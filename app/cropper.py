import os
import urllib.request
import subprocess
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import imageio_ffmpeg

def get_ffmpeg_path():
    """Get the path to the ffmpeg executable bundled with imageio-ffmpeg."""
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        print(f"Error getting ffmpeg path from imageio-ffmpeg: {e}")
        return "ffmpeg"  # Fallback to system path

def ensure_model_downloaded():
    """Downloads the MediaPipe full-range Face Detector model if not already present.
    The full-range model detects faces at any distance (not just close-up selfies).
    """
    model_dir = os.path.dirname(os.path.abspath(__file__))
    # Prefer full-range model — handles distant and small faces in wide shots
    model_path = os.path.join(model_dir, "blaze_face_full_range.tflite")
    if not os.path.exists(model_path):
        url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_full_range/float16/1/blaze_face_full_range.tflite"
        print(f"[INFO] Downloading full-range face detection model from: {url}")
        os.makedirs(model_dir, exist_ok=True)
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as response, open(model_path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"[INFO] Full-range model downloaded to {model_path}")
        except Exception as e:
            print(f"[WARN] Could not download full-range model ({e}), falling back to short-range.")
            model_path = os.path.join(model_dir, "blaze_face_short_range.tflite")
            if not os.path.exists(model_path):
                url = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
                req2 = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
                with urllib.request.urlopen(req2, timeout=30) as response, open(model_path, 'wb') as out_file:
                    out_file.write(response.read())
    return model_path

def kalman_smooth(coords, q_noise=0.05, r_noise=15.0):
    """
    Applies a 1D Linear Kalman Filter to smooth face X-coordinates.
    A position-only state model acts as an adaptive low-pass filter,
    avoiding velocity-induced overshoots and oscillations.
    q_noise: controls process covariance (smaller = smoother, less responsive)
    r_noise: controls measurement covariance (larger = smoother, ignores fluctuations)
    """
    if len(coords) == 0:
        return []
    
    smoothed = []
    x = coords[0]  # Initial state estimate (position)
    P = 1.0        # Initial state covariance
    
    for z in coords:
        # Predict step
        x_pred = x
        P_pred = P + q_noise
        
        # Update step
        y = z - x_pred     # Measurement residual
        S = P_pred + r_noise  # Residual covariance
        K = P_pred / S     # Kalman gain
        
        x = x_pred + K * y
        P = (1.0 - K) * P_pred
        
        smoothed.append(x)
        
    return smoothed

def moving_average_smooth(coords, window_size=25):
    """
    Applies a Symmetric Moving Average window to smooth face X-coordinates.
    Symmetric window prevents lagging behind the actual face movement.
    """
    if len(coords) == 0:
        return []
    
    smoothed = []
    n = len(coords)
    k = window_size // 2
    
    for i in range(n):
        start = max(0, i - k)
        end = min(n, i + k + 1)
        window = coords[start:end]
        smoothed.append(sum(window) / len(window))
        
    return smoothed

def process_video_pipeline(
    input_path: str,
    output_path: str,
    smoothness_window: int = 25,
    smoothing_method: str = "moving_average",  # "moving_average" or "kalman"
    priority: str = "Center Face",             # "Center Face" or "Largest Face"
    task_id: str = None,
    progress_store: dict = None
):
    """
    Executes the 4-phase smart cropping pipeline using the new MediaPipe Tasks API.
    Updates progress_store[task_id] with percentage and current status.
    """
    def update_progress(percentage: float, status: str):
        if progress_store is not None and task_id is not None:
            if task_id in progress_store:
                progress_store[task_id].update({
                    "percentage": round(percentage, 1),
                    "status": status
                })
            else:
                progress_store[task_id] = {
                    "percentage": round(percentage, 1),
                    "status": status,
                    "completed": False,
                    "error": None
                }
        print(f"[{task_id}] {status} - {percentage:.1f}%")

    try:
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found at {input_path}")

        # --- Phase A: Video Ingestion & Analysis ---
        update_progress(0.0, "Initializing video reader...")
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Failed to open the input video file using OpenCV.")
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0 or width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions or frame count detected.")
            
        update_progress(2.0, f"Analysis: Scanning video ({width}x{height}, {fps:.1f} FPS, {total_frames} frames)...")
        
        # Ensure MediaPipe Tasks Face Detection Model is downloaded
        model_path = ensure_model_downloaded()
        
        # Set up MediaPipe Tasks options
        # Lower confidence threshold catches smaller/distant faces better
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.30
        )

        # Detection scale: downscale wide frames so the model can spot smaller faces.
        # MediaPipe works best on images ~720px wide; faces look "larger" at lower res.
        DETECT_MAX_W = 720
        if width > DETECT_MAX_W:
            detect_scale = DETECT_MAX_W / width
        else:
            detect_scale = 1.0
        detect_w = int(width * detect_scale)
        detect_h = int(height * detect_scale)
        
        raw_x_coordinates = []
        last_known_x = width / 2.0  # Initial default: center of the frame
        
        # Open detector in a context manager
        with vision.FaceDetector.create_from_options(options) as face_detector:
            frame_idx = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Downscale frame for detection (improves detection of small/distant faces)
                if detect_scale < 1.0:
                    small_frame = cv2.resize(frame, (detect_w, detect_h), interpolation=cv2.INTER_LINEAR)
                else:
                    small_frame = frame
                rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # Perform Face Detection
                results = face_detector.detect(mp_image)
                target_x = last_known_x
                
                if results.detections:
                    selected_detection = None
                    
                    if len(results.detections) == 1:
                        selected_detection = results.detections[0]
                    else:
                        # Multi-face priority logic
                        if priority == "Largest Face":
                            max_area = -1.0
                            for detection in results.detections:
                                bbox = detection.bounding_box
                                area = bbox.width * bbox.height
                                if area > max_area:
                                    max_area = area
                                    selected_detection = detection
                        else:  # "Center Face"
                            min_dist_to_center = width * 2.0
                            center_point = width / 2.0
                            for detection in results.detections:
                                bbox = detection.bounding_box
                                center_x_pos = float(bbox.origin_x) + (float(bbox.width) / 2.0)
                                dist = abs(center_x_pos - center_point)
                                if dist < min_dist_to_center:
                                    min_dist_to_center = dist
                                    selected_detection = detection
                                    
                    if selected_detection:
                        bbox = selected_detection.bounding_box
                        # Scale detection coords back to original frame resolution
                        center_x_pos = (float(bbox.origin_x) + float(bbox.width) / 2.0) / detect_scale
                        target_x = center_x_pos
                        last_known_x = target_x
                        
                raw_x_coordinates.append(target_x)
                frame_idx += 1
                
                # Progress mapping: Phase A runs from 2% to 45%
                if frame_idx % max(1, total_frames // 20) == 0 or frame_idx == total_frames:
                    p = 2.0 + (frame_idx / total_frames) * 43.0
                    update_progress(p, f"Analysis: Scanning frame {frame_idx}/{total_frames}...")
                    
        cap.release()
        
        if len(raw_x_coordinates) == 0:
            raise ValueError("Failed to extract frame coordinates or video is empty.")
            
        # --- Phase B: Virtual Camera Motion Smoothing ---
        update_progress(45.0, "Smoothing virtual camera coordinates...")
        if smoothing_method == "kalman":
            r_val = float(smoothness_window) * 0.6
            q_val = 1.0 / float(smoothness_window) if smoothness_window > 0 else 0.05
            smoothed_x = kalman_smooth(raw_x_coordinates, q_noise=q_val, r_noise=r_val)
        else:
            smoothed_x = moving_average_smooth(raw_x_coordinates, window_size=smoothness_window)
            
        # --- Phase C: Crop frames → temp AVI using MJPG codec ---
        # MJPG (Motion JPEG) is always built into OpenCV — no external codec
        # needed, never crashes. We write to AVI then FFmpeg converts to mp4.
        # (stdin pipe approach was abandoned: asyncio's ProactorEventLoop on
        # Windows silently drops pipe writes, so FFmpeg received 0 frames.)
        update_progress(50.0, "Preparing to render cropped frames...")

        # Enforce even dimensions for codec compatibility
        H_crop = (height // 2) * 2
        W_crop = int(H_crop * (9.0 / 16.0))
        W_crop = (W_crop // 2) * 2

        if W_crop > width:
            W_crop = (width // 2) * 2

        import tempfile, os as _os, shutil as _shutil

        # Write temp AVI to system temp dir (short path, no spaces)
        temp_dir = tempfile.gettempdir()
        temp_avi_path = os.path.join(temp_dir, f"crop_{task_id}.avi")

        fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        out = cv2.VideoWriter(temp_avi_path, fourcc, fps, (W_crop, H_crop))

        if not out.isOpened():
            raise ValueError("Failed to open OpenCV VideoWriter (MJPG). Check OpenCV installation.")

        cap = cv2.VideoCapture(input_path)
        frame_idx = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                s_x = smoothed_x[min(frame_idx, len(smoothed_x) - 1)]
                left = int(round(s_x - W_crop / 2))
                right = left + W_crop

                # Clamp to frame boundaries
                if left < 0:
                    left = 0
                    right = W_crop
                elif right > width:
                    right = width
                    left = width - W_crop

                left = max(0, left)
                right = min(width, right)

                cropped_frame = frame[0:H_crop, left:right]
                cropped_frame = np.ascontiguousarray(cropped_frame)

                # Guarantee exact dimensions before writing
                if cropped_frame.shape[1] != W_crop or cropped_frame.shape[0] != H_crop:
                    cropped_frame = cv2.resize(cropped_frame, (W_crop, H_crop), interpolation=cv2.INTER_LINEAR)

                out.write(cropped_frame)

                frame_idx += 1
                if frame_idx % max(1, total_frames // 20) == 0 or frame_idx == total_frames:
                    p = 50.0 + (frame_idx / total_frames) * 35.0
                    update_progress(p, f"Rendering: Writing frame {frame_idx}/{total_frames}...")
        finally:
            cap.release()
            out.release()

        if not os.path.exists(temp_avi_path) or os.path.getsize(temp_avi_path) < 1000:
            raise ValueError(f"Temp AVI was not written correctly ({os.path.getsize(temp_avi_path) if os.path.exists(temp_avi_path) else 0} bytes).")

        # --- Phase D: FFmpeg converts AVI → MP4 (h264) + mux audio ---
        update_progress(87.0, "Encoding to h264 and merging audio...")
        ffmpeg_bin = get_ffmpeg_path()

        ffmpeg_cmd = [
            ffmpeg_bin,
            "-y",
            "-i", temp_avi_path,
            "-i", input_path,
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            output_path
        ]

        print(f"[INFO] Running FFmpeg: {' '.join(ffmpeg_cmd)}")
        result = subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        )

        # Cleanup temp AVI
        try:
            if os.path.exists(temp_avi_path):
                os.remove(temp_avi_path)
        except Exception as e:
            print(f"[WARN] Could not remove temp AVI: {e}")

        if result.returncode != 0:
            stderr_str = result.stderr.decode('utf-8', errors='ignore')
            print(f"[ERROR] FFmpeg failed (code {result.returncode}):\n{stderr_str}")
            raise RuntimeError(f"FFmpeg encoding failed: {stderr_str[-400:]}")

        out_size = os.path.getsize(output_path) if os.path.exists(output_path) else 0
        if out_size < 1000:
            raise FileNotFoundError(f"Output MP4 is invalid ({out_size} bytes).")
            
        if progress_store is not None and task_id is not None:
            if task_id in progress_store:
                progress_store[task_id].update({
                    "percentage": 100.0,
                    "status": "Complete! Ready to download.",
                    "completed": True,
                    "error": None
                })
            
    except Exception as e:
        import traceback
        err_msg = str(e)
        print(f"Error in video pipeline: {err_msg}")
        traceback.print_exc()
        if progress_store is not None and task_id is not None:
            if task_id in progress_store:
                progress_store[task_id].update({
                    "percentage": 100.0,
                    "status": f"Failed: {err_msg}",
                    "completed": True,
                    "error": err_msg
                })
