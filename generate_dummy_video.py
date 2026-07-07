import os
import subprocess
import cv2
import numpy as np
import sys

# Adjust path to import get_ffmpeg_path from app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app.cropper import get_ffmpeg_path

def generate_dummy_video():
    print("[INFO] Generating dummy video...")
    width, height = 640, 360
    fps = 30
    duration_sec = 3
    total_frames = fps * duration_sec
    
    # 1. Write video frames
    temp_video = "temp_dummy.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_video, fourcc, fps, (width, height))
    
    for i in range(total_frames):
        # Create black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        # Draw a moving square
        x = int(50 + (i / total_frames) * (width - 150))
        y = height // 2
        cv2.rectangle(frame, (x, y - 40), (x + 80, y + 40), (255, 100, 100), -1)
        # Add frame text
        cv2.putText(frame, f"Frame {i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        out.write(frame)
        
    out.release()
    print("[INFO] Video track generated.")
    
    # 2. Add dummy audio track using bundled FFmpeg
    ffmpeg_bin = get_ffmpeg_path()
    output_video = "dummy_with_audio.mp4"
    
    # Generate 3 seconds of silent audio and merge
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", temp_video,
        "-f", "lavfi",
        "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
        "-c:v", "copy",
        "-c:a", "aac",
        "-t", str(duration_sec),
        output_video
    ]
    
    print(f"Running FFmpeg: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    )
    
    # Clean up intermediate video
    if os.path.exists(temp_video):
        os.remove(temp_video)
        
    if result.returncode == 0 and os.path.exists(output_video):
        print(f"[SUCCESS] Generated dummy video with audio at: {os.path.abspath(output_video)}")
    else:
        print("[ERROR] Failed to add audio track.")
        print(result.stderr.decode('utf-8', errors='ignore'))

if __name__ == "__main__":
    generate_dummy_video()
