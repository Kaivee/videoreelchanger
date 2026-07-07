import cv2
import os

def extract_frames():
    video_path = "output.mp4"
    if not os.path.exists(video_path):
        print(f"Error: {video_path} not found.")
        return
        
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Extracting keyframes from {video_path}. Total frames: {total_frames}")
    
    indices = [0, total_frames // 2, total_frames - 1]
    names = ["frame_first.jpg", "frame_middle.jpg", "frame_last.jpg"]
    
    for idx, name in zip(indices, names):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            cv2.imwrite(name, frame)
            print(f"Saved {name} at frame index {idx} (shape: {frame.shape})")
        else:
            print(f"Failed to read frame at index {idx}")
            
    cap.release()

if __name__ == "__main__":
    extract_frames()
