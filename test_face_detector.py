import os
import urllib.request
import cv2
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app.cropper import ensure_model_downloaded
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

IMAGE_URL = "https://upload.wikimedia.org/wikipedia/commons/8/8d/President_Barack_Obama.jpg"
IMAGE_PATH = "obama.jpg"

def run_face_test():
    # Download image
    if not os.path.exists(IMAGE_PATH):
        print(f"Downloading sample image from {IMAGE_URL}...")
        req = urllib.request.Request(
            IMAGE_URL,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response, open(IMAGE_PATH, 'wb') as out_file:
            out_file.write(response.read())
    
    # Load model
    model_path = ensure_model_downloaded()
    
    # Initialize detector
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.FaceDetectorOptions(base_options=base_options, min_detection_confidence=0.45)
    
    with vision.FaceDetector.create_from_options(options) as face_detector:
        # Load image with OpenCV
        image = cv2.imread(IMAGE_PATH)
        height, width, _ = image.shape
        print(f"Loaded image. Resolution: {width}x{height}")
        
        # Convert to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        
        # Run detection
        results = face_detector.detect(mp_image)
        print("Detections found:", len(results.detections))
        
        for i, detection in enumerate(results.detections):
            bbox = detection.bounding_box
            center_x = bbox.origin_x + bbox.width / 2
            center_y = bbox.origin_y + bbox.height / 2
            
            # Print relative coords
            rel_x = center_x / width
            rel_y = center_y / height
            print(f"Detection {i}:")
            print(f"  Pixel Bounding Box: origin_x={bbox.origin_x}, origin_y={bbox.origin_y}, w={bbox.width}, h={bbox.height}")
            print(f"  Pixel Center: X={center_x:.1f}, Y={center_y:.1f}")
            print(f"  Relative Center: X={rel_x:.4f}, Y={rel_y:.4f}")
            
if __name__ == "__main__":
    run_face_test()
