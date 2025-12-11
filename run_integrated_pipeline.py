# run_integrated_pipeline.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from qdrant_utils import create_collection_if_not_exists
from embedding_generator import init_reid_model
from video_processor import process_video_stream

def main():
    # 1. Create Qdrant collection
    create_collection_if_not_exists()
    
    # 2. Initialize ReID model (shared across all cameras)
    reid_model = init_reid_model('yolov9m.pt')
    
    # 3. Process videos from different cameras
    camera_configs = [
        {
            "camera_id": 1,
            "video_path": "camera1_video.mp4",  # Replace with actual paths
            "detection_model": "yolov9m.pt"
        },
        {
            "camera_id": 2,
            "video_path": "camera2_video.mp4",
            "detection_model": "yolov9m.pt"
        }
    ]
    
    print("Starting multi-camera ReID pipeline...")
    
    # For simplicity, process one camera at a time
    # In production, you might want to use threading for multiple cameras
    for config in camera_configs:
        print(f"Processing Camera {config['camera_id']}...")
        process_video_stream(
            camera_id=config['camera_id'],
            video_path=config['video_path'],
            detection_model_path=config['detection_model']
        )
    
    print("✅ Pipeline completed!")

if __name__ == "__main__":
    main()