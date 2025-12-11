# video_processor.py
from pool_manager import add_embedding
from embedding_generator import get_embedding_from_model, init_reid_model
import cv2
import numpy as np

def process_video_stream(camera_id, video_path, detection_model_path, reid_model_path='yolov9m.pt'):
    """
    Process video stream with YOLO detection and ReID feature extraction.
    
    Args:
        camera_id: Unique ID for this camera
        video_path: Path to video file or camera index
        detection_model_path: Path to YOLO detection model
        reid_model_path: Path to ReID feature extractor model
    """
    from ultralytics import YOLO
    from deep_sort_realtime.deepsort_tracker import DeepSort
    
    # Initialize models
    print("Initializing models...")
    detector = YOLO(detection_model_path)
    reid_model = init_reid_model(reid_model_path)
    tracker = DeepSort(max_age=30)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Could not open video: {video_path}")
        return
    
    frame_id = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # Run detection
        detection_results = detector(frame, verbose=False)
        
        if detection_results and detection_results[0].boxes is not None:
            # Format detections for DeepSORT
            detections = []
            boxes = detection_results[0].boxes
            for box in boxes:
                if box.cls == 0:  # Person class only
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, 'person'))
            
            # Update tracker
            tracks = tracker.update_tracks(detections, frame=frame)
            
            # Process each track
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                bbox = track.to_ltrb()
                x1, y1, x2, y2 = bbox
                
                # Crop person from frame
                x1_int, y1_int, x2_int, y2_int = map(int, [x1, y1, x2, y2])
                if x1_int < x2_int and y1_int < y2_int:  # Valid bbox
                    cropped_person = frame[y1_int:y2_int, x1_int:x2_int]
                    
                    # Get embedding using ReID model
                    embedding = get_embedding_from_model(
                        cropped_image=cropped_person,
                        model=reid_model,
                        bbox=[x1, y1, x2, y2],
                        frame=frame
                    )
                    
                    # Add to pooling manager
                    pooled = add_embedding(
                        camera_id=camera_id,
                        track_id=track_id,
                        embedding=embedding
                    )
                    
                    # Send to Qdrant if pooling threshold reached
                    if pooled is not None:
                        from data_ingest import add_person_to_qdrant
                        
                        add_person_to_qdrant(
                            camera_id=camera_id,
                            local_track_id=track_id,
                            frame_number=frame_id,
                            bbox=[x1, y1, x2, y2],
                            cropped_image=cropped_person,
                            model=reid_model,
                            global_id=-1
                        )
                        
                        # Visualize
                        cv2.rectangle(frame, (x1_int, y1_int), (x2_int, y2_int), 
                                    (0, 255, 0), 2)
                        cv2.putText(frame, f"ID: {track_id}", (x1_int, y1_int - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Display frame (optional)
        cv2.imshow(f'Camera {camera_id}', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Finished processing video for camera {camera_id}")