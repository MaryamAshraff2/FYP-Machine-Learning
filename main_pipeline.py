# main_pipeline.py
import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import time
from collections import defaultdict
from embedding_generator import init_reid_model, extract_embedding
from data_ingest import create_point_from_embedding
from qdrant_utils import add_point_to_batch, flush_batch, create_collection_if_not_exists

class PersonReIDPipeline:
    def __init__(self, 
                 camera_id=1,
                 video_source=0,
                 yolo_model_path='yolov8n.pt',
                 reid_model_path='osnet_ain_x1_0.pt',
                 pooling_threshold=10,
                 conf_threshold=0.5,
                 iou_threshold=0.5):
        
        self.camera_id = camera_id
        
        # Initialize models
        print("🚀 Initializing YOLOv8...")
        self.detector = YOLO(yolo_model_path)
        
        print("🚀 Initializing DeepSORT...")
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            nms_max_overlap=1.0,
            max_cosine_distance=0.4,
            nn_budget=None,
            override_track_class=None,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=True
        )
        
        # To:
        print("🚀 Initializing ReID model...")
        self.reid_model = init_reid_model('resnet50')  # Use 'resnet50' instead
        
        # Pooling configuration
        self.pooling_threshold = pooling_threshold
        self.embedding_pools = defaultdict(list)  # (track_id) -> list of embeddings
        self.track_metadata = defaultdict(dict)   # (track_id) -> metadata
        
        # Performance tracking
        self.frame_count = 0
        self.total_processing_time = 0
        
        # Open video source
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise ValueError(f"❌ Cannot open video source: {video_source}")
        
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"📊 Video FPS: {self.fps:.1f}")
        
        # Qdrant setup
        create_collection_if_not_exists()
        
    def extract_and_pool_embeddings(self, frame, bbox, track_id):
        """
        Extract OSNet embedding and apply mean pooling.
        Returns pooled embedding if threshold reached, None otherwise.
        """
        try:
            # Extract OSNet embedding
            embedding = extract_embedding(
                frame=frame,
                bbox=bbox,
                model=self.reid_model
            )
            
            if embedding is None:
                return None
            
            # Add to pooling buffer
            self.embedding_pools[track_id].append(embedding)
            
            # Check if we have enough samples for pooling
            if len(self.embedding_pools[track_id]) >= self.pooling_threshold:
                # Perform mean pooling
                pooled_embedding = np.mean(self.embedding_pools[track_id], axis=0).tolist()
                
                # Clear the pool for this track
                self.embedding_pools[track_id] = []
                
                return pooled_embedding
            
            return None
            
        except Exception as e:
            print(f"⚠️ Error extracting/pooling embedding for track {track_id}: {e}")
            return None
    
    def process_frame(self, frame):
        """Process a single frame."""
        start_time = time.time()
        self.frame_count += 1
        
        # Run YOLO detection
        results = self.detector(frame, conf=0.5, iou=0.5, verbose=False)[0]
        
        # Format detections for DeepSORT
        detections = []
        if results.boxes is not None:
            boxes = results.boxes.cpu().numpy()
            for box in boxes:
                if box.cls == 0:  # Person class
                    x1, y1, x2, y2 = box.xyxy[0]
                    conf = box.conf[0]
                    detections.append(([x1, y1, x2 - x1, y2 - y1], conf, 'person'))
        
        # Update DeepSORT tracker
        tracks = self.tracker.update_tracks(detections, frame=frame)
        
        # Process each tracked person
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_ltrb()  # [x1, y1, x2, y2]
            
            # Store metadata
            if track_id not in self.track_metadata:
                self.track_metadata[track_id] = {
                    'first_seen': self.frame_count,
                    'last_seen': self.frame_count,
                    'bbox_history': [],
                    'frame_numbers': []
                }
            
            # Update metadata
            self.track_metadata[track_id]['last_seen'] = self.frame_count
            self.track_metadata[track_id]['bbox_history'].append(bbox)
            self.track_metadata[track_id]['frame_numbers'].append(self.frame_count)
            
            # Extract and pool embeddings
            pooled_embedding = self.extract_and_pool_embeddings(frame, bbox, track_id)
            
            # If pooling threshold reached, send to Qdrant
            if pooled_embedding is not None:
                metadata = self.track_metadata[track_id]
                
                # Calculate average bbox from history
                avg_bbox = np.mean(metadata['bbox_history'][-self.pooling_threshold:], axis=0)
                
                # Send to Qdrant
                # from data_ingest import create_point_from_embedding, flush_batch, add_point_to_batch

                # Create Qdrant point
                point = create_point_from_embedding(
                    camera_id=self.camera_id,
                    local_track_id=track_id,
                    frame_number=self.frame_count,
                    bbox=avg_bbox.tolist(),
                    embedding=pooled_embedding
                )
                add_point_to_batch(point)

                # Clear old metadata to prevent memory leak
                if len(metadata['bbox_history']) > 100:  # Keep last 100 entries
                    metadata['bbox_history'] = metadata['bbox_history'][-50:]
                    metadata['frame_numbers'] = metadata['frame_numbers'][-50:]
        
        # Calculate and display FPS
        processing_time = time.time() - start_time
        self.total_processing_time += processing_time
        avg_fps = self.frame_count / self.total_processing_time if self.total_processing_time > 0 else 0
        
        # Display frame with tracking info
        self.display_frame(frame, tracks, avg_fps)
        
        return frame
    
    def display_frame(self, frame, tracks, avg_fps):
        """Display frame with tracking information."""
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            bbox = track.to_ltrb()
            x1, y1, x2, y2 = map(int, bbox)
            
            # Draw bounding box
            color = (0, 255, 0)  # Green
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw track ID
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Draw pooling status
            pool_size = len(self.embedding_pools.get(track_id, []))
            cv2.putText(frame, f"Pool: {pool_size}/{self.pooling_threshold}", 
                       (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {avg_fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display camera info
        cv2.putText(frame, f"Camera: {self.camera_id}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display statistics
        cv2.putText(frame, f"Active Tracks: {len(self.track_metadata)}", (10, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow(f'Camera {self.camera_id} - Person ReID', frame)
    
    def run(self):
        """Main loop to process video."""
        print(f"🎬 Starting Person ReID Pipeline for Camera {self.camera_id}")
        print("Press 'q' to quit, 'p' to pause/resume")
        
        paused = False
        
        while self.cap.isOpened():
            if not paused:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Process frame
                processed_frame = self.process_frame(frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                paused = not paused
                print(f"{'⏸️ Paused' if paused else '▶️ Resumed'}")
        
        # Cleanup
        self.cap.release()
        cv2.destroyAllWindows()
        flush_batch()
        
        # Print statistics
        print(f"\n📊 Pipeline Statistics for Camera {self.camera_id}:")
        print(f"   Total frames processed: {self.frame_count}")
        print(f"   Average FPS: {self.frame_count/self.total_processing_time:.1f}")
        print(f"   Total unique tracks: {len(self.track_metadata)}")
        print(f"   Embedding pools active: {len(self.embedding_pools)}")
        print("✅ Pipeline completed!")

def main():
    """Main function to run the pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Person ReID Pipeline')
    parser.add_argument('--camera', type=int, default=1, help='Camera ID')
    parser.add_argument('--source', type=str, default='0', 
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--yolo-model', type=str, default='yolov8n.pt',
                       help='Path to YOLO model')
    parser.add_argument('--reid-model', type=str, default='osnet_ain_x1_0.pt',
                       help='Path to OSNet ReID model')
    parser.add_argument('--pooling', type=int, default=10,
                       help='Number of frames for mean pooling')
    
    args = parser.parse_args()
    
    try:
        # Convert source to int if it's a webcam index
        video_source = int(args.source) if args.source.isdigit() else args.source
        
        # Initialize and run pipeline
        pipeline = PersonReIDPipeline(
            camera_id=args.camera,
            video_source=video_source,
            yolo_model_path=args.yolo_model,
            reid_model_path=args.reid_model,
            pooling_threshold=args.pooling
        )
        
        pipeline.run()
        
    except Exception as e:
        print(f"❌ Error in pipeline: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()