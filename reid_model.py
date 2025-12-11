import numpy as np
import torch
import cv2
from ultralytics import YOLO
# Import necessary utility functions (assuming ReID class is defined elsewhere or imported)
from ultralytics.utils.plotting import save_one_box
from ultralytics.utils.ops import xywh2xyxy

# --- (Your existing ReID class definition goes here, unchanged) ---

class ReID:
    # ... (Implementation remains the same) ...
    """YOLO model as encoder for re-identification."""

    def __init__(self, model: str):
        # Initialize encoder for re-identification.
        self.model = YOLO(model)
        try:
            embed_layer = [len(self.model.model.model) - 2] if ".pt" in model else [-1]
        except Exception:
            embed_layer = [-1] 
            
        self.model(embed=embed_layer, verbose=False, save=False)

    def __call__(self, img: np.ndarray, dets: np.ndarray) -> list[np.ndarray]:
        # Extract embeddings for detected objects.
        # ... (Implementation remains the same) ...
        boxes_tensor = xywh2xyxy(torch.from_numpy(dets[:, :4]))
        cropped_objects = [
            save_one_box(det, img, save=False) 
            for det in boxes_tensor
        ]
        feats = self.model.predictor(cropped_objects)
        
        if len(feats) != dets.shape[0] and feats[0].shape[0] == dets.shape[0]:
            feats = feats[0] 
            
        return [f.cpu().numpy() for f in feats]

# --- NEW UTILITY FUNCTION TO FORMAT DETECTIONS ---

def format_yolo_output(results, target_classes=None) -> np.ndarray:
    """
    Converts YOLO detection results into the required (x_center, y_center, w, h, conf, class_id) format.
    
    Args:
        results: The output object from YOLO's predict() method.
        target_classes: A list of class IDs (integers) to filter for (e.g., [0] for 'person').
    
    Returns:
        np.ndarray: Detections in the required format.
    """
    if not results or not results[0].boxes.data.numel():
        return np.empty((0, 6), dtype=np.float32)

    # Get the raw detection tensor (x_min, y_min, x_max, y_max, conf, class_id)
    data = results[0].boxes.data.cpu().numpy()

    # Filter by target class if specified
    if target_classes is not None:
        data = data[np.isin(data[:, 5], target_classes)]
    
    if data.shape[0] == 0:
        return np.empty((0, 6), dtype=np.float32)

    # 1. Convert xyxy (min/max) to xywh (center, w, h)
    x_min, y_min, x_max, y_max, conf, class_id = data.T
    
    w = x_max - x_min
    h = y_max - y_min
    x_center = x_min + w / 2
    y_center = y_min + h / 2
    
    # 2. Stack and transpose back to (N, 6)
    formatted_dets = np.stack([x_center, y_center, w, h, conf, class_id], axis=1)
    
    return formatted_dets.astype(np.float32)


# --- MODIFIED VIDEO PROCESSING LOOP WITH ACTUAL DETECTION ---

def run_tracking_and_reid(video_path: str, reid_model_path: str, detection_model_path: str):
    
    # --- 1. Initialization ---
    # A. Re-ID Encoder (Feature Extractor)
    reid_encoder = ReID(model=reid_model_path)
    # B. Object Detector (Provides bounding boxes)
    detector = YOLO(detection_model_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    frame_count = 0
    # YOLO COCO class ID for 'person' is 0. We'll only track people for Re-ID.
    TARGET_CLASSES = [0] 

    print(f"Tracking and Re-ID started. Target classes: {TARGET_CLASSES}")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        
        # --- (A) OBJECT DETECTION (Actual Detection) ---
        # Run the detector model on the current frame
        detection_results = detector.predict(source=frame, verbose=False)
        
        # --- (B) FORMAT DETECTION OUTPUT ---
        # Convert detector results into the required (x_center, y_center, w, h, conf, class_id) format
        dets = format_yolo_output(detection_results, target_classes=TARGET_CLASSES)
        
        if dets.shape[0] > 0:
            # --- (C) FEATURE EXTRACTION (ReID) ---
            # Call the ReID encoder with the current frame and the actual detections
            feature_embeddings = reid_encoder(img=frame, dets=dets)
            print(feature_embeddings)
            
            # --- (D) TRACKING / RE-ID LOGIC (Post-Processing) ---
            # This is where the feature embeddings are used to assign IDs.
            # print(f"Frame {frame_count}: Detected {dets.shape[0]} objects.")
            # print(f"  Extracted {len(feature_embeddings)} embeddings (Dim: {feature_embeddings[0].shape})")
            
            # Example visualization of bounding boxes (optional)
            for i in range(dets.shape[0]):
                x, y, w, h = dets[i, :4]
                # Convert back to xyxy for drawing (requires original image size for scaling)
                x1 = int(x - w/2)
                y1 = int(y - h/2)
                x2 = int(x + w/2)
                y2 = int(y + h/2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Display the frame with bounding boxes 
        cv2.imshow('Tracking and Re-ID Pipeline', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # --- Cleanup ---
    cap.release()
    cv2.destroyAllWindows()
    print("\nVideo processing complete.")


if __name__ == "__main__":
    # --- Configuration ---
    VIDEO_FILE = 'NED-KHI-P26_001_2025-09-03-08-20-01_2025-09-03-08-30-00 (online-video-cutter.com).mp4'  # <<< MUST BE A VALID VIDEO PATH
    # Standard YOLO for Bounding Boxes
    DETECTION_MODEL_PATH = 'yolov9m.pt' 
    # The same or a dedicated model for feature extraction
    REID_MODEL_PATH = 'yolov9m.pt' 

    # To run this, replace 'my_input_video.mp4' with a path to a video file 
    # (e.g., a video with people).
    
    run_tracking_and_reid(VIDEO_FILE, REID_MODEL_PATH, DETECTION_MODEL_PATH)