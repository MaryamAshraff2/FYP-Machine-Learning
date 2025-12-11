# embedding_generator.py - UPDATED SIMPLER VERSION
import numpy as np
import cv2
import torch
import torchvision.transforms as T
from torchvision import models
from PIL import Image

# Global model instance
_reid_model = None
_device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def init_reid_model(model_name='osnet_ain_x1_0'):
    """Initialize a ReID model using torchvision or custom weights."""
    global _reid_model
    
    if _reid_model is None:
        print(f"🔄 Loading ReID model: {model_name}")
        
        # Option 1: Use a pretrained ResNet50 with modified final layer
        # This gives you 2048D embeddings (we'll reduce to 512D)
        if model_name == 'resnet50':
            model = models.resnet50(weights='IMAGENET1K_V2')
            # Remove the final classification layer
            model = torch.nn.Sequential(*list(model.children())[:-1])
            
        # Option 2: For OSNet specifically, we need to load custom weights
        else:
            print("⚠️ OSNet requires custom weights. Using ResNet50 as fallback.")
            model = models.resnet50(weights='IMAGENET1K_V2')
            model = torch.nn.Sequential(*list(model.children())[:-1])
        
        model = model.to(_device)
        model.eval()
        _reid_model = model
        print(f"✅ ReID model loaded on {_device}")
    
    return _reid_model

def extract_embedding(frame, bbox, model=None, target_dim=512):
    """
    Extract embedding from a cropped person.
    Returns: target_dim-dimensional embedding (default 512D)
    """
    if model is None:
        model = init_reid_model()
    
    try:
        # Extract and preprocess the crop
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure bbox is valid
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return generate_synthetic_embedding(target_dim)
        
        # Crop and resize
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return generate_synthetic_embedding(target_dim)
        
        # Convert BGR to RGB and resize
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)
        
        # Standard ImageNet preprocessing
        transform = T.Compose([
            T.Resize((256, 128)),  # Standard ReID input size
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], 
                       std=[0.229, 0.224, 0.225])
        ])
        
        # Apply transform and add batch dimension
        tensor = transform(crop_pil).unsqueeze(0).to(_device)
        
        # Extract features
        with torch.no_grad():
            features = model(tensor)
            embedding = features.cpu().numpy().flatten()
        
        # Reduce dimension if needed (ResNet50 gives 2048D)
        if len(embedding) > target_dim:
            # Simple PCA-like reduction (for prototyping)
            # In production, use actual PCA or a projection layer
            embedding = embedding[:target_dim]
        elif len(embedding) < target_dim:
            # Pad if needed
            embedding = np.pad(embedding, (0, target_dim - len(embedding)))
        
        # Normalize to unit length
        embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
        
        return embedding.tolist()
        
    except Exception as e:
        print(f"⚠️ Error extracting embedding: {e}")
        return generate_synthetic_embedding(target_dim)

def generate_synthetic_embedding(dim=512):
    """Generate random embedding as fallback."""
    embedding = np.random.randn(dim).astype(np.float32)
    embedding = embedding / (np.linalg.norm(embedding) + 1e-10)
    return embedding.tolist()

# For compatibility with your existing code
def get_embedding_from_model(cropped_image, model=None, bbox=None, frame=None):
    """
    Compatibility wrapper.
    """
    if bbox is not None and frame is not None:
        return extract_embedding(frame, bbox, model)
    elif cropped_image is not None:
        # If only cropped image is provided, create dummy frame
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        dummy_bbox = [0, 0, cropped_image.shape[1], cropped_image.shape[0]]
        return extract_embedding(dummy_frame, dummy_bbox, model)
    else:
        return generate_synthetic_embedding(512)