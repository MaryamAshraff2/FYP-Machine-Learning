from qdrant_client.http import models
from embedding_generator import get_embedding_from_model
import time

def create_point_from_embedding(camera_id, local_track_id, frame_number, bbox, 
                                cropped_image=None, model=None, global_id=-1,
                                embedding=None):
    """Create a Qdrant PointStruct for a pooled embedding."""
    if embedding is None:
        embedding = get_embedding_from_model(cropped_image, model, bbox)
    
    timestamp = int(time.time() * 1000)
    cid = int(camera_id)
    tid = int(local_track_id)
    ts = int(timestamp % 1000000)
    point_id = int(f"{cid:02d}{tid:04d}{ts:06d}")

    payload = {
        "camera_id": camera_id,
        "local_track_id": local_track_id,
        "global_id": global_id,
        "frame_number": frame_number,
        "bbox": bbox,
        "status": "active",
        "timestamp": timestamp,
        "embedding_dim": len(embedding),
        "is_pooled": True
    }

    point = models.PointStruct(id=point_id, vector=embedding, payload=payload)
    return point
