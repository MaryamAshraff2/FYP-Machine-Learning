# pool_manager.py

import numpy as np

# Pool structure:
#   key = (camera_id, track_id)
#   value = [list of embeddings]
pool = {}

def add_embedding(camera_id, track_id, embedding):
    """
    Add a single-frame embedding to the pool.
    When the pool reaches 10 embeddings, compute the pooled (mean) embedding.
    """
    key = (camera_id, track_id)

    # Add embedding to the list
    pool.setdefault(key, []).append(embedding)

    # Pooling condition — every 10 embeddings
    if len(pool[key]) >= 10:
        pooled = np.mean(pool[key], axis=0).tolist()
        pool[key] = []  # reset after pooling
        return pooled

    # Not enough embeddings yet → return None
    return None
