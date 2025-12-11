from qdrant_client import QdrantClient
from qdrant_client.http import models
import config
import time

# Qdrant client setup
client = QdrantClient(
    url=config.QDRANT_URL,
    api_key=config.API_KEY,
    timeout=60.0
)

# Batch buffer
points_batch = []

BATCH_SIZE = 50
RETRY_COUNT = 3
RETRY_DELAY = 2  # seconds

def create_collection_if_not_exists():
    try:
        client.get_collection(config.COLLECTION_NAME)
        print(f"Collection '{config.COLLECTION_NAME}' already exists.")
    except:
        client.recreate_collection(
            collection_name=config.COLLECTION_NAME,
            vectors=models.VectorParams(size=config.VECTOR_DIM, distance=models.Distance.COSINE)
        )
        print(f"Created collection '{config.COLLECTION_NAME}'.")

def _send_batch(batch):
    for attempt in range(RETRY_COUNT):
        try:
            client.upsert(collection_name=config.COLLECTION_NAME, points=batch, wait=True)
            print(f"✅ Upserted {len(batch)} points to Qdrant")
            return
        except Exception as e:
            print(f"⚠️ Upsert failed (attempt {attempt+1}/{RETRY_COUNT}): {e}")
            time.sleep(RETRY_DELAY)
    print("❌ Failed to upsert batch after retries!")

def add_point_to_batch(point):
    points_batch.append(point)
    if len(points_batch) >= BATCH_SIZE:
        _send_batch(points_batch.copy())
        points_batch.clear()

def flush_batch():
    if points_batch:
        _send_batch(points_batch.copy())
        points_batch.clear()
