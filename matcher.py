# matcher.py
from qdrant_client import QdrantClient
from config import COLLECTION

client = QdrantClient(url="http://localhost:6333")

def match_across_cameras(new_embedding, exclude_camera=None):
    results = client.search(
        collection_name=COLLECTION,
        query_vector=new_embedding,
        limit=5,
        query_filter={
            "must_not": [
                {"key": "camera_id", "match": {"value": exclude_camera}}
            ]
        }
    )
    return results
