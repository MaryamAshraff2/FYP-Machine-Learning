from qdrant_utils import client
import config

def assign_global_id(point_id, matched_global_id):

    client.update(
        collection_name=config.COLLECTION_NAME,
        points=[{
            "id": point_id,
            "payload": {
                "global_id": matched_global_id
            }
        }]
    )

    print(f"✔ Updated global_id for point {point_id} → {matched_global_id}")
