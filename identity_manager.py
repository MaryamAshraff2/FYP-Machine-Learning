from qdrant_utils import client
import config

global_id_counter = 1

# Maps (camera_id, local_track_id) → global_id
global_map = {}


def update_qdrant_global_id(point_id, global_id):
    """Update an existing point in Qdrant with the assigned global_id."""
    client.update(
        collection_name=config.COLLECTION_NAME,
        points=[
            {
                "id": point_id,
                "payload": {"global_id": global_id}
            }
        ]
    )
    print(f"✔ Updated Qdrant point {point_id} → global_id={global_id}")


def assign_global_id(camera_id, local_track_id, point_id, matched_global=None):
    """
    Assign or reuse a global ID.

    matched_global → global_id coming from a match (same person)
    point_id → Qdrant point ID of the inserted vector
    """

    global global_id_counter

    # CASE 1: We already know this person globally
    if matched_global:
        global_map[(camera_id, local_track_id)] = matched_global
        update_qdrant_global_id(point_id, matched_global)
        return matched_global

    # CASE 2: New person → assign new global ID
    new_global = global_id_counter
    global_id_counter += 1

    global_map[(camera_id, local_track_id)] = new_global
    update_qdrant_global_id(point_id, new_global)

    return new_global


def get_global_id(camera_id, local_track_id):
    """Return global_id if known, else None."""
    return global_map.get((camera_id, local_track_id), None)
