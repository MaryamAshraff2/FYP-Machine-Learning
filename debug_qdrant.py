# from qdrant_client import QdrantClient
# from qdrant_client.http import models
# import config

# def full_diagnostic():
#     client = QdrantClient(url=config.QDRANT_URL, api_key=config.API_KEY)
    
#     print("🔍 FULL DIAGNOSTIC 🔍")
#     print("="*60)
    
#     # 1. Test connection
#     try:
#         version = client.get_latest_version()
#         print(f"✅ Connected to Qdrant. Version info available.")
#     except:
#         print("❌ Cannot connect to Qdrant")
#         return
    
#     # 2. List all collections
#     print("\n📊 Collections:")
#     try:
#         collections = client.get_collections()
#         for col in collections.collections:
#             print(f"  - {col.name}")
#     except Exception as e:
#         print(f"  Error: {e}")
    
#     # 3. Check specific collection
#     print(f"\n🎯 Checking '{config.COLLECTION_NAME}':")
#     try:
#         info = client.get_collection(config.COLLECTION_NAME)
#         print(f"  Status: {info.status}")
#         print(f"  Vectors count: {info.vectors_count}")
#         print(f"  Points count: {info.points_count}")
        
#         # 4. Try to add a test point
#         print(f"\n🧪 Adding test point...")
#         client.upsert(
#             collection_name=config.COLLECTION_NAME,
#             points=[
#                 models.PointStruct(
#                     id=999999,
#                     vector=[0.5] * 256,
#                     payload={"diagnostic": True, "test": "from_diagnostic"}
#                 )
#             ],
#             wait=True
#         )
#         print(f"  ✅ Test point added (ID: 999999)")
        
#         # 5. Retrieve it back
#         print(f"\n📥 Retrieving test point...")
#         points = client.retrieve(
#             collection_name=config.COLLECTION_NAME,
#             ids=[999999]
#         )
#         if points:
#             print(f"  ✅ Retrieved: ID={points[0].id}, Payload={points[0].payload}")
#         else:
#             print(f"  ❌ Point not found after insertion!")
            
#         # 6. Count all points
#         count = client.count(config.COLLECTION_NAME)
#         print(f"\n📈 Total points in collection: {count.count}")
        
#     except Exception as e:
#         print(f"  ❌ Error: {e}")

# if __name__ == "__main__":
#     full_diagnostic()
