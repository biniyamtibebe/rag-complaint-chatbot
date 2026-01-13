import pandas as pd
import chromadb
import os
from tqdm import tqdm  # nice progress bar

def load_prebuilt_vector_store(parquet_path=r'C:\Users\hp\Downloads\complaint_embeddings.parquet'):
    """
    Load pre-built embeddings from parquet into ChromaDB with batch adding to avoid batch size limit.
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {os.path.abspath(parquet_path)}")

    print(f"Loading pre-built embeddings from: {os.path.abspath(parquet_path)}")
    
    df = pd.read_parquet(parquet_path)
    print(f"Loaded {len(df):,} chunks from parquet")
    print("Columns:", df.columns.tolist())

    client = chromadb.PersistentClient(path="vector_store/")
    collection_name = "cfpb_full_complaints"
    
    # Get or create collection (delete old one if you want fresh start)
    try:
        client.delete_collection(collection_name)
    except:
        pass  # collection didn't exist
    
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # optional: good for sentence embeddings
    )

    BATCH_SIZE = 5000  # safe value, can go up to ~5461 on most systems

    embeddings_list = df['embedding'].tolist()
    documents_list = df['document'].tolist()
    ids_list = df['id'].astype(str).tolist()
    metadatas_list = df['metadata'].tolist()

    print(f"Adding {len(df):,} items in batches of {BATCH_SIZE}...")

    for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Indexing batches"):
        end = min(i + BATCH_SIZE, len(df))
        
        batch_embeddings = embeddings_list[i:end]
        batch_documents  = documents_list[i:end]
        batch_ids        = ids_list[i:end]
        batch_metadatas  = metadatas_list[i:end]

        collection.add(
            embeddings=batch_embeddings,
            documents=batch_documents,
            metadatas=batch_metadatas,
            ids=batch_ids
        )

    final_count = collection.count()
    print(f"Successfully loaded {final_count:,} documents into collection '{collection_name}'")
    print("Vector store is now ready for querying!")

    return collection