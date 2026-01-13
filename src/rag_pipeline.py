import pandas as pd
import chromadb
import os
from tqdm import tqdm   # For nice progress bar (pip install tqdm if not installed)

# ──── Add / make sure these are present ────
from sentence_transformers import SentenceTransformer
from transformers import pipeline
# Optional: for better error handling
import traceback

def load_prebuilt_vector_store(parquet_path=r"C:\Users\hp\Downloads\complaint_embeddings.parquet"):
    """
    Load pre-built embeddings from parquet into ChromaDB with **batching**
    to avoid the max batch size error (5461 items).
    """
    if not os.path.exists(parquet_path):
        raise FileNotFoundError(f"Parquet file not found: {os.path.abspath(parquet_path)}")

    print(f"Reading parquet file: {os.path.abspath(parquet_path)}")
    
    df = pd.read_parquet(parquet_path)
    total_chunks = len(df)
    print(f"Loaded {total_chunks:,} chunks from parquet")
    print("Columns:", df.columns.tolist())

    client = chromadb.PersistentClient(path="vector_store/")
    collection_name = "cfpb_full_complaints_v2"  # changed name to avoid conflict

    # Optional: delete previous collection if you want a clean start
    try:
        client.delete_collection(collection_name)
        print(f"Deleted old collection '{collection_name}' (clean start)")
    except:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # recommended for sentence-transformers
    )

    # Prepare data lists
    embeddings_list = df['embedding'].tolist()
    documents_list = df['document'].tolist()
    ids_list = df['id'].astype(str).tolist()
    metadatas_list = df['metadata'].tolist()

    BATCH_SIZE = 5000  # safe value (you can try 5400 if you want to push it)

    print(f"\nAdding {total_chunks:,} items in batches of {BATCH_SIZE}... "
          f"({total_chunks // BATCH_SIZE + 1} batches)")

    # Add in batches with progress bar
    for start_idx in tqdm(range(0, total_chunks, BATCH_SIZE), desc="Indexing"):
        end_idx = min(start_idx + BATCH_SIZE, total_chunks)

        batch_embeddings = embeddings_list[start_idx:end_idx]
        batch_documents  = documents_list[start_idx:end_idx]
        batch_ids        = ids_list[start_idx:end_idx]
        batch_metadatas  = metadatas_list[start_idx:end_idx]

        collection.add(
            embeddings=batch_embeddings,
            documents=batch_documents,
            metadatas=batch_metadatas,
            ids=batch_ids
        )

    final_count = collection.count()
    print(f"\nSUCCESS! Loaded {final_count:,} documents into collection '{collection_name}'")
    print("Vector store is ready for querying.")

    return collection

# ... after load_prebuilt_vector_store() ...

def retrieve_chunks(query, collection, top_k=5):
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_emb = model.encode([query])[0].tolist()  # make it list
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k
    )
    return results['documents'][0], results['metadatas'][0]


def generate_answer(query, chunks, metadatas):
    if not chunks:
        return "I don't have enough relevant information to answer this."

    context = "\n\n".join([
        f"[Chunk {i}] {meta.get('product', 'Unknown')} - {meta.get('issue', 'N/A')}\n{chunk}"
        for i, (chunk, meta) in enumerate(zip(chunks, metadatas), 1)
    ])

    prompt = f"""You are a helpful financial complaints analyst.
Use ONLY the provided excerpts to answer. Be concise and evidence-based.

Excerpts:
{context}

Question: {query}

Answer:"""

    generator = pipeline("text-generation", model="mistralai/Mistral-7B-Instruct-v0.2")
    response = generator(prompt, max_new_tokens=250, temperature=0.7)[0]['generated_text']

    if "Answer:" in response:
        return response.split("Answer:")[-1].strip()
    return response.strip()


def rag_pipeline(query, collection, top_k=5):
    chunks, metadatas = retrieve_chunks(query, collection, top_k)
    answer = generate_answer(query, chunks, metadatas)
    return answer, chunks, metadatas
if __name__ == "__main__":
    print("Loading vector store...")
    try:
        collection = load_prebuilt_vector_store()
        print("Vector store loaded successfully!")
        print(f"Total documents in collection: {collection.count():,}")

        test_queries = [
            "Why are people unhappy with credit cards?",
            "Common problems with personal loans",
            "issues with money transfers"
        ]

        for q in test_queries:
            print("\n" + "="*80)
            print(f"QUERY: {q}")
            try:
                answer, chunks, metadatas = rag_pipeline(q, collection)
                print("\nANSWER:")
                print(answer)
                print("\nTop 3 sources (first 200 chars):")
                for i, chunk in enumerate(chunks[:3], 1):
                    print(f"[{i}] {chunk[:200]}...")
            except Exception as e:
                print(f"Error querying '{q}':")
                import traceback
                traceback.print_exc()

    except Exception as e:
        print("Error during loading:")
        import traceback
        traceback.print_exc()