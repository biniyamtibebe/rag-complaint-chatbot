import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline

# Load pre-built vector store (from complaint_embeddings.parquet)
# Workflow: For full dataset, load parquet and populate ChromaDB.
# Learning: Pre-built saves time; ensure same embedding model.
def load_prebuilt_vector_store(parquet_path=r'C:\Users\hp\Downloads\complaint_embeddings.parquet'):
    """
    Assume parquet has columns: embeddings (list), documents (str), metadatas (dict)
    """
    import pandas as pd
    df = pd.read_parquet(parquet_path)
    client = chromadb.PersistentClient(path=r'C:\Users\hp\Desktop\complaint-chatbot\rag-complaint-chatbot\vector_store/')
    collection = client.get_or_create_collection(name='full_complaints')
    collection.add(
        embeddings=df['embeddings'].tolist(),
        documents=df['text_chunks'].tolist(),  # Adjust column names as per parquet
        metadatas=df['metadata'].tolist(),
        ids=df['chunk_id'].tolist()  # Adjust
    )
    return collection

# Retriever
def retrieve_chunks(query, collection, top_k=5):
    """
    Workflow: Embed query, search DB.
    Learning: Cosine similarity for semantic match.
    """
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_emb = model.encode(query)
    results = collection.query(query_embeddings=[query_emb.tolist()], n_results=top_k)
    return results['documents'][0], results['metadatas'][0]

# Prompt Template
PROMPT_TEMPLATE = """
You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. Use the following retrieved complaint excerpts to formulate your answer. If the context doesn't contain the answer, state that you don't have enough information.
Context: {context}
Question: {question}
Answer:
"""

# Generator
def generate_answer(query, chunks, metadatas):
    """
    Workflow: Format prompt, call LLM.
    Learning: RAG grounds answers in real data, reduces hallucinations.
    """
    context = "\n".join([f"Chunk {i+1} (from {meta['product_category']}): {chunk}" for i, (chunk, meta) in enumerate(zip(chunks, metadatas))])
    prompt = PROMPT_TEMPLATE.format(context=context, question=query)
    
    # Use lightweight LLM (e.g., Mistral via pipeline)
    generator = pipeline('text-generation', model='mistralai/Mistral-7B-v0.1', device=0 if torch.cuda.is_available() else -1)
    response = generator(prompt, max_new_tokens=200, do_sample=True, temperature=0.7)[0]['generated_text']
    return response.split("Answer:")[-1].strip()  # Extract answer

# Full RAG Pipeline
def rag_pipeline(query, collection):
    chunks, metadatas = retrieve_chunks(query, collection)
    answer = generate_answer(query, chunks, metadatas)
    return answer, chunks, metadatas