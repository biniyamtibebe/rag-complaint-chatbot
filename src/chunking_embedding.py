from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Workflow: Split text into overlapping chunks.
    Learning: Overlap preserves context across chunks.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    return splitter.split_text(text)

def embed_chunks(chunks):
    """
    Workflow: Embed list of chunks.
    Learning: Batch encoding is efficient.
    """
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return model.encode(chunks)

def build_vector_store(embeddings, chunks, metadata, path=r'c:\Users\hp\Desktop\complaint-chatbot\rag-complaint-chatbot\vector_store/'):
    """
    Workflow: Create ChromaDB collection.
    Learning: Metadata allows filtering during retrieval.
    """
    client = chromadb.PersistentClient(path=path)
    collection = client.get_or_create_collection(name='complaints')
    collection.add(
        embeddings=embeddings.tolist(),
        documents=chunks,
        metadatas=metadata,
        ids=[f"chunk_{i}" for i in range(len(embeddings))]
    )
    return collection