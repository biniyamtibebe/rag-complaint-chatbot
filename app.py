import streamlit as st
from src.rag_pipeline import load_prebuilt_vector_store, rag_pipeline

# Workflow: Load DB once in session.
if 'collection' not in st.session_state:
    st.session_state.collection = load_prebuilt_vector_store()

st.title("CrediTrust Complaint Chatbot")

# Text input
query = st.text_input("Ask about complaints (e.g., Why unhappy with Credit Cards?)")

if st.button("Ask"):
    if query:
        with st.spinner("Analyzing..."):
            answer, chunks, metadatas = rag_pipeline(query, st.session_state.collection)
        st.write("**Answer:**")
        st.write(answer)  # Streaming not native; use st.write for now
        
        st.write("**Sources:**")
        for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
            with st.expander(f"Source {i+1} ({meta['product_category']})"):
                st.write(chunk)

if st.button("Clear"):
    st.session_state.clear()

# Learning: UI builds trust with sources; non-tech users can query easily.
# Run: streamlit run app.py