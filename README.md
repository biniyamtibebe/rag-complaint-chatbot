# Intelligent Complaint Analysis Chatbot  
**RAG-Powered Tool for Turning CFPB Customer Complaints into Actionable Insights**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-FF4B4B)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-9cf)](https://www.trychroma.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📖 Project Overview

This project builds an **internal AI-powered chatbot** for **CrediTrust Financial** (a fictional fast-growing digital finance company) that helps Product Managers, Support, and Compliance teams quickly understand customer pain points from thousands of monthly complaints.

It uses **Retrieval-Augmented Generation (RAG)** to:
- Retrieve relevant customer complaint excerpts using semantic search
- Generate concise, evidence-based answers using a local LLM
- Enable natural language questions like  
  _"Why are people unhappy with credit cards?"_  
  _"What are the top issues in personal loans in the last 6 months?"_

**Core technologies**:
- Vector database: **ChromaDB** (1.37M+ pre-computed chunks)
- Embeddings: `all-MiniLM-L6-v2` (sentence-transformers)
- LLM generation: Mistral-7B (or any compatible model via HuggingFace)
- Interface: **Streamlit**

## 🎯 Business Value & KPIs

- Reduce time to identify major complaint trends: **days → minutes**
- Empower non-technical teams (Support, Compliance, Product) to get insights without analysts
- Move from reactive firefighting → **proactive issue identification & fixing**

## 📂 Project Structure
rag-complaint-chatbot/
├── data/
│   ├── raw/                     # Original CFPB data (not included)
│   └── processed/               # Cleaned & filtered data
├── vector_store/                # Persisted ChromaDB index (~1.37M chunks)
├── src/
│   ├── preprocessing.py
│   ├── chunking_embedding.py    # Sample embedding pipeline
│   └── rag_pipeline.py          # Retrieval + generation logic
├── notebooks/                   # EDA, sampling, evaluation
├── app.py                       # Streamlit chatbot UI
├── requirements.txt
├── README.md
└── .gitignore

_______

## ⚡ Quick Start

### 1. Prerequisites

- Python 3.10+
- At least **8–12 GB RAM** (for loading ~1.37M embeddings + LLM inference)
- GPU highly recommended for faster LLM generation

_____

### 2. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/rag-complaint-chatbot.git
cd rag-complaint-chatbot

# Create virtual environment
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows

# Install dependencies
pip install -r requirements.txt

3. Important Files You Need

complaint_embeddings.parquet (~1–2 GB)
Place in: C:\Users\hp\Downloads\ or update path in rag_pipeline.py

4. Run the Chatbot
Bash# First run: will load & index the full 1.37M chunks (may take 10–60 min once)
# Subsequent runs: very fast (index already persisted)

streamlit run app.py
Open browser → http://localhost:8501


🔧 Main Components

|File                        |Purpose
|src/rag_pipeline.py,        |"Loads vector DB, query embedding, retrieval, LLM generation"
|app.py,Streamlit            |chat interface with sources display
|notebooks/,                 |"EDA, sampling, chunking experiments, evaluation"
|vector_store/,ChromaDB      |persisted index (created on first run)


🛠️ Tech Stack

Vector DB: ChromaDB
Embeddings: sentence-transformers/all-MiniLM-L6-v2 (384 dim)
LLM: Mistral-7B-Instruct-v0.2 (or any via transformers pipeline)
UI: Streamlit
Data: CFPB Consumer Complaint Database (~1.37M chunks)



📊 Evaluation & Next Steps

Qualitative evaluation done in notebooks (relevance, faithfulness, usefulness)
Possible improvements:
Add metadata filtering (product, date range, issue category)
Hybrid search (keyword + semantic)
Better prompt engineering & few-shot examples
Quantized/faster LLM models (GGUF, llama.cpp)
Authentication & role-based access



🙏 Acknowledgments

Consumer Financial Protection Bureau (CFPB) for open complaint data
Sentence Transformers & Hugging Face teams
ChromaDB community for excellent vector database