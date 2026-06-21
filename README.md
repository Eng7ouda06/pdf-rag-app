# PDF RAG App

A full-stack AI web application that lets you upload any PDF and ask questions about it using Retrieval Augmented Generation (RAG).

## How it works
1. Upload a PDF → it gets split into chunks and stored in a vector database
2. Ask a question → system finds the most relevant chunks using semantic search
3. LLM answers based only on the retrieved context

## Stack
- **Backend:** Flask, Python
- **LLM:** Llama 3.3 70B via Groq API
- **Vector DB:** ChromaDB
- **Embeddings:** SentenceTransformers (all-MiniLM-L6-v2)
- **PDF parsing:** PyPDF

## Setup
```bash
pip install flask groq chromadb sentence-transformers pypdf python-dotenv
```

Add your Groq API key to `.env`: