import os
from flask import Flask, request, jsonify, render_template
from groq import Groq
from pypdf import PdfReader
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

embedding_function = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
chroma_client = chromadb.Client()
collection = None

def index_pdf(path):
    global collection
    chroma_client.delete_collection("pdf_docs") if "pdf_docs" in [c.name for c in chroma_client.list_collections()] else None
    collection = chroma_client.create_collection("pdf_docs", embedding_function=embedding_function)
    
    reader = PdfReader(path)
    chunks = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            for i in range(0, len(text), 500):
                chunks.append(text[i:i+500])
    
    collection.add(documents=chunks, ids=[f"chunk{i}" for i in range(len(chunks))])
    return len(chunks)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["pdf"]
    path = f"uploads/{file.filename}"
    file.save(path)
    chunks = index_pdf(path)
    return jsonify({"message": f"PDF indexed! {chunks} chunks stored."})

@app.route("/ask", methods=["POST"])
def ask():
    if collection is None:
        return jsonify({"answer": "Please upload a PDF first."})
    
    question = request.json["question"]
    results = collection.query(query_texts=[question], n_results=3)
    context = "\n".join(results["documents"][0])
    
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": f"Answer based only on this context:\n{context}"},
            {"role": "user", "content": question}
        ]
    )
    
    return jsonify({"answer": response.choices[0].message.content})

if __name__ == "__main__":
    app.run(debug=True)