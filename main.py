from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import requests
import tempfile
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaEmbeddings, OllamaLLM

# -------------------------
# FastAPI App
# -------------------------
app = FastAPI(title="AI Battle - PDF RAG System")

# -------------------------
# Input Schema
# -------------------------
class PDFRequest(BaseModel):
    pdf_url: str
    questions: list[str]

# -------------------------
# Download PDF
# -------------------------
def download_pdf(url):
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        temp_file.write(response.content)
        temp_file.close()

        return temp_file.name
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to download PDF")

# -------------------------
# Build RAG Pipeline (LOW MEMORY MODE)
# -------------------------
def build_rag(pdf_path):
    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # Smaller chunks = less RAM
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = splitter.split_documents(documents)

    # Lightweight embeddings (Laptop friendly)
    embeddings = OllamaEmbeddings(model="llama3")

    # Vector store
    vectorstore = FAISS.from_documents(docs, embeddings)

    # LLM
    llm = OllamaLLM(model="llama3")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return llm, retriever

# -------------------------
# AI Battle Endpoint
# -------------------------
@app.post("/aibattle")
def ai_battle(request: PDFRequest):
    pdf_path = download_pdf(request.pdf_url)

    try:
        llm, retriever = build_rag(pdf_path)
        answers = []

        for question in request.questions:
            try:
                docs = retriever.get_relevant_documents(question)

                context = "\n\n".join([d.page_content for d in docs])

                prompt = f"""
You are an AI assistant. Answer ONLY from the context.

Context:
{context}

Question:
{question}

Answer:
"""

                response = llm.invoke(prompt)
                answers.append(response)

            except Exception as e:
                answers.append("Error while processing this question")

        return {"answers": answers}

    finally:
        # Cleanup temp file
        try:
            os.remove(pdf_path)
        except:
            pass
