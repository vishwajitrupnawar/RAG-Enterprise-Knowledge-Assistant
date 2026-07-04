"""
FastAPI service exposing the RAG pipeline: document ingestion and question
answering endpoints, backed by a FAISS vector store.
"""
import shutil
import tempfile
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import settings
from app.ingestion import load_document, split_documents
from app.vectorstore import add_documents, index_exists
from app.rag_chain import answer_question

app = FastAPI(
    title="LLM Enterprise Knowledge Assistant",
    description="RAG pipeline API: ingest internal documents and query them in natural language.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    chunks_used: int


class IngestResponse(BaseModel):
    files_ingested: List[str]
    chunks_added: int


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": index_exists()}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(files: List[UploadFile] = File(...)):
    """Upload one or more documents (.pdf, .txt, .docx, .md) to add to the knowledge base."""
    tmp_dir = Path(tempfile.mkdtemp())
    saved_paths = []
    try:
        for upload in files:
            dest = tmp_dir / upload.filename
            with dest.open("wb") as f:
                shutil.copyfileobj(upload.file, f)
            saved_paths.append(str(dest))

        raw_docs = []
        for path in saved_paths:
            raw_docs.extend(load_document(path))
        chunks = split_documents(raw_docs)

        if not chunks:
            raise HTTPException(status_code=400, detail="No extractable text found in uploaded files.")

        add_documents(chunks)
        return IngestResponse(
            files_ingested=[Path(p).name for p in saved_paths],
            chunks_added=len(chunks),
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question against the ingested knowledge base."""
    if not index_exists():
        raise HTTPException(status_code=400, detail="No documents ingested yet. Call /ingest first.")
    try:
        result = answer_question(request.question, k=request.top_k)
        return QueryResponse(**result)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.API_HOST, port=settings.API_PORT, reload=True)
