"""
Ingestion pipeline: load raw documents (PDF, TXT, DOCX, MD), split them into
retrieval-sized chunks, and attach source metadata for citation.
"""
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
)

from app.config import settings

LOADER_MAP = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
    ".md": UnstructuredMarkdownLoader,
}


def load_document(file_path: str) -> List[Document]:
    """Load a single file into LangChain Document objects based on extension."""
    suffix = Path(file_path).suffix.lower()
    loader_cls = LOADER_MAP.get(suffix)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {list(LOADER_MAP)}")

    loader = loader_cls(file_path)
    docs = loader.load()

    for doc in docs:
        doc.metadata["source"] = Path(file_path).name
    return docs


def load_directory(directory: str) -> List[Document]:
    """Load every supported file inside a directory (non-recursive)."""
    docs: List[Document] = []
    dir_path = Path(directory)
    if not dir_path.exists():
        return docs

    for file_path in dir_path.iterdir():
        if file_path.suffix.lower() in LOADER_MAP:
            try:
                docs.extend(load_document(str(file_path)))
            except Exception as exc:  # keep ingestion resilient to one bad file
                print(f"[ingestion] Skipped {file_path.name}: {exc}")
    return docs


def split_documents(documents: List[Document]) -> List[Document]:
    """Chunk documents into overlapping windows sized for embedding + retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def ingest_files(file_paths: List[str]) -> List[Document]:
    """End-to-end: load a list of file paths and return chunked documents."""
    raw_docs: List[Document] = []
    for path in file_paths:
        raw_docs.extend(load_document(path))
    return split_documents(raw_docs)
