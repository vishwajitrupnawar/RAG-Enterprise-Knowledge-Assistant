"""
FAISS vector store management: build, persist, load, and incrementally update
the embedding index used for retrieval.
"""
from pathlib import Path
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from app.config import settings

_embeddings: Optional[HuggingFaceEmbeddings] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """Lazily instantiate the embedding model (loaded once, reused everywhere)."""
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    return _embeddings


def index_exists() -> bool:
    return (Path(settings.VECTORSTORE_DIR) / "index.faiss").exists()


def load_vectorstore() -> Optional[FAISS]:
    if not index_exists():
        return None
    return FAISS.load_local(
        settings.VECTORSTORE_DIR,
        get_embeddings(),
        allow_dangerous_deserialization=True,
    )


def build_vectorstore(documents: List[Document]) -> FAISS:
    """Create a brand-new FAISS index from chunked documents and persist it."""
    if not documents:
        raise ValueError("No documents provided to build the vector store.")
    store = FAISS.from_documents(documents, get_embeddings())
    Path(settings.VECTORSTORE_DIR).mkdir(parents=True, exist_ok=True)
    store.save_local(settings.VECTORSTORE_DIR)
    return store


def add_documents(documents: List[Document]) -> FAISS:
    """Add new chunks to an existing index, or create one if none exists yet."""
    store = load_vectorstore()
    if store is None:
        return build_vectorstore(documents)

    store.add_documents(documents)
    store.save_local(settings.VECTORSTORE_DIR)
    return store


def get_retriever(k: int = None):
    store = load_vectorstore()
    if store is None:
        raise RuntimeError("Vector store is empty. Ingest documents before querying.")
    return store.as_retriever(search_kwargs={"k": k or settings.TOP_K})
