"""
Central configuration for the LLM Enterprise Knowledge Assistant.
All values can be overridden via environment variables (see .env.example).
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- Embeddings ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- LLM provider: "openai" or "huggingface" ---
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "huggingface")

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    HUGGINGFACEHUB_API_TOKEN: str = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")
    HF_LLM_REPO_ID: str = os.getenv("HF_LLM_REPO_ID", "HuggingFaceH4/zephyr-7b-beta")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    # --- Retrieval ---
    TOP_K: int = int(os.getenv("TOP_K", "4"))

    # --- Storage paths ---
    VECTORSTORE_DIR: str = os.getenv("VECTORSTORE_DIR", "vectorstore")
    RAW_DOCS_DIR: str = os.getenv("RAW_DOCS_DIR", "data/raw")

    # --- API ---
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))


settings = Settings()
