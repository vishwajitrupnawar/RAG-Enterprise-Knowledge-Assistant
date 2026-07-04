# LLM Enterprise Knowledge Assistant (RAG Pipeline)

A full-stack Retrieval-Augmented Generation (RAG) system: upload internal
documents, and ask natural-language questions grounded in their content.

**Stack:** Python · FastAPI · LangChain · FAISS · Hugging Face Embeddings ·
Streamlit · Docker

## Architecture

```
Documents (.pdf/.docx/.txt/.md)
        │
        ▼
 Ingestion (load + chunk)   app/ingestion.py
        │
        ▼
 Embeddings (HF sentence-transformers)   app/vectorstore.py
        │
        ▼
 FAISS vector store (persisted to disk)
        │
        ▼
 Retriever ──► Prompt ──► LLM (OpenAI or HF Hub)   app/rag_chain.py
        │
        ▼
 FastAPI endpoints (/ingest, /query, /health)   app/main.py
        │
        ▼
 Streamlit UI   streamlit_ui/app.py
```

## Project layout

```
rag_project/
├── app/
│   ├── config.py       # env-driven settings
│   ├── ingestion.py     # document loading + chunking
│   ├── vectorstore.py   # FAISS index build/load/update
│   ├── rag_chain.py     # retriever -> prompt -> LLM
│   └── main.py          # FastAPI app
├── streamlit_ui/
│   └── app.py            # Streamlit frontend
├── data/sample_docs/      # sample document to test with
├── requirements.txt
├── Dockerfile             # API image
├── Dockerfile.streamlit   # UI image
├── docker-compose.yml
└── .env.example
```

## Setup (local, no Docker)

```bash
cd rag_project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set an LLM provider:
- **Free option:** get a token at huggingface.co/settings/tokens, set
  `HUGGINGFACEHUB_API_TOKEN` and leave `LLM_PROVIDER=huggingface`.
- **OpenAI option:** set `LLM_PROVIDER=openai` and `OPENAI_API_KEY`.

Embeddings run locally via `sentence-transformers` — no API key needed for those.

## Run locally

Terminal 1 — API:
```bash
uvicorn app.main:app --reload
```

Terminal 2 — UI:
```bash
streamlit run streamlit_ui/app.py
```

Open http://localhost:8501, upload `data/sample_docs/sample_policy.txt`
(or your own files), then ask a question like *"What is the refund policy
for enterprise clients?"*

## Run with Docker

```bash
docker compose up --build
```
- API: http://localhost:8000/docs (interactive Swagger UI)
- UI: http://localhost:8501

## API reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Returns API status and whether an index exists |
| `/ingest` | POST | Multipart file upload; chunks + embeds + indexes documents |
| `/query`  | POST | `{"question": "..."}` → `{"answer", "sources", "chunks_used"}` |

## Notes on this build

This code was written and syntax-verified in this session, but package
installation and end-to-end execution require internet access which this
sandbox doesn't have — so run `pip install -r requirements.txt` and test it
in your own environment before treating it as final. If anything errors on
first run, paste me the traceback and I'll fix it.
