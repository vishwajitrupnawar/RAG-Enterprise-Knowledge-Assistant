"""
Streamlit UI for the LLM Enterprise Knowledge Assistant.
Talks to the FastAPI backend over HTTP so the UI and API can be deployed
and scaled independently (see docker-compose.yml).
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📚", layout="wide")
st.title("📚 LLM Enterprise Knowledge Assistant")
st.caption("Upload internal documents, then ask questions grounded in their content (RAG).")

with st.sidebar:
    st.header("1. Ingest documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if st.button("Ingest", use_container_width=True, disabled=not uploaded_files):
        files_payload = [
            ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
            for f in uploaded_files
        ]
        with st.spinner("Chunking, embedding, and indexing..."):
            try:
                resp = requests.post(f"{API_URL}/ingest", files=files_payload, timeout=120)
                resp.raise_for_status()
                data = resp.json()
                st.success(f"Ingested {len(data['files_ingested'])} file(s), {data['chunks_added']} chunks added.")
            except requests.RequestException as exc:
                st.error(f"Ingestion failed: {exc}")

    st.divider()
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        status = "🟢 Ready" if health.get("index_ready") else "🟡 No documents indexed yet"
        st.caption(f"API status: {status}")
    except requests.RequestException:
        st.caption("🔴 API unreachable")

st.header("2. Ask a question")
question = st.text_input("Your question", placeholder="e.g. What is our refund policy for enterprise clients?")

if st.button("Ask", type="primary", disabled=not question):
    with st.spinner("Retrieving relevant context and generating an answer..."):
        try:
            resp = requests.post(f"{API_URL}/query", json={"question": question}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            st.subheader("Answer")
            st.write(data["answer"])
            st.caption(f"Used {data['chunks_used']} retrieved chunk(s) from: {', '.join(data['sources'])}")
        except requests.RequestException as exc:
            st.error(f"Query failed: {exc}")
