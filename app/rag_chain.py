"""
Builds the retrieval-augmented generation chain: retriever -> prompt -> LLM.
Supports swapping between OpenAI and Hugging Face Hub as the generation model
via the LLM_PROVIDER setting, so the same codebase works with a paid key or
a free-tier Hugging Face token.
"""
from typing import Dict, List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.config import settings
from app.vectorstore import get_retriever

SYSTEM_PROMPT = """You are an enterprise knowledge assistant. Answer the question \
using ONLY the context provided below. If the answer is not contained in the \
context, say you don't have enough information rather than guessing.

Context:
{context}

Question: {question}

Answer concisely and cite the source file name(s) you used."""

PROMPT = ChatPromptTemplate.from_template(SYSTEM_PROMPT)


def get_llm():
    """Return a chat/completion model based on the configured provider."""
    if settings.LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        if not settings.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY is not set but LLM_PROVIDER=openai.")
        return ChatOpenAI(model=settings.OPENAI_MODEL, temperature=0.2, api_key=settings.OPENAI_API_KEY)

    # Default: Hugging Face Hub inference endpoint
    from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

    if not settings.HUGGINGFACEHUB_API_TOKEN:
        raise RuntimeError("HUGGINGFACEHUB_API_TOKEN is not set but LLM_PROVIDER=huggingface.")

    endpoint = HuggingFaceEndpoint(
        repo_id=settings.HF_LLM_REPO_ID,
        huggingfacehub_api_token=settings.HUGGINGFACEHUB_API_TOKEN,
        temperature=0.2,
        max_new_tokens=512,
    )
    return ChatHuggingFace(llm=endpoint)


def _format_docs(docs) -> str:
    return "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {d.page_content}" for d in docs)


def answer_question(question: str, k: int = None) -> Dict:
    """Run the full RAG pipeline for a single question and return answer + sources."""
    retriever = get_retriever(k=k)
    docs = retriever.invoke(question)

    chain = (
        {"context": lambda x: _format_docs(docs), "question": RunnablePassthrough()}
        | PROMPT
        | get_llm()
        | StrOutputParser()
    )
    answer = chain.invoke(question)

    sources: List[str] = sorted({d.metadata.get("source", "unknown") for d in docs})
    return {"answer": answer, "sources": sources, "chunks_used": len(docs)}
