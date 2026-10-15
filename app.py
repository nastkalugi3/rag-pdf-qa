"""Streamlit demo: upload a document and ask questions about it."""
import os
import tempfile
from pathlib import Path

import streamlit as st

from ragapp.config import config
from ragapp.pipeline import RAGPipeline

st.set_page_config(page_title="RAG PDF Q&A")
st.title("Ask your documents (RAG)")
st.caption(f"Embeddings: {config.embed_provider} | LLM: {config.llm_provider}")

if "rag" not in st.session_state:
    st.session_state.rag = RAGPipeline()
rag = st.session_state.rag

up = st.file_uploader("Upload a PDF, text or Markdown file", type=["pdf", "txt", "md"])
if up and st.button("Index document"):
    name = Path(up.name).name  # strip any directory part from the client-supplied name
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix) as f:
        f.write(up.read())
        path = f.name
    try:
        n = rag.ingest(path, source=name)
    finally:
        os.unlink(path)
    st.success(f"Added {n} chunks. Total in store: {rag.store.count()}")

q = st.text_input("Your question")
if q and st.button("Ask", type="primary"):
    out = rag.ask(q)
    st.markdown("### Answer")
    st.write(out["answer"])
    with st.expander("Sources"):
        for s in out["sources"]:
            st.write(f"- {s['source']} (chunk {s['chunk']}, score {s['score']})")
