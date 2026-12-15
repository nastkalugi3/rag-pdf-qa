"""RAG pipeline: ingest documents and answer questions with sources."""
from __future__ import annotations

from .chunker import chunk_text
from .config import config as default_config
from .embeddings import get_embedder
from .llm import get_llm
from .loader import load_document
from .store import VectorStore

EMPTY_INDEX_ANSWER = "Index is empty — ingest a document first"


class RAGPipeline:
    """Ties together loader, chunker, embeddings, vector store and LLM."""

    def __init__(self, cfg=default_config):
        """Build the store and the LLM from a Config (the module-level one by default)."""
        self.cfg = cfg
        self.store = VectorStore(get_embedder(cfg), cfg.persist_dir,
                                 search_mode=cfg.search_mode)
        self.llm = get_llm(cfg)

    def ingest(self, path: str, source: str | None = None) -> int:
        """Read a document, split it and index the chunks. Returns the number of chunks stored.

        `source` is the name shown in answers; it defaults to the path. Ingesting a source
        again replaces its earlier chunks.
        """
        text = load_document(path)
        chunks = chunk_text(text, self.cfg.chunk_size, self.cfg.chunk_overlap)
        return self.store.add(chunks, source=source or str(path))

    def ask(self, question: str) -> dict:
        """Answer a question from the indexed documents.

        Returns {"answer": str, "sources": [{"source", "chunk", "score"}]}. If nothing is
        indexed, the LLM is not called and the answer says so.
        """
        hits = self.store.query(question, self.cfg.top_k)
        if not hits:
            return {"answer": EMPTY_INDEX_ANSWER, "sources": []}
        context = "\n\n".join(h["text"] for h in hits)
        answer = self.llm.generate(question, context)
        sources = [{"source": h["meta"].get("source"), "chunk": h["meta"].get("chunk"),
                    "score": round(1 - h["distance"], 3)} for h in hits]
        return {"answer": answer, "sources": sources}
