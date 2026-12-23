"""RAG pipeline: ingest documents and answer questions with sources."""
from __future__ import annotations

from .chunker import chunk_text
from .config import config as default_config
from .embeddings import get_embedder
from .llm import NO_ANSWER, get_llm
from .loader import load_document
from .store import VectorStore

NOT_FOUND_ANSWERS = {
    "ru": "В документах нет ответа на этот вопрос.",
    "en": "The documents do not answer this question.",
}
EMPTY_INDEX_ANSWER = "Index is empty — ingest a document first"


class DocumentTooLarge(ValueError):
    """The document gives more chunks than the configured limit."""


def not_found_answer(question: str) -> str:
    """Refusal in the language of the question (Russian or English)."""
    has_cyrillic = any("а" <= char <= "я" or char == "ё" for char in question.lower())
    return NOT_FOUND_ANSWERS["ru" if has_cyrillic else "en"]


class RAGPipeline:
    """Ties together loader, chunker, embeddings, vector store and LLM."""

    def __init__(self, cfg=default_config, embedder=None, llm=None):
        """Build the store and the LLM from a Config (the module-level one by default).

        Pass a ready embedder and LLM to share them between pipelines: the E5 model takes
        hundreds of megabytes, one copy per visitor would not fit into memory.
        """
        self.cfg = cfg
        self.store = VectorStore(embedder or get_embedder(cfg), cfg.persist_dir,
                                 search_mode=cfg.search_mode)
        self.llm = llm or get_llm(cfg)

    def ingest(self, path: str, source: str | None = None, max_chunks: int | None = None) -> int:
        """Read a document, split it and index the chunks. Returns the number of chunks stored.

        `source` is the name shown in answers; it defaults to the path. Ingesting a source
        again replaces its earlier chunks. Raises DocumentTooLarge above max_chunks.
        """
        text = load_document(path)
        chunks = chunk_text(text, self.cfg.chunk_size, self.cfg.chunk_overlap)
        if max_chunks is not None and len(chunks) > max_chunks:
            raise DocumentTooLarge(f"{len(chunks)} chunks, the limit is {max_chunks}")
        return self.store.add(chunks, source=source or str(path))

    def ask(self, question: str) -> dict:
        """Answer a question from the indexed documents.

        Returns {"answer": str, "sources": [{"source", "chunk", "score", "text"}]}. If nothing is
        indexed, the LLM is not called and the answer says so.
        """
        hits = self.store.query(question, self.cfg.top_k)
        if not hits:
            return {"answer": EMPTY_INDEX_ANSWER, "sources": []}
        context = "\n\n".join(h["text"] for h in hits)
        answer = self.llm.generate(question, context)
        if NO_ANSWER in answer:
            answer = not_found_answer(question)
        sources = [{"source": h["meta"].get("source"), "chunk": h["meta"].get("chunk"),
                    "score": round(1 - h["distance"], 3), "text": h["text"]} for h in hits]
        return {"answer": answer, "sources": sources}
