"""Configuration through environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass


# Note: the defaults below read the environment once, when this module is imported.
# Changing os.environ afterwards has no effect; pass explicit values to Config(...) instead.
@dataclass
class Config:
    """Settings of the pipeline; defaults come from environment variables at import time."""

    # Embeddings: 'local' (offline, no key), 'e5' (free neural model, downloaded once) or 'openai' (needs OPENAI_API_KEY)
    embed_provider: str = os.getenv("EMBED_PROVIDER", "local")
    # Search: 'vector' or 'hybrid' (vector + BM25 word search)
    search_mode: str = os.getenv("SEARCH_MODE", "vector")
    # Answer generation: 'stub' (offline) | 'openai' | 'anthropic' | 'ollama'
    llm_provider: str = os.getenv("LLM_PROVIDER", "stub")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")
    # Any service with an OpenAI-compatible API; empty means OpenAI itself
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    anthropic_model: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("TOP_K", "4"))
    # None keeps the index in memory: the public demo stores nothing on disk
    persist_dir: str | None = os.getenv("PERSIST_DIR", "./chroma_db")
    # Limits of the public demo (app.py): they protect the owner's API budget
    max_questions_per_session: int = int(os.getenv("MAX_QUESTIONS_PER_SESSION", "10"))
    max_questions_per_day: int = int(os.getenv("MAX_QUESTIONS_PER_DAY", "200"))
    max_chunks: int = int(os.getenv("MAX_CHUNKS", "400"))


config = Config()
