"""Vector store on ChromaDB with externally computed embeddings."""
from __future__ import annotations

import hashlib
import uuid
import weakref
from typing import List

import chromadb
import numpy as np
from chromadb.config import Settings

from .lexical import bm25_scores, fuse


def _chunk_id(source: str, text: str) -> str:
    """Stable id of a chunk: SHA-256 of the source name and the chunk text."""
    return hashlib.sha256(f"{source}\0{text}".encode("utf-8")).hexdigest()


class VectorStore:
    """Persistent cosine-similarity index of text chunks, backed by a ChromaDB collection."""

    def __init__(self, embedder, persist_dir: str | None = "./chroma_db", collection: str = "docs",
                 search_mode: str = "vector"):
        """Open (or create) the collection in persist_dir; embedder must have embed(list[str]).

        With persist_dir=None the index lives in memory, is private to this object and is
        deleted together with it.
        """
        if search_mode not in {"vector", "hybrid"}:
            raise ValueError(f"Unknown search mode: {search_mode}")
        self.embedder = embedder
        self.search_mode = search_mode
        settings = Settings(anonymized_telemetry=False)
        if persist_dir is None:
            # In-memory clients of one process share their data, so a unique name is what keeps
            # the documents of one visitor away from another.
            self._client = chromadb.EphemeralClient(settings=settings)
            collection = f"tmp-{uuid.uuid4().hex}"
        else:
            self._client = chromadb.PersistentClient(path=persist_dir, settings=settings)
        # We compute embeddings ourselves, so Chroma is used as a plain vector store.
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

        if persist_dir is None:
            weakref.finalize(self, self._client.delete_collection, collection)

    def add(self, chunks: List[str], source: str) -> int:
        """Index chunks of one document, replacing anything stored earlier under the same source.

        Chunk ids are hashes of source and text, so re-ingesting a file never creates duplicates.
        Identical chunks inside one document are stored once. Returns the number of chunks stored.
        """
        self.delete_source(source)
        unique = {}
        for i, text in enumerate(chunks):
            unique.setdefault(_chunk_id(source, text), (i, text))
        if not unique:
            return 0
        ids = list(unique)
        texts = [unique[k][1] for k in ids]
        self._col.upsert(
            ids=ids,
            documents=texts,
            embeddings=self.embedder.embed(texts),
            metadatas=[{"source": source, "chunk": unique[k][0]} for k in ids],
        )
        return len(ids)

    def delete_source(self, source: str) -> None:
        """Remove all chunks that were ingested under this source name."""
        self._col.delete(where={"source": source})

    def query(self, question: str, top_k: int = 4) -> List[dict]:
        """Return up to top_k closest chunks as dicts with text, meta and cosine distance."""
        if self._col.count() == 0:
            return []
        # some models (E5) encode questions differently from documents
        embed_query = getattr(self.embedder, "embed_query", None)
        q_emb = embed_query(question) if embed_query else self.embedder.embed([question])[0]
        if self.search_mode == "hybrid":
            return self._query_hybrid(question, q_emb, top_k)
        res = self._col.query(query_embeddings=[q_emb], n_results=top_k)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return [{"text": d, "meta": m, "distance": dist}
                for d, m, dist in zip(docs, metas, dists)]

    def _query_hybrid(self, question: str, q_emb: List[float], top_k: int) -> List[dict]:
        """Rank all chunks by vector and by words and merge both rankings.

        Reads the whole collection, which is fine for a few documents (thousands of chunks).
        `distance` stays the cosine distance, so `score` in answers keeps its meaning.
        """
        data = self._col.get(include=["documents", "metadatas", "embeddings"])
        vectors, query = np.asarray(data["embeddings"]), np.asarray(q_emb)
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
        # a hashing vector of a text without known words is zero: avoid dividing by it
        cosine = (vectors @ query) / np.where(norms == 0, 1, norms)
        merged = fuse(cosine[None, :], bm25_scores(data["documents"], [question]))[0]
        order = np.argsort(-merged, kind="stable")[:top_k]
        return [{"text": data["documents"][i], "meta": data["metadatas"][i],
                 "distance": float(1 - cosine[i])} for i in order]

    def count(self) -> int:
        """Number of chunks in the index."""
        return self._col.count()

    def reset(self) -> None:
        """Delete the whole collection and create an empty one."""
        self._client.delete_collection(self._col.name)
        self._col = self._client.get_or_create_collection(
            name=self._col.name, metadata={"hnsw:space": "cosine"}
        )
