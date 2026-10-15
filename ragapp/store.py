"""Vector store on ChromaDB with externally computed embeddings."""
from __future__ import annotations

import hashlib
from typing import List

import chromadb
from chromadb.config import Settings


def _chunk_id(source: str, text: str) -> str:
    """Stable id of a chunk: SHA-256 of the source name and the chunk text."""
    return hashlib.sha256(f"{source}\0{text}".encode("utf-8")).hexdigest()


class VectorStore:
    """Persistent cosine-similarity index of text chunks, backed by a ChromaDB collection."""

    def __init__(self, embedder, persist_dir: str = "./chroma_db", collection: str = "docs"):
        """Open (or create) the collection in persist_dir; embedder must have embed(list[str])."""
        self.embedder = embedder
        self._client = chromadb.PersistentClient(
            path=persist_dir, settings=Settings(anonymized_telemetry=False)
        )
        # We compute embeddings ourselves, so Chroma is used as a plain vector store.
        self._col = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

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
        q_emb = self.embedder.embed([question])[0]
        res = self._col.query(query_embeddings=[q_emb], n_results=top_k)
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return [{"text": d, "meta": m, "distance": dist}
                for d, m, dist in zip(docs, metas, dists)]

    def count(self) -> int:
        """Number of chunks in the index."""
        return self._col.count()

    def reset(self) -> None:
        """Delete the whole collection and create an empty one."""
        self._client.delete_collection(self._col.name)
        self._col = self._client.get_or_create_collection(
            name=self._col.name, metadata={"hnsw:space": "cosine"}
        )
