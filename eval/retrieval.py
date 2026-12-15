"""Building blocks of the retrieval evaluation: data, chunkers, retrievers, metrics."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from ragapp.embeddings import E5Embedder, LocalEmbedder
from ragapp.lexical import bm25_scores, fuse

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"
DATASET = HERE / "dataset.jsonl"


@dataclass(frozen=True)
class Chunk:
    """A piece of a document."""

    doc: str
    text: str


def normalize(text: str) -> str:
    """Collapse whitespace the same way the chunker does."""
    return " ".join(text.split())


def load_dataset(path: Path = DATASET) -> list[dict]:
    """Read the questions, one JSON object per line."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def legacy_chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """The chunker before the fix, kept only to measure what the fix changes."""
    text = normalize(text)
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if end < len(text):
            cut = max(chunk.rfind(". "), chunk.rfind(" "))
            if cut > chunk_size // 2:
                chunk = chunk[: cut + 1]
                end = start + len(chunk)
        chunks.append(chunk.strip())
        start = end - overlap if end - overlap > start else end
    return [c for c in chunks if c]


def build_chunks(chunker: Callable, size: int, overlap: int) -> list[Chunk]:
    """Split every document of the corpus."""
    return [
        Chunk(path.name, text)
        for path in sorted(CORPUS_DIR.glob("*.md"))
        for text in chunker(path.read_text(encoding="utf-8"), size, overlap)
    ]


def score_dense(embedder, chunks: Sequence[Chunk], questions: Sequence[str]) -> np.ndarray:
    """Cosine similarity, questions x chunks. Exact search instead of Chroma's approximate one."""
    docs = np.array(embedder.embed([c.text for c in chunks]))
    one = getattr(embedder, "embed_query", None) or (lambda q: embedder.embed([q])[0])
    return np.array([one(q) for q in questions]) @ docs.T


def all_scores(chunks: Sequence[Chunk], questions: Sequence[str], e5: E5Embedder) -> dict:
    """Score matrices of every retriever compared in the report."""
    dense, bm25 = score_dense(e5, chunks, questions), bm25_scores([c.text for c in chunks], questions)
    return {
        "hashing": score_dense(LocalEmbedder(), chunks, questions),
        "bm25": bm25,
        "e5": dense,
        "hybrid": fuse(dense, bm25),
    }


def is_relevant(chunk: Chunk, question: dict) -> bool:
    """A chunk is relevant if it comes from the right document and holds a whole evidence quote."""
    return chunk.doc == question["doc"] and any(
        normalize(quote) in chunk.text for quote in question["evidence"]
    )


def evaluate(scores: np.ndarray, chunks: Sequence[Chunk], questions: Sequence[dict],
             top_k: int = 4, budget: int = 3200) -> list[dict]:
    """Per-question results.

    hit_k      - evidence is among the top_k chunks
    hit_budget - evidence is in the leading chunks that fit into `budget` characters; a fair
                 comparison of chunk sizes, because large chunks win at equal k by volume alone
    rr         - 1 / rank of the first relevant chunk
    """
    rows = []
    for row, question in zip(scores, questions):
        order = np.argsort(-row, kind="stable")
        rank = next((r for r, i in enumerate(order, 1) if is_relevant(chunks[i], question)), None)
        used, fits = 0, 0
        for i in order:
            used += len(chunks[i].text)
            if used > budget:
                break
            fits += 1
        rows.append({
            "id": question["id"], "style": question["style"], "rank": rank,
            "hit_1": float(rank == 1), "hit_k": float(rank is not None and rank <= top_k),
            "hit_budget": float(rank is not None and rank <= fits),
            "rr": 1 / rank if rank else 0.0,
            "top": int(order[0]), "top_score": float(row[order[0]]),
        })
    return rows


def bootstrap_ci(values: Sequence[float], n_boot: int = 10_000, seed: int = 42) -> tuple:
    """95% percentile bootstrap interval of the mean. Pass differences for a paired comparison."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n_boot, len(values)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))
