"""Offline tests of the chunk boundaries, hybrid search and the evaluation data and metrics."""
import numpy as np
import pytest

from eval.retrieval import CORPUS_DIR, Chunk, bootstrap_ci, evaluate, load_dataset, normalize
from ragapp.chunker import chunk_text
from ragapp.config import Config
from ragapp.lexical import fuse, tokenize
from ragapp.pipeline import RAGPipeline


def test_chunks_end_at_sentences():
    text = "One short sentence here. " * 40
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 2
    assert all(c.endswith(".") for c in chunks)


def test_chunks_lose_no_text():
    words = [f"w{i}" for i in range(500)]
    joined = " ".join(chunk_text(" ".join(words), chunk_size=200, overlap=40))
    assert all(w in joined for w in words)


def test_tokenize_matches_word_forms():
    assert tokenize("Тыквы") == tokenize("тыкв")


def test_fuse_prefers_chunk_ranked_high_by_both():
    merged = fuse(np.array([[0.9, 0.8, 0.1]]), np.array([[0.0, 5.0, 4.0]]))
    assert merged.argmax() == 1


def test_hybrid_search_finds_word_form(tmp_path):
    cfg = Config(embed_provider="local", llm_provider="stub", search_mode="hybrid",
                 persist_dir=str(tmp_path / "chroma"), chunk_size=60, chunk_overlap=0, top_k=1)
    doc = tmp_path / "doc.txt"
    doc.write_text("Кошки спят почти весь день на диване. Урожай тыкв собирают осенью в октябре.",
                   encoding="utf-8")
    rag = RAGPipeline(cfg)
    rag.ingest(str(doc))
    assert "октябре" in rag.store.query("когда собирают тыквы", top_k=1)[0]["text"]


def test_unknown_search_mode(tmp_path):
    with pytest.raises(ValueError):
        RAGPipeline(Config(embed_provider="local", search_mode="typo", persist_dir=str(tmp_path)))


def test_dataset_is_consistent():
    data = load_dataset()
    corpus = {p.name: normalize(p.read_text(encoding="utf-8")) for p in CORPUS_DIR.glob("*.md")}
    assert len({q["id"] for q in data}) == len(data)
    assert len({q["question"] for q in data}) == len(data)
    for q in data:
        assert q["answerable"] == bool(q["evidence"])
        assert all(normalize(e) in corpus[q["doc"]] for e in q["evidence"])


def test_metrics():
    chunks = [Chunk("a.md", "x" * 10), Chunk("a.md", "the answer"), Chunk("b.md", "the answer")]
    question = {"id": "q", "style": "s", "doc": "a.md", "evidence": ["the answer"]}
    row = evaluate(np.array([[0.9, 0.5, 0.1]]), chunks, [question], top_k=2, budget=15)[0]
    assert (row["rank"], row["hit_1"], row["hit_k"], row["hit_budget"], row["rr"]) == (
        2, 0, 1, 0, 0.5)


def test_bootstrap_ci_contains_mean():
    low, high = bootstrap_ci([0, 1] * 20)
    assert low < 0.5 < high
