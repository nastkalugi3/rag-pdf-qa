"""Offline tests of the retrieval pipeline (local embeddings + stub LLM, no keys)."""
import os
import sys
import types

os.environ.setdefault("EMBED_PROVIDER", "local")
os.environ.setdefault("LLM_PROVIDER", "stub")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from ragapp.chunker import chunk_text  # noqa: E402
from ragapp.config import Config  # noqa: E402
from ragapp.embeddings import LocalEmbedder  # noqa: E402
from ragapp.pipeline import EMPTY_INDEX_ANSWER, RAGPipeline  # noqa: E402

SAMPLE_PDF = Path(__file__).resolve().parents[1] / "sample" / "sample.pdf"


def make_rag(tmp_path, **kw):
    cfg = Config(embed_provider="local", llm_provider="stub",
                 persist_dir=str(tmp_path / "chroma"), **kw)
    return RAGPipeline(cfg)


def test_chunker_overlap():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 260 for c in chunks)


def test_chunker_empty():
    assert chunk_text("   \n  ") == []


def test_local_embedder_deterministic():
    e = LocalEmbedder(n_features=128)
    a = e.embed(["hello world"])
    b = e.embed(["hello world"])
    assert a == b and len(a[0]) == 128


def test_pipeline_retrieves_relevant_chunk(tmp_path):
    rag = make_rag(tmp_path, chunk_size=200, chunk_overlap=20, top_k=2)
    doc = tmp_path / "doc.txt"
    doc.write_text(
        "Cats are mammals. Python is a programming language. "
        "The churn model reached a ROC-AUC of zero point eight seven.",
        encoding="utf-8",
    )
    assert rag.ingest(str(doc)) > 0
    out = rag.ask("What ROC-AUC did the model reach?")
    assert out["sources"] and "answer" in out
    hits = rag.store.query("ROC-AUC of the model", top_k=1)
    assert "ROC-AUC" in hits[0]["text"]


def test_pdf_end_to_end(tmp_path):
    rag = make_rag(tmp_path, top_k=2)
    assert rag.ingest(str(SAMPLE_PDF)) > 0
    out = rag.ask("Which model was trained and what ROC-AUC did it reach?")
    assert "ROC-AUC" in out["answer"]
    assert all(s["source"].endswith("sample.pdf") for s in out["sources"])


def test_unsupported_format(tmp_path):
    rag = make_rag(tmp_path)
    bad = tmp_path / "x.docx"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        rag.ingest(str(bad))


def test_double_ingest_does_not_duplicate(tmp_path):
    rag = make_rag(tmp_path, chunk_size=200, chunk_overlap=20, top_k=10)
    doc = tmp_path / "doc.txt"
    doc.write_text("Cats are mammals. " * 30 + "The model reached a ROC-AUC of 0.87. " * 10, encoding="utf-8")
    first = rag.ingest(str(doc))
    count_after_first = rag.store.count()
    second = rag.ingest(str(doc))
    assert first == second
    assert rag.store.count() == count_after_first
    hits = rag.store.query("ROC-AUC", top_k=10)
    texts = [h["text"] for h in hits]
    assert len(texts) == len(set(texts))


def test_reingest_replaces_old_chunks(tmp_path):
    rag = make_rag(tmp_path, chunk_size=200, chunk_overlap=20)
    doc = tmp_path / "doc.txt"
    doc.write_text("Old content about zebras.", encoding="utf-8")
    rag.ingest(str(doc))
    doc.write_text("New content about whales.", encoding="utf-8")
    rag.ingest(str(doc))
    assert rag.store.count() == 1
    assert "whales" in rag.store.query("whales", top_k=1)[0]["text"]


def test_ingest_uses_given_source_name(tmp_path):
    rag = make_rag(tmp_path)
    doc = tmp_path / "tmpabc123.txt"
    doc.write_text("Some text about cats.", encoding="utf-8")
    rag.ingest(str(doc), source="report.txt")
    assert rag.ask("cats")["sources"][0]["source"] == "report.txt"


def test_empty_index_does_not_call_llm(tmp_path):
    rag = make_rag(tmp_path)

    class Boom:
        def generate(self, question, context):
            raise AssertionError("LLM must not be called on an empty index")

    rag.llm = Boom()
    out = rag.ask("anything")
    assert out == {"answer": EMPTY_INDEX_ANSWER, "sources": []}


def test_anthropic_provider_with_mocked_client(tmp_path, monkeypatch):
    """The Anthropic code path runs against a fake client: no network, no key, no package."""
    calls = {}

    class FakeMessages:
        def create(self, **kwargs):
            calls.update(kwargs)
            return types.SimpleNamespace(content=[types.SimpleNamespace(text="fake answer")])

    class FakeAnthropic:
        def __init__(self, api_key):
            calls["api_key"] = api_key
            self.messages = FakeMessages()

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeAnthropic))

    cfg = Config(embed_provider="local", llm_provider="anthropic", anthropic_api_key="test-key",
                 persist_dir=str(tmp_path / "chroma"))
    rag = RAGPipeline(cfg)
    doc = tmp_path / "doc.txt"
    doc.write_text("The churn model reached a ROC-AUC of 0.87.", encoding="utf-8")
    rag.ingest(str(doc))

    out = rag.ask("What ROC-AUC?")
    assert out["answer"] == "fake answer"
    assert calls["api_key"] == "test-key"
    assert "ROC-AUC of 0.87" in calls["messages"][0]["content"]
    assert "What ROC-AUC?" in calls["messages"][0]["content"]
