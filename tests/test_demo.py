"""Tests of the public demo: privacy of indexes, limits, refusals and the page itself."""
import gc
import os
import sys
import types
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from ragapp.config import Config
from ragapp.embeddings import LocalEmbedder
from ragapp.limits import DailyLimit
from ragapp.pipeline import DocumentTooLarge, RAGPipeline

APP = str(Path(__file__).resolve().parents[1] / "app.py")


class FixedLLM:
    def __init__(self, reply):
        self.reply = reply

    def generate(self, question, context):
        return self.reply


def memory_rag(llm=None, **kw):
    cfg = Config(embed_provider="local", llm_provider="stub", persist_dir=None, **kw)
    return RAGPipeline(cfg, LocalEmbedder(), llm)


def write(tmp_path, text):
    doc = tmp_path / "doc.txt"
    doc.write_text(text, encoding="utf-8")
    return str(doc)


def test_visitors_do_not_see_each_others_documents(tmp_path):
    first, second = memory_rag(), memory_rag()
    first.ingest(write(tmp_path, "Secret salary report."))
    assert first.store.count() == 1
    assert second.store.count() == 0
    assert second.store.query("salary") == []


def test_index_is_deleted_with_the_session(tmp_path):
    rag, other = memory_rag(), memory_rag()
    rag.ingest(write(tmp_path, "Secret salary report."))
    name = rag.store._col.name
    del rag
    gc.collect()
    assert name not in [c.name for c in other.store._client.list_collections()]


@pytest.mark.parametrize(("question", "expected"), [
    ("Есть ли ответ?", "В документах нет ответа на этот вопрос."),
    ("Is there an answer?", "The documents do not answer this question."),
])
def test_refusal_is_shown_in_the_language_of_the_question(tmp_path, question, expected):
    rag = memory_rag(FixedLLM("NO_ANSWER."))
    rag.ingest(write(tmp_path, "Some text."))
    assert rag.ask(question)["answer"] == expected


def test_large_document_is_rejected_and_not_stored(tmp_path):
    rag = memory_rag()
    with pytest.raises(DocumentTooLarge):
        rag.ingest(write(tmp_path, "word " * 5000), max_chunks=3)
    assert rag.store.count() == 0


def test_daily_limit_stops_and_restarts_next_day():
    day = [date(2026, 1, 1)]
    limit = DailyLimit(2, today=lambda: day[0])
    assert [limit.take() for _ in range(3)] == [True, True, False]
    day[0] = date(2026, 1, 2)
    assert limit.take()


def test_openai_client_gets_the_base_url_and_a_token_limit(tmp_path, monkeypatch):
    calls = {}

    def create(**kwargs):
        calls.update(kwargs)
        message = types.SimpleNamespace(content="fake answer")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    def fake_openai(**kwargs):
        calls.update(kwargs)
        chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
        return types.SimpleNamespace(chat=chat)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=fake_openai))
    cfg = Config(embed_provider="local", llm_provider="openai", openai_api_key="test-key",
                 openai_base_url="https://llm.example/v1", persist_dir=None)
    rag = RAGPipeline(cfg)
    rag.ingest(write(tmp_path, "Some text."))
    assert rag.ask("What?")["answer"] == "fake answer"
    assert calls["base_url"] == "https://llm.example/v1"
    assert calls["max_tokens"] == 500


def test_page_finds_passages_without_an_llm():
    page = AppTest.from_file(APP, default_timeout=60).run()
    assert not page.exception
    page.button[0].click().run()
    assert not page.exception
    assert len(page.expander) == 4


def test_session_limit_stops_calls_of_the_model(monkeypatch):
    import streamlit as st

    from ragapp import config as config_module
    from ragapp import llm as llm_module

    calls = []

    class CountingLLM:
        def generate(self, question, context):
            calls.append(question)
            return "answer"

    st.cache_resource.clear()
    monkeypatch.setattr(config_module.config, "llm_provider", "openai")
    monkeypatch.setattr(config_module.config, "max_questions_per_session", 2)
    monkeypatch.setattr(llm_module, "get_llm", lambda cfg: CountingLLM())
    page = AppTest.from_file(APP, default_timeout=60).run()
    for _ in range(3):
        page.button[0].click().run()
    st.cache_resource.clear()
    assert not page.exception
    assert len(calls) == 2
    assert "максимум вопросов" in page.warning[0].value


@pytest.mark.skipif(os.getenv("RUN_E5") != "1", reason="downloads 470 MB; set RUN_E5=1 (CI does)")
def test_e5_matches_a_paraphrase_with_the_installed_libraries():
    """Guards against library updates: version 1.0 of tokenizers broke this path unnoticed."""
    from ragapp.embeddings import E5Embedder

    model = E5Embedder()
    query = np.array(model.embed_query("Сколько стоит доставка?"))
    right, wrong = np.array(model.embed(["Цена отправки заказа 300 рублей.",
                                         "Кошки спят большую часть дня."]))
    assert len(query) == model.dim
    assert query @ right > query @ wrong
