"""Streamlit demo: ask the sample lessons or your own document.

Run: streamlit run app.py
"""
import logging
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import streamlit as st

# Streamlit Cloud passes secrets as environment variables once they are loaded, and
# ragapp.config reads the environment on import. Hence this line before the imports below.
st.secrets.load_if_toml_exists()

from ragapp.config import config  # noqa: E402
from ragapp.embeddings import get_embedder  # noqa: E402
from ragapp.limits import DailyLimit  # noqa: E402
from ragapp.llm import get_llm  # noqa: E402
from ragapp.pipeline import DocumentTooLarge, RAGPipeline  # noqa: E402

log = logging.getLogger("app")

LESSONS = Path(__file__).parent / "eval" / "corpus"
SAMPLES = "Уроки по машинному обучению"
OWN = "Свой документ"
EXAMPLES = [
    "Почему временной ряд нельзя перемешивать перед разбиением?",
    "К чему могут привести плохие или шумные данные?",
    "Как работает механизм внимания в трансформерах?",
]
REPO = "https://github.com/nastkalugi3/rag-pdf-qa"
SEARCH_ONLY = config.llm_provider == "stub"
# Nothing is written to disk: every index of the demo lives in memory.
DEMO_CONFIG = replace(config, persist_dir=None)


@st.cache_resource(show_spinner="Загружаю модель поиска…")
def load_embedder():
    """One embedding model for all visitors."""
    return get_embedder(config)


@st.cache_resource
def load_llm():
    """One LLM client for all visitors."""
    return get_llm(config)


@st.cache_resource
def load_daily_limit() -> DailyLimit:
    """One counter of questions for all visitors."""
    return DailyLimit(config.max_questions_per_day)


@st.cache_resource(show_spinner="Готовлю уроки: при первом запуске это около минуты…")
def load_lessons() -> RAGPipeline:
    """Index of the sample lessons, shared and never changed by visitors."""
    rag = RAGPipeline(DEMO_CONFIG, load_embedder(), load_llm())
    for path in sorted(LESSONS.glob("*.md")):
        rag.ingest(str(path), source=path.name)
    return rag


def own_index() -> RAGPipeline:
    """Private index of this visitor; it disappears when the session ends."""
    if "rag" not in st.session_state:
        st.session_state.rag = RAGPipeline(DEMO_CONFIG, load_embedder(), load_llm())
    return st.session_state.rag


def upload_document(rag: RAGPipeline) -> None:
    """Show the upload form and index the chosen file."""
    file = st.file_uploader("PDF, TXT или Markdown, до 5 МБ", type=["pdf", "txt", "md"])
    note = "Документ хранится в памяти до конца сессии и виден только вам."
    if not SEARCH_ONLY:
        note += (" Для ответа его фрагменты отправляются сервису языковой модели: "
                 "не загружайте конфиденциальные файлы.")
    st.caption(note)
    if not file or not st.button("Добавить документ"):
        return
    name = Path(file.name).name  # strip any directory part from the client-supplied name
    with tempfile.NamedTemporaryFile(delete=False, suffix=Path(name).suffix) as tmp:
        tmp.write(file.read())
    try:
        with st.spinner("Читаю документ…"):
            chunks = rag.ingest(tmp.name, source=name, max_chunks=config.max_chunks)
    except DocumentTooLarge:
        st.error("Документ слишком большой для демо. Попробуйте файл примерно до 100 страниц.")
    except Exception:  # a broken PDF can fail in many ways; the visitor needs a clear message
        log.exception("Could not read an uploaded document")
        st.error("Не получилось прочитать файл. Возможно, он повреждён или защищён паролем.")
    else:
        if chunks:
            st.success(f"Готово: {name}, фрагментов: {chunks}")
        else:
            st.warning("В файле нет текста. Сканы без распознанного текста не поддерживаются.")
    finally:
        os.unlink(tmp.name)


def answer(rag: RAGPipeline, question: str) -> None:
    """Check the limits, ask the pipeline and show the answer with its sources."""
    used = st.session_state.get("used", 0)
    if not SEARCH_ONLY:  # search is free, only calls of a paid model are limited
        if used >= config.max_questions_per_session:
            st.warning("Вы задали максимум вопросов за сессию. Код проекта: " + REPO)
            return
        if not load_daily_limit().take():
            st.warning("Дневной лимит демо исчерпан, приходите завтра. Код проекта: " + REPO)
            return
        st.session_state.used = used + 1
    try:
        with st.spinner("Ищу ответ…"):
            result = rag.ask(question)
    except Exception:  # network, key or quota problems of the provider
        log.exception("The LLM request failed")
        st.error("Языковая модель сейчас недоступна. Попробуйте позже.")
        return
    if not SEARCH_ONLY:
        st.subheader("Ответ")
        st.write(result["answer"])
    st.subheader("Найденные фрагменты")
    for source in result["sources"]:
        with st.expander(f"{source['source']}, близость {source['score']:.2f}",
                         expanded=SEARCH_ONLY and source is result["sources"][0]):
            st.text(source["text"])  # plain text: a document must not inject markup into the page


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="Вопросы к документам (RAG)", page_icon="📄")
    st.title("Вопросы к документам")
    st.write("Задайте вопрос, и приложение найдёт подходящие фрагменты"
             + ("." if SEARCH_ONLY else " и ответит только по ним. "
                "Если ответа в документе нет, оно так и скажет."))
    if SEARCH_ONLY:
        st.info("Сейчас включён только поиск: языковая модель не подключена.")

    example_clicked = False
    if st.radio("Где искать", [SAMPLES, OWN], horizontal=True) == SAMPLES:
        rag = load_lessons()
        st.caption("Примеры вопросов. На последний ответа в уроках нет"
                   + (": поиск всё равно покажет самые близкие фрагменты." if SEARCH_ONLY else "."))
        for example in EXAMPLES:
            if st.button(example):
                st.session_state.question = example
                example_clicked = True
    else:
        rag = own_index()
        upload_document(rag)
        if rag.store.count() == 0:
            return

    with st.form("ask", border=False):
        question = st.text_input("Ваш вопрос", key="question", max_chars=300)
        asked = st.form_submit_button("Спросить", type="primary")
    # Streamlit reruns the page on every click: ask only on purpose, or each click costs money.
    if (asked or example_clicked) and question.strip():
        answer(rag, question.strip())

    st.divider()
    st.caption(f"[Код и измерения качества]({REPO}) · Уроки: ML-For-Beginners, Microsoft, MIT")


main()
