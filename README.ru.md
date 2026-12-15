# RAG PDF Q&A

Задаёте вопрос по PDF и получаете ответ вместе с фрагментами, из которых он взят. Документ режется на чанки,
чанки превращаются в эмбеддинги и лежат в ChromaDB, ближайшие к вопросу уходят в LLM как контекст.

English version: [README.md](README.md)

*Проект портфолио (программа Data Scientist, Нетология).*

## Задача

LLM не знает, что написано в ваших закрытых документах, а вставлять в промпт PDF на 50 страниц долго и дорого.
RAG сначала ищет по документу и отдаёт модели только нужные куски. Здесь небольшая читаемая реализация этой идеи,
где каждый элемент (эмбеддинги, LLM, векторная база) меняется через переменные окружения.

## Результаты

Качество поиска измерено на 60 вопросах по 10 урокам на русском языке (269 фрагментов). Варианты сравнивались на dev (31 вопрос),
ниже итог на отложенном test (29 вопросов). hit@k: доля вопросов, для которых фрагмент с ответом попал в первые k.

| Вариант | hit@1 | hit@4 | 95% ДИ, hit@4 | MRR |
|---|---|---|---|---|
| Было: hashing, старая нарезка | 0.17 | 0.34 (10/29) | 0.17–0.52 | 0.28 |
| BM25 + стемминг | 0.52 | 0.76 (22/29) | 0.59–0.90 | 0.63 |
| **`EMBED_PROVIDER=e5 SEARCH_MODE=hybrid`** | **0.62** | **0.86 (25/29)** | 0.72–0.97 | **0.74** |

- Выигрыш гибрида над исходным вариантом: +0,52 по hit@4 (95% ДИ 0,34–0,69).
- Преимущество гибрида над BM25 по hit@4 не доказано: +0,10 (95% ДИ −0,03–0,24). Нужна выборка больше.
- Порог по близости плохо отсеивает вопросы без ответа: на test AUC 0,70, отклонено 4 из 7.
- Вопросы и разметка составлены с помощью ИИ и ещё не проверены человеком. Методика и разбор промахов: [eval/README.md](eval/README.md).
- Качество сгенерированных ответов не измерялось. Провайдеры OpenAI, Anthropic и Ollama с настоящими сервисами не запускались; путь Anthropic покрыт тестом с фейковым клиентом.
- 20 офлайн-тестов проходят.

По умолчанию включён офлайн-режим с hashing-векторизатором: он сопоставляет слова, а не смысл, и нужен для тестов и демо.
Для реальной работы включите `e5` и `hybrid` (бесплатно, без ключей) и настоящую LLM.

## Стек

Python, ChromaDB, pypdf, scikit-learn (hashing-эмбеддинги), Streamlit, Docker. Опционально: OpenAI, Anthropic, Ollama.
Python 3.12+ (в CI 3.12). Последний локальный запуск: Python 3.14, chromadb 1.5.9, pypdf 6.20.1, scikit-learn 1.9.1, streamlit 1.66.0.

## Архитектура

```mermaid
flowchart LR
    PDF[PDF / TXT / MD] --> L[loader] --> C[chunker] --> E1[эмбеддинги]
    E1 --> V[(ChromaDB<br/>косинусная близость)]
    Q[Вопрос] --> E2[эмбеддинги] --> S[поиск top-k]
    V --> S
    S --> P[контекст + вопрос] --> LLM --> A[Ответ + источники]
```

Провайдеры выбираются переменными окружения:

| Переменная | Значения | По умолчанию |
|---|---|---|
| `EMBED_PROVIDER` | `local` (hashing, офлайн), `e5` (нейросетевая модель, бесплатно), `openai` | `local` |
| `SEARCH_MODE` | `vector`, `hybrid` (вектор + BM25) | `vector` |
| `LLM_PROVIDER` | `stub` (офлайн), `openai`, `anthropic`, `ollama` | `stub` |

Остальные настройки (размер чанка, перекрытие, top-k, названия моделей) перечислены в `.env.example` и `ragapp/config.py`.
Для индексации и для вопросов используйте одного провайдера эмбеддингов: векторы разных провайдеров несравнимы.

## Быстрый старт

### Локально, офлайн, без ключей

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python cli.py ingest sample/sample.pdf
python cli.py ask "What ROC-AUC did the model reach?"
streamlit run app.py          # демо в браузере: http://localhost:8501
pytest -q
```

Индекс хранится в `./chroma_db` (меняется через `PERSIST_DIR`). Он создаётся при первом запуске и не попадает в git.

### С настоящей LLM

```bash
cp .env.example .env     # отредактировать и загрузить в shell, например: set -a; source .env; set +a
export EMBED_PROVIDER=openai LLM_PROVIDER=openai OPENAI_API_KEY=<ваш ключ>
pip install openai
python cli.py ingest mydoc.pdf
python cli.py ask "О чём этот документ?"
```

Бесплатный локальный вариант: запустить Ollama и указать `LLM_PROVIDER=ollama OLLAMA_MODEL=llama3`.
Для Anthropic: `pip install anthropic`, `LLM_PROVIDER=anthropic` и `ANTHROPIC_API_KEY`.

### Docker

```bash
docker build -t rag-pdf-qa .
docker run -p 8501:8501 rag-pdf-qa
# с настоящей LLM: -e LLM_PROVIDER=openai -e EMBED_PROVIDER=openai -e OPENAI_API_KEY=<ваш ключ>
```

В образ ставятся только офлайн-зависимости. Чтобы использовать OpenAI или Anthropic в Docker, сначала раскомментируйте
нужную строку в `requirements.txt`. Docker-образ собирается в CI при каждом push.

## Пример

Команда (офлайн-режим, `sample/sample.pdf`):

```bash
python cli.py ask "What ROC-AUC did the model reach?"
```

Вывод (сокращён; заглушка возвращает найденный фрагмент вместо генерации):

```json
{
  "answer": "[STUB - set LLM_PROVIDER and an API key for real answers]\nMost relevant passage:\nCustomer Churn Project Report. The dataset contains 10000 bank customers ... the holdout ROC-AUC reached 0.87. ...",
  "sources": [
    {"source": "sample/sample.pdf", "chunk": 0, "score": 0.352}
  ]
}
```

`score` это косинусная близость вопроса и чанка. С настоящей LLM в `answer` будет сгенерированный ответ,
а `sources` останется таким же.

## Структура репозитория

```
rag-pdf-qa/
├── ragapp/
│   ├── loader.py       # PDF / TXT / MD в текст (pypdf)
│   ├── chunker.py      # перекрывающиеся чанки, разрез по границе предложения или слова
│   ├── embeddings.py   # local hashing / OpenAI
│   ├── store.py        # обёртка над ChromaDB (косинусное расстояние)
│   ├── llm.py          # stub / OpenAI / Anthropic / Ollama
│   ├── config.py       # настройки из переменных окружения
│   └── pipeline.py     # ingest() и ask()
├── cli.py              # ingest / ask из терминала
├── app.py              # демо на Streamlit
├── tests/              # офлайн-тесты
├── eval/               # набор вопросов и оценка поиска
├── .github/workflows/ci.yml  # pytest и сборка Docker
├── sample/             # sample.pdf и скрипт, который его создаёт
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

## Ограничения и что улучшить

- Эмбеддинги по умолчанию лексические. Для качественного поиска включите `EMBED_PROVIDER=e5 SEARCH_MODE=hybrid`.
- Чанки идентифицируются хешем имени источника и текста, а повторный ingest заменяет старые чанки источника. Источник это имя файла, поэтому два разных файла с одинаковым именем перезапишут друг друга.
- Чанкинг идёт по символам, а не по токенам, заголовкам или страницам; номера страниц в метаданные не пишутся.
- Сканы PDF без текстового слоя не читаются (OCR нет).
- Гибридный поиск читает все фрагменты индекса: подходит для небольшого числа документов.
- Нет реранкинга и потоковой выдачи ответа.
- Код для OpenAI, Anthropic и Ollama не запускался с настоящими сервисами; тестом покрыт только Anthropic, с фейковым клиентом.
- Нет защиты от prompt injection: текст из загруженного документа попадает в LLM как есть и может попытаться переписать инструкции.
- Нет ограничения размера файла: очень большой файл читается в память и индексируется целиком.

## Лицензия

MIT, см. [LICENSE](LICENSE).
