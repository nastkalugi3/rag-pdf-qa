# RAG PDF Q&A

![Don't scroll. Just ask.](docs/cover.png)

**[Open the live demo](https://nastkalugi3-rag-pdf.streamlit.app)**: search in 10 lessons or in your own PDF, no sign-in. The page is in Russian and shows
the passages it finds; answers from an LLM are not connected there. If the app is asleep, press the button to wake it.

Ask questions about PDF documents and get an answer with the passages it came from. The document is split
into chunks, the chunks are embedded and stored in ChromaDB, and the closest ones are passed to an LLM as context.

Russian version: [README.ru.md](README.ru.md)

*Portfolio project (Data Science program, Netology).*

## Problem

LLMs do not know what is in your private documents, and pasting a 50-page PDF into a prompt is slow and costly.
Retrieval-augmented generation (RAG) searches the document first and gives the model only the relevant parts.
This project is a small, readable implementation of that idea where every piece (embeddings, LLM, vector store)
can be swapped through environment variables.

## Results

Retrieval was measured on 60 questions about 10 lessons in Russian (269 chunks). Variants were compared on dev (31 questions);
the table shows the held-out test part (29 questions). hit@k is the share of questions whose answer passage is in the top k.

| Variant | hit@1 | hit@4 | 95% CI, hit@4 | MRR |
|---|---|---|---|---|
| Before: hashing, old chunker | 0.17 | 0.34 (10/29) | 0.17–0.52 | 0.28 |
| BM25 + stemming | 0.52 | 0.76 (22/29) | 0.59–0.90 | 0.63 |
| **`EMBED_PROVIDER=e5 SEARCH_MODE=hybrid`** | **0.62** | **0.86 (25/29)** | 0.72–0.97 | **0.74** |

- Hybrid beats the original setup by 0.52 in hit@4 (95% CI 0.34–0.69).
- Its advantage over BM25 alone is not proven for hit@4: +0.10 (95% CI −0.03–0.24). A larger sample is needed.
- A similarity threshold is a weak filter for questions without an answer: test AUC 0.70, 4 of 7 refused.
- Questions and labels were drafted with AI and have not been reviewed by a person yet. Method and error analysis (in Russian): [eval/README.md](eval/README.md).
- Preliminary check of answers on dev with a small open model, Qwen2.5-1.5B: it refused 7 of 7 questions without an answer and wrongly refused 1 of 29 where the passage was found. Correctness of the answers has not been reviewed by a person, and test was not used: [eval/README.md](eval/README.md#ответы-llm).
- 29 tests pass offline; one more runs the real E5 model and is enabled in CI.

The default is the offline hashing vectorizer, which matches words rather than meaning. It is for tests and demos.
For real use, switch on `e5` and `hybrid` (free, no keys) and a real LLM.

## Stack

Python, ChromaDB, pypdf, scikit-learn (hashing embeddings), Streamlit, Docker. Optional: OpenAI, Anthropic, Ollama.
Python 3.12+ (CI uses 3.12). Last run locally on Python 3.14 with chromadb 1.5.9, pypdf 6.20.1, scikit-learn 1.9.1, streamlit 1.66.0.

## Architecture

```mermaid
flowchart LR
    PDF[PDF / TXT / MD] --> L[loader] --> C[chunker] --> E1[embeddings]
    E1 --> V[(ChromaDB<br/>cosine similarity)]
    Q[Question] --> E2[embeddings] --> S[top-k search]
    V --> S
    S --> P[context + question] --> LLM --> A[Answer + sources]
```

Providers are chosen with environment variables:

| Setting | Values | Default |
|---|---|---|
| `EMBED_PROVIDER` | `local` (hashing, offline), `e5` (neural model, free), `openai` | `local` |
| `SEARCH_MODE` | `vector`, `hybrid` (vector + BM25) | `vector` |
| `LLM_PROVIDER` | `stub` (offline), `openai`, `anthropic`, `ollama` | `stub` |

Other settings (chunk size, overlap, top-k, model names) are listed in `.env.example` and `ragapp/config.py`.
Use the same embedding provider for ingest and for questions; vectors from different providers cannot be compared.

## Public demo on Streamlit Community Cloud

Live at [nastkalugi3-rag-pdf.streamlit.app](https://nastkalugi3-rag-pdf.streamlit.app). A visitor asks about 10 ready lessons or uploads a document. Every session has its own in-memory index, nothing is written
to disk. Without an LLM key the demo works as search only.

1. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, press **Create app**.
2. Repository `nastkalugi3/rag-pdf-qa`, branch `main`, file `app.py`, Python 3.12 in **Advanced settings**.
3. Paste the lines of [`.streamlit/secrets.example.toml`](.streamlit/secrets.example.toml) into **Secrets**.
   The first two are enough for search; answers need the other three with your own key.
4. Set a spending limit in the account of the LLM provider.

Limits: 10 questions per session and 200 a day for everyone (`MAX_QUESTIONS_PER_SESSION`, `MAX_QUESTIONS_PER_DAY`). On two
cores the first start took 17 seconds, not counting the model download. The app then holds 1.0 GB of memory (peak 1.3 GB).

## Quickstart

### Local, offline, no keys

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python cli.py ingest sample/sample.pdf
python cli.py ask "What ROC-AUC did the model reach?"
streamlit run app.py          # browser demo at http://localhost:8501
pytest -q
```

The index is stored in `./chroma_db` (change with `PERSIST_DIR`). It is created on first run and ignored by git.

### With a real LLM

```bash
cp .env.example .env     # then edit it, and load it into your shell, e.g. set -a; source .env; set +a
export EMBED_PROVIDER=openai LLM_PROVIDER=openai OPENAI_API_KEY=<your key>
python cli.py ingest mydoc.pdf
python cli.py ask "What is this document about?"
```

For a free local option, run Ollama and use `LLM_PROVIDER=ollama OLLAMA_MODEL=llama3`.
For Anthropic, `pip install anthropic` and set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY`.

### Docker

```bash
docker build -t rag-pdf-qa .
docker run -p 8501:8501 rag-pdf-qa
# real LLM: add -e LLM_PROVIDER=openai -e EMBED_PROVIDER=openai -e OPENAI_API_KEY=<your key>
```

OpenAI works in the image as is. To use Anthropic in Docker, uncomment its line in `requirements.txt` first.
The image is built in CI on every push.

## Example

Command (offline mode, `sample/sample.pdf`):

```bash
python cli.py ask "What ROC-AUC did the model reach?"
```

Output (shortened; the stub returns the top passage instead of generating text):

```json
{
  "answer": "[STUB - set LLM_PROVIDER and an API key for real answers]\nMost relevant passage:\nCustomer Churn Project Report. The dataset contains 10000 bank customers ... the holdout ROC-AUC reached 0.87. ...",
  "sources": [
    {"source": "sample/sample.pdf", "chunk": 0, "score": 0.352}
  ]
}
```

`score` is cosine similarity between the question and the chunk. With a real LLM, `answer` is a generated sentence
and `sources` stays the same.

## Repository structure

```
rag-pdf-qa/
├── ragapp/
│   ├── loader.py       # PDF / TXT / MD to text (pypdf)
│   ├── chunker.py      # overlapping chunks, cuts at sentence or word boundaries
│   ├── embeddings.py   # local hashing / OpenAI
│   ├── store.py        # ChromaDB wrapper (cosine distance)
│   ├── llm.py          # stub / OpenAI / Anthropic / Ollama
│   ├── config.py       # settings from environment variables
│   └── pipeline.py     # ingest() and ask()
├── cli.py              # ingest / ask from the terminal
├── app.py              # Streamlit demo
├── tests/              # offline tests
├── eval/               # question set and retrieval evaluation
├── .github/workflows/ci.yml  # pytest and docker build
├── sample/             # sample.pdf and the script that makes it
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

## Limitations and next steps

- Default embeddings are lexical. For good search, set `EMBED_PROVIDER=e5 SEARCH_MODE=hybrid`.
- Chunks are identified by a hash of source name and text, and re-ingesting a source replaces its old chunks. The source is the file name, so two different files with the same name overwrite each other.
- Chunking is by characters, not by tokens, headings or pages, and page numbers are not stored in the metadata.
- Scanned PDFs without a text layer give no text (no OCR).
- Hybrid search reads every chunk in the index, which suits a small number of documents.
- No reranking, no streaming of answers.
- `LLM_PROVIDER=openai` was run against a local OpenAI-compatible server, not OpenAI itself. Anthropic is covered by a test with a fake client, Ollama was not run.
- The only protection against prompt injection is a line in the prompt saying that the context is text, not commands. It lowers the risk and guarantees nothing.
- File size is limited only in the web demo (5 MB and 400 chunks), not in the command line.
- The daily question limit of the demo lives in memory and resets on restart. Set the hard spending limit in the account of the LLM provider.

## License

MIT, see [LICENSE](LICENSE).
