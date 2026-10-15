# RAG PDF Q&A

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

This is a pipeline, not a trained model, so there is no accuracy figure. What I checked:

- 11 offline tests pass (chunking, deterministic embeddings, retrieval on a text file, end-to-end on `sample/sample.pdf`, error on unsupported format, re-ingest without duplicates, empty index, Anthropic provider against a mocked client).
- The offline CLI example below returns the right passage for the sample PDF.
- I did not measure retrieval quality (recall@k, answer accuracy) on a labelled question set, and I did not run the OpenAI, Anthropic or Ollama providers against real services, since that needs keys or a local model. The Anthropic path is covered by a test with a fake client.

The offline mode uses a hashing vectorizer, which matches words rather than meaning. It is for tests and demos.
For real use, switch to OpenAI embeddings and a real LLM.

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
| `EMBED_PROVIDER` | `local` (hashing, offline), `openai` | `local` |
| `LLM_PROVIDER` | `stub` (offline), `openai`, `anthropic`, `ollama` | `stub` |

Other settings (chunk size, overlap, top-k, model names) are listed in `.env.example` and `ragapp/config.py`.
Use the same embedding provider for ingest and for questions; vectors from different providers cannot be compared.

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
pip install openai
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

The image installs only the offline dependencies. To use OpenAI or Anthropic in Docker, uncomment the provider line in
`requirements.txt` first. Docker image is built in CI on every push.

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
├── tests/test_rag.py   # offline tests
├── .github/workflows/ci.yml  # pytest and docker build
├── sample/             # sample.pdf and the script that makes it
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

## Limitations and next steps

- Offline embeddings are lexical. Quality questions need a real embedding model, ideally one that handles several languages.
- No evaluation set yet. A small labelled set of questions with expected passages would let me measure recall@k and compare chunk sizes.
- Chunks are identified by a hash of source name and text, and re-ingesting a source replaces its old chunks. The source is the file name, so two different files with the same name overwrite each other.
- Chunking is by characters, not by tokens, headings or pages, and page numbers are not stored in the metadata.
- Scanned PDFs without a text layer give no text (no OCR).
- No reranking, no hybrid (keyword + vector) search, no streaming of answers.
- The OpenAI, Anthropic and Ollama code paths were not run against real services; only the Anthropic one is tested, with a fake client.
- No protection against prompt injection: text inside an uploaded document goes to the LLM as is and can try to override the instructions.
- No limit on file size: a very large upload is read into memory and indexed whole.
- Retrieval quality has not been measured (see the evaluation set point above).

## License

MIT, see [LICENSE](LICENSE).
