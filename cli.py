"""Command line interface: ingest documents and ask questions.

  python cli.py ingest sample/sample.pdf
  python cli.py ask "What ROC-AUC did the model reach?"
"""
from __future__ import annotations

import argparse
import json

from ragapp.pipeline import RAGPipeline


def main():
    p = argparse.ArgumentParser(description="RAG PDF Q&A")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest", help="index a PDF, TXT or MD file")
    pi.add_argument("path")
    pa = sub.add_parser("ask", help="ask a question about the indexed documents")
    pa.add_argument("question")
    args = p.parse_args()

    rag = RAGPipeline()
    if args.cmd == "ingest":
        n = rag.ingest(args.path)
        print(f"Chunks added: {n} | total in store: {rag.store.count()}")
    else:
        out = rag.ask(args.question)
        for source in out["sources"]:
            del source["text"]  # keep the terminal output short
        print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
