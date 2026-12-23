"""Generate answers with the configured LLM and measure refusals.

  LLM_PROVIDER=openai OPENAI_API_KEY=... python -m eval.answers dev --name gpt
  ... then once, after all choices are made: python -m eval.answers test --name gpt

Whether an answer is right cannot be decided by code: the column `correct` of the CSV is filled in
by a reader (1 or 0), who compares the answer with the quotation in `evidence`.
"""
from __future__ import annotations

import argparse
import csv
import logging
import time
from dataclasses import replace
from pathlib import Path

from ragapp.config import config
from ragapp.pipeline import RAGPipeline, not_found_answer

from .retrieval import CORPUS_DIR, load_dataset, normalize

log = logging.getLogger("eval")
RESULTS = Path(__file__).resolve().parent / "results"


def answer_all(rag: RAGPipeline, questions: list[dict]) -> list[dict]:
    """Ask every question and note what was retrieved, whether it refused and how long it took."""
    rows = []
    for q in questions:
        started = time.perf_counter()
        out = rag.ask(q["question"])
        texts = [normalize(s["text"]) for s in out["sources"]]
        rows.append({
            "id": q["id"], "style": q["style"], "answerable": int(q["answerable"]),
            "question": q["question"], "evidence": " | ".join(q["evidence"]),
            "found": int(any(normalize(e) in t for e in q["evidence"] for t in texts)),
            "refused": int(out["answer"] == not_found_answer(q["question"])),
            "seconds": round(time.perf_counter() - started, 1),
            "answer": out["answer"], "correct": "",
        })
        log.info("%s refused=%s %.1fs", q["id"], rows[-1]["refused"], rows[-1]["seconds"])
    return rows


def summary(rows: list[dict]) -> dict[str, str]:
    """Counts that need no judgement, as 'k/n'."""
    groups = {
        "refused, no answer in documents": [r for r in rows if not r["answerable"]],
        "refused, passage was found": [r for r in rows if r["answerable"] and r["found"]],
        "refused, passage was not found": [r for r in rows if r["answerable"] and not r["found"]],
    }
    return {name: f"{sum(r['refused'] for r in part)}/{len(part)}" for name, part in groups.items()}


def main() -> None:
    """Index the corpus in memory, answer one split and save the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "test"])
    parser.add_argument("--name", required=True, help="short name of the model for the file name")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    rag = RAGPipeline(replace(config, persist_dir=None))
    for path in sorted(CORPUS_DIR.glob("*.md")):
        rag.ingest(str(path), source=path.name)
    rows = answer_all(rag, [q for q in load_dataset() if q["split"] == args.split])
    with (RESULTS / f"answers_{args.split}_{args.name}.csv").open("w", newline="",
                                                                  encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, value in summary(rows).items():
        log.info("%s: %s", name, value)


if __name__ == "__main__":
    main()
