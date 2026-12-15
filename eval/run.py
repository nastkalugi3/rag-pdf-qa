"""Run the evaluation.

  python -m eval.run dev    # compare all variants, choose on these numbers
  python -m eval.run test   # baseline against the chosen variant, once
"""
from __future__ import annotations

import argparse
import csv
import json
import logging

import numpy as np

from ragapp.chunker import chunk_text

from .retrieval import (
    HERE,
    E5Embedder,
    all_scores,
    bootstrap_ci,
    build_chunks,
    evaluate,
    legacy_chunk_text,
    load_dataset,
)

log = logging.getLogger("eval")
RESULTS = HERE / "results"
CHUNKERS = {"legacy": legacy_chunk_text, "fixed": chunk_text}
SIZES = ((400, 60), (800, 120), (1200, 180))
METRICS = ("hit_1", "hit_k", "hit_budget", "rr")
BASELINE = ("hashing", "legacy", 800, 120)
# no neural model: shows whether the model earns its 470 MB; fixed before the test run
LIGHT = ("bm25", "fixed", 800, 120)
CHOICE_FILE = RESULTS / "choice.json"


def write_csv(name: str, rows: list[dict]) -> None:
    """Save rows to eval/results."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_dev(questions: list[dict], e5: E5Embedder) -> None:
    """Grid over chunker, size and retriever. Choice: hit_budget, then MRR."""
    table = []
    for chunker in CHUNKERS:
        for size, overlap in SIZES:
            chunks = build_chunks(CHUNKERS[chunker], size, overlap)
            for name, scores in all_scores(chunks, [q["question"] for q in questions], e5).items():
                rows = evaluate(scores, chunks, questions)
                table.append({"retriever": name, "chunker": chunker, "size": size,
                              "overlap": overlap, "n_chunks": len(chunks),
                              **{m: round(float(np.mean([r[m] for r in rows])), 3) for m in METRICS}})
    table.sort(key=lambda r: (-r["hit_budget"], -r["rr"]))
    write_csv("dev_grid.csv", table)
    best = {k: table[0][k] for k in ("retriever", "chunker", "size", "overlap")}
    CHOICE_FILE.write_text(json.dumps(best, indent=2) + "\n")
    for row in table:
        log.info(row)


def run_test(questions: list[dict], e5: E5Embedder) -> None:
    """Baseline and BM25 against the variant chosen on dev, with paired intervals."""
    best = tuple(json.loads(CHOICE_FILE.read_text()).values())
    results = {}
    for label, (name, chunker, size, overlap) in {"baseline": BASELINE, "bm25": LIGHT, "chosen": best}.items():
        chunks = build_chunks(CHUNKERS[chunker], size, overlap)
        scores = all_scores(chunks, [q["question"] for q in questions], e5)[name]
        results[label] = evaluate(scores, chunks, questions)
        write_csv(f"test_{label}.csv", [
            {**r, "question": q["question"], "top_doc": chunks[r["top"]].doc,
             "top_text": chunks[r["top"]].text[:300]}
            for r, q in zip(results[label], questions)])
    summary = []
    for m in METRICS:
        old, light, new = (np.array([r[m] for r in results[k]])
                           for k in ("baseline", "bm25", "chosen"))
        row = {"metric": m, "n": len(old)}
        for label, values in (("baseline", old), ("bm25", light), ("chosen", new),
                              ("chosen_minus_baseline", new - old),
                              ("chosen_minus_bm25", new - light)):
            low, high = bootstrap_ci(values)
            row |= {label: round(float(values.mean()), 3), f"{label}_ci": f"{low:.2f}..{high:.2f}"}
        summary.append(row)
        log.info(row)
    write_csv("test_summary.csv", summary)


def main() -> None:
    """Parse the split and run it."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    split = parser.parse_args().split
    questions = [q for q in load_dataset() if q["split"] == split and q["answerable"]]
    (run_dev if split == "dev" else run_test)(questions, E5Embedder())


if __name__ == "__main__":
    main()
