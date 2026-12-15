"""Can the similarity of the best chunk tell that the documents hold no answer?

The threshold is chosen on dev and checked on test:  python -m eval.no_answer
"""
from __future__ import annotations

import logging

import numpy as np

from ragapp.chunker import chunk_text

from .retrieval import E5Embedder, build_chunks, load_dataset, score_dense

log = logging.getLogger("eval")


def main() -> None:
    """Choose the threshold with the best balanced accuracy on dev and apply it to test."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    data = load_dataset()
    chunks = build_chunks(chunk_text, 800, 120)
    top = score_dense(E5Embedder(), chunks, [q["question"] for q in data]).max(axis=1)
    has = np.array([q["answerable"] for q in data])
    dev = np.array([q["split"] == "dev" for q in data])

    def rates(threshold: float, part: np.ndarray) -> tuple:
        kept = top >= threshold
        return kept[part & has].mean(), (~kept)[part & ~has].mean()

    best = max(np.unique(top[dev]), key=lambda t: sum(rates(t, dev)))
    for name, part in (("dev", dev), ("test", ~dev)):
        answered, refused = rates(best, part)
        pos, neg = top[part & has], top[part & ~has]
        auc = np.mean(pos[:, None] > neg[None, :])
        log.info("%s: threshold %.3f, kept answerable %.2f (n=%d), refused unanswerable %.2f "
                 "(n=%d), AUC %.2f", name, best, answered, len(pos), refused, len(neg), auc)


if __name__ == "__main__":
    main()
