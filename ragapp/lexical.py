"""Word search (BM25 over stems) and its fusion with vector search."""
from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Sequence

import numpy as np

RRF_K = 60  # the usual constant of reciprocal rank fusion; not tuned


@lru_cache(maxsize=1)
def _stemmers() -> tuple:
    """Build the stemmers once."""
    import snowballstemmer

    return snowballstemmer.stemmer("russian"), snowballstemmer.stemmer("english")


def tokenize(text: str) -> list[str]:
    """Lowercase words reduced to stems, so that 'тыквы' and 'тыкв' match."""
    russian, english = _stemmers()
    return [
        english.stemWord(w) if w.isascii() else russian.stemWord(w)
        for w in re.findall(r"\w+", text.lower())
    ]


def bm25_scores(texts: Sequence[str], questions: Sequence[str]) -> np.ndarray:
    """BM25 scores, questions x texts.

    The classic IDF is zero for a word found in half of the chunks, which breaks search in short
    documents. The always positive variant used by Lucene replaces it.
    """
    from rank_bm25 import BM25Okapi

    class PositiveBM25(BM25Okapi):
        """BM25 with IDF = log(1 + (N - n + 0.5) / (n + 0.5))."""

        def _calc_idf(self, nd: dict) -> None:
            for word, n in nd.items():
                self.idf[word] = math.log(1 + (self.corpus_size - n + 0.5) / (n + 0.5))

    index = PositiveBM25([tokenize(t) for t in texts])
    return np.array([index.get_scores(tokenize(q)) for q in questions])


def fuse(*scores: np.ndarray) -> np.ndarray:
    """Reciprocal rank fusion: adds 1 / (k + rank), so score scales do not matter."""
    total = np.zeros_like(scores[0], dtype=float)
    for matrix in scores:
        ranks = (-matrix).argsort(axis=1, kind="stable").argsort(axis=1) + 1
        total += 1.0 / (RRF_K + ranks)
    return total
