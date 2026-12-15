"""Split text into overlapping chunks, preferring sentence or word boundaries."""
from __future__ import annotations

from typing import List


def _boundary(chunk: str, min_pos: int) -> int:
    """Return the length to cut `chunk` to: after a sentence, else after a word, else 0.

    The two kinds are tried in turn: the last space is always to the right of the last ". ",
    so taking the maximum of both would never cut at a sentence.
    """
    sentence = max(chunk.rfind(mark) for mark in (". ", "! ", "? "))
    if sentence > min_pos:
        return sentence + 2
    word = chunk.rfind(" ")
    return word + 1 if word > min_pos else 0


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """Split text into chunks of about chunk_size characters that overlap by `overlap` characters."""
    text = " ".join(text.split())  # normalize whitespace
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # try to cut at a sentence or word boundary
        if end < len(text):
            cut = _boundary(chunk, min_pos=chunk_size // 2)
            if cut:
                chunk = chunk[:cut]
                end = start + len(chunk)
        chunks.append(chunk.strip())
        start = end - overlap if end - overlap > start else end
    return [c for c in chunks if c]
