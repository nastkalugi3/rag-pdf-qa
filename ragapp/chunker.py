"""Split text into overlapping chunks, preferring sentence or word boundaries."""
from __future__ import annotations

from typing import List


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
            cut = max(chunk.rfind(". "), chunk.rfind(" "))
            if cut > chunk_size // 2:
                chunk = chunk[: cut + 1]
                end = start + len(chunk)
        chunks.append(chunk.strip())
        start = end - overlap if end - overlap > start else end
    return [c for c in chunks if c]
