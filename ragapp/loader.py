"""Load documents as plain text. Supports PDF (pypdf), TXT and Markdown."""
from __future__ import annotations

from pathlib import Path


def load_document(path: str | Path) -> str:
    """Return the plain text of a PDF, TXT or MD file. Undecodable bytes become U+FFFD."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix.lower() == ".pdf":
        return _load_pdf(path)
    if path.suffix.lower() in {".txt", ".md"}:
        return path.read_text(encoding="utf-8", errors="replace")
    raise ValueError(f"Unsupported format: {path.suffix}")


def _load_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)
