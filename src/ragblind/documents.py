"""Reads the original documents, page by page, and notices text that is nonsense."""

from __future__ import annotations

import os
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from .errors import RagblindError

TEXT_FILES = {".txt", ".md", ".markdown", ".rst", ".text"}


@dataclass
class Page:
    number: int
    text: str
    problem: str | None = None  # "no text" or "garbled"


@dataclass
class Document:
    name: str
    pages: list[Page]


def looks_garbled(text: str) -> bool:
    """True for text no reader could understand. Careful: it only speaks up when it is obvious."""
    solid = [c for c in text if not c.isspace()]
    if len(solid) < 80:
        return False
    odd = sum(unicodedata.category(c) in ("Co", "Cc", "Cn") or c == "\ufffd" for c in solid)
    if odd / len(solid) > 0.15:
        return True
    letters = [c for c in unicodedata.normalize("NFD", text) if c.isalpha()]  # é counts as e
    latin = [c for c in letters if "a" <= c.lower() <= "z"]
    if len(latin) < 200 or len(latin) < 0.8 * len(letters):
        return False
    # Languages in Latin letters use about 35 to 50 vowels per 100 letters, program code a bit over 20.
    vowels = sum(c.lower() in "aeiouy" for c in latin) / len(latin)
    # The most common damage moves every letter by the same distance, which turns small letters into capitals.
    capitals = sum(c.isupper() for c in latin) / len(latin)
    return vowels < 0.18 or (vowels < 0.27 and capitals > 0.6)


def _read_pdf(path: Path) -> list[Page]:
    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise RagblindError(f"Could not open {path.name}: {error}") from None
    pages = []
    try:
        for i, page in enumerate(pdf, 1):
            # A line break inside a word is stored as U+FFFE.
            text = page.get_textpage().get_text_range(errors="ignore").replace("\ufffe", "").replace("\x02", "")
            problem = "garbled" if looks_garbled(text) else None
            if len(re.findall(r"\w", text)) < 10 and any(o.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE for o in page.get_objects()):
                problem = "no text"
            pages.append(Page(i, text, problem))
    except pdfium.PdfiumError as error:
        raise RagblindError(f"{path.name} is damaged at page {len(pages) + 1}: {error}") from None
    finally:
        pdf.close()
    return pages


def read(source: str | os.PathLike | Iterable) -> list[Document]:
    """A file, a folder, or a list of them."""
    if not isinstance(source, (str, os.PathLike)):
        return [d for item in source for d in read(item)]
    root = Path(source)
    if not root.exists():
        raise RagblindError(f"Not found: {root}")
    files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
    files = [p for p in files if p.suffix.lower() in TEXT_FILES | {".pdf"}]
    if not files:
        raise RagblindError(f"No PDF, text or Markdown files in {root}")
    documents = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            pages = _read_pdf(path)
        else:
            pages = [Page(1, path.read_text(encoding="utf-8", errors="replace"))]
        documents.append(Document(str(path.relative_to(root)) if root.is_dir() else path.name, pages))
    return documents
