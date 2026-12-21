"""Page-by-page PDF extraction using PyMuPDF (fitz) with metadata preservation."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")


@dataclass(frozen=True)
class PageDocument:
    """Represents extracted text and provenance metadata for a single PDF page."""

    doc_name: str
    page_number: int
    text: str
    source_path: str


def clean_page_text(raw_text: str) -> str:
    """Normalize PDF whitespace while preserving exact wording and paragraph boundaries."""
    if not raw_text:
        return ""

    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def load_pdf(pdf_path: str | Path, doc_name: str | None = None) -> list[PageDocument]:
    """Extract text page by page from a single PDF file.

    Args:
        pdf_path: Path to the PDF file on disk.
        doc_name: Optional override for the document filename stored in metadata.

    Returns:
        List of non-empty PageDocument objects (1-indexed page numbers).
    """
    path = Path(pdf_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    resolved_doc_name = doc_name or path.name
    start = time.perf_counter()
    pages: list[PageDocument] = []

    with fitz.open(path) as document:
        total_pages = len(document)
        for page_index, page in enumerate(document, start=1):
            raw_text = page.get_text("text")
            cleaned = clean_page_text(raw_text)
            if not cleaned:
                logger.debug(
                    "Skipping empty page | doc=%s page=%d",
                    resolved_doc_name,
                    page_index,
                )
                continue

            pages.append(
                PageDocument(
                    doc_name=resolved_doc_name,
                    page_number=page_index,
                    text=cleaned,
                    source_path=str(path),
                )
            )

    elapsed_ms = (time.perf_counter() - start) * 1000
    if not pages:
        logger.warning(
            "No extractable text found in PDF (possibly scanned) | doc=%s total_pages=%d",
            resolved_doc_name,
            total_pages,
        )
    else:
        logger.info(
            "Loaded PDF | doc=%s extracted_pages=%d/%d extraction_ms=%.2f",
            resolved_doc_name,
            len(pages),
            total_pages,
            elapsed_ms,
        )

    return pages


def load_pdfs_from_directory(directory: str | Path) -> list[PageDocument]:
    """Load all PDF files from a directory sorted alphabetically."""
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise FileNotFoundError(f"PDF directory not found: {dir_path}")

    pdf_files = sorted(
        (p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: p.name.lower(),
    )

    if not pdf_files:
        logger.warning("No PDF files found in directory | dir=%s", dir_path)
        return []

    all_pages: list[PageDocument] = []
    for pdf_file in pdf_files:
        all_pages.extend(load_pdf(pdf_file))

    return all_pages
