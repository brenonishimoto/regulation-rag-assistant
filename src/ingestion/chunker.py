"""Configurable text chunking with overlap and full citation metadata."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from src.ingestion.loader import PageDocument

_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "; ", ", ", " ", "")


@dataclass(frozen=True)
class Chunk:
    """A single indexed text chunk with deterministic ID and source metadata."""

    chunk_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    text: str


def generate_chunk_id(doc_name: str, page_number: int, chunk_index: int) -> str:
    """Generate a deterministic UUIDv5 chunk identifier for idempotent indexing."""
    seed = f"{doc_name}::p{page_number}::c{chunk_index}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


class TextChunker:
    """Splits page text into overlapping chunks respecting natural boundaries."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}.")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size})."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Split raw text into chunks of at most `chunk_size` with `chunk_overlap`."""
        cleaned = text.strip()
        if not cleaned:
            return []
        if len(cleaned) <= self.chunk_size:
            return [cleaned]

        segments = self._recursive_split(cleaned, _SEPARATORS)
        return self._merge_segments_with_overlap(segments)

    def _recursive_split(self, text: str, separators: tuple[str, ...]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        if not separators:
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return [
                text[i : i + self.chunk_size]
                for i in range(0, len(text), self.chunk_size)
            ]

        if sep not in text:
            return self._recursive_split(text, remaining_seps)

        raw_parts = text.split(sep)
        reattached: list[str] = []
        for idx, part in enumerate(raw_parts):
            piece = f"{part}{sep}" if idx < len(raw_parts) - 1 else part
            piece = piece.strip()
            if piece:
                reattached.append(piece)

        results: list[str] = []
        for piece in reattached:
            if len(piece) <= self.chunk_size:
                results.append(piece)
            else:
                results.extend(self._recursive_split(piece, remaining_seps))
        return results

    def _extract_overlap_prefix(self, text: str) -> str:
        """Extract up to `chunk_overlap` trailing characters without cutting words."""
        if self.chunk_overlap == 0 or not text:
            return ""
        if len(text) <= self.chunk_overlap:
            return text

        tail = text[-self.chunk_overlap :]
        first_space = tail.find(" ")
        if 0 < first_space < len(tail) - 1:
            tail = tail[first_space + 1 :]
        return tail.strip()

    def _merge_segments_with_overlap(self, segments: list[str]) -> list[str]:
        chunks: list[str] = []
        current = ""

        for segment in segments:
            if not current:
                current = segment
                continue

            candidate = f"{current} {segment}"
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            chunks.append(current)
            overlap = self._extract_overlap_prefix(current)
            if overlap and len(f"{overlap} {segment}") <= self.chunk_size:
                current = f"{overlap} {segment}"
            else:
                current = segment

        if current:
            chunks.append(current)

        return chunks

    def chunk_page(self, page: PageDocument) -> list[Chunk]:
        """Split a single PageDocument into metadata-enriched Chunk instances."""
        pieces = self.split_text(page.text)
        return [
            Chunk(
                chunk_id=generate_chunk_id(page.doc_name, page.page_number, idx),
                doc_name=page.doc_name,
                page_number=page.page_number,
                chunk_index=idx,
                text=piece,
            )
            for idx, piece in enumerate(pieces)
        ]

    def chunk_documents(self, pages: Iterable[PageDocument]) -> list[Chunk]:
        """Split an iterable of PageDocuments into a flat list of Chunks."""
        all_chunks: list[Chunk] = []
        for page in pages:
            all_chunks.extend(self.chunk_page(page))
        return all_chunks
