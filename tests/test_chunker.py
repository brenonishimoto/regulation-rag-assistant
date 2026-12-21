"""Unit tests for TextChunker and deterministic chunk metadata preservation."""

from __future__ import annotations

import uuid

import pytest

from src.ingestion.chunker import TextChunker, generate_chunk_id
from src.ingestion.loader import PageDocument


def test_chunker_rejects_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="chunk_size"):
        TextChunker(chunk_size=0, chunk_overlap=0)

    with pytest.raises(ValueError, match="chunk_overlap"):
        TextChunker(chunk_size=100, chunk_overlap=-1)

    with pytest.raises(ValueError, match="smaller than chunk_size"):
        TextChunker(chunk_size=100, chunk_overlap=100)


def test_chunk_page_preserves_metadata_and_deterministic_id() -> None:
    page = PageDocument(
        doc_name="rfp_01_2026.pdf",
        page_number=4,
        text="Section 1. Proposals must be submitted no later than 6:00 PM on May 15, 2026.",
        source_path="data/pdfs/rfp_01_2026.pdf",
    )
    chunker = TextChunker(chunk_size=500, chunk_overlap=50)

    chunks = chunker.chunk_page(page)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.doc_name == "rfp_01_2026.pdf"
    assert chunk.page_number == 4
    assert chunk.chunk_index == 0
    assert chunk.text == page.text
    assert chunk.chunk_id == generate_chunk_id("rfp_01_2026.pdf", 4, 0)
    # Deterministic UUIDv5 compatible with Qdrant point IDs
    assert uuid.UUID(chunk.chunk_id).version == 5


def test_chunk_page_splits_long_text_with_overlap_and_size_bounds() -> None:
    sentences = [
        f"Clause {i}. The contractor shall provide a valid tax compliance certificate "
        f"within {i + 5} business days following execution of the agreement."
        for i in range(1, 12)
    ]
    page = PageDocument(
        doc_name="service_agreement.pdf",
        page_number=7,
        text="\n\n".join(sentences),
        source_path="data/pdfs/service_agreement.pdf",
    )
    chunker = TextChunker(chunk_size=300, chunk_overlap=80)

    chunks = chunker.chunk_page(page)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert len(chunk.text) <= 300
        assert chunk.doc_name == "service_agreement.pdf"
        assert chunk.page_number == 7
        assert chunk.chunk_index == idx

    # Verify consecutive chunks share overlapping words
    for prev_chunk, next_chunk in zip(chunks, chunks[1:], strict=False):
        tail_words = prev_chunk.text.split()[-4:]
        assert any(word in next_chunk.text for word in tail_words)


def test_chunk_documents_handles_multiple_pages_and_empty_text() -> None:
    pages = [
        PageDocument(doc_name="reg.pdf", page_number=1, text="   ", source_path="reg.pdf"),
        PageDocument(
            doc_name="reg.pdf",
            page_number=2,
            text="Section 2. Late delivery penalties accrue at 0.5% per business day.",
            source_path="reg.pdf",
        ),
        PageDocument(
            doc_name="reg.pdf",
            page_number=3,
            text="Section 3. This agreement is governed by the laws of the State of New York.",
            source_path="reg.pdf",
        ),
    ]
    chunker = TextChunker(chunk_size=200, chunk_overlap=40)

    chunks = chunker.chunk_documents(pages)

    assert len(chunks) == 2
    assert [c.page_number for c in chunks] == [2, 3]
    assert chunks[0].chunk_id != chunks[1].chunk_id


def test_chunker_handles_unbroken_token_longer_than_chunk_size() -> None:
    long_token = "A" * 250
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)

    pieces = chunker.split_text(long_token)

    assert len(pieces) == 3
    assert all(len(piece) <= 100 for piece in pieces)
    assert pieces[0] == "A" * 100
    assert pieces[1] == "A" * 100
    assert "A" * 50 in pieces[2]
