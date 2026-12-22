"""Unit tests for the interactive CLI chat mode."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pymupdf
from rich.console import Console

from src.api.main import AppServices
from src.cli import discover_available_pdfs, run_chat_session
from src.config import Settings
from src.generation.rag_chain import RAGChain
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid_search import BM25Index, HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from tests.test_api import FakeQdrantClient


def _write_sample_pdf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=11)
    doc.save(path)
    doc.close()


def _make_cli_services(
    tmp_path: Path,
    gemini_payload: dict | None = None,
    gemini_api_key: str = "test-key",
) -> tuple[AppServices, MagicMock]:
    settings = Settings(
        gemini_api_key=gemini_api_key,
        data_dir=tmp_path / "pdfs",
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "storage" / "qdrant",
        bm25_index_path=tmp_path / "storage" / "bm25_index.json",
        chunk_size=400,
        chunk_overlap=80,
    )
    fake_qdrant = FakeQdrantClient()
    bm25_index = BM25Index()

    mock_embedder = MagicMock()
    mock_embedder.embed_passages.side_effect = lambda texts: [[0.5, 0.5] for _ in texts]
    mock_embedder.embed_query.return_value = [0.5, 0.5]

    mock_cross_encoder = MagicMock()
    mock_cross_encoder.predict.side_effect = lambda pairs: [3.0 for _ in pairs]

    mock_genai = MagicMock()
    if gemini_payload is not None:
        mock_genai.models.generate_content.return_value = SimpleNamespace(
            text=json.dumps(gemini_payload, ensure_ascii=False),
            parsed=None,
        )

    pipeline = IngestionPipeline(
        settings=settings,
        qdrant_client=fake_qdrant,
        embedder=mock_embedder,
        bm25_index=bm25_index,
    )
    retriever = HybridRetriever(
        settings=settings,
        qdrant_client=fake_qdrant,
        embedder=mock_embedder,
        bm25_index=bm25_index,
    )
    reranker = CrossEncoderReranker(settings=settings, model=mock_cross_encoder)
    rag_chain = RAGChain(
        retriever=retriever,
        reranker=reranker,
        settings=settings,
        genai_client=mock_genai,
    )

    services = AppServices(
        settings=settings,
        qdrant_client=fake_qdrant,
        bm25_index=bm25_index,
        ingestion_pipeline=pipeline,
        rag_chain=rag_chain,
    )
    return services, mock_genai


def test_discover_available_pdfs_merges_disk_and_indexed(tmp_path: Path) -> None:
    pdf_dir = tmp_path / "pdfs"
    _write_sample_pdf(pdf_dir / "alpha.pdf", "Alpha text")
    _write_sample_pdf(pdf_dir / "beta.pdf", "Beta text")

    discovered = discover_available_pdfs(pdf_dir, indexed_docs=["beta.pdf", "legacy.pdf"])

    assert [(name, path is not None, is_idx) for name, path, is_idx in discovered] == [
        ("alpha.pdf", True, False),
        ("beta.pdf", True, True),
        ("legacy.pdf", False, True),
    ]


def test_cli_select_unindexed_pdf_auto_ingests_and_answers_questions(tmp_path: Path) -> None:
    gemini_answer = {
        "answer": "The contract term is 24 months.",
        "found_in_context": True,
        "confidence": "high",
        "citations": [
            {
                "document": "contract_2026.pdf",
                "page": 1,
                "quote": "Clause 1. Contract term is 24 months.",
            }
        ],
    }
    services, mock_genai = _make_cli_services(tmp_path, gemini_payload=gemini_answer)
    _write_sample_pdf(
        services.settings.data_dir / "contract_2026.pdf",
        "Clause 1. Contract term is 24 months.",
    )

    # Sequence: select document #1 -> ask a question -> /docs -> /exit
    inputs = iter(["1", "What is the contract term?", "/docs", "/exit"])
    console = Console(record=True, width=120)

    exit_code = run_chat_session(
        services=services,
        console=console,
        input_fn=lambda _prompt: next(inputs),
    )

    output = console.export_text()
    assert exit_code == 0
    assert "Indexed contract_2026.pdf" in output
    assert "The contract term is 24 months." in output
    assert "contract_2026.pdf" in output
    assert "page 1" in output
    mock_genai.models.generate_content.assert_called_once()


def test_cli_supports_switching_documents_mid_session(tmp_path: Path) -> None:
    gemini_answer = {
        "answer": "Not found in context.",
        "found_in_context": False,
        "confidence": "low",
        "citations": [],
    }
    services, _ = _make_cli_services(tmp_path, gemini_payload=gemini_answer)
    _write_sample_pdf(services.settings.data_dir / "doc_a.pdf", "Document A clauses.")
    _write_sample_pdf(services.settings.data_dir / "doc_b.pdf", "Document B clauses.")

    # Select doc_a (#1), then /switch to doc_b (#2), ask question, then /exit
    inputs = iter(["1", "/switch", "2", "Any penalty mentioned?", "/exit"])
    console = Console(record=True, width=120)

    exit_code = run_chat_session(
        services=services,
        console=console,
        input_fn=lambda _prompt: next(inputs),
    )

    output = console.export_text()
    assert exit_code == 0
    assert "Scope: doc_a.pdf" in output
    assert "Scope: doc_b.pdf" in output
    assert "Explicit Refusal" in output
