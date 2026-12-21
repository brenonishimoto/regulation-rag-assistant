"""API integration tests for /health, /ingest, and /query with mocked Qdrant and Gemini."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pymupdf
from fastapi.testclient import TestClient

from src.api.main import AppServices, create_app
from src.config import Settings
from src.generation.rag_chain import RAGChain
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid_search import BM25Index, HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


def _create_sample_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create an in-memory multi-page PDF using PyMuPDF for realistic ingestion tests."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class FakeQdrantClient:
    """Lightweight in-memory Qdrant double supporting collection, upsert, delete, and query."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self.collections[collection_name] = {}

    def delete(self, collection_name: str, points_selector: Any) -> None:
        if collection_name not in self.collections:
            return
        doc_filter = points_selector.filter.must[0].match.value
        self.collections[collection_name] = {
            pid: point
            for pid, point in self.collections[collection_name].items()
            if point.payload.get("doc_name") != doc_filter
        }

    def upsert(self, collection_name: str, points: list[Any]) -> None:
        self.collections.setdefault(collection_name, {})
        for point in points:
            self.collections[collection_name][str(point.id)] = point

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        query_filter: Any = None,
        limit: int = 10,
        with_payload: bool = True,
    ) -> SimpleNamespace:
        points = list(self.collections.get(collection_name, {}).values())
        if query_filter is not None:
            doc_filter = query_filter.must[0].match.value
            points = [p for p in points if p.payload.get("doc_name") == doc_filter]

        scored = [
            SimpleNamespace(id=p.id, score=0.90, payload=p.payload)
            for p in points[:limit]
        ]
        return SimpleNamespace(points=scored)


def _build_test_client(
    tmp_path: Path,
    gemini_payload: dict[str, Any] | None = None,
    rerank_scores: list[float] | None = None,
    gemini_api_key: str = "test-gemini-key",
    genai_client_override: Any | None = None,
) -> tuple[TestClient, AppServices, MagicMock]:
    settings = Settings(
        gemini_api_key=gemini_api_key,
        data_dir=tmp_path / "pdfs",
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "storage" / "qdrant",
        bm25_index_path=tmp_path / "storage" / "bm25_index.json",
        chunk_size=400,
        chunk_overlap=80,
        rerank_score_threshold=-2.0,
    )

    fake_qdrant = FakeQdrantClient()
    bm25_index = BM25Index()

    mock_embedder = MagicMock()
    mock_embedder.embed_passages.side_effect = lambda texts: [[0.5, 0.5, 0.5] for _ in texts]
    mock_embedder.embed_query.return_value = [0.5, 0.5, 0.5]

    mock_cross_encoder = MagicMock()
    if rerank_scores is not None:
        mock_cross_encoder.predict.return_value = rerank_scores
    else:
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
        genai_client=genai_client_override if genai_client_override is not None else mock_genai,
    )

    services = AppServices(
        settings=settings,
        qdrant_client=fake_qdrant,
        bm25_index=bm25_index,
        ingestion_pipeline=pipeline,
        rag_chain=rag_chain,
    )
    app = create_app(settings=settings, services=services)
    return TestClient(app), services, mock_genai


def test_health_endpoint(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)

    with client:
        response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["qdrant_collection_ready"] is False
    assert body["indexed_chunks"] == 0
    assert body["indexed_documents"] == []
    assert body["llm_configured"] is True


def test_ingest_upload_and_grounded_query_flow(tmp_path: Path) -> None:
    pdf_bytes = _create_sample_pdf_bytes(
        [
            "RFP 01/2026 - General Provisions. Scope: managed cloud infrastructure services.",
            "Section 12. The deadline to file an administrative appeal is 3 business days.",
        ]
    )
    gemini_answer = {
        "answer": "The deadline to file an administrative appeal is 3 business days.",
        "found_in_context": True,
        "confidence": "high",
        "citations": [
            {
                "document": "rfp_2026.pdf",
                "page": 2,
                "quote": (
                    "Section 12. The deadline to file an administrative appeal is 3 business days."
                ),
            }
        ],
    }

    client, _, mock_genai = _build_test_client(tmp_path, gemini_payload=gemini_answer)

    with client:
        ingest_resp = client.post(
            "/ingest",
            files=[("files", ("rfp_2026.pdf", pdf_bytes, "application/pdf"))],
        )
        assert ingest_resp.status_code == 200
        ingest_data = ingest_resp.json()
        assert ingest_data["status"] == "ingested"
        assert ingest_data["documents_processed"] == ["rfp_2026.pdf"]
        assert ingest_data["total_pages"] == 2
        assert ingest_data["total_chunks"] >= 2

        health_resp = client.get("/health")
        assert health_resp.json()["qdrant_collection_ready"] is True
        assert health_resp.json()["indexed_documents"] == ["rfp_2026.pdf"]

        query_resp = client.post(
            "/query",
            json={
                "question": "What is the deadline to file an administrative appeal?",
                "doc_name": "rfp_2026.pdf",
            },
        )
        assert query_resp.status_code == 200
        query_data = query_resp.json()
        assert query_data["found_in_context"] is True
        assert query_data["confidence"] == "high"
        assert len(query_data["citations"]) == 1
        assert query_data["citations"][0]["document"] == "rfp_2026.pdf"
        assert query_data["citations"][0]["page"] == 2
        assert query_data["retrieved_chunks_count"] >= 1
        assert query_data["latency"]["total_ms"] >= 0.0
        mock_genai.models.generate_content.assert_called_once()


def test_ingest_rejects_non_pdf_file(tmp_path: Path) -> None:
    client, _, _ = _build_test_client(tmp_path)

    with client:
        response = client.post(
            "/ingest",
            files=[("files", ("notes.txt", b"plain text", "text/plain"))],
        )

    assert response.status_code == 400
    assert ".pdf" in response.json()["detail"]


def test_ingest_from_directory_without_upload(tmp_path: Path) -> None:
    client, services, _ = _build_test_client(tmp_path)
    services.settings.data_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = services.settings.data_dir / "regulation.pdf"
    pdf_path.write_bytes(_create_sample_pdf_bytes(["Clause 1. Initial term of 12 months."]))

    with client:
        response = client.post("/ingest")

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ingested"
    assert data["documents_processed"] == ["regulation.pdf"]
    assert data["total_chunks"] == 1


def test_query_returns_explicit_refusal_when_reranker_filters_all_chunks(tmp_path: Path) -> None:
    client, services, mock_genai = _build_test_client(
        tmp_path,
        rerank_scores=[-9.5],  # Below threshold (-2.0) -> pre-LLM refusal
    )
    services.settings.data_dir.mkdir(parents=True, exist_ok=True)
    (services.settings.data_dir / "rfp.pdf").write_bytes(
        _create_sample_pdf_bytes(["Environmental licensing requirements and audit rules."])
    )

    with client:
        client.post("/ingest")
        response = client.post(
            "/query",
            json={"question": "What is the CFO annual compensation?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert data["found_in_context"] is False
    assert data["confidence"] == "low"
    assert data["citations"] == []
    assert data["retrieved_chunks_count"] == 0
    mock_genai.models.generate_content.assert_not_called()


def test_query_returns_503_when_gemini_api_key_missing(tmp_path: Path) -> None:
    settings = Settings(
        gemini_api_key="",
        data_dir=tmp_path / "pdfs",
        storage_dir=tmp_path / "storage",
        qdrant_path=tmp_path / "storage" / "qdrant",
        bm25_index_path=tmp_path / "storage" / "bm25_index.json",
    )
    fake_qdrant = FakeQdrantClient()
    bm25_index = BM25Index()
    mock_embedder = MagicMock()
    mock_embedder.embed_passages.side_effect = lambda texts: [[0.5, 0.5] for _ in texts]
    mock_embedder.embed_query.return_value = [0.5, 0.5]
    mock_cross_encoder = MagicMock()
    mock_cross_encoder.predict.side_effect = lambda pairs: [2.0 for _ in pairs]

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
    rag_chain = RAGChain(retriever=retriever, reranker=reranker, settings=settings)

    services = AppServices(
        settings=settings,
        qdrant_client=fake_qdrant,
        bm25_index=bm25_index,
        ingestion_pipeline=pipeline,
        rag_chain=rag_chain,
    )
    app = create_app(settings=settings, services=services)
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "doc.pdf").write_bytes(
        _create_sample_pdf_bytes(["Contract term shall remain in effect for 24 months."])
    )

    with TestClient(app) as client:
        client.post("/ingest")
        resp = client.post("/query", json={"question": "What is the contract term?"})

    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]
