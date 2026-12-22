"""Unit tests for BM25 index, Reciprocal Rank Fusion (RRF), HybridRetriever, and Reranker."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.config import Settings
from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_search import (
    BM25Index,
    HybridRetriever,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from src.retrieval.reranker import CrossEncoderReranker


def _make_chunk(
    chunk_id: str,
    doc_name: str,
    page: int,
    text: str,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_name=doc_name,
        page_number=page,
        chunk_index=chunk_index,
        text=text,
    )


def test_tokenize_for_bm25_normalizes_multilingual_accents_and_numbers() -> None:
    tokens = tokenize_for_bm25(
        "Quais as regras da Regulation Art. 14.133/2021 — Cláusula 5ª: Caução de 5%?"
    )
    assert tokens == [
        "regras",
        "regulation",
        "art",
        "14",
        "133",
        "2021",
        "clausula",
        "5a",
        "caucao",
        "5",
    ]


def test_bm25_index_search_filtering_idempotency_and_persistence(tmp_path: Path) -> None:
    c1 = _make_chunk("c1", "rfp_a.pdf", 1, "Appeal submission deadline: within 3 business days.")
    c2 = _make_chunk("c2", "rfp_b.pdf", 2, "Appeal submission deadline in tender B: 5 days.")
    c3 = _make_chunk("c3", "rfp_a.pdf", 3, "Tax and labor compliance qualification rules.")

    index = BM25Index([c1, c2, c3])

    all_hits = index.search("appeal deadline", top_k=5)
    assert len(all_hits) == 2
    assert {chunk.chunk_id for chunk, _ in all_hits} == {"c1", "c2"}

    # Exact doc_name filtering
    filtered_hits = index.search("appeal", top_k=5, doc_name="rfp_b.pdf")
    assert len(filtered_hits) == 1
    assert filtered_hits[0][0].chunk_id == "c2"

    # Idempotent upsert replaces previous chunks for rfp_a.pdf
    c1_updated = _make_chunk(
        "c1-new", "rfp_a.pdf", 1, "Updated performance bond and contractual guarantee terms."
    )
    index.upsert_document_chunks("rfp_a.pdf", [c1_updated])
    assert len(index) == 2
    assert index.documents == ["rfp_a.pdf", "rfp_b.pdf"]

    # JSON save and load roundtrip
    index_file = tmp_path / "bm25_index.json"
    index.save(index_file)
    reloaded = BM25Index.load(index_file)

    assert len(reloaded) == 2
    hits_after_reload = reloaded.search("performance bond guarantee", top_k=5)
    assert len(hits_after_reload) == 1
    assert hits_after_reload[0][0].chunk_id == "c1-new"


def test_reciprocal_rank_fusion_combines_and_boosts_consensus_hits() -> None:
    c1 = _make_chunk("c1", "doc.pdf", 1, "chunk 1")
    c2 = _make_chunk("c2", "doc.pdf", 2, "chunk 2")
    c3 = _make_chunk("c3", "doc.pdf", 3, "chunk 3")

    # c2 appears at rank 2 in vector AND rank 1 in BM25 -> should beat single-source rank 1 hits
    vector_results = [(c1, 0.92), (c2, 0.85)]
    bm25_results = [(c2, 7.4), (c3, 4.1)]

    fused = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60)

    assert [item.chunk_id for item in fused] == ["c2", "c1", "c3"]
    assert pytest.approx(fused[0].rrf_score, rel=1e-6) == (1 / 62) + (1 / 61)
    assert fused[0].vector_rank == 2
    assert fused[0].bm25_rank == 1
    assert fused[1].bm25_rank is None
    assert fused[2].vector_rank is None

    # Verify top_k slicing
    top_2 = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60, top_k=2)
    assert len(top_2) == 2


def test_reciprocal_rank_fusion_rejects_non_positive_k() -> None:
    with pytest.raises(ValueError, match="rrf_k"):
        reciprocal_rank_fusion([], [], rrf_k=0)


def test_hybrid_retriever_combines_mocked_qdrant_and_bm25_with_doc_filter() -> None:
    c1 = _make_chunk("c1", "contract.pdf", 2, "Early termination penalty is 10%.")
    c2 = _make_chunk("c2", "other.pdf", 5, "Early termination penalty is 20%.")

    bm25_index = BM25Index([c1, c2])

    mock_qdrant = MagicMock()
    mock_qdrant.collection_exists.return_value = True
    mock_qdrant.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                id="c1",
                score=0.91,
                payload={
                    "chunk_id": "c1",
                    "doc_name": "contract.pdf",
                    "page_number": 2,
                    "chunk_index": 0,
                    "text": c1.text,
                },
            )
        ]
    )

    mock_embedder = MagicMock()
    mock_embedder.embed_query.return_value = [0.1, 0.2, 0.3]

    settings = Settings(vector_top_k=5, bm25_top_k=5, rrf_k=60, rerank_top_k=5)
    retriever = HybridRetriever(
        settings=settings,
        qdrant_client=mock_qdrant,
        embedder=mock_embedder,
        bm25_index=bm25_index,
    )

    results = retriever.search("early termination penalty", doc_name="contract.pdf")

    assert len(results) == 1
    assert results[0].chunk_id == "c1"
    assert results[0].doc_name == "contract.pdf"
    assert results[0].vector_rank == 1
    assert results[0].bm25_rank == 1

    # Confirm Qdrant query_points received a doc_name payload filter
    _, call_kwargs = mock_qdrant.query_points.call_args
    assert call_kwargs["query_filter"] is not None
    assert call_kwargs["query_filter"].must[0].key == "doc_name"
    assert call_kwargs["query_filter"].must[0].match.value == "contract.pdf"


def test_cross_encoder_reranker_orders_and_filters_by_threshold() -> None:
    candidates = [
        RetrievedChunk("c1", "doc.pdf", 1, "irrelevant background text", rrf_score=0.03),
        RetrievedChunk("c2", "doc.pdf", 2, "10% penalty defined in Section 8", rrf_score=0.02),
        RetrievedChunk(
            "c3", "doc.pdf", 3, "general sanctions and compliance clause", rrf_score=0.025
        ),
    ]

    mock_cross_encoder = MagicMock()
    mock_cross_encoder.predict.return_value = [-6.5, 4.2, 0.8]

    reranker = CrossEncoderReranker(score_threshold=-1.0, model=mock_cross_encoder)
    ranked = reranker.rerank("what is the penalty?", candidates, top_n=2)

    assert [c.chunk_id for c in ranked] == ["c2", "c3"]
    assert ranked[0].rerank_score == pytest.approx(4.2)
    assert ranked[1].rerank_score == pytest.approx(0.8)
    # Ensure original candidate list was not mutated in place
    assert candidates[0].rerank_score is None
