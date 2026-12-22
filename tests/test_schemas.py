"""Unit tests for Pydantic response schemas and RAGChain zero-hallucination guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors
from pydantic import ValidationError

from src.config import Settings
from src.generation.rag_chain import QueryCache, RAGChain
from src.generation.schemas import (
    Citation,
    ConfidenceLevel,
    QueryRequest,
    RAGResponse,
)
from src.retrieval.hybrid_search import RetrievedChunk


def test_rag_response_valid_grounded_answer() -> None:
    response = RAGResponse(
        answer="The late delivery penalty is 0.5% per day.",
        found_in_context=True,
        confidence=ConfidenceLevel.HIGH,
        citations=[
            Citation(
                document="it_contract.pdf",
                page=12,
                quote="Section 14. Late delivery penalties shall accrue at 0.5% per day of delay.",
            )
        ],
    )
    assert response.found_in_context is True
    assert response.confidence == ConfidenceLevel.HIGH
    assert len(response.citations) == 1
    assert response.citations[0].page == 12


def test_rag_response_valid_explicit_refusal() -> None:
    response = RAGResponse(
        answer="The requested information was not found in the provided documents.",
        found_in_context=False,
        confidence=ConfidenceLevel.LOW,
        citations=[],
    )
    assert response.found_in_context is False
    assert response.citations == []


def test_rag_response_enforces_citation_consistency() -> None:
    # found_in_context=True without citations must fail
    with pytest.raises(ValidationError, match="at least one citation"):
        RAGResponse(
            answer="The deadline is 30 days.",
            found_in_context=True,
            confidence=ConfidenceLevel.HIGH,
            citations=[],
        )

    # found_in_context=False with citations must fail
    with pytest.raises(ValidationError, match="must be empty"):
        RAGResponse(
            answer="Not found.",
            found_in_context=False,
            confidence=ConfidenceLevel.LOW,
            citations=[Citation(document="rfp.pdf", page=1, quote="Some excerpt")],
        )


def test_citation_and_query_request_validation() -> None:
    with pytest.raises(ValidationError):
        Citation(document="rfp.pdf", page=0, quote="Text")

    with pytest.raises(ValidationError):
        Citation(document="   ", page=1, quote="Text")

    with pytest.raises(ValidationError):
        Citation(document="rfp.pdf", page=1, quote="   ")

    with pytest.raises(ValidationError):
        QueryRequest(question="  hi  ")

    req = QueryRequest(question="  What is the appeal deadline?  ", doc_name="   ")
    assert req.question == "What is the appeal deadline?"
    assert req.doc_name is None


def test_rag_chain_short_circuits_without_calling_llm_when_no_chunks() -> None:
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = []
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = []
    mock_genai = MagicMock()

    chain = RAGChain(
        retriever=mock_retriever,
        reranker=mock_reranker,
        settings=Settings(gemini_api_key="test-key"),
        genai_client=mock_genai,
    )

    result = chain.answer("What is the performance bond amount?")

    assert result.found_in_context is False
    assert result.confidence == ConfidenceLevel.LOW
    assert result.citations == []
    assert result.latency.generation_ms == 0.0
    mock_genai.models.generate_content.assert_not_called()


def test_rag_chain_downgrades_to_refusal_if_llm_hallucinates_citation_source() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_name="real_rfp.pdf",
        page_number=3,
        text="The administrative appeal deadline is 3 business days.",
        rrf_score=0.03,
        rerank_score=3.5,
    )

    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [chunk]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [chunk]

    # LLM fabricates a non-existent document/page in citations
    hallucinated_json = json.dumps(
        {
            "answer": "The deadline is 10 days.",
            "found_in_context": True,
            "confidence": "high",
            "citations": [
                {
                    "document": "fabricated_doc.pdf",
                    "page": 99,
                    "quote": "Fabricated 10-day deadline.",
                }
            ],
        }
    )
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text=hallucinated_json,
        parsed=None,
    )

    chain = RAGChain(
        retriever=mock_retriever,
        reranker=mock_reranker,
        settings=Settings(gemini_api_key="test-key"),
        genai_client=mock_genai,
    )

    result = chain.answer("What is the appeal deadline?")

    assert result.found_in_context is False
    assert result.confidence == ConfidenceLevel.LOW
    assert result.citations == []


def test_rag_chain_falls_back_to_secondary_model_on_503() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_name="rfp.pdf",
        page_number=2,
        text="Total vacancies: 50 positions.",
        rrf_score=0.03,
        rerank_score=4.0,
    )

    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [chunk]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [chunk]

    valid_json = json.dumps(
        {
            "answer": "There are 50 positions.",
            "found_in_context": True,
            "confidence": "high",
            "citations": [
                {
                    "document": "rfp.pdf",
                    "page": 2,
                    "quote": "Total vacancies: 50 positions.",
                }
            ],
        }
    )

    server_503 = genai_errors.ServerError(
        503,
        {"error": {"code": 503, "message": "High demand", "status": "UNAVAILABLE"}},
        None,
    )
    mock_genai = MagicMock()
    mock_genai.models.generate_content.side_effect = [
        server_503,
        SimpleNamespace(text=valid_json, parsed=None),
    ]

    settings = Settings(
        gemini_api_key="test-key",
        gemini_model="gemini-3.8-flash",
        gemini_fallback_model="gemini-3.5-flash-lite",
    )
    chain = RAGChain(
        retriever=mock_retriever,
        reranker=mock_reranker,
        settings=settings,
        genai_client=mock_genai,
    )

    result = chain.answer("How many vacancies?")

    assert result.found_in_context is True
    assert result.citations[0].page == 2
    assert mock_genai.models.generate_content.call_count == 2
    called_models = [
        call.kwargs["model"] for call in mock_genai.models.generate_content.call_args_list
    ]
    assert called_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]


def test_rag_chain_query_cache_hits_and_invalidates_on_doc_update(tmp_path: Path) -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_name="rfp.pdf",
        page_number=3,
        text="30 positions for Auditor and 116 for Analyst.",
        rrf_score=0.03,
        rerank_score=-1.5,
    )
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [chunk]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [chunk]

    valid_json = json.dumps(
        {
            "answer": "30 Auditor and 116 Analyst positions.",
            "found_in_context": True,
            "confidence": "high",
            "citations": [
                {
                    "document": "rfp.pdf",
                    "page": 3,
                    "quote": "30 positions for Auditor and 116 for Analyst.",
                }
            ],
        }
    )
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text=valid_json,
        parsed=None,
    )

    cache_path = tmp_path / "query_cache.json"
    cache = QueryCache(path=cache_path, max_entries=10)
    settings = Settings(
        gemini_api_key="test-key",
        llm_max_output_tokens=512,
        query_cache_enabled=True,
        query_cache_path=cache_path,
    )
    chain = RAGChain(
        retriever=mock_retriever,
        reranker=mock_reranker,
        settings=settings,
        genai_client=mock_genai,
        query_cache=cache,
    )

    first = chain.answer("Quais as vagas?", doc_name="rfp.pdf")
    assert first.cache_hit is False
    assert mock_genai.models.generate_content.call_count == 1

    # Verify max_output_tokens and disabled AFC were passed to Gemini
    sent_config = mock_genai.models.generate_content.call_args.kwargs["config"]
    assert sent_config.max_output_tokens == 512
    assert sent_config.automatic_function_calling.disable is True

    # Normalized repeat query hits cache without calling retriever, reranker, or Gemini
    second = chain.answer("  quais as vagas  ", doc_name="rfp.pdf")
    assert second.cache_hit is True
    assert second.answer == first.answer
    assert second.latency.generation_ms == 0.0
    assert mock_genai.models.generate_content.call_count == 1
    assert mock_retriever.search.call_count == 1

    # Re-loading cache from disk preserves entry; invalidating doc clears it
    reloaded_cache = QueryCache(path=cache_path, max_entries=10)
    assert len(reloaded_cache) == 1
    removed = reloaded_cache.invalidate_documents(["rfp.pdf"])
    assert removed == 1
    assert len(reloaded_cache) == 0


def test_rag_chain_corrects_transposed_page_when_quote_is_verbatim() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        doc_name="rfb_concurso.pdf",
        page_number=1,
        text=(
            "Concurso publico para provimento de 146 vagas, "
            "sendo 30 de Auditor e 116 de Analista."
        ),
        rrf_score=0.03,
        rerank_score=-1.2,
    )
    mock_retriever = MagicMock()
    mock_retriever.search.return_value = [chunk]
    mock_reranker = MagicMock()
    mock_reranker.rerank.return_value = [chunk]

    # LLM reports wrong page number (3) but copies an exact verbatim quote from page 1
    wrong_page_json = json.dumps(
        {
            "answer": "São 146 vagas (30 Auditor e 116 Analista).",
            "found_in_context": True,
            "confidence": "high",
            "citations": [
                {
                    "document": "rfb_concurso.pdf",
                    "page": 3,
                    "quote": "provimento de 146 vagas, sendo 30 de Auditor e 116 de Analista.",
                }
            ],
        }
    )
    mock_genai = MagicMock()
    mock_genai.models.generate_content.return_value = SimpleNamespace(
        text=wrong_page_json,
        parsed=None,
    )

    chain = RAGChain(
        retriever=mock_retriever,
        reranker=mock_reranker,
        settings=Settings(gemini_api_key="test-key", query_cache_enabled=False),
        genai_client=mock_genai,
    )

    result = chain.answer("Quais as vagas?")

    assert result.found_in_context is True
    assert len(result.citations) == 1
    assert result.citations[0].document == "rfb_concurso.pdf"
    assert result.citations[0].page == 1
