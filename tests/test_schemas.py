"""Unit tests for Pydantic response schemas and RAGChain zero-hallucination guardrails."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from src.config import Settings
from src.generation.rag_chain import RAGChain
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
