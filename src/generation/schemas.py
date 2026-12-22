"""Pydantic schemas for strict structured RAG outputs and FastAPI DTOs."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator


class ConfidenceLevel(StrEnum):
    """Discrete confidence level assigned by the generation stage."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Citation(BaseModel):
    """Mandatory verifiable source citation pointing to an exact PDF page and quote."""

    document: str = Field(
        ...,
        min_length=1,
        description="Exact source PDF filename (matching the DOC header).",
    )
    page: int = Field(
        ...,
        ge=1,
        description="1-indexed page number where the excerpt appears (matching the PAGE header).",
    )
    quote: str = Field(
        ...,
        min_length=1,
        description="Verbatim excerpt copied from the retrieved context supporting the answer.",
    )

    @field_validator("document", "quote")
    @classmethod
    def strip_and_require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned


class RAGResponse(BaseModel):
    """Strict structured output contract enforced on Gemini responses."""

    answer: str = Field(
        ...,
        min_length=1,
        description=(
            "Direct answer grounded exclusively in the retrieved excerpts, "
            "or an explicit refusal stating that the information was not found in the documents."
        ),
    )
    found_in_context: bool = Field(
        ...,
        description=(
            "True only if the provided context explicitly contains the answer; False otherwise."
        ),
    )
    confidence: ConfidenceLevel = Field(
        ...,
        description="Confidence level assigned to the answer: high, medium, or low.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description=(
            "Required list of verbatim citations when found_in_context=True; "
            "must be empty when found_in_context=False."
        ),
    )

    @field_validator("answer")
    @classmethod
    def validate_answer_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("answer must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def validate_grounding_consistency(self) -> RAGResponse:
        if not self.found_in_context and self.citations:
            raise ValueError("citations must be empty when found_in_context is False.")
        if self.found_in_context and not self.citations:
            raise ValueError(
                "citations must contain at least one citation when found_in_context is True."
            )
        return self


class LatencyMetrics(BaseModel):
    """Per-stage latency telemetry in milliseconds."""

    retrieval_ms: float = Field(..., ge=0.0)
    rerank_ms: float = Field(..., ge=0.0)
    generation_ms: float = Field(..., ge=0.0)
    total_ms: float = Field(..., ge=0.0)


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question about the indexed RFPs, regulations, or contracts.",
    )
    doc_name: str | None = Field(
        default=None,
        description="Optional exact PDF filename filter.",
    )
    top_n: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for the final number of reranked chunks sent to the LLM.",
    )

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 3:
            raise ValueError("question must have at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("doc_name")
    @classmethod
    def normalize_doc_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class QueryResponse(RAGResponse):
    """API response for POST /query extending RAGResponse with observability metadata."""

    retrieved_chunks_count: int = Field(default=0, ge=0)
    cache_hit: bool = Field(default=False)
    latency: LatencyMetrics


class IngestResponse(BaseModel):
    """API response for POST /ingest."""

    status: str
    documents_processed: list[str]
    total_pages: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    extraction_ms: float = Field(..., ge=0.0)
    chunking_ms: float = Field(..., ge=0.0)
    embedding_ms: float = Field(..., ge=0.0)
    indexing_ms: float = Field(..., ge=0.0)
    total_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """API response for GET /health."""

    status: str
    qdrant_collection_ready: bool
    indexed_chunks: int = Field(..., ge=0)
    indexed_documents: list[str]
    llm_configured: bool
