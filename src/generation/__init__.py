"""Structured output schemas and Gemini RAG generation chain."""

from src.generation.rag_chain import (
    DEFAULT_REFUSAL_MESSAGE,
    SYSTEM_INSTRUCTION,
    RAGChain,
    build_refusal_response,
    build_user_prompt,
    format_context,
)
from src.generation.schemas import (
    Citation,
    ConfidenceLevel,
    HealthResponse,
    IngestResponse,
    LatencyMetrics,
    QueryRequest,
    QueryResponse,
    RAGResponse,
)

__all__ = [
    "DEFAULT_REFUSAL_MESSAGE",
    "SYSTEM_INSTRUCTION",
    "Citation",
    "ConfidenceLevel",
    "HealthResponse",
    "IngestResponse",
    "LatencyMetrics",
    "QueryRequest",
    "QueryResponse",
    "RAGChain",
    "RAGResponse",
    "build_refusal_response",
    "build_user_prompt",
    "format_context",
]
