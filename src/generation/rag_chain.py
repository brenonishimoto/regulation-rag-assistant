"""Strict zero-hallucination RAG generation chain powered by Google Gemini."""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from src.config import Settings, get_settings
from src.generation.schemas import (
    Citation,
    ConfidenceLevel,
    LatencyMetrics,
    QueryResponse,
    RAGResponse,
)
from src.retrieval.hybrid_search import HybridRetriever, RetrievedChunk
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504, 529}


class LLMServiceError(RuntimeError):
    """Raised when the upstream Gemini API fails after retries and fallback."""

DEFAULT_REFUSAL_MESSAGE = (
    "The requested information was not found in the provided documents. "
    "I cannot answer reliably without explicit evidence in the retrieved context."
)

SYSTEM_INSTRUCTION = """\
You are a Legal & Regulatory Document Analyst (RFPs, regulations, contracts).

STRICT RULES (ZERO HALLUCINATION):
1. Use EXCLUSIVELY the excerpts inside <context>. External knowledge or guessing is FORBIDDEN.
2. If <context> does not explicitly answer the question: set "found_in_context": false, \
"confidence": "low", "citations": [], and clearly state in "answer" that the information \
was not found in the provided documents.
3. If <context> answers the question: set "found_in_context": true, "confidence": "high" or \
"medium", include exact numbers, quantities, dates, deadlines, and monetary values stated in \
the text, and add citations with:
   - "document": exact DOCUMENT header value;
   - "page": exact integer PAGE_NUMBER header value;
   - "quote": shortest verbatim excerpt from <context> that proves the answer (do not paraphrase).
4. Reply concisely in the same language as the user's question.
"""

_CACHE_NORM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_question_for_cache(question: str) -> str:
    folded = unicodedata.normalize("NFKD", question)
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch)).lower()
    return _CACHE_NORM_RE.sub(" ", ascii_only).strip()


class QueryCache:
    """Lightweight JSON-persisted LRU cache for repeated RAG queries with doc invalidation."""

    def __init__(self, path: Path | None = None, max_entries: int = 500) -> None:
        self.path = path
        self.max_entries = max(1, max_entries)
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        if self.path and self.path.exists():
            self._load()

    @staticmethod
    def make_key(question: str, doc_name: str | None, top_n: int | None) -> str:
        scope = doc_name or "__ALL__"
        norm_q = _normalize_question_for_cache(question)
        return f"{scope}::{top_n if top_n is not None else 'default'}::{norm_q}"

    def _load(self) -> None:
        if not self.path or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = OrderedDict(raw)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable query cache at %s: %s", self.path, exc)
            self._entries = OrderedDict()

    def _save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get(
        self,
        question: str,
        doc_name: str | None,
        top_n: int | None,
    ) -> tuple[RAGResponse, int] | None:
        key = self.make_key(question, doc_name, top_n)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        try:
            rag_response = RAGResponse.model_validate(entry["response"])
            chunks_count = int(entry.get("retrieved_chunks_count", 0))
            return rag_response, chunks_count
        except (KeyError, ValidationError):
            self._entries.pop(key, None)
            return None

    def set(
        self,
        question: str,
        doc_name: str | None,
        top_n: int | None,
        response: RAGResponse,
        retrieved_chunks_count: int,
    ) -> None:
        key = self.make_key(question, doc_name, top_n)
        self._entries[key] = {
            "doc_name": doc_name,
            "response": response.model_dump(mode="json"),
            "retrieved_chunks_count": retrieved_chunks_count,
        }
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        self._save()

    def invalidate_documents(self, doc_names: list[str]) -> int:
        """Remove cached answers scoped to any updated document or the global ALL scope."""
        if not self._entries:
            return 0
        affected = set(doc_names) | {None}
        keys_to_remove = [
            key
            for key, entry in self._entries.items()
            if entry.get("doc_name") in affected
        ]
        for key in keys_to_remove:
            self._entries.pop(key, None)
        if keys_to_remove:
            self._save()
        return len(keys_to_remove)

    def clear(self) -> None:
        self._entries.clear()
        self._save()

    def __len__(self) -> int:
        return len(self._entries)


def build_refusal_response(message: str = DEFAULT_REFUSAL_MESSAGE) -> RAGResponse:
    """Create a canonical explicit refusal response."""
    return RAGResponse(
        answer=message,
        found_in_context=False,
        confidence=ConfidenceLevel.LOW,
        citations=[],
    )


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with unambiguous provenance headers (no competing index numbers)."""
    blocks: list[str] = []
    for chunk in chunks:
        header = f"[EXCERPT | DOCUMENT: {chunk.doc_name} | PAGE_NUMBER: {chunk.page_number}]"
        blocks.append(f"{header}\n{chunk.text}")
    return "<context>\n" + "\n\n---\n\n".join(blocks) + "\n</context>"


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build the grounded user prompt combining context blocks and the user question."""
    context_block = format_context(chunks)
    return (
        f"{context_block}\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Analyze the <context> above and answer <question> strictly following the JSON schema."
    )


class RAGChain:
    """Orchestrates hybrid retrieval, Cross-Encoder reranking, and Gemini structured generation."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        settings: Settings | None = None,
        genai_client: Any | None = None,
        query_cache: QueryCache | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.settings = settings or get_settings()
        self._genai_client = genai_client
        self.query_cache = query_cache

    @property
    def genai_client(self) -> Any:
        if self._genai_client is None:
            api_key = self.settings.gemini_api_key.strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
                )
            self._genai_client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=25_000,
                    retry_options=types.HttpRetryOptions(
                        attempts=2,
                        initial_delay=0.5,
                        max_delay=2.0,
                    ),
                ),
            )
        return self._genai_client

    def _parse_and_verify_response(
        self,
        raw_response: Any,
        chunks: list[RetrievedChunk],
    ) -> RAGResponse:
        """Validate LLM JSON against RAGResponse and verify citations exist in retrieved context."""
        payload_dict: dict[str, Any] | None = None

        parsed = getattr(raw_response, "parsed", None)
        if isinstance(parsed, RAGResponse):
            payload_dict = parsed.model_dump()
        elif isinstance(parsed, dict):
            payload_dict = parsed
        else:
            raw_text = getattr(raw_response, "text", None)
            if not raw_text:
                logger.warning("Gemini returned an empty response; returning explicit refusal.")
                return build_refusal_response()
            try:
                payload_dict = json.loads(raw_text)
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON from Gemini response; returning refusal.")
                return build_refusal_response()

        if not isinstance(payload_dict, dict):
            return build_refusal_response()

        found = bool(payload_dict.get("found_in_context", False))
        if not found:
            answer_text = str(payload_dict.get("answer") or "").strip() or DEFAULT_REFUSAL_MESSAGE
            return build_refusal_response(answer_text)

        # Verify each cited (document, page) pair against retrieved chunks; if the model
        # transposed a page number but copied a real verbatim quote, recover the true page.
        valid_sources = {(chunk.doc_name, chunk.page_number) for chunk in chunks}
        normalized_chunks = [
            (chunk.doc_name, chunk.page_number, " ".join(chunk.text.split()).lower())
            for chunk in chunks
        ]
        raw_citations = payload_dict.get("citations") or []
        verified_citations: list[dict[str, Any]] = []

        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            doc = str(item.get("document") or "").strip()
            quote = str(item.get("quote") or "").strip()
            try:
                page = int(item.get("page"))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                page = -1

            if (doc, page) in valid_sources and quote:
                verified_citations.append({"document": doc, "page": page, "quote": quote})
                continue

            # Fallback: verify whether the verbatim quote actually exists in a retrieved chunk
            norm_quote = " ".join(quote.split()).lower()
            matched_chunk = next(
                (
                    (c_doc, c_page)
                    for c_doc, c_page, c_text in normalized_chunks
                    if len(norm_quote) >= 15
                    and norm_quote in c_text
                    and (not doc or doc == c_doc)
                ),
                None,
            )
            if matched_chunk is not None:
                true_doc, true_page = matched_chunk
                logger.warning(
                    "Corrected citation page using verbatim quote match | "
                    "doc=%s reported_page=%s true_page=%s",
                    true_doc,
                    page,
                    true_page,
                )
                verified_citations.append(
                    {"document": true_doc, "page": true_page, "quote": quote}
                )
            else:
                logger.warning(
                    "Dropped unverified citation not present in retrieved context | doc=%s page=%s",
                    doc,
                    page,
                )

        if not verified_citations:
            logger.warning(
                "LLM claimed found_in_context=True without verifiable citations; "
                "downgrading to explicit refusal."
            )
            return build_refusal_response()

        try:
            return RAGResponse(
                answer=str(payload_dict.get("answer") or ""),
                found_in_context=True,
                confidence=payload_dict.get("confidence", ConfidenceLevel.MEDIUM),
                citations=[Citation(**cit) for cit in verified_citations],
            )
        except ValidationError as exc:
            logger.warning("Pydantic validation failed after LLM generation: %s", exc)
            return build_refusal_response()

    def _call_gemini_with_fallback(
        self,
        prompt: str,
        config: types.GenerateContentConfig,
    ) -> tuple[Any, str]:
        """Call Gemini with automatic fallback to `gemini_fallback_model` on 503/429 spikes."""
        models_to_try = [self.settings.gemini_model]
        fallback = self.settings.gemini_fallback_model.strip()
        if fallback and fallback not in models_to_try:
            models_to_try.append(fallback)

        last_error: genai_errors.APIError | None = None
        for idx, model_name in enumerate(models_to_try):
            try:
                response = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                return response, model_name
            except genai_errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                has_fallback = idx < len(models_to_try) - 1
                if status_code in _TRANSIENT_HTTP_CODES and has_fallback:
                    logger.warning(
                        "Gemini model %s returned %s; retrying with fallback model %s",
                        model_name,
                        status_code,
                        models_to_try[idx + 1],
                    )
                    continue
                raise LLMServiceError(
                    f"Gemini API error ({status_code}) on model '{model_name}': {exc.message}"
                ) from exc

        raise LLMServiceError(f"Gemini API unavailable: {last_error}")

    def generate_from_chunks(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[RAGResponse, float]:
        """Generate a grounded RAGResponse from pre-selected chunks and return generation_ms."""
        if not chunks:
            logger.info(
                "Generation skipped (no relevant chunks after reranking) | "
                "found_in_context=False generation_ms=0.00"
            )
            return build_refusal_response(), 0.0

        prompt = build_user_prompt(question=question, chunks=chunks)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=self.settings.llm_temperature,
            max_output_tokens=self.settings.llm_max_output_tokens,
            response_mime_type="application/json",
            response_schema=RAGResponse,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        gen_start = time.perf_counter()
        raw_response, used_model = self._call_gemini_with_fallback(prompt=prompt, config=config)
        generation_ms = (time.perf_counter() - gen_start) * 1000

        validated = self._parse_and_verify_response(raw_response, chunks)
        logger.info(
            "Generation completed | model=%s found_in_context=%s confidence=%s "
            "citations=%d generation_ms=%.2f",
            used_model,
            validated.found_in_context,
            validated.confidence.value,
            len(validated.citations),
            generation_ms,
        )
        return validated, generation_ms

    def answer(
        self,
        question: str,
        doc_name: str | None = None,
        top_n: int | None = None,
    ) -> QueryResponse:
        """Run the full RAG pipeline (cache -> retrieve -> rerank -> generate) with telemetry."""
        total_start = time.perf_counter()

        if self.query_cache is not None and self.settings.query_cache_enabled:
            cached = self.query_cache.get(question=question, doc_name=doc_name, top_n=top_n)
            if cached is not None:
                cached_rag, cached_chunks = cached
                total_ms = (time.perf_counter() - total_start) * 1000
                logger.info(
                    "RAG query cache hit | doc_filter=%s found_in_context=%s total_ms=%.2f",
                    doc_name or "ALL",
                    cached_rag.found_in_context,
                    total_ms,
                )
                return QueryResponse(
                    answer=cached_rag.answer,
                    found_in_context=cached_rag.found_in_context,
                    confidence=cached_rag.confidence,
                    citations=cached_rag.citations,
                    retrieved_chunks_count=cached_chunks,
                    cache_hit=True,
                    latency=LatencyMetrics(
                        retrieval_ms=0.0,
                        rerank_ms=0.0,
                        generation_ms=0.0,
                        total_ms=round(total_ms, 2),
                    ),
                )

        retrieval_start = time.perf_counter()
        candidates = self.retriever.search(query=question, doc_name=doc_name)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        rerank_start = time.perf_counter()
        top_chunks = self.reranker.rerank(
            query=question,
            candidates=candidates,
            top_n=top_n,
        )
        rerank_ms = (time.perf_counter() - rerank_start) * 1000

        rag_response, generation_ms = self.generate_from_chunks(
            question=question,
            chunks=top_chunks,
        )

        if (
            self.query_cache is not None
            and self.settings.query_cache_enabled
            and rag_response.found_in_context
        ):
            self.query_cache.set(
                question=question,
                doc_name=doc_name,
                top_n=top_n,
                response=rag_response,
                retrieved_chunks_count=len(top_chunks),
            )

        total_ms = (time.perf_counter() - total_start) * 1000

        logger.info(
            "RAG query finished | doc_filter=%s retrieved=%d reranked=%d "
            "found_in_context=%s cache_hit=False retrieval_ms=%.2f rerank_ms=%.2f "
            "generation_ms=%.2f total_ms=%.2f",
            doc_name or "ALL",
            len(candidates),
            len(top_chunks),
            rag_response.found_in_context,
            retrieval_ms,
            rerank_ms,
            generation_ms,
            total_ms,
        )

        return QueryResponse(
            answer=rag_response.answer,
            found_in_context=rag_response.found_in_context,
            confidence=rag_response.confidence,
            citations=rag_response.citations,
            retrieved_chunks_count=len(top_chunks),
            cache_hit=False,
            latency=LatencyMetrics(
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )
