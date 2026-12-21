"""Strict zero-hallucination RAG generation chain powered by Google Gemini."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from google import genai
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

DEFAULT_REFUSAL_MESSAGE = (
    "A informação solicitada não foi encontrada nos documentos fornecidos. "
    "Não é possível responder com segurança sem evidência explícita no contexto."
)

SYSTEM_INSTRUCTION = """\
Você é um Engenheiro e Analista Jurídico-Regulatório especializado em editais, regulamentos e contratos.

REGRAS OBRIGATÓRIAS (ALUCINAÇÃO ZERO):
1. Responda EXCLUSIVAMENTE com base nos trechos fornecidos dentro da tag <context>.
2. É ESTRITAMENTE PROIBIDO usar conhecimento externo, fazer suposições, inferir valores implícitos ou completar lacunas.
3. Se a informação solicitada NÃO constar de forma explícita e suficiente no <context>:
   - Defina "found_in_context": false
   - Defina "confidence": "low"
   - Defina "citations": []
   - Escreva em "answer" uma recusa clara informando que a informação não foi encontrada nos documentos fornecidos.
4. Se a informação constar no <context>:
   - Defina "found_in_context": true
   - Defina "confidence" como "high" (evidência direta e inequívoca) ou "medium" (evidência parcial ou que exige atenção a condições descritas no texto)
   - Inclua em "citations" uma ou mais citações com:
     * "document": exatamente o valor do campo DOC do cabeçalho do trecho;
     * "page": exatamente o número inteiro do campo PAGE do cabeçalho do trecho;
     * "quote": trecho literal (verbatim) copiado do texto do contexto que sustenta a resposta, sem parafrasear.
5. Responda sempre em Português do Brasil (PT-BR), de forma clara, objetiva e auditável.
"""


def build_refusal_response(message: str = DEFAULT_REFUSAL_MESSAGE) -> RAGResponse:
    """Create a canonical explicit refusal response."""
    return RAGResponse(
        answer=message,
        found_in_context=False,
        confidence=ConfidenceLevel.LOW,
        citations=[],
    )


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit provenance headers for grounded citations."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        header = f"[FONTE {idx} | DOC: {chunk.doc_name} | PAGE: {chunk.page_number}]"
        blocks.append(f"{header}\n{chunk.text}")
    return "<context>\n" + "\n\n---\n\n".join(blocks) + "\n</context>"


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Build the grounded user prompt combining context blocks and the user question."""
    context_block = format_context(chunks)
    return (
        f"{context_block}\n\n"
        f"<question>\n{question}\n</question>\n\n"
        "Analise o <context> acima e responda à <question> seguindo rigorosamente o schema JSON."
    )


class RAGChain:
    """Orchestrates hybrid retrieval, Cross-Encoder reranking, and Gemini structured generation."""

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        settings: Settings | None = None,
        genai_client: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.settings = settings or get_settings()
        self._genai_client = genai_client

    @property
    def genai_client(self) -> Any:
        if self._genai_client is None:
            api_key = self.settings.gemini_api_key.strip()
            if not api_key or api_key == "your_gemini_api_key_here":
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
                )
            self._genai_client = genai.Client(api_key=api_key)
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

        # Verify each cited (document, page) pair actually came from the retrieved chunks.
        valid_sources = {(chunk.doc_name, chunk.page_number) for chunk in chunks}
        raw_citations = payload_dict.get("citations") or []
        verified_citations: list[dict[str, Any]] = []

        for item in raw_citations:
            if not isinstance(item, dict):
                continue
            doc = str(item.get("document") or "").strip()
            page = item.get("page")
            quote = str(item.get("quote") or "").strip()
            if (doc, page) in valid_sources and quote:
                verified_citations.append({"document": doc, "page": page, "quote": quote})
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
            response_mime_type="application/json",
            response_schema=RAGResponse,
        )

        gen_start = time.perf_counter()
        raw_response = self.genai_client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=config,
        )
        generation_ms = (time.perf_counter() - gen_start) * 1000

        validated = self._parse_and_verify_response(raw_response, chunks)
        logger.info(
            "Generation completed | model=%s found_in_context=%s confidence=%s "
            "citations=%d generation_ms=%.2f",
            self.settings.gemini_model,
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
        """Run the full RAG pipeline (retrieve -> rerank -> generate) with latency telemetry."""
        total_start = time.perf_counter()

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
        total_ms = (time.perf_counter() - total_start) * 1000

        logger.info(
            "RAG query finished | doc_filter=%s retrieved=%d reranked=%d "
            "found_in_context=%s retrieval_ms=%.2f rerank_ms=%.2f "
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
            latency=LatencyMetrics(
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=round(rerank_ms, 2),
                generation_ms=round(generation_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )
