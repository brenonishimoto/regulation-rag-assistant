"""FastAPI application exposing /health, /ingest, and /query endpoints."""

from __future__ import annotations

import logging
import shutil
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from qdrant_client import QdrantClient

from src.config import Settings, configure_logging, get_settings
from src.generation.rag_chain import QueryCache, RAGChain
from src.generation.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.ingestion.pipeline import IngestionPipeline, IngestionReport
from src.retrieval.hybrid_search import BM25Index, EmbeddingModel, HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


@dataclass
class AppServices:
    """Shared runtime services container ensuring a single local Qdrant lock."""

    settings: Settings
    qdrant_client: Any
    bm25_index: BM25Index
    ingestion_pipeline: IngestionPipeline
    rag_chain: RAGChain
    owns_qdrant_client: bool = False

    def close(self) -> None:
        if self.owns_qdrant_client and hasattr(self.qdrant_client, "close"):
            self.qdrant_client.close()


def build_default_services(settings: Settings | None = None) -> AppServices:
    """Construct production services sharing a single QdrantClient, embedder, and BM25 index."""
    resolved = settings or get_settings()
    resolved.data_dir.mkdir(parents=True, exist_ok=True)
    resolved.qdrant_path.mkdir(parents=True, exist_ok=True)

    qdrant_client = QdrantClient(path=str(resolved.qdrant_path))
    embedder = EmbeddingModel(resolved.embedding_model)
    bm25_index = BM25Index.load(resolved.bm25_index_path)
    query_cache = (
        QueryCache(
            path=resolved.query_cache_path,
            max_entries=resolved.query_cache_max_entries,
        )
        if resolved.query_cache_enabled
        else None
    )

    ingestion_pipeline = IngestionPipeline(
        settings=resolved,
        qdrant_client=qdrant_client,
        embedder=embedder,
        bm25_index=bm25_index,
        query_cache=query_cache,
    )
    retriever = HybridRetriever(
        settings=resolved,
        qdrant_client=qdrant_client,
        embedder=embedder,
        bm25_index=bm25_index,
    )
    reranker = CrossEncoderReranker(settings=resolved)
    rag_chain = RAGChain(
        retriever=retriever,
        reranker=reranker,
        settings=resolved,
        query_cache=query_cache,
    )

    return AppServices(
        settings=resolved,
        qdrant_client=qdrant_client,
        bm25_index=bm25_index,
        ingestion_pipeline=ingestion_pipeline,
        rag_chain=rag_chain,
        owns_qdrant_client=True,
    )


def get_services(request: Request) -> AppServices:
    """FastAPI dependency returning initialized application services."""
    return request.app.state.services


def _merge_reports(reports: list[IngestionReport]) -> IngestionReport:
    docs = sorted({doc for report in reports for doc in report.documents_processed})
    return IngestionReport(
        documents_processed=docs,
        total_pages=sum(r.total_pages for r in reports),
        total_chunks=sum(r.total_chunks for r in reports),
        extraction_ms=round(sum(r.extraction_ms for r in reports), 2),
        chunking_ms=round(sum(r.chunking_ms for r in reports), 2),
        embedding_ms=round(sum(r.embedding_ms for r in reports), 2),
        indexing_ms=round(sum(r.indexing_ms for r in reports), 2),
        total_ms=round(sum(r.total_ms for r in reports), 2),
    )


def create_app(
    settings: Settings | None = None,
    services: AppServices | None = None,
) -> FastAPI:
    """Application factory supporting clean dependency injection for production and tests."""
    resolved_settings = settings or (services.settings if services else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)
        if services is not None:
            app.state.services = services
            yield
            return

        logger.info("Initializing Regulation RAG Assistant services...")
        runtime_services = build_default_services(resolved_settings)
        app.state.services = runtime_services
        try:
            yield
        finally:
            logger.info("Shutting down Regulation RAG Assistant services...")
            runtime_services.close()

    app = FastAPI(
        title="Regulation RAG Assistant",
        description=(
            "Zero-hallucination RFP, regulation, and contract analysis assistant powered by "
            "Hybrid RAG (Qdrant + BM25 + RRF), Cross-Encoder Reranking, and Structured Citations."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["System"])
    def health_check(svc: AppServices = Depends(get_services)) -> HealthResponse:
        collection_ready = bool(
            svc.qdrant_client.collection_exists(svc.settings.qdrant_collection)
        )
        api_key = svc.settings.gemini_api_key.strip()
        llm_configured = bool(api_key and api_key != "your_gemini_api_key_here")

        return HealthResponse(
            status="ok",
            qdrant_collection_ready=collection_ready,
            indexed_chunks=len(svc.bm25_index),
            indexed_documents=svc.bm25_index.documents,
            llm_configured=llm_configured,
        )

    @app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
    def ingest_documents(
        files: list[UploadFile] | None = File(default=None),
        svc: AppServices = Depends(get_services),
    ) -> IngestResponse:
        if files:
            svc.settings.data_dir.mkdir(parents=True, exist_ok=True)
            reports: list[IngestionReport] = []

            for upload in files:
                raw_name = upload.filename or ""
                safe_name = Path(raw_name).name
                if not safe_name or Path(safe_name).suffix.lower() != ".pdf":
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Only .pdf files are supported. Received: '{raw_name}'.",
                    )

                destination = svc.settings.data_dir / safe_name
                try:
                    with destination.open("wb") as buffer:
                        shutil.copyfileobj(upload.file, buffer)
                finally:
                    upload.file.close()

                reports.append(
                    svc.ingestion_pipeline.ingest_pdf(destination, doc_name=safe_name)
                )

            merged = _merge_reports(reports)
            return IngestResponse(
                status="ingested" if merged.total_chunks > 0 else "no_extractable_text",
                documents_processed=merged.documents_processed,
                total_pages=merged.total_pages,
                total_chunks=merged.total_chunks,
                extraction_ms=merged.extraction_ms,
                chunking_ms=merged.chunking_ms,
                embedding_ms=merged.embedding_ms,
                indexing_ms=merged.indexing_ms,
                total_ms=merged.total_ms,
            )

        try:
            report = svc.ingestion_pipeline.ingest_directory(svc.settings.data_dir)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc

        return IngestResponse(
            status="ingested" if report.total_chunks > 0 else "no_documents_found",
            documents_processed=report.documents_processed,
            total_pages=report.total_pages,
            total_chunks=report.total_chunks,
            extraction_ms=round(report.extraction_ms, 2),
            chunking_ms=round(report.chunking_ms, 2),
            embedding_ms=round(report.embedding_ms, 2),
            indexing_ms=round(report.indexing_ms, 2),
            total_ms=round(report.total_ms, 2),
        )

    @app.post("/query", response_model=QueryResponse, tags=["RAG"])
    def query_documents(
        payload: QueryRequest,
        svc: AppServices = Depends(get_services),
    ) -> QueryResponse:
        try:
            return svc.rag_chain.answer(
                question=payload.question,
                doc_name=payload.doc_name,
                top_n=payload.top_n,
            )
        except RuntimeError as exc:
            logger.error("Query failed due to configuration/runtime error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return app


app = create_app()
