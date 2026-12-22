"""End-to-end document ingestion pipeline: PDF -> Chunks -> Qdrant + BM25."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.config import Settings, get_settings
from src.ingestion.chunker import Chunk, TextChunker
from src.ingestion.loader import PageDocument, load_pdf, load_pdfs_from_directory
from src.retrieval.hybrid_search import BM25Index, EmbeddingModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionReport:
    """Summary and latency metrics returned after running ingestion."""

    documents_processed: list[str]
    total_pages: int
    total_chunks: int
    extraction_ms: float
    chunking_ms: float
    embedding_ms: float
    indexing_ms: float
    total_ms: float


class IngestionPipeline:
    """Orchestrates PDF extraction, chunking, and dual indexing (Qdrant + BM25)."""

    def __init__(
        self,
        settings: Settings | None = None,
        qdrant_client: QdrantClient | None = None,
        embedder: EmbeddingModel | None = None,
        bm25_index: BM25Index | None = None,
        chunker: TextChunker | None = None,
        query_cache: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._qdrant_client = qdrant_client
        self._embedder = embedder
        self._bm25_index = bm25_index
        self.query_cache = query_cache
        self.chunker = chunker or TextChunker(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

    @property
    def qdrant_client(self) -> QdrantClient:
        if self._qdrant_client is None:
            self.settings.qdrant_path.mkdir(parents=True, exist_ok=True)
            self._qdrant_client = QdrantClient(path=str(self.settings.qdrant_path))
        return self._qdrant_client

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = EmbeddingModel(self.settings.embedding_model)
        return self._embedder

    @property
    def bm25_index(self) -> BM25Index:
        if self._bm25_index is None:
            self._bm25_index = BM25Index.load(self.settings.bm25_index_path)
        return self._bm25_index

    def _ensure_collection(self, vector_size: int) -> None:
        collection = self.settings.qdrant_collection
        if not self.qdrant_client.collection_exists(collection):
            logger.info(
                "Creating Qdrant collection | collection=%s vector_size=%d distance=COSINE",
                collection,
                vector_size,
            )
            self.qdrant_client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def _delete_doc_from_qdrant(self, doc_name: str) -> None:
        collection = self.settings.qdrant_collection
        if not self.qdrant_client.collection_exists(collection):
            return
        self.qdrant_client.delete(
            collection_name=collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="doc_name",
                            match=MatchValue(value=doc_name),
                        )
                    ]
                )
            ),
        )

    def _upsert_qdrant(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        batch_size: int = 64,
    ) -> None:
        if not chunks:
            return

        self._ensure_collection(vector_size=len(vectors[0]))

        doc_names = sorted({chunk.doc_name for chunk in chunks})
        for doc_name in doc_names:
            self._delete_doc_from_qdrant(doc_name)

        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_name": chunk.doc_name,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

        collection = self.settings.qdrant_collection
        for start_idx in range(0, len(points), batch_size):
            batch = points[start_idx : start_idx + batch_size]
            self.qdrant_client.upsert(collection_name=collection, points=batch)

    def _update_bm25(self, chunks: list[Chunk]) -> None:
        grouped: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            grouped[chunk.doc_name].append(chunk)

        for doc_name, doc_chunks in grouped.items():
            self.bm25_index.upsert_document_chunks(doc_name, doc_chunks)

        self.bm25_index.save(self.settings.bm25_index_path)

    def ingest_pages(
        self,
        pages: list[PageDocument],
        extraction_ms: float = 0.0,
    ) -> IngestionReport:
        """Chunk, embed, and index extracted PageDocuments into Qdrant and BM25."""
        pipeline_start = time.perf_counter()

        if not pages:
            return IngestionReport(
                documents_processed=[],
                total_pages=0,
                total_chunks=0,
                extraction_ms=extraction_ms,
                chunking_ms=0.0,
                embedding_ms=0.0,
                indexing_ms=0.0,
                total_ms=extraction_ms,
            )

        chunk_start = time.perf_counter()
        chunks = self.chunker.chunk_documents(pages)
        chunking_ms = (time.perf_counter() - chunk_start) * 1000

        if not chunks:
            return IngestionReport(
                documents_processed=sorted({p.doc_name for p in pages}),
                total_pages=len(pages),
                total_chunks=0,
                extraction_ms=extraction_ms,
                chunking_ms=chunking_ms,
                embedding_ms=0.0,
                indexing_ms=0.0,
                total_ms=extraction_ms + chunking_ms,
            )

        embed_start = time.perf_counter()
        vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
        embedding_ms = (time.perf_counter() - embed_start) * 1000

        index_start = time.perf_counter()
        self._upsert_qdrant(chunks, vectors)
        self._update_bm25(chunks)
        indexing_ms = (time.perf_counter() - index_start) * 1000

        total_ms = extraction_ms + (time.perf_counter() - pipeline_start) * 1000
        docs = sorted({chunk.doc_name for chunk in chunks})

        if self.query_cache is not None and hasattr(self.query_cache, "invalidate_documents"):
            invalidated = self.query_cache.invalidate_documents(docs)
            if invalidated:
                logger.info("Invalidated %d cached query response(s) after ingestion", invalidated)

        logger.info(
            "Ingestion completed | docs=%d pages=%d chunks=%d extraction_ms=%.2f "
            "chunking_ms=%.2f embedding_ms=%.2f indexing_ms=%.2f total_ms=%.2f",
            len(docs),
            len(pages),
            len(chunks),
            extraction_ms,
            chunking_ms,
            embedding_ms,
            indexing_ms,
            total_ms,
        )

        return IngestionReport(
            documents_processed=docs,
            total_pages=len(pages),
            total_chunks=len(chunks),
            extraction_ms=extraction_ms,
            chunking_ms=chunking_ms,
            embedding_ms=embedding_ms,
            indexing_ms=indexing_ms,
            total_ms=total_ms,
        )

    def ingest_pdf(self, pdf_path: str | Path, doc_name: str | None = None) -> IngestionReport:
        """Extract and index a single PDF file."""
        extract_start = time.perf_counter()
        pages = load_pdf(pdf_path, doc_name=doc_name)
        extraction_ms = (time.perf_counter() - extract_start) * 1000
        return self.ingest_pages(pages, extraction_ms=extraction_ms)

    def ingest_directory(self, directory: str | Path | None = None) -> IngestionReport:
        """Extract and index all PDFs found in a directory."""
        target_dir = Path(directory) if directory is not None else self.settings.data_dir
        extract_start = time.perf_counter()
        pages = load_pdfs_from_directory(target_dir)
        extraction_ms = (time.perf_counter() - extract_start) * 1000
        return self.ingest_pages(pages, extraction_ms=extraction_ms)
