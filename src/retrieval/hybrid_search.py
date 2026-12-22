"""Hybrid retrieval combining Qdrant vector search and BM25 via Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import logging
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi

from src.config import Settings, get_settings
from src.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Accent-folded Portuguese and English stopwords that distort BM25 IDF on legal/regulatory queries.
_BM25_STOPWORDS: frozenset[str] = frozenset(
    {
        # Portuguese
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "dela", "dele",
        "do", "dos", "e", "ela", "ele", "em", "entre", "essa", "esse", "esta",
        "este", "foi", "ha", "isso", "isto", "mais", "mas", "na", "nas", "nessa",
        "nesse", "nesta", "neste", "no", "nos", "o", "onde", "os", "ou", "para",
        "pela", "pelo", "por", "possui", "quais", "qual", "quando", "que", "quem",
        "sao", "se", "sem", "ser", "seu", "sua", "sobre", "tem", "um", "uma",
        # English
        "an", "and", "are", "at", "be", "by", "does", "for", "from", "has",
        "have", "how", "in", "is", "it", "of", "on", "or", "that", "the",
        "this", "to", "was", "what", "when", "where", "which", "who", "with",
    }
)


@dataclass
class RetrievedChunk:
    """Chunk returned by retrieval and reranking stages with full score telemetry."""

    chunk_id: str
    doc_name: str
    page_number: int
    text: str
    chunk_index: int = 0
    rrf_score: float = 0.0
    vector_score: float | None = None
    bm25_score: float | None = None
    vector_rank: int | None = None
    bm25_rank: int | None = None
    rerank_score: float | None = None


def tokenize_for_bm25(text: str) -> list[str]:
    """Accent-folding lowercase alphanumeric tokenizer with PT-BR/EN stopword filtering."""
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    tokens = _TOKEN_RE.findall(ascii_text.lower())
    filtered = [tok for tok in tokens if tok not in _BM25_STOPWORDS]
    return filtered or tokens


class EmbeddingModel:
    """Lazy-loading SentenceTransformer wrapper with E5 asymmetric prefix support."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        self.model_name = model_name
        self._model: Any | None = None
        self._is_e5 = "e5" in model_name.lower()

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying SentenceTransformer weights are loaded in memory."""
        return self._model is not None

    def warmup(self) -> None:
        """Eagerly download (if needed) and load the embedding model into memory."""
        self._load_model()

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model | model=%s", self.model_name)
            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
            except Exception:
                logger.info(
                    "Embedding model not found in local cache; downloading | model=%s",
                    self.model_name,
                )
                self._model = SentenceTransformer(self.model_name)
        return self._model

    @property
    def dimension(self) -> int:
        model = self._load_model()
        dim = model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self.model_name}.")
        return int(dim)

    def embed_passages(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        """Encode document chunks (adds 'passage: ' prefix for E5 models)."""
        if not texts:
            return []
        prepared = [f"passage: {t}" for t in texts] if self._is_e5 else texts
        model = self._load_model()
        vectors = model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a search query (adds 'query: ' prefix for E5 models)."""
        prepared = f"query: {query}" if self._is_e5 else query
        model = self._load_model()
        vector = model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


class BM25Index:
    """Persistent JSON-backed BM25 lexical index with document-level idempotency."""

    def __init__(self, chunks: list[Chunk] | None = None) -> None:
        self._chunks: list[Chunk] = list(chunks) if chunks else []
        self._tokenized_corpus: list[list[str]] = [
            tokenize_for_bm25(chunk.text) for chunk in self._chunks
        ]
        self._bm25: BM25Okapi | None = None
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def documents(self) -> list[str]:
        """Sorted list of unique indexed document names."""
        return sorted({chunk.doc_name for chunk in self._chunks})

    def upsert_document_chunks(self, doc_name: str, new_chunks: list[Chunk]) -> None:
        """Replace all chunks belonging to `doc_name` with `new_chunks`."""
        retained_chunks: list[Chunk] = []
        retained_tokens: list[list[str]] = []

        for chunk, tokens in zip(self._chunks, self._tokenized_corpus, strict=True):
            if chunk.doc_name != doc_name:
                retained_chunks.append(chunk)
                retained_tokens.append(tokens)

        for chunk in new_chunks:
            retained_chunks.append(chunk)
            retained_tokens.append(tokenize_for_bm25(chunk.text))

        self._chunks = retained_chunks
        self._tokenized_corpus = retained_tokens
        self._rebuild_index()

    def delete_document(self, doc_name: str) -> int:
        """Remove all chunks for `doc_name` and return how many were removed."""
        before = len(self._chunks)
        self.upsert_document_chunks(doc_name, [])
        return before - len(self._chunks)

    def search(
        self,
        query: str,
        top_k: int = 15,
        doc_name: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Run BM25 lexical search with optional exact document filtering."""
        if not self._chunks or self._bm25 is None or top_k <= 0:
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        query_token_set = set(query_tokens)
        raw_scores = self._bm25.get_scores(query_tokens)

        scored: list[tuple[Chunk, float]] = []
        for chunk, doc_tokens, score in zip(
            self._chunks, self._tokenized_corpus, raw_scores, strict=True
        ):
            if doc_name and chunk.doc_name != doc_name:
                continue
            # Require at least one lexical token overlap so non-matching chunks are excluded,
            # while still handling tiny single-document corpora gracefully.
            if not query_token_set.intersection(doc_tokens):
                continue
            scored.append((chunk, float(score)))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:top_k]

    def save(self, path: str | Path) -> None:
        """Persist the index safely to JSON on disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "chunk_id": chunk.chunk_id,
                "doc_name": chunk.doc_name,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
            for chunk in self._chunks
        ]
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BM25Index:
        """Load a persisted JSON BM25 index, or return an empty index if missing."""
        target = Path(path)
        if not target.exists():
            return cls()

        raw_items = json.loads(target.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                chunk_id=item["chunk_id"],
                doc_name=item["doc_name"],
                page_number=int(item["page_number"]),
                chunk_index=int(item.get("chunk_index", 0)),
                text=item["text"],
            )
            for item in raw_items
        ]
        return cls(chunks=chunks)


def reciprocal_rank_fusion(
    vector_results: list[tuple[Chunk, float]],
    bm25_results: list[tuple[Chunk, float]],
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Combine dense vector and lexical BM25 rankings using Reciprocal Rank Fusion (RRF).

    Formula: RRF(d) = sum(1 / (rrf_k + rank_i(d))) across all retrievers returning d.
    """
    if rrf_k <= 0:
        raise ValueError(f"rrf_k must be positive, got {rrf_k}.")

    fused: dict[str, RetrievedChunk] = {}

    for rank, (chunk, score) in enumerate(vector_results, start=1):
        entry = fused.get(chunk.chunk_id)
        if entry is None:
            entry = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_name=chunk.doc_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
            )
            fused[chunk.chunk_id] = entry
        entry.rrf_score += 1.0 / (rrf_k + rank)
        entry.vector_score = float(score)
        entry.vector_rank = rank

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        entry = fused.get(chunk.chunk_id)
        if entry is None:
            entry = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                doc_name=chunk.doc_name,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
            )
            fused[chunk.chunk_id] = entry
        entry.rrf_score += 1.0 / (rrf_k + rank)
        entry.bm25_score = float(score)
        entry.bm25_rank = rank

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            -item.rrf_score,
            item.vector_rank if item.vector_rank is not None else math.inf,
            item.bm25_rank if item.bm25_rank is not None else math.inf,
            item.chunk_id,
        ),
    )

    return ranked[:top_k] if top_k is not None else ranked


class HybridRetriever:
    """Executes vector search (Qdrant) + lexical search (BM25) fused with RRF."""

    def __init__(
        self,
        settings: Settings | None = None,
        qdrant_client: QdrantClient | None = None,
        embedder: EmbeddingModel | None = None,
        bm25_index: BM25Index | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._qdrant_client = qdrant_client
        self._embedder = embedder
        self._bm25_index = bm25_index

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

    def reload_bm25(self) -> None:
        """Reload the BM25 index from disk."""
        self._bm25_index = BM25Index.load(self.settings.bm25_index_path)

    def _vector_search(
        self,
        query: str,
        top_k: int,
        doc_name: str | None = None,
    ) -> list[tuple[Chunk, float]]:
        collection = self.settings.qdrant_collection
        if not self.qdrant_client.collection_exists(collection):
            logger.warning("Qdrant collection does not exist yet | collection=%s", collection)
            return []

        query_vector = self.embedder.embed_query(query)
        query_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="doc_name",
                        match=MatchValue(value=doc_name),
                    )
                ]
            )
            if doc_name
            else None
        )

        response = self.qdrant_client.query_points(
            collection_name=collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        results: list[tuple[Chunk, float]] = []
        for point in response.points:
            payload = point.payload or {}
            chunk = Chunk(
                chunk_id=str(payload.get("chunk_id", point.id)),
                doc_name=str(payload.get("doc_name", "")),
                page_number=int(payload.get("page_number", 0)),
                chunk_index=int(payload.get("chunk_index", 0)),
                text=str(payload.get("text", "")),
            )
            results.append((chunk, float(point.score)))

        return results

    def search(
        self,
        query: str,
        top_k: int | None = None,
        doc_name: str | None = None,
    ) -> list[RetrievedChunk]:
        """Execute hybrid retrieval (vector + BM25 + RRF) and log latency telemetry."""
        if not query or not query.strip():
            return []

        total_start = time.perf_counter()

        vec_start = time.perf_counter()
        vector_hits = self._vector_search(
            query=query,
            top_k=self.settings.vector_top_k,
            doc_name=doc_name,
        )
        vector_ms = (time.perf_counter() - vec_start) * 1000

        bm25_start = time.perf_counter()
        bm25_hits = self.bm25_index.search(
            query=query,
            top_k=self.settings.bm25_top_k,
            doc_name=doc_name,
        )
        bm25_ms = (time.perf_counter() - bm25_start) * 1000

        resolved_top_k = top_k if top_k is not None else self.settings.rerank_top_k
        fused = reciprocal_rank_fusion(
            vector_results=vector_hits,
            bm25_results=bm25_hits,
            rrf_k=self.settings.rrf_k,
            top_k=resolved_top_k,
        )

        retrieval_ms = (time.perf_counter() - total_start) * 1000
        logger.info(
            "Hybrid retrieval completed | doc_filter=%s vector_hits=%d bm25_hits=%d "
            "fused=%d vector_ms=%.2f bm25_ms=%.2f retrieval_ms=%.2f",
            doc_name or "ALL",
            len(vector_hits),
            len(bm25_hits),
            len(fused),
            vector_ms,
            bm25_ms,
            retrieval_ms,
        )
        return fused
