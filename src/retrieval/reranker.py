"""Cross-Encoder reranking stage to refine top-K hybrid retrieval candidates."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

from src.config import Settings, get_settings
from src.retrieval.hybrid_search import RetrievedChunk

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Reranks retrieved chunks using a multilingual Cross-Encoder model."""

    def __init__(
        self,
        model_name: str | None = None,
        score_threshold: float | None = None,
        settings: Settings | None = None,
        model: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_name = model_name or self.settings.reranker_model
        self.default_score_threshold = (
            score_threshold
            if score_threshold is not None
            else self.settings.rerank_score_threshold
        )
        self._model = model

    @property
    def is_loaded(self) -> bool:
        """Return True when the underlying CrossEncoder weights are loaded in memory."""
        return self._model is not None

    def warmup(self) -> None:
        """Eagerly download (if needed) and load the Cross-Encoder model into memory."""
        self._load_model()

    def _load_model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            logger.info("Loading Cross-Encoder reranker | model=%s", self.model_name)
            try:
                self._model = CrossEncoder(self.model_name, local_files_only=True)
            except Exception:
                logger.info(
                    "Reranker model not found in local cache; downloading | model=%s",
                    self.model_name,
                )
                self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Score (query, candidate) pairs, apply threshold filtering, and return top-N."""
        start = time.perf_counter()

        if not candidates or not query.strip():
            logger.info("Reranking skipped (empty candidates or query) | rerank_ms=0.00")
            return []

        resolved_top_n = top_n if top_n is not None else self.settings.final_top_n
        resolved_threshold = (
            score_threshold
            if score_threshold is not None
            else self.default_score_threshold
        )

        pairs = [(query, candidate.text) for candidate in candidates]
        model = self._load_model()
        try:
            raw_scores = model.predict(pairs, show_progress_bar=False)
        except TypeError:
            raw_scores = model.predict(pairs)

        rescored = [
            replace(candidate, rerank_score=float(score))
            for candidate, score in zip(candidates, raw_scores, strict=True)
        ]

        filtered = [
            chunk
            for chunk in rescored
            if chunk.rerank_score is not None and chunk.rerank_score >= resolved_threshold
        ]
        filtered.sort(
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else float("-inf")),
                -item.rrf_score,
            )
        )
        selected = filtered[:resolved_top_n]

        rerank_ms = (time.perf_counter() - start) * 1000
        top_score = selected[0].rerank_score if selected else None
        logger.info(
            "Reranking completed | candidates=%d passed_threshold=%d returned=%d "
            "threshold=%.2f top_score=%s rerank_ms=%.2f",
            len(candidates),
            len(filtered),
            len(selected),
            resolved_threshold,
            f"{top_score:.4f}" if top_score is not None else "N/A",
            rerank_ms,
        )
        return selected
