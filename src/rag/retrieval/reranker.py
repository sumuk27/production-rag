"""
src/rag/retrieval/reranker.py — Cross-encoder reranking for retrieved candidates.

WHY CROSS-ENCODER RERANKING?
----------------------------
Bi-encoders (like all-MiniLM-L6-v2) encode the query and each document
independently, which is fast for searching thousands of chunks but cannot
model fine-grained token-level interactions between query and document.

A cross-encoder takes (query, document_text) together in a single forward
pass and outputs a direct relevance logit, making it much stronger at
ordering the top-K candidates retrieved by HybridRetriever.

MODEL LIFECYCLE:
----------------
The CrossEncoder model is loaded lazily on the first `rerank()` call (or
injected directly via `model=...` for unit testing) and reused across calls.
"""

from __future__ import annotations

from typing import Any

from loguru import logger
from sentence_transformers import CrossEncoder

from rag.config import settings

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    """
    Reranks retrieved candidate chunks using a SentenceTransformers CrossEncoder.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        batch_size: int = 32,
        model: Any | None = None,
    ) -> None:
        """
        Args:
            model_name: HuggingFace CrossEncoder model identifier.
            batch_size: Number of (query, document) pairs scored per batch.
            model:      Optional pre-loaded/mocked CrossEncoder instance.
                        If None, the model is loaded lazily on first rerank().
        """
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be a positive integer.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self._model: Any | None = model

        logger.debug(
            f"CrossEncoderReranker created (model={self.model_name}, "
            f"loaded={self._model is not None})"
        )

    def _get_model(self) -> Any:
        """Load the CrossEncoder lazily on first use and reuse thereafter."""
        if self._model is None:
            logger.info(f"Loading cross-encoder model: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
            logger.success(f"Cross-encoder model loaded: {self.model_name}")
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Score and reorder candidate chunks for `query`.

        Original candidate dictionaries are never mutated; shallow copies are
        returned with an added `reranker_score` field while preserving `id`,
        `text`, `metadata`, `similarity`, `bm25_score`, and `rrf_score`.

        Args:
            query:      User question string. Must be non-empty.
            candidates: Candidate chunk dicts from HybridRetriever (or similar).
            top_k:      Maximum number of reranked chunks to return.
                        Defaults to settings.retrieval_top_k.

        Returns:
            Up to `top_k` copied candidate dicts sorted by descending
            `reranker_score` (tie-broken by original candidate index, then ID).
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        k = top_k if top_k is not None else settings.retrieval_top_k
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError("top_k must be a positive integer.")
        if k < 1:
            raise ValueError("top_k must be at least 1.")

        if not candidates:
            logger.debug("CrossEncoderReranker received empty candidate list")
            return []

        pairs = [(query, str(cand.get("text", ""))) for cand in candidates]
        model = self._get_model()
        raw_scores = list(model.predict(pairs, batch_size=self.batch_size))

        if len(raw_scores) != len(candidates):
            raise ValueError(
                f"Cross-encoder returned {len(raw_scores)} scores for "
                f"{len(candidates)} candidates."
            )

        scored: list[tuple[float, int, str, dict[str, Any]]] = []
        for idx, (cand, raw_score) in enumerate(
            zip(candidates, raw_scores, strict=True)
        ):
            score_val = float(raw_score)
            chunk_id = str(cand.get("id", ""))
            scored.append((score_val, idx, chunk_id, cand))

        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        reranked: list[dict[str, Any]] = []
        for score_val, _idx, _chunk_id, cand in scored[:k]:
            # Shallow copy so caller's candidate dicts remain untouched.
            copied = dict(cand)
            copied["reranker_score"] = round(score_val, 6)
            reranked.append(copied)

        logger.info(
            f"Reranked {len(candidates)} candidates -> top {len(reranked)} "
            f"(top score: {reranked[0]['reranker_score']:.4f})"
        )
        return reranked
