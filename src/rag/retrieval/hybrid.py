"""
src/rag/retrieval/hybrid.py — Hybrid retrieval combining Semantic + BM25 via RRF.

WHY HYBRID RETRIEVAL?
---------------------
Semantic search (dense embeddings) excels at paraphrased questions and
conceptual similarity, while BM25 excels at exact keywords, rare terms,
and named entities. Combining both via Reciprocal Rank Fusion (RRF)
captures the strengths of each without comparing incompatible raw scores.

RRF FORMULA:
------------
For each candidate chunk d:

    RRF(d) = sum( weight_r / (rrf_k + rank_r(d)) )

where rank_r(d) is the 1-based position of chunk d in retriever r's results.
"""

from __future__ import annotations

from typing import Any

from loguru import logger

from rag.config import settings
from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.semantic import SemanticRetriever


class HybridRetriever:
    """
    Combines SemanticRetriever and BM25Retriever using weighted Reciprocal Rank Fusion.
    """

    def __init__(
        self,
        semantic_retriever: SemanticRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        """
        Args:
            semantic_retriever: Configured SemanticRetriever instance.
            bm25_retriever:     Configured BM25Retriever instance.
            rrf_k:              RRF smoothing constant (default: 60).
            semantic_weight:    Weight applied to semantic ranks (default: 1.0).
            bm25_weight:        Weight applied to BM25 ranks (default: 1.0).
        """
        if isinstance(rrf_k, bool) or not isinstance(rrf_k, int):
            raise TypeError("rrf_k must be a positive integer.")
        if rrf_k < 1:
            raise ValueError("rrf_k must be at least 1.")

        for name, weight in (
            ("semantic_weight", semantic_weight),
            ("bm25_weight", bm25_weight),
        ):
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise TypeError(f"{name} must be a non-negative number.")
            if weight < 0.0:
                raise ValueError(f"{name} cannot be negative.")

        self.semantic_retriever = semantic_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.semantic_weight = float(semantic_weight)
        self.bm25_weight = float(bm25_weight)

        logger.debug(
            f"HybridRetriever initialized (rrf_k={self.rrf_k}, "
            f"semantic_weight={self.semantic_weight}, bm25_weight={self.bm25_weight})"
        )

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Retrieve and fuse top-K chunks from semantic and BM25 retrievers.

        Args:
            query:          User's natural-language or keyword query.
            top_k:          Number of final fused chunks to return.
                            Defaults to settings.retrieval_top_k.
            candidate_k:    Number of candidates fetched from each retriever
                            before fusion. Defaults to max(top_k * 2, top_k + 5).
            min_similarity: Minimum cosine similarity threshold forwarded to
                            SemanticRetriever (default: 0.0).

        Returns:
            List of up to `top_k` fused chunk dicts sorted by descending
            `rrf_score` (tie-broken by minimum original rank, then chunk ID).
            Each dict preserves `id`, `text`, `metadata`, `similarity`,
            `bm25_score`, and `rrf_score`.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        k = self._validate_positive_int(
            top_k if top_k is not None else settings.retrieval_top_k,
            name="top_k",
        )
        cand_k = self._validate_positive_int(
            candidate_k if candidate_k is not None else max(k * 2, k + 5),
            name="candidate_k",
        )

        if isinstance(min_similarity, bool) or not isinstance(
            min_similarity, (int, float)
        ):
            raise TypeError("min_similarity must be a float in [0.0, 1.0].")
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0.0 and 1.0.")

        semantic_results = self.semantic_retriever.retrieve(
            query,
            top_k=cand_k,
            min_similarity=min_similarity,
        )
        bm25_results = self.bm25_retriever.retrieve(
            query,
            top_k=cand_k,
        )

        fused: dict[str, dict[str, Any]] = {}
        min_ranks: dict[str, int] = {}

        # 1. Accumulate semantic RRF contributions (1-based ranks).
        for rank, item in enumerate(semantic_results, start=1):
            chunk_id = str(item["id"])
            entry = fused.get(chunk_id)
            if entry is None:
                entry = {
                    "id": chunk_id,
                    "text": item.get("text", ""),
                    "metadata": item.get("metadata", {}),
                    "similarity": item.get("similarity"),
                    "bm25_score": None,
                    "rrf_score": 0.0,
                }
                fused[chunk_id] = entry
                min_ranks[chunk_id] = rank
            else:
                if entry["similarity"] is None:
                    entry["similarity"] = item.get("similarity")
                min_ranks[chunk_id] = min(min_ranks[chunk_id], rank)

            entry["rrf_score"] += self.semantic_weight / (self.rrf_k + rank)

        # 2. Accumulate BM25 RRF contributions (1-based ranks).
        for rank, item in enumerate(bm25_results, start=1):
            chunk_id = str(item["id"])
            entry = fused.get(chunk_id)
            if entry is None:
                entry = {
                    "id": chunk_id,
                    "text": item.get("text", ""),
                    "metadata": item.get("metadata", {}),
                    "similarity": None,
                    "bm25_score": item.get("bm25_score"),
                    "rrf_score": 0.0,
                }
                fused[chunk_id] = entry
                min_ranks[chunk_id] = rank
            else:
                if entry["bm25_score"] is None:
                    entry["bm25_score"] = item.get("bm25_score")
                min_ranks[chunk_id] = min(min_ranks[chunk_id], rank)

            entry["rrf_score"] += self.bm25_weight / (self.rrf_k + rank)

        if not fused:
            logger.info("HybridRetriever found 0 matching chunks")
            return []

        ranked = sorted(
            fused.values(),
            key=lambda item: (
                -item["rrf_score"],
                min_ranks[item["id"]],
                item["id"],
            ),
        )

        # Round rrf_score after sorting so full precision governs ranking/ties.
        results: list[dict[str, Any]] = []
        for item in ranked[:k]:
            results.append(
                {
                    **item,
                    "rrf_score": round(item["rrf_score"], 6),
                }
            )

        logger.info(
            f"HybridRetriever returned {len(results)} chunks "
            f"(candidates: semantic={len(semantic_results)}, bm25={len(bm25_results)}, "
            f"unique={len(fused)})"
        )
        return results

    def retrieve_with_deduplication(
        self,
        query: str,
        top_k: int | None = None,
        candidate_k: int | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict[str, Any]]:
        """
        Same as retrieve(), plus near-duplicate 200-char prefix filtering
        compatible with SemanticRetriever.retrieve_with_deduplication().
        """
        results = self.retrieve(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
            min_similarity=min_similarity,
        )

        if len(results) <= 1:
            return results

        deduplicated: list[dict[str, Any]] = []
        seen_prefixes: set[str] = set()

        for result in results:
            prefix = result["text"][:200].strip()
            if prefix not in seen_prefixes:
                deduplicated.append(result)
                seen_prefixes.add(prefix)

        return deduplicated

    @staticmethod
    def _validate_positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be a positive integer.")
        if value < 1:
            raise ValueError(f"{name} must be at least 1.")
        return value
