"""
src/rag/retrieval/bm25.py — Lexical keyword search using BM25.

WHY BM25 ALONGSIDE SEMANTIC SEARCH?
------------------------------------
Dense embeddings (like all-MiniLM-L6-v2) capture high-level meaning,
but they can miss exact keywords, rare names, foreign words, or code
identifiers (e.g., "gleichgeschaltet", "greet()", "Tarnow").

BM25 (Best Matching 25) scores documents based on exact term frequency
and inverse document frequency (IDF), making it strong on exact terms
and named entities.

SINGLE SOURCE OF TRUTH:
-----------------------
BM25Retriever does NOT store a duplicate corpus on disk. It builds its
in-memory BM25Okapi index lazily from `ChromaStore.get_all_documents()`,
and provides `invalidate()` so the pipeline can trigger a clean rebuild
after indexing or force-reindexing.
"""

from __future__ import annotations

import re
from typing import Any

from loguru import logger
from rank_bm25 import BM25Okapi

from rag.config import settings
from rag.vectorstore.chroma_store import ChromaStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """
    Deterministically tokenize text into lowercase alphanumeric terms.

    Args:
        text: Input string to tokenize.

    Returns:
        List of lowercase alphanumeric tokens.
    """
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """
    In-memory BM25 keyword retriever backed by ChromaStore.

    The index is built lazily on first `retrieve()` call and can be cleared
    via `invalidate()` when the underlying ChromaDB collection changes.
    """

    def __init__(self, store: ChromaStore) -> None:
        """
        Args:
            store: A connected ChromaStore instance serving as the single
                   source of truth for persisted chunks.
        """
        self.store = store
        self._bm25: BM25Okapi | None = None
        self._documents: list[dict[str, Any]] = []
        self._doc_token_sets: list[set[str]] = []
        self._initialized: bool = False

        logger.debug("BM25Retriever created (index will be built lazily)")

    # ------------------------------------------------------------------
    # PUBLIC: index lifecycle
    # ------------------------------------------------------------------

    def invalidate(self) -> None:
        """
        Clear the cached in-memory BM25 index.

        The next `retrieve()` call will rebuild the index from ChromaDB.
        """
        self._bm25 = None
        self._documents = []
        self._doc_token_sets = []
        self._initialized = False
        logger.debug("BM25 index invalidated")

    def _ensure_index(self) -> None:
        """Build the in-memory BM25 index from ChromaStore if not initialized."""
        if self._initialized:
            return

        documents = self.store.get_all_documents()
        self._documents = documents

        if not documents:
            self._bm25 = None
            self._doc_token_sets = []
            self._initialized = True
            logger.debug("BM25 index initialized with empty collection (0 chunks)")
            return

        tokenized_corpus = [tokenize(doc.get("text", "")) for doc in documents]
        self._doc_token_sets = [set(tokens) for tokens in tokenized_corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._initialized = True

        logger.info(f"BM25 index built in memory ({len(documents)} chunks)")

    # ------------------------------------------------------------------
    # PUBLIC: retrieve
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Find the top-K chunks matching the query using BM25 lexical scoring.

        Args:
            query: User question or keyword query. Must be non-empty.
            top_k: Maximum number of results to return.
                   Defaults to settings.retrieval_top_k.

        Returns:
            List of result dicts sorted by descending `bm25_score` with
            deterministic tie-breaking by chunk `id`. Each dict has:
              - "id":         Original chunk ID
              - "text":       Original chunk text
              - "metadata":   Original chunk metadata
              - "bm25_score": Float BM25 score
              - "similarity": None (BM25 does not compute cosine similarity)

        Raises:
            ValueError: If `query` is empty or `top_k < 1`.
            TypeError:  If `top_k` is not a positive integer or None.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k is None:
            k = settings.retrieval_top_k
        else:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be a positive integer.")
            if top_k < 1:
                raise ValueError("top_k must be at least 1.")
            k = top_k

        self._ensure_index()

        if not self._documents or self._bm25 is None:
            logger.warning("BM25 index is empty — returning no results")
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            logger.debug("Query produced zero alphanumeric tokens — returning []")
            return []

        query_token_set = set(query_tokens)
        scores = self._bm25.get_scores(query_tokens)

        # Keep only chunks that share at least one query token so non-matching
        # chunks are never returned as arbitrary zero-score results.
        candidates: list[tuple[float, str, dict[str, Any]]] = []
        for doc, token_set, raw_score in zip(
            self._documents,
            self._doc_token_sets,
            scores,
            strict=True,
        ):
            if not (query_token_set & token_set):
                continue
            candidates.append((float(raw_score), str(doc["id"]), doc))

        if not candidates:
            logger.info("BM25 retrieved 0 matching chunks")
            return []

        # Deterministic sort: highest score first, then ascending chunk ID.
        candidates.sort(key=lambda item: (-item[0], item[1]))

        results: list[dict[str, Any]] = []
        for score, chunk_id, doc in candidates[:k]:
            results.append(
                {
                    "id": chunk_id,
                    "text": doc.get("text", ""),
                    "metadata": doc.get("metadata", {}),
                    "bm25_score": round(score, 4),
                    "similarity": None,
                }
            )

        logger.info(
            f"BM25 retrieved {len(results)} chunks "
            f"(top score: {results[0]['bm25_score']:.4f})"
        )
        return results
