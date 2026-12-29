"""
tests/test_hybrid.py — Unit tests for HybridRetriever and weighted RRF fusion.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from rag.retrieval import BM25Retriever, HybridRetriever, SemanticRetriever


def _sem_item(
    chunk_id: str,
    text: str,
    similarity: float = 0.85,
    source: str = "doc.pdf",
    page: int | None = 1,
) -> dict:
    meta: dict = {"source": source}
    if page is not None:
        meta["page"] = page
    return {
        "id": chunk_id,
        "text": text,
        "metadata": meta,
        "similarity": similarity,
        "distance": round(1.0 - similarity, 4),
    }


def _bm25_item(
    chunk_id: str,
    text: str,
    bm25_score: float = 12.5,
    source: str = "doc.pdf",
    page: int | None = 1,
) -> dict:
    meta: dict = {"source": source}
    if page is not None:
        meta["page"] = page
    return {
        "id": chunk_id,
        "text": text,
        "metadata": meta,
        "bm25_score": bm25_score,
        "similarity": None,
    }


@pytest.fixture
def mock_semantic() -> MagicMock:
    mock = MagicMock(spec=SemanticRetriever)
    mock.retrieve.return_value = []
    return mock


@pytest.fixture
def mock_bm25() -> MagicMock:
    mock = MagicMock(spec=BM25Retriever)
    mock.retrieve.return_value = []
    return mock


class TestHybridFusionAndRRF:
    """Tests for RRF scoring, deduplication, weights, and tie-breaking."""

    def test_both_retrievers_contribute_and_shared_chunk_is_not_duplicated(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        """
        Chunk 'c2' appears in both lists (rank 2 semantic, rank 1 BM25),
        so its RRF score sums both contributions and it appears only once.
        """
        mock_semantic.retrieve.return_value = [
            _sem_item("c1", "Semantic top hit", similarity=0.91),
            _sem_item("c2", "Shared hit", similarity=0.84),
        ]
        mock_bm25.retrieve.return_value = [
            _bm25_item("c2", "Shared hit", bm25_score=18.0),
            _bm25_item("c3", "BM25-only hit", bm25_score=11.0),
        ]

        hybrid = HybridRetriever(mock_semantic, mock_bm25, rrf_k=60)
        results = hybrid.retrieve("test query", top_k=5)

        ids = [r["id"] for r in results]
        assert ids == ["c2", "c1", "c3"]
        assert len(ids) == len(set(ids))

        # Exact RRF check for c2: 1/(60+2) + 1/(60+1)
        expected_c2 = round(1.0 / 62 + 1.0 / 61, 6)
        assert results[0]["rrf_score"] == expected_c2
        assert results[0]["similarity"] == 0.84
        assert results[0]["bm25_score"] == 18.0

        # Single-retriever hits preserve their available score and None for the other
        assert results[1]["similarity"] == 0.91
        assert results[1]["bm25_score"] is None
        assert results[2]["similarity"] is None
        assert results[2]["bm25_score"] == 11.0

    def test_configurable_weights_change_ranking(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        mock_semantic.retrieve.return_value = [
            _sem_item("sem_1", "Semantic rank 1", similarity=0.95),
        ]
        mock_bm25.retrieve.return_value = [
            _bm25_item("bm_1", "BM25 rank 1", bm25_score=20.0),
        ]

        hybrid_bm25_heavy = HybridRetriever(
            mock_semantic,
            mock_bm25,
            rrf_k=60,
            semantic_weight=0.5,
            bm25_weight=2.0,
        )
        results = hybrid_bm25_heavy.retrieve("query", top_k=2)

        assert [r["id"] for r in results] == ["bm_1", "sem_1"]
        assert results[0]["rrf_score"] == round(2.0 / 61, 6)
        assert results[1]["rrf_score"] == round(0.5 / 61, 6)

    def test_configurable_rrf_k(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        mock_semantic.retrieve.return_value = [_sem_item("c1", "Text 1", similarity=0.9)]
        mock_bm25.retrieve.return_value = []

        hybrid = HybridRetriever(mock_semantic, mock_bm25, rrf_k=10)
        results = hybrid.retrieve("query", top_k=1)

        assert results[0]["rrf_score"] == round(1.0 / 11, 6)

    def test_deterministic_tie_breaking_by_min_rank_then_chunk_id(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        """
        With equal weights and rrf_k=60:
        - 'id_b' is semantic rank 1 (min_rank=1, rrf=1/61)
        - 'id_a' is BM25 rank 1 (min_rank=1, rrf=1/61)
        Same rrf_score and same min_rank => broken deterministically by chunk ID ('id_a' < 'id_b').
        """
        mock_semantic.retrieve.return_value = [
            _sem_item("id_b", "Semantic hit", similarity=0.80),
        ]
        mock_bm25.retrieve.return_value = [
            _bm25_item("id_a", "BM25 hit", bm25_score=14.0),
        ]

        hybrid = HybridRetriever(mock_semantic, mock_bm25, rrf_k=60)
        results = hybrid.retrieve("query", top_k=2)

        assert [r["id"] for r in results] == ["id_a", "id_b"]

    def test_candidate_k_default_and_override(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        hybrid = HybridRetriever(mock_semantic, mock_bm25)

        hybrid.retrieve("query", top_k=5)
        mock_semantic.retrieve.assert_called_with("query", top_k=10, min_similarity=0.0)
        mock_bm25.retrieve.assert_called_with("query", top_k=10)

        hybrid.retrieve("query", top_k=3, candidate_k=12, min_similarity=0.25)
        mock_semantic.retrieve.assert_called_with("query", top_k=12, min_similarity=0.25)
        mock_bm25.retrieve.assert_called_with("query", top_k=12)

    def test_missing_results_from_either_or_both_retrievers(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        hybrid = HybridRetriever(mock_semantic, mock_bm25)

        # Empty from both
        assert hybrid.retrieve("query") == []

        # Only semantic returns results
        mock_semantic.retrieve.return_value = [_sem_item("s1", "Only semantic")]
        res_sem = hybrid.retrieve("query", top_k=5)
        assert [r["id"] for r in res_sem] == ["s1"]

        # Only BM25 returns results
        mock_semantic.retrieve.return_value = []
        mock_bm25.retrieve.return_value = [_bm25_item("b1", "Only BM25")]
        res_bm = hybrid.retrieve("query", top_k=5)
        assert [r["id"] for r in res_bm] == ["b1"]

    def test_preserves_text_metadata_ids_and_does_not_overwrite_similarity(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock
    ) -> None:
        mock_semantic.retrieve.return_value = [
            _sem_item("abc", "Exact text", similarity=0.77, source="guide.pdf", page=4)
        ]
        mock_bm25.retrieve.return_value = [
            _bm25_item("abc", "Exact text", bm25_score=9.5, source="guide.pdf", page=4)
        ]

        hybrid = HybridRetriever(mock_semantic, mock_bm25)
        results = hybrid.retrieve("Exact text", top_k=1)

        item = results[0]
        assert item["id"] == "abc"
        assert item["text"] == "Exact text"
        assert item["metadata"] == {"source": "guide.pdf", "page": 4}
        assert item["similarity"] == 0.77
        assert item["bm25_score"] == 9.5
        assert item["rrf_score"] != item["similarity"]


class TestHybridValidation:
    """Validation tests for HybridRetriever configuration and query parameters."""

    @pytest.mark.parametrize(
        ("kwargs", "exc_type"),
        [
            ({"rrf_k": 0}, ValueError),
            ({"rrf_k": -5}, ValueError),
            ({"rrf_k": True}, TypeError),
            ({"semantic_weight": -0.1}, ValueError),
            ({"bm25_weight": -1.0}, ValueError),
            ({"semantic_weight": True}, TypeError),
        ],
    )
    def test_invalid_init_params_raise(
        self, mock_semantic: MagicMock, mock_bm25: MagicMock, kwargs, exc_type
    ) -> None:
        with pytest.raises(exc_type):
            HybridRetriever(mock_semantic, mock_bm25, **kwargs)

    @pytest.mark.parametrize(
        ("query", "top_k", "candidate_k", "exc_type"),
        [
            ("", 5, None, ValueError),
            ("   ", 5, None, ValueError),
            ("valid", 0, None, ValueError),
            ("valid", -1, None, ValueError),
            ("valid", True, None, TypeError),
            ("valid", 5, 0, ValueError),
            ("valid", 5, False, TypeError),
        ],
    )
    def test_invalid_retrieve_params_raise(
        self,
        mock_semantic: MagicMock,
        mock_bm25: MagicMock,
        query,
        top_k,
        candidate_k,
        exc_type,
    ) -> None:
        hybrid = HybridRetriever(mock_semantic, mock_bm25)
        with pytest.raises(exc_type):
            hybrid.retrieve(query, top_k=top_k, candidate_k=candidate_k)
