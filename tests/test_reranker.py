"""
tests/test_reranker.py — Unit tests for CrossEncoderReranker.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

import rag.retrieval.reranker as reranker_module
from rag.retrieval import CrossEncoderReranker


def _make_candidate(
    chunk_id: str,
    text: str,
    similarity: float | None = 0.75,
    bm25_score: float | None = 12.0,
    rrf_score: float = 0.031,
    source: str = "sample.pdf",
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
        "bm25_score": bm25_score,
        "rrf_score": rrf_score,
    }


@pytest.fixture
def mock_cross_encoder() -> MagicMock:
    model = MagicMock()
    model.predict.return_value = [0.2, 0.9, 0.5]
    return model


class TestCrossEncoderReranker:
    """Unit tests for reranking, field preservation, and validation."""

    def test_pair_construction_scoring_ordering_and_top_k(
        self, mock_cross_encoder: MagicMock
    ) -> None:
        candidates = [
            _make_candidate("c1", "Low relevance text", similarity=0.80, rrf_score=0.032),
            _make_candidate("c2", "High relevance text", similarity=0.65, rrf_score=0.025),
            _make_candidate("c3", "Medium relevance text", similarity=None, bm25_score=14.0),
        ]
        reranker = CrossEncoderReranker(batch_size=16, model=mock_cross_encoder)

        results = reranker.rerank("What is the main topic?", candidates, top_k=2)

        mock_cross_encoder.predict.assert_called_once_with(
            [
                ("What is the main topic?", "Low relevance text"),
                ("What is the main topic?", "High relevance text"),
                ("What is the main topic?", "Medium relevance text"),
            ],
            batch_size=16,
        )
        assert [r["id"] for r in results] == ["c2", "c3"]
        assert results[0]["reranker_score"] == 0.9
        assert results[1]["reranker_score"] == 0.5

    def test_preserves_original_fields_without_overwriting_or_mutating(
        self, mock_cross_encoder: MagicMock
    ) -> None:
        c1 = _make_candidate(
            "id_1",
            "Text one",
            similarity=0.77,
            bm25_score=11.5,
            rrf_score=0.0327,
            source="guide.pdf",
            page=4,
        )
        c2 = _make_candidate("id_2", "Text two", similarity=0.60, bm25_score=None)
        mock_cross_encoder.predict.return_value = [1.5, -0.5]

        reranker = CrossEncoderReranker(model=mock_cross_encoder)
        results = reranker.rerank("query", [c1, c2], top_k=2)

        # Original candidate dicts must not be mutated
        assert "reranker_score" not in c1
        assert "reranker_score" not in c2

        # Returned dicts preserve all original fields and scores intact
        top = results[0]
        assert top["id"] == "id_1"
        assert top["text"] == "Text one"
        assert top["metadata"] == {"source": "guide.pdf", "page": 4}
        assert top["similarity"] == 0.77
        assert top["bm25_score"] == 11.5
        assert top["rrf_score"] == 0.0327
        assert top["reranker_score"] == 1.5

    def test_deterministic_tie_breaking_by_original_rank_then_id(
        self, mock_cross_encoder: MagicMock
    ) -> None:
        candidates = [
            _make_candidate("id_z", "First original"),
            _make_candidate("id_a", "Second original"),
            _make_candidate("id_m", "Third original"),
        ]
        mock_cross_encoder.predict.return_value = [0.5, 0.5, 0.5]

        reranker = CrossEncoderReranker(model=mock_cross_encoder)
        results = reranker.rerank("query", candidates, top_k=3)

        assert [r["id"] for r in results] == ["id_z", "id_a", "id_m"]

    def test_empty_candidate_list_returns_empty_without_calling_model(
        self, mock_cross_encoder: MagicMock
    ) -> None:
        reranker = CrossEncoderReranker(model=mock_cross_encoder)
        assert reranker.rerank("valid query", [], top_k=5) == []
        mock_cross_encoder.predict.assert_not_called()

    def test_lazy_initialization_and_model_reuse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_model = MagicMock()
        fake_model.predict.return_value = [0.8]
        factory = MagicMock(return_value=fake_model)

        monkeypatch.setattr(reranker_module, "CrossEncoder", factory)

        reranker = CrossEncoderReranker()
        # Model is NOT loaded on construction
        factory.assert_not_called()

        cand = [_make_candidate("c1", "Some text")]
        reranker.rerank("query 1", cand, top_k=1)
        reranker.rerank("query 2", cand, top_k=1)

        # Loaded once lazily and reused across calls
        factory.assert_called_once_with(reranker_module.DEFAULT_RERANKER_MODEL)
        assert fake_model.predict.call_count == 2

    def test_model_output_length_mismatch_raises_value_error(
        self, mock_cross_encoder: MagicMock
    ) -> None:
        mock_cross_encoder.predict.return_value = [0.5]  # 1 score for 2 candidates
        reranker = CrossEncoderReranker(model=mock_cross_encoder)

        with pytest.raises(ValueError, match="returned 1 scores for 2 candidates"):
            reranker.rerank(
                "query",
                [_make_candidate("c1", "A"), _make_candidate("c2", "B")],
                top_k=2,
            )

    @pytest.mark.parametrize(
        ("kwargs", "exc_type"),
        [
            ({"model_name": ""}, ValueError),
            ({"model_name": "   "}, ValueError),
            ({"batch_size": 0}, ValueError),
            ({"batch_size": -4}, ValueError),
            ({"batch_size": True}, TypeError),
        ],
    )
    def test_invalid_init_parameters_raise(self, kwargs, exc_type) -> None:
        with pytest.raises(exc_type):
            CrossEncoderReranker(**kwargs)

    @pytest.mark.parametrize(
        ("query", "top_k", "exc_type"),
        [
            ("", 5, ValueError),
            ("   ", 5, ValueError),
            ("valid query", 0, ValueError),
            ("valid query", -1, ValueError),
            ("valid query", True, TypeError),
            ("valid query", "5", TypeError),
        ],
    )
    def test_invalid_rerank_parameters_raise(
        self, mock_cross_encoder: MagicMock, query, top_k, exc_type
    ) -> None:
        reranker = CrossEncoderReranker(model=mock_cross_encoder)
        with pytest.raises(exc_type):
            reranker.rerank(query, [_make_candidate("c1", "Text")], top_k=top_k)
