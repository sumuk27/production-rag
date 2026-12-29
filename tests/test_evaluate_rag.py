"""
tests/test_evaluate_rag.py — Unit tests for the end-to-end RAG evaluator.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from evals.evaluate_rag import (
    compute_citation_metrics,
    compute_keyword_recall,
    compute_normalized_exact_match,
    evaluate_pipeline,
    extract_citations,
    is_abstention,
    normalize_text,
    validate_judge_model,
    validate_rag_dataset,
)

from rag.chunking import Chunk
from rag.generation.answerer import INSUFFICIENT_EVIDENCE_MESSAGE
from rag.pipeline import RAGPipeline
from rag.vectorstore import ChromaStore


def _dummy_vec(seed: int = 0, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[seed % dim] = 1.0
    return vec


class TestNormalizationAndCitations:
    """Tests for normalization, keyword baseline, abstention, and citations."""

    def test_normalize_text_and_exact_match(self) -> None:
        assert normalize_text("Hello,   RAG!! ") == "hello rag"
        assert compute_normalized_exact_match("Hello, RAG!", "hello rag") == 1.0
        assert compute_normalized_exact_match("Other", "hello rag") == 0.0

    def test_keyword_recall_and_abstention(self) -> None:
        score = compute_keyword_recall(
            "Gretl was a nurse in Berlin.",
            ["gretl", "nurse", "paris"],
        )
        assert score == round(2 / 3, 4)
        assert compute_keyword_recall("Anything", []) is None
        assert is_abstention(INSUFFICIENT_EVIDENCE_MESSAGE) is True
        assert is_abstention("Gretl was a nurse [Source 1].") is False

    def test_extract_citations_and_id_mapping(self) -> None:
        retrieved = [
            {"id": "chunk_a", "text": "A"},
            {"id": "chunk_b", "text": "B"},
            {"id": "chunk_c", "text": "C"},
        ]
        valid, invalid, cited_ids = extract_citations(
            "Grounded [Source 1, Source 3] and invalid [Source 99].",
            retrieved,
        )
        assert valid == [1, 3]
        assert invalid == [99]
        assert cited_ids == ["chunk_a", "chunk_c"]

        metrics = compute_citation_metrics(
            valid,
            invalid,
            cited_ids,
            expected_citation_ids=["chunk_a", "chunk_b"],
            answerable=True,
        )
        assert metrics["citation_precision"] == 0.5
        assert metrics["citation_coverage"] == 0.5
        assert metrics["invalid_citation_rate"] == round(1 / 3, 4)


class TestDatasetAndJudgeValidation:
    """Tests for dataset integrity and separate judge enforcement."""

    def test_validate_rag_dataset_passes_and_catches_errors(self) -> None:
        valid_ds = {
            "dataset_name": "test_v1",
            "questions": [
                {
                    "question_id": "q1",
                    "category": "partial_information",
                    "answerable": True,
                    "question": "Q1?",
                    "expected_answer": "Ans 1",
                    "relevant_chunk_ids": ["c1"],
                    "expected_citation_ids": ["c1"],
                },
                {
                    "question_id": "q2",
                    "category": "unsupported",
                    "answerable": False,
                    "question": "Q2?",
                    "expected_answer": INSUFFICIENT_EVIDENCE_MESSAGE,
                    "relevant_chunk_ids": [],
                    "expected_citation_ids": [],
                },
            ],
        }
        summary = validate_rag_dataset(valid_ds, existing_chunk_ids={"c1"})
        assert summary["valid"] is True
        assert summary["answerable_questions"] == 1
        assert summary["unsupported_questions"] == 1

        # Missing chunk ID in ChromaDB fails validation
        with pytest.raises(ValueError, match="not found in ChromaDB"):
            validate_rag_dataset(valid_ds, existing_chunk_ids=set())

        # Duplicate ID fails validation
        dup_ds = {
            "questions": [valid_ds["questions"][0], valid_ds["questions"][0]]
        }
        with pytest.raises(ValueError, match="Duplicate question_id"):
            validate_rag_dataset(dup_ds, existing_chunk_ids={"c1"})

    def test_validate_judge_model_rejects_same_model(self) -> None:
        with pytest.raises(ValueError, match="separate from the generation model"):
            validate_judge_model("gemini-3.5-flash-lite", "gemini-3.5-flash-lite")
        validate_judge_model("gemini-2.5-pro", "gemini-3.5-flash-lite")


class TestEndToEndEvaluationMocked:
    """End-to-end evaluator tests with mocked Gemini & CrossEncoder."""

    def test_evaluate_pipeline_serialization_partial_unsupported_and_errors(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import rag.generation.answerer as answerer_module
        import rag.pipeline as pipeline_module
        import rag.retrieval.reranker as reranker_module

        db_dir = tmp_path / "chroma_eval"
        monkeypatch.setattr(pipeline_module.settings, "chroma_dir", db_dir)
        monkeypatch.setattr(
            pipeline_module.settings, "chroma_collection_name", "eval_test_col"
        )
        monkeypatch.setattr(answerer_module.settings, "google_api_key", "fake-key")

        store = ChromaStore(persist_directory=db_dir, collection_name="eval_test_col")
        c1 = Chunk(
            text="Gretl's brother Hans was a Nazi; the other brother's name is unknown.",
            metadata={"source": "sample.pdf", "page": 3, "chunk_index": 0},
            token_count=14,
        )
        c2 = Chunk(
            text="Abraham Mekheles arranged Sylvia's wedding in Brownsville.",
            metadata={"source": "sample.pdf", "page": 2, "chunk_index": 0},
            token_count=10,
        )
        store.add_chunks([(c1, _dummy_vec(0)), (c2, _dummy_vec(1))])
        id1 = ChromaStore._make_chunk_id(c1)
        id2 = ChromaStore._make_chunk_id(c2)

        dataset = {
            "dataset_name": "mock_rag_eval_v1",
            "questions": [
                {
                    "question_id": "q_ans",
                    "category": "partial_information",
                    "answerable": True,
                    "question": "What happened to Gretl's brothers?",
                    "expected_answer": "Hans was a Nazi; the other is unnamed.",
                    "required_keywords": ["hans", "nazi"],
                    "relevant_chunk_ids": [id1],
                    "expected_citation_ids": [id1],
                },
                {
                    "question_id": "q_err",
                    "category": "named_entity",
                    "answerable": True,
                    "question": "Trigger error?",
                    "expected_answer": "Abraham Mekheles",
                    "required_keywords": ["mekheles"],
                    "relevant_chunk_ids": [id2],
                    "expected_citation_ids": [id2],
                },
                {
                    "question_id": "q_unsup",
                    "category": "unsupported",
                    "answerable": False,
                    "question": "What is the capital of Mars?",
                    "expected_answer": INSUFFICIENT_EVIDENCE_MESSAGE,
                    "required_keywords": [],
                    "relevant_chunk_ids": [],
                    "expected_citation_ids": [],
                },
            ],
        }
        ds_path = tmp_path / "rag_eval_dataset.json"
        ds_path.write_text(json.dumps(dataset), encoding="utf-8")

        class FakeEmbedder:
            model_name = "fake-embedder"

            def embed_query(self, query: str) -> list[float]:
                return _dummy_vec(0)

        fake_client = MagicMock()

        def _fake_generate(model, contents, config):
            if "Trigger error?" in contents:
                raise RuntimeError("Simulated API outage")
            if "capital of Mars" in contents:
                return SimpleNamespace(text=INSUFFICIENT_EVIDENCE_MESSAGE)
            return SimpleNamespace(text="Hans was a Nazi [Source 1].")

        fake_client.models.generate_content.side_effect = _fake_generate
        monkeypatch.setattr(
            answerer_module.genai, "Client", lambda api_key: fake_client
        )
        monkeypatch.setattr(pipeline_module, "Embedder", FakeEmbedder)

        fake_ce = MagicMock()
        fake_ce.predict.side_effect = (
            lambda pairs, batch_size=32: [
                1.0 if "Hans" in doc else 0.1 for _, doc in pairs
            ]
        )
        monkeypatch.setattr(reranker_module, "CrossEncoder", lambda name: fake_ce)

        out_path = tmp_path / "rag_hybrid_reranked_results.json"
        report = evaluate_pipeline(
            dataset_path=ds_path,
            mode="hybrid_reranked",
            top_k=2,
            output_path=out_path,
            pipeline=RAGPipeline(),
        )

        assert out_path.exists()
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert saved["dataset_version"] == "mock_rag_eval_v1"
        assert saved["retrieval_config"]["mode"] == "hybrid_reranked"
        assert saved["retrieval_config"]["reranking_enabled"] is True
        assert saved["aggregate_metrics"]["total_evaluated"] == 3
        assert saved["aggregate_metrics"]["errors"] == 1
        assert saved["aggregate_metrics"]["keyword_recall_baseline"] == 1.0
        assert saved["aggregate_metrics"]["citation_precision"] == 1.0
        assert saved["aggregate_metrics"]["citation_coverage"] == 1.0
        assert saved["aggregate_metrics"]["correct_abstention_rate"] == 1.0
        assert saved["aggregate_metrics"]["false_abstention_rate"] == 0.0
        assert report["question_results"][1]["error"] == "RuntimeError: Simulated API outage"

    def test_hybrid_instrumentation_does_not_double_count_retrieval_latency(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Regression test: nested SemanticRetriever/BM25Retriever calls inside
        HybridRetriever must not double-count retrieval_latency_ms.
        """
        import time

        from evals.evaluate_rag import _instrument_pipeline

        from rag.retrieval import BM25Retriever, HybridRetriever, SemanticRetriever

        sem = MagicMock(spec=SemanticRetriever)
        bm25 = MagicMock(spec=BM25Retriever)

        def _slow_sem(*args, **kwargs):
            time.sleep(0.03)
            return [{"id": "c1", "text": "Text", "metadata": {}, "similarity": 0.9}]

        def _slow_bm25(*args, **kwargs):
            time.sleep(0.03)
            return [
                {
                    "id": "c1",
                    "text": "Text",
                    "metadata": {},
                    "bm25_score": 5.0,
                    "similarity": None,
                }
            ]

        sem.retrieve.side_effect = _slow_sem
        bm25.retrieve.side_effect = _slow_bm25

        pipe = RAGPipeline()
        pipe._retriever = sem
        pipe._bm25_retriever = bm25
        pipe._hybrid_retriever = HybridRetriever(sem, bm25)

        state: dict = {
            "retrieval_latency_ms": 0.0,
            "reranking_latency_ms": 0.0,
            "generation_latency_ms": 0.0,
            "retrieved_chunks": [],
        }
        _instrument_pipeline(pipe, state)

        t0 = time.perf_counter()
        res = pipe._get_hybrid_retriever().retrieve("test", top_k=1)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        assert len(res) == 1
        # Measured retrieval latency must not exceed wall-clock time (no 2x sum)
        assert state["retrieval_latency_ms"] <= wall_ms + 5.0
        assert state["retrieval_latency_ms"] >= 50.0
