"""
evals/evaluate_rag.py — End-to-end RAG pipeline evaluation runner.

Evaluates the complete RAGPipeline (retrieval, optional reranking, Gemini
answer generation, citation validation, and abstention) against
`evals/rag_eval_dataset.json` across `semantic`, `bm25`, `hybrid`, and
`hybrid_reranked` modes.

Usage:
    python evals/evaluate_rag.py --mode hybrid_reranked
    python evals/evaluate_rag.py --mode semantic --limit 3
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag.config import settings
from rag.generation.answerer import (
    _CITATION_NUMBER_RE,
    _CITATION_RE,
    INSUFFICIENT_EVIDENCE_MESSAGE,
)
from rag.pipeline import RAGPipeline

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {
        "direct_factual",
        "exact_keyword",
        "named_entity",
        "paraphrased",
        "multi_chunk",
        "multi_document",
        "partial_information",
        "unsupported",
    }
)
ALLOWED_MODES: frozenset[str] = frozenset(
    {"semantic", "bm25", "hybrid", "hybrid_reranked"}
)
DEFAULT_DATASET_PATH = Path("evals/rag_eval_dataset.json")
PROMPT_VERSION = "qa_prompt_v1"

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation, and collapse whitespace."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def compute_normalized_exact_match(answer: str, expected_answer: str) -> float:
    """Return 1.0 if normalized answer equals normalized expected_answer, else 0.0."""
    if not expected_answer.strip():
        return 0.0
    return 1.0 if normalize_text(answer) == normalize_text(expected_answer) else 0.0


def compute_keyword_recall(answer: str, required_keywords: list[str]) -> float | None:
    """
    Transparent heuristic baseline: fraction of required keywords present in
    the normalized answer. This is NOT equivalent to semantic correctness.
    """
    if not required_keywords:
        return None
    norm_answer = normalize_text(answer)
    hits = sum(
        1 for kw in required_keywords if normalize_text(kw) in norm_answer
    )
    return round(hits / len(required_keywords), 4)


def is_abstention(answer: str) -> bool:
    """Return True when the generated answer abstains due to insufficient evidence."""
    norm_answer = normalize_text(answer)
    norm_default = normalize_text(INSUFFICIENT_EVIDENCE_MESSAGE)
    return (
        norm_default in norm_answer
        or "don t have enough information" in norm_answer
        or "do not have enough information" in norm_answer
    )


def extract_citations(
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[list[int], list[int], list[str]]:
    """
    Extract 1-based citation numbers from `answer` and map valid citations
    to retrieved chunk IDs.

    Returns:
        (valid_citations, invalid_citations, cited_chunk_ids)
    """
    cited_numbers = {
        int(num)
        for block in _CITATION_RE.findall(answer)
        for num in _CITATION_NUMBER_RE.findall(block)
    }
    available = set(range(1, len(retrieved_chunks) + 1))
    valid = sorted(cited_numbers & available)
    invalid = sorted(cited_numbers - available)
    cited_chunk_ids = [str(retrieved_chunks[n - 1]["id"]) for n in valid]
    return valid, invalid, cited_chunk_ids


def compute_citation_metrics(
    valid_citations: list[int],
    invalid_citations: list[int],
    cited_chunk_ids: list[str],
    expected_citation_ids: list[str],
    answerable: bool,
) -> dict[str, float | None]:
    """Compute per-question citation precision, coverage, and invalid citation rate."""
    total_refs = len(valid_citations) + len(invalid_citations)
    invalid_rate = (len(invalid_citations) / total_refs) if total_refs > 0 else 0.0

    expected_set = set(expected_citation_ids)
    cited_set = set(cited_chunk_ids)

    if cited_set:
        precision: float | None = len(cited_set & expected_set) / len(cited_set)
    else:
        precision = 0.0 if answerable else None

    if answerable and expected_set:
        coverage: float | None = len(cited_set & expected_set) / len(expected_set)
    else:
        coverage = None

    return {
        "citation_precision": round(precision, 4) if precision is not None else None,
        "citation_coverage": round(coverage, 4) if coverage is not None else None,
        "invalid_citation_rate": round(invalid_rate, 4),
    }


def validate_rag_dataset(
    dataset: dict[str, Any],
    existing_chunk_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Validate end-to-end RAG evaluation dataset integrity."""
    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty 'questions' list.")

    errors: list[str] = []
    seen_ids: set[str] = set()
    answerable_count = 0
    unsupported_count = 0

    for idx, item in enumerate(questions):
        qid = item.get("question_id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"Question at index {idx} has missing/invalid 'question_id'.")
            continue

        if qid in seen_ids:
            errors.append(f"Duplicate question_id: '{qid}'.")
        seen_ids.add(qid)

        cat = item.get("category")
        if cat not in ALLOWED_CATEGORIES:
            errors.append(f"{qid}: invalid category '{cat}'.")

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            errors.append(f"{qid}: 'answerable' must be a boolean.")
            continue

        rel_ids = item.get("relevant_chunk_ids")
        exp_cit_ids = item.get("expected_citation_ids")
        if not isinstance(rel_ids, list) or not isinstance(exp_cit_ids, list):
            errors.append(
                f"{qid}: 'relevant_chunk_ids' and 'expected_citation_ids' must be lists."
            )
            continue

        if not isinstance(item.get("expected_answer"), str) or not item["expected_answer"].strip():
            errors.append(f"{qid}: 'expected_answer' must be a non-empty string.")

        if answerable:
            answerable_count += 1
            if cat == "unsupported":
                errors.append(f"{qid}: answerable=True cannot use category='unsupported'.")
            if not rel_ids:
                errors.append(f"{qid}: answerable question must have relevant_chunk_ids.")
        else:
            unsupported_count += 1
            if cat != "unsupported":
                errors.append(f"{qid}: answerable=False must use category='unsupported'.")
            if rel_ids or exp_cit_ids:
                errors.append(
                    f"{qid}: unsupported question must have empty chunk and citation IDs."
                )

        if existing_chunk_ids is not None:
            for cid in set(rel_ids) | set(exp_cit_ids):
                if cid not in existing_chunk_ids:
                    errors.append(f"{qid}: chunk ID '{cid}' not found in ChromaDB.")

    if errors:
        raise ValueError("RAG dataset validation failed:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "total_questions": len(questions),
        "answerable_questions": answerable_count,
        "unsupported_questions": unsupported_count,
    }


def validate_judge_model(judge_model: str | None, generation_model: str) -> None:
    """Ensure an optional LLM-as-judge is distinct from the generation model."""
    if judge_model and judge_model.strip() == generation_model.strip():
        raise ValueError(
            "LLM-as-judge model must be separate from the generation model "
            f"('{generation_model}')."
        )


def _instrument_pipeline(
    pipeline: RAGPipeline,
    state: dict[str, Any],
) -> None:
    """
    Wrap pipeline retrieval/reranking/generation accessors on this instance
    to capture exact retrieved chunks and per-stage timings without modifying
    production pipeline logic.
    """
    orig_get_sem = pipeline._get_retriever
    orig_get_bm25 = pipeline._get_bm25_retriever
    orig_get_hyb = pipeline._get_hybrid_retriever
    orig_get_rerank = pipeline._get_reranker
    orig_get_ans = pipeline._get_answerer

    wrapped: set[str] = set()

    def _wrap_retriever(name: str, getter: Callable[[], Any]) -> Any:
        inst = getter()
        if name not in wrapped:
            wrapped.add(name)
            for method_name in ("retrieve", "retrieve_with_deduplication"):
                if hasattr(inst, method_name):
                    orig_fn = getattr(inst, method_name)

                    def _timed(*args: Any, _orig: Any = orig_fn, **kwargs: Any) -> Any:
                        # Guard against nested retriever calls (e.g. HybridRetriever
                        # calling SemanticRetriever and BM25Retriever) so retrieval
                        # latency and retrieved_chunks are only recorded once at the
                        # outermost call.
                        depth = state.get("_ret_depth", 0)
                        state["_ret_depth"] = depth + 1
                        t0 = time.perf_counter()
                        try:
                            res = _orig(*args, **kwargs)
                        finally:
                            state["_ret_depth"] = depth
                        if depth == 0:
                            state["retrieval_latency_ms"] += (
                                time.perf_counter() - t0
                            ) * 1000.0
                            state["retrieved_chunks"] = res
                        return res

                    setattr(inst, method_name, _timed)
        return inst

    def _wrap_reranker() -> Any:
        inst = orig_get_rerank()
        if "reranker" not in wrapped:
            wrapped.add("reranker")
            orig_rerank = inst.rerank

            def _timed_rerank(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                res = orig_rerank(*args, **kwargs)
                state["reranking_latency_ms"] += (
                    time.perf_counter() - t0
                ) * 1000.0
                state["retrieved_chunks"] = res
                return res

            inst.rerank = _timed_rerank
        return inst

    def _wrap_answerer() -> Any:
        inst = orig_get_ans()
        if "answerer" not in wrapped:
            wrapped.add("answerer")
            orig_answer = inst.answer

            def _timed_answer(
                question: str,
                retrieved_chunks: list[dict[str, Any]],
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                state["retrieved_chunks"] = retrieved_chunks
                t0 = time.perf_counter()
                res = orig_answer(question, retrieved_chunks, *args, **kwargs)
                state["generation_latency_ms"] += (
                    time.perf_counter() - t0
                ) * 1000.0
                return res

            inst.answer = _timed_answer
        return inst

    pipeline._get_retriever = lambda: _wrap_retriever("sem", orig_get_sem)  # type: ignore[method-assign]
    pipeline._get_bm25_retriever = lambda: _wrap_retriever("bm25", orig_get_bm25)  # type: ignore[method-assign]
    pipeline._get_hybrid_retriever = lambda: _wrap_retriever("hyb", orig_get_hyb)  # type: ignore[method-assign]
    pipeline._get_reranker = _wrap_reranker  # type: ignore[method-assign]
    pipeline._get_answerer = _wrap_answerer  # type: ignore[method-assign]


def evaluate_pipeline(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    mode: str = "semantic",
    top_k: int = 5,
    output_path: Path | None = None,
    pipeline: RAGPipeline | None = None,
    limit: int | None = None,
    manual_labels: dict[str, dict[str, float]] | None = None,
    judge: Callable[[dict[str, Any]], dict[str, float]] | None = None,
    judge_model: str | None = None,
) -> dict[str, Any]:
    """
    Run end-to-end RAG evaluation through RAGPipeline and save JSON results.
    """
    if mode not in ALLOWED_MODES:
        raise ValueError(f"Unsupported mode: '{mode}'. Choose from {sorted(ALLOWED_MODES)}")

    validate_judge_model(judge_model, settings.gemini_model_name)

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    pipe = pipeline or RAGPipeline()

    store = pipe._get_store()
    existing_ids = {doc["id"] for doc in store.get_all_documents()}
    validation = validate_rag_dataset(dataset, existing_ids)

    questions = dataset["questions"][:limit] if limit is not None else dataset["questions"]

    pipeline_mode = "hybrid" if mode == "hybrid_reranked" else mode
    use_reranking = mode == "hybrid_reranked"

    state: dict[str, Any] = {
        "retrieval_latency_ms": 0.0,
        "reranking_latency_ms": 0.0,
        "generation_latency_ms": 0.0,
        "retrieved_chunks": [],
    }
    _instrument_pipeline(pipe, state)

    question_results: list[dict[str, Any]] = []
    manual_labels = manual_labels or {}

    for item in questions:
        qid = item["question_id"]
        state["retrieval_latency_ms"] = 0.0
        state["reranking_latency_ms"] = 0.0
        state["generation_latency_ms"] = 0.0
        state["retrieved_chunks"] = []

        t_total_start = time.perf_counter()
        error_msg: str | None = None
        generated_answer = ""
        model_used = settings.gemini_model_name

        try:
            response = pipe.query(
                item["question"],
                top_k=top_k,
                retrieval_mode=pipeline_mode,
                reranking=use_reranking,
            )
            generated_answer = response.answer
            model_used = response.model or settings.gemini_model_name
        except Exception as exc:  # noqa: BLE001
            error_msg = f"{type(exc).__name__}: {exc}"

        total_latency_ms = (time.perf_counter() - t_total_start) * 1000.0
        retrieved_chunks = state["retrieved_chunks"]
        retrieved_chunk_ids = [str(c["id"]) for c in retrieved_chunks]

        valid_cit, invalid_cit, cited_chunk_ids = extract_citations(
            generated_answer, retrieved_chunks
        )
        cit_metrics = compute_citation_metrics(
            valid_cit,
            invalid_cit,
            cited_chunk_ids,
            item["expected_citation_ids"],
            item["answerable"],
        )

        abstained = is_abstention(generated_answer) if error_msg is None else False
        kw_recall = compute_keyword_recall(
            generated_answer, item.get("required_keywords", [])
        )
        exact_match = compute_normalized_exact_match(
            generated_answer, item["expected_answer"]
        )

        manual = manual_labels.get(qid, {})
        judge_scores: dict[str, float] = {}
        if judge is not None and error_msg is None:
            judge_scores = judge(
                {
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                    "generated_answer": generated_answer,
                    "retrieved_chunks": retrieved_chunks,
                }
            )

        question_results.append(
            {
                "question_id": qid,
                "category": item["category"],
                "answerable": item["answerable"],
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "generated_answer": generated_answer,
                "error": error_msg,
                "retrieved_chunk_ids": retrieved_chunk_ids,
                "valid_citation_numbers": valid_cit,
                "invalid_citation_numbers": invalid_cit,
                "cited_chunk_ids": cited_chunk_ids,
                "abstained": abstained,
                "keyword_recall": kw_recall,
                "normalized_exact_match": exact_match,
                "manual_correctness": manual.get("correctness"),
                "manual_faithfulness": manual.get("faithfulness"),
                "manual_relevance": manual.get("relevance"),
                "unsupported_claim_rate": manual.get("unsupported_claim_rate"),
                "judge_faithfulness": judge_scores.get("faithfulness"),
                "judge_relevance": judge_scores.get("relevance"),
                **cit_metrics,
                "latency_ms": {
                    "retrieval": round(state["retrieval_latency_ms"], 2),
                    "reranking": round(state["reranking_latency_ms"], 2),
                    "generation": round(state["generation_latency_ms"], 2),
                    "total": round(total_latency_ms, 2),
                },
            }
        )

    aggregates = _compute_aggregates(question_results)

    resolved_output = output_path or Path(f"evals/rag_{mode}_results.json")
    report: dict[str, Any] = {
        "dataset_version": dataset.get("dataset_name", "unknown"),
        "evaluation_timestamp": datetime.now(UTC).isoformat(),
        "retrieval_config": {
            "mode": mode,
            "pipeline_mode": pipeline_mode,
            "reranking_enabled": use_reranking,
            "top_k": top_k,
            "embedding_model": settings.embedding_model_name,
            "reranker_model": settings.reranker_model_name if use_reranking else None,
        },
        "generation_model": model_used,
        "judge_model": judge_model,
        "prompt_version": PROMPT_VERSION,
        "validation": validation,
        "aggregate_metrics": aggregates,
        "question_results": question_results,
    }

    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    resolved_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _compute_aggregates(results: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in results if r["answerable"] and r["error"] is None]
    unsupported = [r for r in results if not r["answerable"] and r["error"] is None]
    errors = sum(1 for r in results if r["error"] is not None)

    correct_abstention = (
        round(sum(1 for r in unsupported if r["abstained"]) / len(unsupported), 4)
        if unsupported
        else None
    )
    unsupported_answer_rate = (
        round(1.0 - correct_abstention, 4)
        if correct_abstention is not None
        else None
    )
    false_abstention = (
        round(sum(1 for r in answerable if r["abstained"]) / len(answerable), 4)
        if answerable
        else None
    )

    return {
        "total_evaluated": len(results),
        "errors": errors,
        "answerable_count": len(answerable),
        "unsupported_count": len(unsupported),
        "keyword_recall_baseline": _mean([r["keyword_recall"] for r in answerable]),
        "normalized_exact_match": _mean(
            [r["normalized_exact_match"] for r in answerable]
        ),
        "manual_correctness": _mean([r["manual_correctness"] for r in answerable]),
        "manual_faithfulness": _mean([r["manual_faithfulness"] for r in answerable]),
        "manual_relevance": _mean([r["manual_relevance"] for r in answerable]),
        "judge_faithfulness": _mean([r["judge_faithfulness"] for r in answerable]),
        "judge_relevance": _mean([r["judge_relevance"] for r in answerable]),
        "citation_precision": _mean([r["citation_precision"] for r in answerable]),
        "citation_coverage": _mean([r["citation_coverage"] for r in answerable]),
        "invalid_citation_rate": _mean(
            [r["invalid_citation_rate"] for r in results if r["error"] is None]
        ),
        "unsupported_claim_rate": _mean(
            [r["unsupported_claim_rate"] for r in answerable]
        ),
        "correct_abstention_rate": correct_abstention,
        "unsupported_answer_rate": unsupported_answer_rate,
        "false_abstention_rate": false_abstention,
        "avg_latency_ms": {
            "retrieval": _mean([r["latency_ms"]["retrieval"] for r in results]),
            "reranking": _mean([r["latency_ms"]["reranking"] for r in results]),
            "generation": _mean([r["latency_ms"]["generation"] for r in results]),
            "total": _mean([r["latency_ms"]["total"] for r in results]),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end RAG evaluation through RAGPipeline."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument(
        "--mode",
        choices=sorted(ALLOWED_MODES),
        default="semantic",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    report = evaluate_pipeline(
        dataset_path=args.dataset,
        mode=args.mode,
        top_k=args.top_k,
        output_path=args.output,
        limit=args.limit,
    )
    print(
        f"Mode={args.mode} | Aggregate Metrics:",
        json.dumps(report["aggregate_metrics"], indent=2),
    )


if __name__ == "__main__":
    main()
