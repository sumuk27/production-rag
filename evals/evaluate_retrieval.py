"""
evals/evaluate_retrieval.py — Reproducible retrieval evaluation runner.

Validates the ground-truth evaluation dataset against ChromaDB, runs
SemanticRetriever at top_k=5, computes Recall@5, Precision@5, MRR@5, and
NDCG@5 over answerable questions, and reports unsupported questions
separately.

Usage:
    python evals/evaluate_retrieval.py
    python evals/evaluate_retrieval.py --output evals/semantic_eval_results.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag.embeddings import Embedder
from rag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    SemanticRetriever,
)
from rag.vectorstore import ChromaStore

ALLOWED_CATEGORIES: frozenset[str] = frozenset(
    {"exact_keyword", "named_entity", "paraphrased", "multi_chunk", "unsupported"}
)
DEFAULT_DATASET_PATH = Path("evals/retrieval_eval_dataset.json")
DEFAULT_OUTPUT_PATH = Path("evals/semantic_eval_results.json")
DEFAULT_BASELINE_PATH = Path("evals/semantic_baseline_results.json")


def validate_dataset(
    dataset: dict[str, Any],
    existing_chunk_ids: set[str],
) -> dict[str, Any]:
    """
    Validate dataset structure, ID uniqueness, label consistency, and
    ground-truth chunk existence in ChromaDB.

    Raises:
        ValueError: If any validation check fails.
    """
    questions = dataset.get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty 'questions' list.")

    errors: list[str] = []
    seen_ids: set[str] = set()
    answerable_count = 0
    unsupported_count = 0

    for idx, item in enumerate(questions):
        qid = item.get("id")
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"Question at index {idx} has missing/invalid 'id'.")
            continue

        if qid in seen_ids:
            errors.append(f"Duplicate question ID: '{qid}'.")
        seen_ids.add(qid)

        category = item.get("category")
        if category not in ALLOWED_CATEGORIES:
            errors.append(f"{qid}: invalid category '{category}'.")

        answerable = item.get("answerable")
        if not isinstance(answerable, bool):
            errors.append(f"{qid}: 'answerable' must be a boolean.")
            continue

        rel_ids = item.get("relevant_chunk_ids")
        if not isinstance(rel_ids, list):
            errors.append(f"{qid}: 'relevant_chunk_ids' must be a list.")
            continue

        # Consistency between 'answerable', 'category', and 'relevant_chunk_ids'
        if answerable:
            answerable_count += 1
            if category == "unsupported":
                errors.append(
                    f"{qid}: answerable=True is inconsistent with category='unsupported'."
                )
            if len(rel_ids) == 0:
                errors.append(
                    f"{qid}: answerable question must have at least one relevant chunk ID."
                )
        else:
            unsupported_count += 1
            if category != "unsupported":
                errors.append(
                    f"{qid}: answerable=False must have category='unsupported', got '{category}'."
                )
            if len(rel_ids) != 0:
                errors.append(
                    f"{qid}: unsupported question must have empty relevant_chunk_ids."
                )

        # Verify every ground-truth chunk ID exists in ChromaDB
        for chunk_id in rel_ids:
            if chunk_id not in existing_chunk_ids:
                errors.append(
                    f"{qid}: relevant_chunk_id '{chunk_id}' not found in ChromaDB."
                )

    if errors:
        raise ValueError("Dataset validation failed:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "total_questions": len(questions),
        "answerable_questions": answerable_count,
        "unsupported_questions": unsupported_count,
        "unique_ids": len(seen_ids),
    }


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant chunks retrieved in the top-k results."""
    if not relevant_ids:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & relevant_ids)
    return hits / len(relevant_ids)


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-k retrieved chunks that are relevant."""
    top_slice = retrieved_ids[:k]
    if not top_slice:
        return 0.0
    hits = len(set(top_slice) & relevant_ids)
    return hits / len(top_slice)


def mrr_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Reciprocal rank of the first relevant chunk within top-k."""
    for rank, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Normalized Discounted Cumulative Gain at k with binary relevance."""
    if not relevant_ids:
        return 0.0
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved_ids[:k], start=1)
        if chunk_id in relevant_ids
    )
    ideal_hits = min(k, len(relevant_ids))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    top_k: int = 5,
    retriever_mode: str = "semantic",
) -> dict[str, Any]:
    """Validate the dataset, evaluate the selected retriever, and save JSON results."""
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))

    store = ChromaStore()
    persisted_docs = store.get_all_documents()
    existing_ids = {doc["id"] for doc in persisted_docs}

    validation_summary = validate_dataset(dataset, existing_ids)

    if retriever_mode == "semantic":
        embedder = Embedder()
        semantic_retriever = SemanticRetriever(embedder=embedder, store=store)
        retriever_label = "SemanticRetriever (retrieve_with_deduplication)"
        model_name = embedder.model_name
        score_key = "similarity"
    elif retriever_mode == "bm25":
        bm25_retriever = BM25Retriever(store=store)
        retriever_label = "BM25Retriever (BM25Okapi)"
        model_name = "BM25Okapi"
        score_key = "bm25_score"
    elif retriever_mode == "hybrid":
        embedder = Embedder()
        semantic_retriever = SemanticRetriever(embedder=embedder, store=store)
        bm25_retriever = BM25Retriever(store=store)
        hybrid_retriever = HybridRetriever(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            rrf_k=60,
            semantic_weight=1.0,
            bm25_weight=1.0,
        )
        retriever_label = "HybridRetriever (RRF k=60, weights=1.0/1.0)"
        model_name = f"{embedder.model_name} + BM25Okapi"
        score_key = "rrf_score"
    elif retriever_mode == "hybrid_reranked":
        embedder = Embedder()
        semantic_retriever = SemanticRetriever(embedder=embedder, store=store)
        bm25_retriever = BM25Retriever(store=store)
        hybrid_retriever = HybridRetriever(
            semantic_retriever=semantic_retriever,
            bm25_retriever=bm25_retriever,
            rrf_k=60,
            semantic_weight=1.0,
            bm25_weight=1.0,
        )
        reranker = CrossEncoderReranker()
        t_load_start = time.perf_counter()
        reranker._get_model()
        model_load_time_seconds = round(time.perf_counter() - t_load_start, 4)
        candidate_pool_k = max(top_k * 2, top_k + 5)
        retriever_label = (
            f"HybridRetriever + CrossEncoderReranker (pool={candidate_pool_k})"
        )
        model_name = f"{embedder.model_name} + BM25Okapi + {reranker.model_name}"
        score_key = "reranker_score"
    else:
        raise ValueError(f"Unsupported retriever_mode: '{retriever_mode}'")

    answerable_results: list[dict[str, Any]] = []
    unsupported_results: list[dict[str, Any]] = []
    rerank_latencies_ms: list[float] = []

    for item in dataset["questions"]:
        candidate_recall: float | None = None
        if retriever_mode == "semantic":
            results = semantic_retriever.retrieve_with_deduplication(
                item["question"], top_k=top_k
            )
        elif retriever_mode == "bm25":
            results = bm25_retriever.retrieve(item["question"], top_k=top_k)
        elif retriever_mode == "hybrid":
            results = hybrid_retriever.retrieve(item["question"], top_k=top_k)
        else:
            candidates = hybrid_retriever.retrieve(
                item["question"], top_k=candidate_pool_k
            )
            if item["answerable"]:
                cand_ids = [c["id"] for c in candidates]
                candidate_recall = recall_at_k(
                    cand_ids, set(item["relevant_chunk_ids"]), candidate_pool_k
                )
            t_rerank_start = time.perf_counter()
            results = reranker.rerank(item["question"], candidates, top_k=top_k)
            rerank_latencies_ms.append((time.perf_counter() - t_rerank_start) * 1000.0)

        retrieved_ids = [r["id"] for r in results]
        relevant_ids = set(item["relevant_chunk_ids"])
        top_score = results[0].get(score_key, 0.0) if results else 0.0

        if item["answerable"]:
            r_k = recall_at_k(retrieved_ids, relevant_ids, top_k)
            p_k = precision_at_k(retrieved_ids, relevant_ids, top_k)
            m_k = mrr_at_k(retrieved_ids, relevant_ids, top_k)
            n_k = ndcg_at_k(retrieved_ids, relevant_ids, top_k)
            row: dict[str, Any] = {
                "id": item["id"],
                "category": item["category"],
                "question": item["question"],
                "relevant_chunk_ids": item["relevant_chunk_ids"],
                "retrieved_chunk_ids": retrieved_ids,
                f"top_{score_key}": top_score,
                f"recall_at_{top_k}": round(r_k, 4),
                f"precision_at_{top_k}": round(p_k, 4),
                f"mrr_at_{top_k}": round(m_k, 4),
                f"ndcg_at_{top_k}": round(n_k, 4),
            }
            if candidate_recall is not None:
                row["candidate_pool_recall"] = round(candidate_recall, 4)
            answerable_results.append(row)
        else:
            unsupported_results.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "relevant_chunk_ids": [],
                    "retrieved_chunk_ids": retrieved_ids,
                    f"top_{score_key}": top_score,
                    "note": (
                        "No relevant supporting chunks exist; "
                        "excluded from answerable retrieval metrics."
                    ),
                }
            )

    n = len(answerable_results)
    cat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable_results:
        cat_groups[r["category"]].append(r)

    category_metrics = {
        cat: {
            "num_questions": len(rows),
            f"recall_at_{top_k}": round(
                sum(r[f"recall_at_{top_k}"] for r in rows) / len(rows), 4
            ),
            f"precision_at_{top_k}": round(
                sum(r[f"precision_at_{top_k}"] for r in rows) / len(rows), 4
            ),
            f"mrr_at_{top_k}": round(
                sum(r[f"mrr_at_{top_k}"] for r in rows) / len(rows), 4
            ),
            f"ndcg_at_{top_k}": round(
                sum(r[f"ndcg_at_{top_k}"] for r in rows) / len(rows), 4
            ),
        }
        for cat, rows in cat_groups.items()
    }

    summary: dict[str, Any] = {
        "dataset_version": dataset.get("dataset_name", "unknown"),
        "retriever": retriever_label,
        "model_name": model_name,
        "collection_name": store.collection_name,
        "total_chunks": store.count(),
        "top_k": top_k,
        "validation": validation_summary,
        "total_questions": len(dataset["questions"]),
        "answerable_questions": n,
        "unsupported_questions": len(unsupported_results),
        "metrics": {
            f"recall_at_{top_k}": round(
                sum(r[f"recall_at_{top_k}"] for r in answerable_results) / n, 4
            ),
            f"precision_at_{top_k}": round(
                sum(r[f"precision_at_{top_k}"] for r in answerable_results) / n, 4
            ),
            f"mrr_at_{top_k}": round(
                sum(r[f"mrr_at_{top_k}"] for r in answerable_results) / n, 4
            ),
            f"ndcg_at_{top_k}": round(
                sum(r[f"ndcg_at_{top_k}"] for r in answerable_results) / n, 4
            ),
        },
        "category_metrics": category_metrics,
        "answerable_results": answerable_results,
        "unsupported_results": unsupported_results,
    }

    if retriever_mode == "hybrid_reranked":
        summary["reranker_stats"] = {
            "candidate_pool_size": candidate_pool_k,
            "candidate_pool_recall": round(
                sum(r["candidate_pool_recall"] for r in answerable_results) / n, 4
            ),
            "model_load_time_seconds": model_load_time_seconds,
            "avg_rerank_latency_ms": round(
                sum(rerank_latencies_ms) / len(rerank_latencies_ms), 2
            ),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate dataset and run reproducible retrieval evaluation."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retriever",
        choices=["semantic", "bm25", "hybrid", "hybrid_reranked"],
        default="semantic",
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    args = parser.parse_args()

    default_outputs = {
        "semantic": DEFAULT_OUTPUT_PATH,
        "bm25": Path("evals/bm25_eval_results.json"),
        "hybrid": Path("evals/hybrid_eval_results.json"),
        "hybrid_reranked": Path("evals/hybrid_reranked_eval_results.json"),
    }
    output_path = args.output or default_outputs[args.retriever]

    summary = run_evaluation(
        dataset_path=args.dataset,
        output_path=output_path,
        top_k=args.top_k,
        retriever_mode=args.retriever,
    )

    print("Dataset Validation:", json.dumps(summary["validation"], indent=2))
    print(f"Retriever ({args.retriever}) Metrics:", json.dumps(summary["metrics"], indent=2))
    print(
        f"Category ({args.retriever}) Metrics:",
        json.dumps(summary["category_metrics"], indent=2),
    )
    if "reranker_stats" in summary:
        print("Reranker Stats:", json.dumps(summary["reranker_stats"], indent=2))
    top_score_key = {
        "semantic": "top_similarity",
        "bm25": "top_bm25_score",
        "hybrid": "top_rrf_score",
        "hybrid_reranked": "top_reranker_score",
    }[args.retriever]
    print(
        f"Unsupported questions ({summary['unsupported_questions']}):",
        [
            {"id": u["id"], top_score_key: u[top_score_key]}
            for u in summary["unsupported_results"]
        ],
    )

    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        b_metrics = baseline.get("metrics", {})
        c_metrics = summary["metrics"]
        diffs = {
            key: (b_metrics.get(key), c_metrics.get(key))
            for key in ("recall_at_5", "mrr_at_5", "ndcg_at_5")
            if b_metrics.get(key) != c_metrics.get(key)
        }
        if diffs:
            print("Differences vs baseline:", diffs)
        else:
            print("Exact match with baseline Recall@5, MRR@5, and NDCG@5.")


if __name__ == "__main__":
    main()
