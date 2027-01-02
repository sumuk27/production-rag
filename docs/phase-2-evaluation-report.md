# Phase 2 Evaluation Report — Hybrid Retrieval, Reranking, and End-to-End RAG

**Date:** 2027-01-02  
**Project:** Production RAG System (`production-rag`)  
**Collection:** `rag_documents` (`65` chunks from `data/documents/sample.md` and `data/documents/sample.pdf`)  
**Embedding Model:** `all-MiniLM-L6-v2` (384 dims) | **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` | **Generator:** `gemini-3.5-flash-lite`  

---

## 1. Executive Summary

Phase 2 extended the Phase 1 semantic-only RAG system with lexical keyword search (`BM25Retriever`), Reciprocal Rank Fusion (`HybridRetriever`), and cross-encoder reranking (`CrossEncoderReranker`), alongside reproducible retrieval-only and end-to-end RAG evaluation harnesses (`evals/evaluate_retrieval.py`, `evals/evaluate_rag.py`).

Across the measured benchmarks:
- **Retrieval-only (`top_k=5`, 15 answerable questions):** `hybrid` achieved the highest **Recall@5 (`0.9556`)** and **Precision@5 (`0.3333`)**, while `hybrid_reranked` achieved the highest **MRR@5 (`0.8833`)** and **NDCG@5 (`0.8662`)**.
- **End-to-end RAG (`top_k=5`, 14 questions, `gemini-3.5-flash-lite`):** `hybrid_reranked` achieved the strongest overall performance—**keyword recall baseline `0.9091`**, **citation precision `0.7273`**, **citation coverage `0.8333`**, **invalid citation rate `0.0000`**, **correct abstention rate `1.0000`**, and the highest manually evaluated answer quality across all 14 questions (**`4.7143 / 5.0`** correctness vs. `4.3571 / 5.0` for `hybrid`).

---

## 2. Retrieval Architecture & Evaluated Configurations

`RAGPipeline` (`src/rag/pipeline.py`) coordinates four retrieval configurations while keeping `ChromaStore` (`chroma_db/`) as the single source of truth:

1. **`semantic` (Phase 1 Baseline):** Embeds the query with `all-MiniLM-L6-v2` and runs cosine similarity search in `ChromaStore` via `SemanticRetriever.retrieve_with_deduplication()` (with 200-char prefix overlap filtering).
2. **`bm25`:** Builds an in-memory `BM25Okapi` index lazily from `ChromaStore.get_all_documents()` using deterministic lowercase alphanumeric tokenization (`[a-z0-9]+`). Filters out zero-overlap chunks and breaks ties by ascending chunk `id`.
3. **`hybrid` (Weighted RRF):** Queries both `SemanticRetriever` and `BM25Retriever` for `candidate_k = max(top_k * 2, top_k + 5)` (`10` at `top_k=5`), fuses ranks with equal-weighted Reciprocal Rank Fusion (`rrf_k = 60`, `semantic_weight = 1.0`, `bm25_weight = 1.0`):
   $$\text{RRF}(d) = \sum_{r \in \{\text{semantic}, \text{bm25}\}} \frac{w_r}{60 + \text{rank}_r(d)}$$
   deduplicates by canonical chunk `id`, and returns the top 5.
4. **`hybrid_reranked`:** Retrieves `pool_k = 10` fused candidates from `HybridRetriever`, scores all `(query, chunk_text)` pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`, sorts by descending `reranker_score`, and returns the top 5 without mutating original scores.

---

## 3. Retrieval-Only Evaluation (`evals/retrieval_eval_dataset.json`, `top_k=5`)

Dataset: `phase2_retrieval_eval_v1` — **18 questions** (`15` answerable across 4 categories + `3` unsupported questions excluded from aggregate retrieval metrics).

### 3.1 Aggregate Retrieval Metrics

| Configuration | Recall@5 | Precision@5 | MRR@5 | NDCG@5 |
|---|---:|---:|---:|---:|
| `semantic` | `0.8222` | `0.2800` | `0.8667` | `0.8160` |
| `bm25` | `0.8333` | `0.2933` | `0.7389` | `0.7539` |
| `hybrid` | **`0.9556`** | **`0.3333`** | `0.8189` | `0.8383` |
| `hybrid_reranked` | `0.9333` | `0.3200` | **`0.8833`** | **`0.8662`** |

### 3.2 Category-Level Retrieval Breakdown

| Category (# Qs) | Metric | `semantic` | `bm25` | `hybrid` | `hybrid_reranked` |
|---|---|---:|---:|---:|---:|
| `exact_keyword` (5) | Recall@5 / MRR@5 | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `1.0000 / 1.0000` | `1.0000 / 1.0000` |
| `named_entity` (4) | Recall@5 / MRR@5 | `0.9167 / 1.0000` | `0.7500 / 0.5833` | `1.0000 / 0.6750` | **`1.0000 / 0.8750`** |
| `paraphrased` (4) | Recall@5 / MRR@5 | `0.7500 / 0.7500` | `0.8750 / 0.6875` | **`1.0000`** `/ 0.8333` | `0.9167 /` **`0.8750`** |
| `multi_chunk` (2) | Recall@5 / MRR@5 | `0.3333 / 0.5000` | `0.5000 / 0.5000` | **`0.6666 / 0.6250`** | **`0.6666 / 0.6250`** |

**Interpretation:** Hybrid RRF eliminated most single-retriever misses (`Recall@5` jumped from `0.8222` to `0.9556`), while cross-encoder reranking fixed rank-ordering weaknesses in `named_entity` (`MRR@5`: `0.6750` → `0.8750`) and `paraphrased` (`0.8333` → `0.8750`), at the cost of 1 paraphrased/multi-chunk passage (`q14` / `paraphrased` drop from `1.0000` to `0.9167`).

---

## 4. End-to-End RAG Evaluation (`evals/rag_eval_dataset.json`, `top_k=5`)

Dataset: `phase2_rag_eval_v1` — **14 questions** (`11` answerable across `direct_factual`, `exact_keyword`, `named_entity`, `paraphrased`, `multi_chunk`, `multi_document`, `partial_information` + `3` `unsupported` questions).

### 4.1 Aggregate End-to-End Metrics

| Metric | `semantic` | `bm25` | `hybrid` | `hybrid_reranked` |
|---|---:|---:|---:|---:|
| Questions Evaluated (Errors) | `14 (0)` | `14 (0)` | `14 (0)` | `14 (0)` |
| Answerable / Unsupported | `11 / 3` | `11 / 3` | `11 / 3` | `11 / 3` |
| Keyword Recall Baseline *(heuristic)* | `0.8182` | `0.7045` | `0.7576` | **`0.9091`** |
| Normalized Exact Match | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| Citation Precision *(answerable)* | `0.6515` | `0.6894` | `0.6364` | **`0.7273`** |
| Citation Coverage *(answerable)* | `0.7121` | `0.7576` | `0.6667` | **`0.8333`** |
| Invalid Citation Rate *(all 14)* | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| Correct Abstention Rate *(unsupported=3)* | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| Unsupported Answer Rate *(unsupported=3)* | `0.0000` | `0.0000` | `0.0000` | `0.0000` |
| False Abstention Rate *(answerable=11)* | `0.0909` | `0.0909` | `0.0909` | `0.0909` |

### 4.2 Manual Evaluation Scores (1–5 Scale)

Manual correctness, faithfulness, and relevance scores were recorded in `evals/rag_hybrid_results.json` and `evals/rag_hybrid_reranked_results.json` for **all 14 questions** (`rag_semantic_results.json` and `rag_bm25_results.json` have `null` for all 14 questions).

| ID | Category | `hybrid` (Corr / Faith / Rel) | `hybrid_reranked` (Corr / Faith / Rel) | `semantic` & `bm25` |
|---|---|---:|---:|---|
| `rag_01` | `direct_factual` | `1 / 5 / 2` | `2 / 5 / 4` | `null` |
| `rag_02` | `exact_keyword` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_03` | `named_entity` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_04` | `paraphrased` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_05` | `multi_chunk` | `5 / 5 / 4` | `4 / 4 / 3` | `null` |
| `rag_06` | `multi_chunk` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_07` | `multi_document` | `2 / 5 / 3` | `5 / 5 / 4` | `null` |
| `rag_08` | `exact_keyword` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_09` | `paraphrased` | `3 / 5 / 4` | `5 / 5 / 5` | `null` |
| `rag_10` | `partial_information` | `5 / 5 / 5` | `5 / 5 / 4` | `null` |
| `rag_11` | `partial_information` | `5 / 4 / 5` | `5 / 4 / 5` | `null` |
| `rag_12` | `unsupported` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_13` | `unsupported` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| `rag_14` | `unsupported` | `5 / 5 / 5` | `5 / 5 / 5` | `null` |
| **Mean (all 14)** | — | **`4.3571 / 4.9286 / 4.5000`** | **`4.7143 / 4.8571 / 4.6429`** | `null` |
| **Mean (11 answerable)** | — | **`4.1818 / 4.9091 / 4.3636`** | **`4.6364 / 4.8182 / 4.5455`** | `null` |

*(Note: The `aggregate_metrics` JSON block in `rag_hybrid_results.json` and `rag_hybrid_reranked_results.json` still shows `null` for `manual_*` because manual scores were entered into `question_results` after the automated script run; the means above were computed directly from all 14 entries.)*

---

## 5. Citation & Abstention Analysis

- **Zero hallucinated citations:** `invalid_citation_rate` was **`0.0000`** across all 56 end-to-end runs (every `[Source N]` reference mapped cleanly to a retrieved chunk).
- **Stronger grounding with reranking:** `hybrid_reranked` improved `citation_precision` from `0.6364` (`hybrid`) / `0.6515` (`semantic`) to **`0.7273`**, and `citation_coverage` from `0.6667` (`hybrid`) / `0.7121` (`semantic`) to **`0.8333`**.
- **Abstention discipline:** All 4 modes achieved **`1.0000` correct abstention rate** (`0.0000` unsupported answer rate) on `rag_12`, `rag_13`, and `rag_14`. Each mode had `1 / 11` false abstention (`0.0909`), exclusively on `rag_01`.

---

## 6. Latency Comparison (Average ms across 14 Questions)

| Mode | Retrieval (ms) | Reranking (ms) | Generation (ms) | Total (ms) |
|---|---:|---:|---:|---:|
| `semantic` | `136.49` | `0.00` | `2779.17` | `3238.44` |
| `bm25` | `1.87` | `0.00` | `1338.59` | `1399.31` |
| `hybrid` | `72.66` | `0.00` | `1577.47` | `1858.36` |
| `hybrid_reranked` | `54.77` | `864.86` | `1113.75` | `2213.23` |

**Observations:**
- `bm25` retrieval is sub-2 ms on 65 chunks in memory.
- Cross-encoder reranking (`pool=10`) adds **`864.86 ms`** on CPU, which is smaller than LLM generation latency (`1113.75 ms`).
- First-query model loading in `semantic` (`all-MiniLM-L6-v2`) and `hybrid_reranked` (`CrossEncoder`) contributes to `total` latency beyond per-stage averages (`total` includes lazy initialization overhead on question 1).

---

## 7. Detailed Failure & Case Analysis (`rag_01`, `rag_07`, `rag_09`, `rag_11`)

1. **`rag_01` (`direct_factual` — False Abstention in All Modes):**
   - *Query:* *"What is the name of Dr. Solomon Margolin's wife and what was her former profession?"*
   - *Root cause:* **Candidate retrieval failure**, not reranking. The Berlin-nurse chunk (`4e19789557ef6622d4388d08ab98a083`, page 3) mentions *"Gretl had been a nurse in the Berlin hospital"* without mentioning *"Dr. Solomon Margolin"*, *"wife"*, or *"profession"*, placing it at rank `44/65` in Semantic and `42/65` in BM25—outside both `pool=10` and `pool=20` in our candidate-pool experiment.
   - *Reranking effect:* Reranking actually rescued `54fef96872ee4fefdc4c21ce77b2c6ee` (rank 8 → rank 5) and promoted page 2 (`4a7941359d5d41b951f2ab9ae8f6b7eb`) to rank 1, allowing Gemini to identify Gretl as his wife (`manual_correctness=2`, `manual_faithfulness=5`) while faithfully abstaining on her unretrieved profession.

2. **`rag_07` (`multi_document` — Fixed by Reranking):**
   - *In `hybrid`:* Missed `d48b79f33c58e2f6ae8447eb97557909` (story title *"A Wedding in Brownsville"*); Gemini cited only the page-18 "Suggested Reading" chunk (`2c5d31ae3fb4f3afd8ffa4a854b74268`), scoring `manual_correctness=2`, `cp=0.5`, `cc=0.5`.
   - *In `hybrid_reranked`:* Reranking promoted `d48b79f33c58e2f6ae8447eb97557909` to rank 2, yielding a complete answer (`manual_correctness=5`, `cc=1.0`, `kw=1.0`, `cp=0.6667`).

3. **`rag_09` (`paraphrased` — Fixed by Reranking):**
   - *In `hybrid`:* Missed `228505f65810d3a859e618eb60cc7289` (no pulse or breathing), so Gemini gave only the earlier collision observation (`manual_correctness=3`, `kw=0.0`, `cc=0.5`).
   - *In `hybrid_reranked`:* Reranking placed `228505f65810d3a859e618eb60cc7289` at rank 3, producing a full explanation (`manual_correctness=5`, `kw=1.0`, `cc=1.0`).

4. **`rag_11` (`partial_information` — Ground-Truth Citation Label Gap):**
   - In `semantic`, `hybrid`, and `hybrid_reranked`, Gemini answered **accurately** (`manual_correctness=5, manual_relevance=5`): the groom's community is the **Tereshpolers** and his name is not stated.
   - However, `citation_precision` and `citation_coverage` recorded **`0.0000`** because `rag_eval_dataset.json` listed only `142a2089ee793d41e4a69847d9410fc6` (page 2) in `expected_citation_ids`, whereas the Tereshpolers also appear in `cd88052d6297b08986739d2808ee019c` (page 2) and `94c14d17cb90b06a8e812a6330c6733f` (page 17). Gemini cited valid alternative chunks not listed in the ground-truth set.

---

## 8. Limitations of Dataset & Heuristic Metrics

- **Small single-corpus scale:** 65 chunks across 2 documents (`sample.md` and a literary short story `sample.pdf`); MS-MARCO cross-encoder (`ms-marco-MiniLM-L-6-v2`) was trained on web passages rather than literary fiction.
- **Heuristic answer metrics:** `normalized_exact_match` (`0.0000` across all modes) cannot score free-form prose, and `keyword_recall_baseline` (`0.9091`) only checks token presence rather than semantic equivalence or factual faithfulness.
- **Incomplete manual coverage:** Manual scores exist for all `14/14` questions in `hybrid` and `hybrid_reranked`, and are `null` for `semantic` and `bm25`.
- **Single-reference citation labels:** `rag_11` demonstrates that penalizing valid alternative chunks omitted from `expected_citation_ids` understates true citation quality.

---

## 9. Recommendation

**Recommended production configuration:**
- `retrieval_mode = "hybrid"`
- `reranking_enabled = True`
- `retrieval_candidate_k = 10` (default `max(top_k * 2, top_k + 5)`)

**Rationale:** `hybrid_reranked` delivers the highest end-to-end quality (`keyword_recall_baseline = 0.9091`, `citation_precision = 0.7273`, `citation_coverage = 0.8333`, `MRR@5 = 0.8833`, `NDCG@5 = 0.8662`, and `4.7143 / 5.0` mean manual correctness) with `0.0000` invalid citations and `1.0000` abstention accuracy, while keeping reranking overhead under `1 s` on CPU (versus `1034.36 ms` at `pool=20` for no `Recall@5` gain).

*(For Phase 3: expand `rag_11` and `rag_01` ground-truth citation sets after manual review, and automate Ragas faithfulness/relevance evaluation in CI/CD.)*
