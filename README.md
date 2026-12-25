# Production RAG System

A production-grade **Retrieval-Augmented Generation (RAG)** system built from scratch in Python. Designed as a clean, modular learning project that demonstrates every stage of a RAG pipeline—from document ingestion and token-aware chunking to persistent vector storage, semantic retrieval, and cited LLM answer generation.

## Project Phases

| Phase | Focus | Status |
|---|---|---|
| **Phase 1** | Fundamental RAG (ingestion → chunking → embeddings → ChromaDB → semantic retrieval → cited Gemini QA) | ✅ Complete |
| **Phase 2** | Production enhancements (BM25 keyword search, hybrid retrieval, cross-encoder reranking) | 🔜 Planned |
| **Phase 3** | Evaluation & deployment (golden dataset, Ragas evaluation, FastAPI service, GitHub Actions CI/CD) | 🔜 Planned |

---

## Phase 1 Features & Supported Formats

- **Document Ingestion:** Extracts text and source metadata (`source`, `file_path`, and `page` for PDFs) from:
  - **PDF** (`.pdf`) via `pypdf` (page-by-page extraction)
  - **Markdown** (`.md`, `.markdown`) via `markdown-it-py` (plain-text extraction)
- **Token-Aware Chunking:** Splits documents using `tiktoken` (`cl100k_base`) with configurable chunk size (`180` tokens) and overlap (`25` tokens) sized for `all-MiniLM-L6-v2`'s 256-token sequence limit.
- **Local Embeddings:** Generates 384-dimensional L2-normalized vectors locally with Sentence Transformers (`all-MiniLM-L6-v2`).
- **Persistent Vector Storage:** Stores chunks, embeddings, and metadata in ChromaDB (`PersistentClient`) using cosine distance and deterministic chunk IDs for safe, idempotent re-indexing.
- **Semantic Retrieval:** Queries ChromaDB for top-$K$ similar chunks, with optional `min_similarity` filtering and near-duplicate overlap removal (`retrieve_with_deduplication`).
- **Cited Answer Generation:** Uses the Google Gen AI SDK (`google-genai`) with `gemini-3.5-flash-lite` and a grounded prompt template (`prompts/qa_prompt.txt`).
- **Citation Validation & Insufficient Evidence:** Parses standalone (`[Source 1]`) and grouped (`[Source 1, Source 2]`, `[Sources 1, 2]`) citations, filters out invalid/out-of-range citation numbers, preserves original `[Source N]` numbering in `RAGResponse`, and returns a clear insufficient-evidence message with empty sources when no relevant evidence is available.

---

## Technology Stack

| Component | Library | Purpose |
|---|---|---|
| PDF parsing | `pypdf` | Pure-Python page-by-page PDF text extraction |
| Markdown parsing | `markdown-it-py` | Clean plain-text extraction from Markdown |
| Tokenization | `tiktoken` | Token-aware chunking (`cl100k_base`) |
| Embeddings | `sentence-transformers` + `torch` | Local `all-MiniLM-L6-v2` embeddings (384 dims) |
| Vector database | `chromadb` | Embedded, persistent vector index (`cosine` space) |
| LLM SDK | `google-genai` | Gemini answer generation (`gemini-3.5-flash-lite`) |
| Configuration | `pydantic` + `pydantic-settings` | Typed settings loaded from `.env` |
| Logging | `loguru` | Structured pipeline and debug logging |
| Testing | `pytest` + `pytest-cov` | Unit and integration test suite |
| Linting & Typing | `ruff`, `mypy` | Style checks and strict static type checking |

---

## Architecture & RAG Pipeline Flow

`RAGPipeline` in `src/rag/pipeline.py` lazily initializes shared component instances (`Embedder`, `ChromaStore`, `SemanticRetriever`, `RAGAnswerer`) and coordinates two main workflows:

### Indexing Flow (`pipeline.index()`)
```text
data/documents/ (.pdf, .md, .markdown)
  └─▶ load_document()          # Extract text + metadata per page/file
        └─▶ TokenChunker       # Split into 180-token chunks (25-token overlap)
              └─▶ Embedder     # Batch-encode into 384-dim normalized vectors
                    └─▶ ChromaStore.add_chunks()  # Idempotent upsert to chroma_db/
```

### Question-Answering Flow (`pipeline.query()`)
```text
User Question
  └─▶ SemanticRetriever.retrieve_with_deduplication()
        ├─▶ Embedder.embed_query()       # Encode question into same 384-dim space
        └─▶ ChromaStore.query()          # Top-K cosine search + dedup
              └─▶ RAGAnswerer.answer()
                    ├─▶ Gemini API       # Grounded generation via prompts/qa_prompt.txt
                    └─▶ _validate_citations()  # Validate [Source N] & build RAGResponse
```

---

## Project Directory Structure

```text
production-rag/
├── src/rag/
│   ├── __init__.py
│   ├── config.py                # Central Pydantic Settings (paths, models, chunking, top-K)
│   ├── pipeline.py              # RAGPipeline orchestrator, IndexResult, index_documents(), ask()
│   ├── ingestion/
│   │   ├── __init__.py          # load_document() dispatcher (.pdf, .md, .markdown)
│   │   ├── pdf_loader.py        # pypdf page-by-page loader
│   │   └── md_loader.py         # markdown-it-py loader
│   ├── chunking/
│   │   ├── __init__.py
│   │   └── token_chunker.py     # TokenChunker & Chunk dataclass
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py          # SentenceTransformer wrapper (all-MiniLM-L6-v2)
│   ├── vectorstore/
│   │   ├── __init__.py
│   │   └── chroma_store.py      # PersistentClient wrapper with cosine space verification
│   ├── retrieval/
│   │   ├── __init__.py
│   │   └── semantic.py          # SemanticRetriever & overlap deduplication
│   └── generation/
│       ├── __init__.py
│       └── answerer.py          # RAGAnswerer, RAGResponse, citation validation
├── data/documents/              # Place .pdf, .md, and .markdown files here
├── prompts/
│   └── qa_prompt.txt            # Grounded QA prompt template
├── tests/                       # Pytest suite (134 tests)
│   ├── test_chunking.py
│   ├── test_embeddings.py
│   ├── test_generation.py
│   ├── test_ingestion.py
│   ├── test_pipeline.py
│   ├── test_retrieval.py
│   └── test_vectorstore.py
├── evals/                       # Reserved for Phase 3 evaluation datasets
├── run_indexing.py              # Script to index data/documents/ and print status
├── run_query.py                 # Interactive CLI script to ask questions
├── pyproject.toml               # Dependencies, Ruff, mypy, and pytest configuration
└── .env.example                 # Environment variable template
```

---

## Prerequisites & Installation (Windows PowerShell)

### 1. Prerequisites
- **Python 3.13+** (configured in `pyproject.toml` via `requires-python = ">=3.13"`)
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/app/apikey)

### 2. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `.venv\Scripts\activate.bat` in Command Prompt or adjust your execution policy for the current user.)*

### 3. Install Dependencies

```powershell
pip install -e ".[dev]"
```

Editable mode (`-e`) links your `src/` directory directly into the virtual environment so edits take effect without reinstalling.

---

## Environment Configuration

Copy `.env.example` to `.env` and add your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Key variables in `.env.example` (never commit `.env` to Git):

- `GOOGLE_API_KEY` — **Required for `query()`** (and `run_query.py`). Not required for `index()` or `status()`.
- `GEMINI_MODEL_NAME` — Optional override (default in `config.py`: `gemini-3.5-flash-lite`).
- `EMBEDDING_MODEL_NAME` — Optional override (default in `config.py`: `all-MiniLM-L6-v2`).
- `RETRIEVAL_TOP_K` — Optional override (default in `config.py`: `5`).

---

## Usage

### 1. Index Documents

Place `.pdf`, `.md`, or `.markdown` files into `data/documents/`, then run:

```powershell
python run_indexing.py
```

Or invoke the pipeline from Python:

```powershell
python -c "from rag.pipeline import index_documents; print(index_documents())"
```

To clear the existing collection and rebuild from scratch (only clears after loading, chunking, and embedding succeed):

```powershell
python -c "from rag.pipeline import index_documents; print(index_documents(force_reindex=True))"
```

### 2. Ask Questions

Run the interactive query script (uses `top_k=10`):

```powershell
python run_query.py
```

Or query from Python (uses `settings.retrieval_top_k=5` by default):

```powershell
python -c "from rag.pipeline import ask; r = ask('What features are listed in the RAG Testing Document?'); print(r.format_with_sources())"
```

### 3. Inspect Database & Pipeline Status

Check the ChromaDB collection name, stored chunk count, models, and configured paths without loading the Gemini client:

```powershell
python -c "import json; from rag.pipeline import RAGPipeline; print(json.dumps(RAGPipeline().status(), indent=2))"
```

---

## ChromaDB Persistence Behavior

- `ChromaStore` initializes `chromadb.PersistentClient` at `chroma_db/` using collection `rag_documents` and enforces `hnsw:space = "cosine"`.
- Indexed chunks survive application restarts: a new `RAGPipeline()` instance immediately reconnects to the persisted collection and can run `status()` and `query()` without re-indexing.
- Chunk IDs are deterministic SHA-256 hashes of `(source, chunk_index, text[:50])`. Re-running `index()` on unchanged files upserts the same IDs without creating duplicate chunks.
- Passing `force_reindex=True` clears the collection **only after** supported documents are found, loaded, chunked, and embedded. If the directory is empty or all files fail to load/chunk, the existing collection is left untouched.

---

## Citation Behavior & Insufficient Evidence

- Retrieved chunks are formatted in the prompt as `[Source 1: <source>, page <N>]`, `[Source 2: ...]`, matching their 1-based position in `retrieved_chunks`.
- `RAGAnswerer._validate_citations()` extracts both standalone (`[Source 1]`) and grouped (`[Source 1, Source 2]`, `[Sources 1, 2]`) citations and validates each number against `1..len(retrieved_chunks)`.
- Out-of-range or invalid citation numbers (such as `[Source 0]` or `[Source 99]`) are logged as warnings and excluded from `chunks_used` and `sources`.
- `RAGResponse.citation_numbers` preserves the original 1-based `[Source N]` numbers alongside `chunks_used`, and `RAGResponse.format_with_sources()` labels each deduplicated source with its original citation number(s).
- If no chunks are retrieved—or if Gemini determines the context lacks the answer—the system returns:
  `"I don't have enough information in the provided documents to answer this question."`
  with `sources=[]` and `chunks_used=[]`.

---

## Running Linting, Type Checks, and Tests

```powershell
# Lint checks
ruff check .

# Static type checking on the pipeline
mypy src/rag/pipeline.py --ignore-missing-imports

# Full unit & integration test suite (uses mocked Gemini calls and temp directories)
pytest --tb=short -q
```

---

## Current Limitations & Planned Improvements

### Current Phase 1 Limitations
- **Non-recursive ingestion:** `pipeline.index()` scans only the top level of `data/documents/` (subdirectories are not traversed).
- **Dense retrieval only:** Phase 1 relies solely on semantic vector similarity, which can miss exact keyword, acronym, or identifier matches.
- **No cross-encoder reranking:** Retrieved chunks are ordered purely by cosine similarity from ChromaDB.
- **No HTTP API or automated evaluation harness:** Interaction is via Python scripts (`run_indexing.py`, `run_query.py`) and the `RAGPipeline` API.

### Planned Phase 2 Improvements (Not Yet Implemented)
- BM25 lexical keyword search
- Hybrid retrieval combining dense semantic search and BM25
- Cross-encoder reranking for higher top-$K$ precision

### Planned Phase 3 Improvements (Not Yet Implemented)
- Golden evaluation dataset and Ragas evaluation metrics
- FastAPI deployment endpoint
- GitHub Actions CI/CD workflow
