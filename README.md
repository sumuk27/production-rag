# Production RAG System

A production-grade **Retrieval-Augmented Generation (RAG)** system built from scratch in Python — designed as a learning project for Computer Science students.

## What is RAG?

Large Language Models (LLMs) like Gemini or GPT are trained on data up to a certain date and cannot access your private documents. **RAG** solves both problems:

1. **Retrieval** — Find the most relevant chunks from *your* documents using semantic search.
2. **Augmented Generation** — Feed those chunks as context to an LLM so it can answer questions *grounded in your data*, with citations.

## Project Phases

| Phase | Focus | Status |
|---|---|---|
| Phase 1 | Fundamental RAG (ingestion → embedding → retrieval → generation) | 🔨 In Progress |
| Phase 2 | Production enhancements (BM25, hybrid search, reranking) | 🔜 Planned |
| Phase 3 | Evaluation & deployment (Ragas, FastAPI, CI/CD) | 🔜 Planned |

## Project Structure

```
production-rag/
├── src/rag/           # Main application package
│   ├── config.py      # Central configuration
│   ├── ingestion/     # PDF & Markdown loaders
│   ├── chunking/      # Token-aware text splitter
│   ├── embeddings/    # Sentence Transformer wrapper
│   ├── vectorstore/   # ChromaDB interface
│   ├── retrieval/     # Semantic search
│   └── generation/    # LLM answer builder
├── data/documents/    # Drop your PDFs and Markdown files here
├── prompts/           # Prompt templates
├── tests/             # Pytest test suite
└── evals/             # Evaluation datasets (Phase 3)
```

## Setup

### 1. Prerequisites

- Python 3.13+
- A Google Gemini API key (free at [aistudio.google.com](https://aistudio.google.com/app/apikey))

### 2. Create and activate virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install the project and its dependencies

```bash
# Install the package in "editable" mode plus dev tools
pip install -e ".[dev]"
```

> **What does `-e` mean?** Editable mode means Python points directly at your `src/` folder.
> Any code change you make is instantly reflected — no reinstall needed.

### 4. Configure secrets

```bash
cp .env.example .env
# Edit .env and add your GOOGLE_API_KEY
```

### 5. Add documents

Drop `.pdf` or `.md` files into `data/documents/`.

### 6. Run the pipeline

```bash
# Coming soon — after Phase 1 is scaffolded
```

### 7. Run tests

```bash
pytest
```

## Tech Stack

| Component | Library | Why |
|---|---|---|
| PDF parsing | `pypdf` | Pure Python, no system deps |
| Tokenization | `tiktoken` | Accurate token counting for any LLM |
| Embeddings | `sentence-transformers` | Local inference, no API key |
| Vector DB | `chromadb` | Zero-config, persists to disk |
| LLM | `google-generativeai` | Free tier, state-of-the-art |
| Config | `pydantic-settings` | Type-safe, reads from .env |
| Logging | `loguru` | Beautiful, simple logs |
| Testing | `pytest` | Industry standard |
| Linting | `ruff` | Fast, replaces flake8+black+isort |

## Learning Resources

- [Sentence Transformers docs](https://www.sbert.net/)
- [ChromaDB docs](https://docs.trychroma.com/)
- [Gemini API docs](https://ai.google.dev/docs)
- [Pydantic docs](https://docs.pydantic.dev/)
