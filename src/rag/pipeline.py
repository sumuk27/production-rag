"""
src/rag/pipeline.py — End-to-end RAG pipeline orchestrator.

WHAT THIS MODULE DOES:
----------------------
This is the "main controller" of the entire RAG system. Think of it
like a manager that coordinates a team of specialists:

  1. Ingestion team: PDF and Markdown loaders
  2. Chunking team: TokenChunker — splits documents into small pieces
  3. Embedding team: Embedder — converts text to vectors
  4. Storage team: ChromaStore — saves and retrieves vectors
  5. Retrieval team: SemanticRetriever — finds relevant chunks
  6. Generation team: RAGAnswerer — produces the final answer

This module wires all of these together into two operations:
  - index(): Scan documents, chunk, embed, and store them.
  - query(): Answer a question using the stored knowledge.

LAZY INITIALIZATION:
--------------------
Heavy components (embedding model, vector database, Gemini client) are
initialized on first use, not at startup. This means:
  - Importing this module is instant.
  - Only the components needed for a specific operation are loaded.
  - Running index() alone does NOT load the Gemini client.
  - Running query() loads the Gemini client only on first call.

IDEMPOTENT INDEXING:
--------------------
Indexing the same document twice is safe. ChromaDB uses deterministic
chunk IDs (based on source, index, and text prefix), so running index()
again on unchanged files will simply overwrite the same items. No data
is lost and no duplicates are created.

FORCE REINDEX:
--------------
To completely clear the vector store and rebuild from scratch, pass
force_reindex=True to index(). ChromaDB is cleared ONLY after all
documents have been successfully loaded, chunked, and embedded. If any
of those stages fail entirely, the existing collection remains untouched.
If no supported documents are found, the collection is never cleared —
even when force_reindex=True.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

from loguru import logger

from rag.chunking import TokenChunker
from rag.config import settings
from rag.embeddings import Embedder
from rag.generation.answerer import RAGAnswerer, RAGResponse
from rag.ingestion import load_document
from rag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    SemanticRetriever,
)
from rag.vectorstore import ChromaStore

# ---------------------------------------------------------------------------
# SUPPORTED FILE EXTENSIONS
# ---------------------------------------------------------------------------
# The ingestion dispatcher in rag/ingestion/__init__.py supports exactly
# these three extensions. We define them here (not hardcoded as strings
# inside loops) so they appear in one place and are easy to update.

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".md", ".markdown"})
SUPPORTED_RETRIEVAL_MODES: frozenset[str] = frozenset({"semantic", "bm25", "hybrid"})


# ---------------------------------------------------------------------------
# TYPED DICT FOR status() RETURN VALUE
# ---------------------------------------------------------------------------
# TypedDict lets mypy (and IDEs) understand the exact keys and value types
# returned by status(), rather than accepting any dict[str, Any].

class PipelineStatus(TypedDict):
    """Typed return value of RAGPipeline.status()."""

    collection_name: str
    chunks_stored: int
    embedding_model: str
    llm_model: str
    retrieval_mode: str
    reranking_enabled: bool
    data_dir: str
    chroma_dir: str


# ---------------------------------------------------------------------------
# INDEX RESULT DATA CLASS
# ---------------------------------------------------------------------------

@dataclass
class IndexResult:
    """
    Summary of a completed indexing operation.

    Returned by RAGPipeline.index() and index_documents().

    Attributes:
        files_found:   Supported files (.pdf, .md, .markdown) discovered.
                       Unsupported files in the directory are ignored and
                       not counted here.
        files_indexed: Files whose content made it all the way through
                       loading, chunking, embedding, and storage.
        files_skipped: Supported files that were attempted but produced no
                       stored chunks (empty content, load error, etc.).
                       files_found == files_indexed + files_skipped.
        chunks_stored: Total number of chunks in ChromaDB after indexing.
        errors:        List of human-readable error messages for any failures.
    """

    files_found: int = 0
    files_indexed: int = 0
    files_skipped: int = 0
    chunks_stored: int = 0
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        """Human-readable summary for logging and printing."""
        status = (
            f"IndexResult: {self.files_indexed}/{self.files_found} files indexed, "
            f"{self.chunks_stored} chunks stored"
        )
        if self.errors:
            status += f", {len(self.errors)} error(s)"
        return status


# ---------------------------------------------------------------------------
# RAG PIPELINE CLASS
# ---------------------------------------------------------------------------

class RAGPipeline:
    """
    End-to-end RAG pipeline: document indexing and question answering.

    This class manages the lifecycle of all pipeline components. Each
    component is created once and reused across multiple calls.

    Usage — indexing:
        pipeline = RAGPipeline()
        result = pipeline.index()
        print(result)

    Usage — querying:
        pipeline = RAGPipeline()
        response = pipeline.query("What is gradient descent?")
        print(response.format_with_sources())

    Usage — combined:
        pipeline = RAGPipeline()
        pipeline.index()
        response = pipeline.query("Explain backpropagation.")
        print(response.format_with_sources())
    """

    def __init__(self) -> None:
        """
        Initialize the pipeline WITHOUT loading any heavy components yet.

        Components (Embedder, ChromaStore, etc.) are loaded lazily — only
        when they are first needed. This keeps startup fast and avoids
        loading the LLM client unless query() is actually called.
        """
        # Private placeholders — None means "not yet loaded".
        self._embedder: Embedder | None = None
        self._store: ChromaStore | None = None
        self._retriever: SemanticRetriever | None = None
        self._bm25_retriever: BM25Retriever | None = None
        self._hybrid_retriever: HybridRetriever | None = None
        self._reranker: CrossEncoderReranker | None = None
        self._answerer: RAGAnswerer | None = None

        logger.debug("RAGPipeline created (components not yet loaded)")

    # ------------------------------------------------------------------
    # PRIVATE: Lazy singleton accessors
    # ------------------------------------------------------------------
    # Each _get_*() method checks if the component is already loaded.
    # If not, it creates it. If yes, it returns the existing instance.
    # This ensures we always reuse a single instance per pipeline object.

    def _get_embedder(self) -> Embedder:
        """
        Return the shared Embedder instance, loading it on first call.

        WHY SHARE THE EMBEDDER?
        The same model MUST be used for indexing (embed_chunks) and
        querying (embed_query). Using two different instances would waste
        memory but be functionally equivalent — the model weights are
        identical. We share one instance to be efficient.
        """
        if self._embedder is None:
            logger.info("Initializing Embedder...")
            self._embedder = Embedder()
        return self._embedder

    def _get_store(self) -> ChromaStore:
        """Return the shared ChromaStore instance, loading it on first call."""
        if self._store is None:
            logger.info("Connecting to ChromaDB vector store...")
            self._store = ChromaStore()
        return self._store

    def _get_retriever(self) -> SemanticRetriever:
        """
        Return the shared SemanticRetriever instance, loading it on first call.

        SemanticRetriever requires both the Embedder and ChromaStore,
        so both are initialized first if they aren't already.
        """
        if self._retriever is None:
            logger.info("Initializing SemanticRetriever...")
            self._retriever = SemanticRetriever(
                embedder=self._get_embedder(),
                store=self._get_store(),
            )
        return self._retriever

    def _get_bm25_retriever(self) -> BM25Retriever:
        """Return the shared BM25Retriever instance, loading it on first call."""
        if self._bm25_retriever is None:
            logger.info("Initializing BM25Retriever...")
            self._bm25_retriever = BM25Retriever(store=self._get_store())
        return self._bm25_retriever

    def _get_hybrid_retriever(self) -> HybridRetriever:
        """Return the shared HybridRetriever instance, loading it on first call."""
        if self._hybrid_retriever is None:
            logger.info("Initializing HybridRetriever...")
            self._hybrid_retriever = HybridRetriever(
                semantic_retriever=self._get_retriever(),
                bm25_retriever=self._get_bm25_retriever(),
            )
        return self._hybrid_retriever

    def _get_reranker(self) -> CrossEncoderReranker:
        """Return the shared CrossEncoderReranker instance, loading it on first call."""
        if self._reranker is None:
            logger.info("Initializing CrossEncoderReranker...")
            self._reranker = CrossEncoderReranker(
                model_name=settings.reranker_model_name,
                batch_size=settings.reranker_batch_size,
            )
        return self._reranker

    def _get_answerer(self) -> RAGAnswerer:
        """
        Return the shared RAGAnswerer instance, loading it on first call.

        RAGAnswerer requires a valid GOOGLE_API_KEY. If the key is missing
        from .env, RAGAnswerer.__init__() raises ValueError immediately.
        This is intentional — we want a clear error message, not a silent
        failure during generation.
        """
        if self._answerer is None:
            logger.info("Initializing RAGAnswerer (requires GOOGLE_API_KEY)...")
            self._answerer = RAGAnswerer()
        return self._answerer

    # ------------------------------------------------------------------
    # PUBLIC: index()
    # ------------------------------------------------------------------

    def index(
        self,
        documents_dir: Path | str | None = None,
        force_reindex: bool = False,
    ) -> IndexResult:
        """
        Scan a directory for documents, then chunk, embed, and store them.

        This is the INDEXING operation: it reads documents from disk and
        builds the vector database that query() searches against.

        Steps:
          1. Resolve the documents directory (defaults to settings.data_dir).
          2. Scan for supported files (.pdf, .md, .markdown).
          3. If no supported files are found, return early WITHOUT modifying ChromaDB.
          4. Load each file; per-file errors are logged and skipped, not fatal.
          5. Collect all loaded pages/documents into one flat list.
          6. If all files failed to load, return WITHOUT modifying ChromaDB.
          7. Chunk all documents in one pass using TokenChunker.
          8. Embed all chunks using the shared Embedder.
          9. If force_reindex=True, clear ChromaDB NOW — only after steps 4–8
             have succeeded and there is verified content ready to replace it.
          10. Upsert all chunk–vector pairs into ChromaDB.
          11. Return an IndexResult with accurate counts and any error messages.

        Args:
            documents_dir: Path to scan for documents.
                           Defaults to settings.data_dir
                           (project_root/data/documents/).
            force_reindex: If True, delete ALL existing vectors in ChromaDB
                           immediately before storing the new chunks.
                           ChromaDB is NOT cleared if no documents are found
                           or if loading/chunking/embedding fails entirely.

        Returns:
            IndexResult where:
              - files_found   = number of supported files discovered
              - files_indexed = files that produced stored chunks
                                (load + chunk + embed + store all succeeded)
              - files_skipped = files_found − files_indexed (empty content or load errors)
              - chunks_stored = total items in ChromaDB after the operation
              - errors        = per-file error messages (non-fatal)
        """
        # --- Step 1: Resolve the documents directory ---
        doc_dir = Path(documents_dir) if documents_dir is not None else settings.data_dir

        if not doc_dir.exists():
            logger.error(f"Documents directory does not exist: {doc_dir}")
            return IndexResult(
                errors=[f"Documents directory not found: {doc_dir}"]
            )

        if not doc_dir.is_dir():
            logger.error(f"Path is not a directory: {doc_dir}")
            return IndexResult(
                errors=[f"Path is not a directory: {doc_dir}"]
            )

        logger.info(f"Scanning for documents in: {doc_dir}")

        # --- Step 2: Discover supported files ---
        # We scan the directory (non-recursive) for supported file types.
        # Subdirectories are not searched in Phase 1.
        candidate_files: list[Path] = sorted(
            p for p in doc_dir.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        # Count any unsupported files in the same directory for the log message.
        # They are intentionally NOT counted in files_found or files_skipped —
        # those fields only track files we attempted to index.
        all_files_in_dir = [p for p in doc_dir.iterdir() if p.is_file()]
        unsupported_count = len(all_files_in_dir) - len(candidate_files)

        logger.info(
            f"Found {len(candidate_files)} supported file(s) "
            f"(and {unsupported_count} unsupported file(s) — ignored)."
        )

        # --- Step 3: Handle empty directory ---
        # IMPORTANT: We do NOT clear ChromaDB if no supported documents are
        # found. The user would lose all their data with nothing to replace it.
        if not candidate_files:
            logger.warning(
                f"No supported documents found in '{doc_dir}'. "
                f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}. "
                "The existing ChromaDB collection was NOT modified."
            )
            return IndexResult(
                files_found=0,
                files_indexed=0,
                files_skipped=0,
                chunks_stored=self._get_store().count(),  # report current count
                errors=[
                    f"No supported documents found in '{doc_dir}'. "
                    f"Drop .pdf, .md, or .markdown files there and try again."
                ],
            )

        # --- Steps 4–5: Load each file and collect all pages/docs ---
        # We process one file at a time and collect the results.
        # A per-file try/except ensures one bad file does not abort the run.
        # We do NOT touch ChromaDB yet — that happens only after successful
        # loading, chunking, and embedding.
        all_documents: list[dict[str, object]] = []
        # Track files that loaded successfully so we can set files_indexed
        # accurately only after the entire pipeline succeeds.
        successfully_loaded: int = 0
        result = IndexResult(files_found=len(candidate_files))

        for file_path in candidate_files:
            logger.info(f"Loading: {file_path.name}")

            try:
                docs = load_document(file_path)

                if not docs:
                    # The loader returned an empty list (e.g., blank PDF).
                    logger.warning(f"  No content extracted from: {file_path.name}")
                    result.files_skipped += 1
                    continue

                all_documents.extend(docs)
                successfully_loaded += 1

                logger.debug(
                    f"  Loaded {len(docs)} page(s)/section(s) from {file_path.name}"
                )

            except FileNotFoundError as exc:
                # The file disappeared between discovery and loading.
                msg = f"File not found (deleted mid-run?): {file_path.name} — {exc}"
                logger.error(msg)
                result.errors.append(msg)
                result.files_skipped += 1

            except ValueError as exc:
                # Unsupported extension — shouldn't happen (we filtered above)
                # but handle defensively.
                msg = f"Unsupported format: {file_path.name} — {exc}"
                logger.error(msg)
                result.errors.append(msg)
                result.files_skipped += 1

            except Exception as exc:  # noqa: BLE001
                # Catch-all for unexpected errors (corrupted PDF, encoding
                # issues, etc.) so the pipeline continues with other files.
                msg = f"Failed to load '{file_path.name}': {type(exc).__name__}: {exc}"
                logger.exception(msg)
                result.errors.append(msg)
                result.files_skipped += 1

        # --- Step 6: Check if any content was actually extracted ---
        # If every file failed or was empty, leave ChromaDB completely
        # untouched — even if force_reindex=True was requested.
        if not all_documents:
            logger.error(
                "All files failed to load or were empty. "
                "No chunks were created. ChromaDB was NOT modified."
            )
            store = self._get_store()
            result.chunks_stored = store.count()  # report unchanged count
            return result

        logger.info(
            f"Successfully loaded content from {successfully_loaded} file(s). "
            f"Total pages/sections collected: {len(all_documents)}."
        )

        # --- Step 7: Chunk all documents ---
        # Chunk in one pass for efficiency. TokenChunker internally logs
        # per-document chunk counts at DEBUG level.
        logger.info("Chunking documents...")

        chunker = TokenChunker()
        chunks = chunker.chunk_documents(all_documents)

        if not chunks:
            logger.warning(
                "Chunking produced zero chunks. "
                "Documents may have been empty after text extraction. "
                "ChromaDB was NOT modified."
            )
            store = self._get_store()
            result.chunks_stored = store.count()
            return result

        logger.info(f"Chunking complete: {len(chunks)} total chunks produced.")

        # --- Step 8: Embed all chunks ---
        logger.info("Generating embeddings...")

        embedder = self._get_embedder()
        chunks_with_embeddings = embedder.embed_chunks(chunks, show_progress=True)

        # --- Step 9: Optionally clear the existing collection ---
        # We clear HERE — only after loading, chunking, and embedding have
        # all succeeded and we have verified content ready to store.
        # This guarantees the existing collection is never wiped unless we
        # have a complete replacement ready to put in its place.
        store = self._get_store()

        if force_reindex:
            existing_count = store.count()
            logger.warning(
                f"force_reindex=True: clearing {existing_count} existing "
                f"chunks from ChromaDB. Replacement data is ready."
            )
            store.clear()

        # --- Step 10: Upsert into ChromaDB ---
        logger.info("Storing chunks in ChromaDB...")

        result.chunks_stored = store.add_chunks(chunks_with_embeddings)

        # Invalidate the cached BM25 index ONLY after ChromaDB has been
        # successfully updated so the next BM25/hybrid query rebuilds lazily.
        if self._bm25_retriever is not None:
            self._bm25_retriever.invalidate()

        # --- Step 11: Finalise counts and return ---
        # files_indexed = files that made it all the way through the pipeline.
        # files_skipped = files_found - files_indexed (consistent by definition).
        result.files_indexed = successfully_loaded
        result.files_skipped = result.files_found - result.files_indexed

        logger.success(str(result))
        return result

    # ------------------------------------------------------------------
    # PUBLIC: query()
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        top_k: int | None = None,
        min_similarity: float = 0.0,
        retrieval_mode: str | None = None,
        reranking: bool | None = None,
    ) -> RAGResponse:
        """
        Answer a natural-language question using the indexed documents.

        This is the QUERYING operation. It:
          1. Validates the input parameters.
          2. Retrieves candidate chunks via the configured retrieval mode
             (semantic, bm25, or hybrid).
          3. Optionally reranks hybrid candidates with CrossEncoderReranker.
          4. Passes the final chunks to Gemini to generate a cited answer.
          5. Returns a RAGResponse with the answer, sources, and chunks.

        Args:
            question:       The user's question. Cannot be empty or whitespace.
            top_k:          Number of chunks to retrieve.
                            Must be a positive integer (≥ 1) if specified.
                            Defaults to settings.retrieval_top_k (5).
            min_similarity: Filter out retrieved semantic chunks below this
                            cosine similarity score in [0.0, 1.0].
            retrieval_mode: Override settings.retrieval_mode
                            ("semantic", "bm25", or "hybrid").
            reranking:      Override settings.reranking_enabled (only applied
                            when retrieval_mode == "hybrid").

        Returns:
            RAGResponse with answer, sources, chunks_used, citation_numbers,
            and model.

        Raises:
            ValueError: If parameters are out of range or unsupported.
            TypeError:  If top_k, min_similarity, or reranking have invalid types.
        """
        # --- Validate question ---
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "question must be a non-empty string. "
                f"Got: {question!r}"
            )

        # --- Validate top_k ---
        if top_k is not None:
            # Accept only genuine positive integers (bool is a subclass of int
            # in Python, so we reject True/False explicitly).
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError(
                    f"top_k must be a positive integer or None, got {type(top_k).__name__}"
                )
            if top_k < 1:
                raise ValueError(
                    f"top_k must be at least 1, got {top_k}"
                )

        # --- Validate min_similarity ---
        # bool is a subclass of int in Python, so isinstance(True, float) is
        # False but isinstance(True, int) is True. We explicitly reject booleans
        # to prevent silently treating True as 1.0 or False as 0.0.
        if isinstance(min_similarity, bool):
            raise TypeError(
                "min_similarity must be a float in [0.0, 1.0], not bool"
            )
        if not isinstance(min_similarity, (int, float)):
            raise TypeError(
                f"min_similarity must be a float in [0.0, 1.0], "
                f"got {type(min_similarity).__name__}"
            )
        if not 0.0 <= min_similarity <= 1.0:
            raise ValueError(
                f"min_similarity must be between 0.0 and 1.0, got {min_similarity}"
            )

        # --- Validate retrieval_mode and reranking ---
        raw_mode = (
            settings.retrieval_mode if retrieval_mode is None else retrieval_mode
        )
        if not isinstance(raw_mode, str):
            raise TypeError(
                f"retrieval_mode must be a string, got {type(raw_mode).__name__}"
            )
        mode = raw_mode.strip().lower()
        if mode not in SUPPORTED_RETRIEVAL_MODES:
            raise ValueError(
                f"Unsupported retrieval_mode: {raw_mode!r}. "
                f"Choose from: {sorted(SUPPORTED_RETRIEVAL_MODES)}"
            )

        use_reranking = (
            settings.reranking_enabled if reranking is None else reranking
        )
        if not isinstance(use_reranking, bool):
            raise TypeError(
                f"reranking must be a bool or None, got {type(use_reranking).__name__}"
            )

        final_k = top_k if top_k is not None else settings.retrieval_top_k

        logger.info(
            f"Query: {question[:80]!r} "
            f"(mode={mode}, reranking={use_reranking}, "
            f"top_k={final_k}, min_similarity={min_similarity})"
        )

        # --- Retrieve relevant chunks ---
        if mode == "semantic":
            if use_reranking:
                logger.warning(
                    "Reranking is only supported in 'hybrid' mode — "
                    "ignoring reranking for 'semantic' mode."
                )
            retriever = self._get_retriever()
            retrieved_chunks = retriever.retrieve_with_deduplication(
                query=question,
                top_k=top_k,
                min_similarity=min_similarity,
            )
        elif mode == "bm25":
            if use_reranking:
                logger.warning(
                    "Reranking is only supported in 'hybrid' mode — "
                    "ignoring reranking for 'bm25' mode."
                )
            bm25_retriever = self._get_bm25_retriever()
            retrieved_chunks = bm25_retriever.retrieve(
                query=question,
                top_k=final_k,
            )
        else:
            hybrid_retriever = self._get_hybrid_retriever()
            candidate_k = settings.retrieval_candidate_k
            if use_reranking:
                pool_k = candidate_k or max(final_k * 2, final_k + 5)
                candidates = hybrid_retriever.retrieve(
                    query=question,
                    top_k=pool_k,
                    candidate_k=pool_k,
                    min_similarity=min_similarity,
                )
                reranker = self._get_reranker()
                retrieved_chunks = reranker.rerank(
                    query=question,
                    candidates=candidates,
                    top_k=final_k,
                )
            else:
                retrieved_chunks = hybrid_retriever.retrieve(
                    query=question,
                    top_k=final_k,
                    candidate_k=candidate_k,
                    min_similarity=min_similarity,
                )

        # --- Generate the answer ---
        # RAGAnswerer handles the case of empty retrieved_chunks gracefully
        # by returning an "insufficient evidence" response.
        answerer = self._get_answerer()

        response = answerer.answer(
            question=question,
            retrieved_chunks=retrieved_chunks,
        )

        return response

    # ------------------------------------------------------------------
    # PUBLIC: status()
    # ------------------------------------------------------------------

    def status(self) -> PipelineStatus:
        """
        Return a snapshot of the pipeline's current state.

        Useful for health-checking and debugging. Does NOT trigger LLM
        initialization (the Gemini client is not loaded just for status).

        Returns:
            PipelineStatus TypedDict with keys:
              - collection_name:  ChromaDB collection name
              - chunks_stored:    Total items in the collection (int)
              - embedding_model:  Model name, or "not loaded" if not yet used
              - llm_model:        Gemini model name from settings
              - data_dir:         Configured documents directory (str)
              - chroma_dir:       ChromaDB persistence directory (str)
        """
        store = self._get_store()

        return {
            "collection_name": store.collection_name,
            "chunks_stored": store.count(),
            "embedding_model": (
                self._embedder.model_name
                if self._embedder is not None
                else "not loaded"
            ),
            "llm_model": settings.gemini_model_name,
            "retrieval_mode": settings.retrieval_mode,
            "reranking_enabled": settings.reranking_enabled,
            "data_dir": str(settings.data_dir),
            "chroma_dir": str(settings.chroma_dir),
        }


# ---------------------------------------------------------------------------
# MODULE-LEVEL CONVENIENCE FUNCTIONS
# ---------------------------------------------------------------------------
# These thin wrappers let you use the pipeline without managing a class
# instance. They create a fresh RAGPipeline each time — suitable for
# one-off scripts, quick tests, and the Python REPL.
#
# For long-running applications or repeated queries, prefer creating
# RAGPipeline() once and reusing it (avoids reloading the embedding model).

def index_documents(
    documents_dir: Path | str | None = None,
    force_reindex: bool = False,
) -> IndexResult:
    """
    Convenience wrapper: index documents using a one-shot RAGPipeline.

    Equivalent to:
        pipeline = RAGPipeline()
        return pipeline.index(documents_dir, force_reindex)

    Args:
        documents_dir: Directory to scan. Defaults to settings.data_dir.
        force_reindex: If True, clear ChromaDB and rebuild from scratch.

    Returns:
        IndexResult with indexing statistics.

    Example:
        from rag.pipeline import index_documents
        result = index_documents()
        print(result)
    """
    pipeline = RAGPipeline()
    return pipeline.index(documents_dir=documents_dir, force_reindex=force_reindex)


def ask(
    question: str,
    top_k: int | None = None,
    min_similarity: float = 0.0,
    retrieval_mode: str | None = None,
    reranking: bool | None = None,
) -> RAGResponse:
    """
    Convenience wrapper: answer a question using a one-shot RAGPipeline.

    Equivalent to:
        pipeline = RAGPipeline()
        return pipeline.query(
            question, top_k, min_similarity, retrieval_mode, reranking
        )

    Args:
        question:       Natural-language question to answer.
        top_k:          Number of chunks to retrieve (default: settings.retrieval_top_k).
        min_similarity: Minimum cosine similarity filter (default: 0.0 = no filter).
        retrieval_mode: Optional retrieval mode ("semantic", "bm25", "hybrid").
        reranking:      Optional reranking override (applies to hybrid mode).

    Returns:
        RAGResponse with the generated answer and source citations.

    Example:
        from rag.pipeline import ask
        response = ask("What is gradient descent?")
        print(response.format_with_sources())
    """
    pipeline = RAGPipeline()
    return pipeline.query(
        question=question,
        top_k=top_k,
        min_similarity=min_similarity,
        retrieval_mode=retrieval_mode,
        reranking=reranking,
    )
