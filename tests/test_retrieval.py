"""
tests/test_retrieval.py — Unit tests for SemanticRetriever.

MOCKING STRATEGY:
-----------------
SemanticRetriever depends on two other classes:
  - Embedder  (converts text to vectors)
  - ChromaStore (stores and searches vectors)

In unit tests, we test ONLY the retriever's logic — not the embedder or store.
So we use Python's `unittest.mock.MagicMock` to create fake versions:

  mock_embedder = MagicMock(spec=Embedder)
  mock_embedder.embed_query.return_value = [0.1, 0.2, ...]

  mock_store = MagicMock(spec=ChromaStore)
  mock_store.query.return_value = [{"text": "...", "similarity": 0.9, ...}]

This way:
  - The test runs instantly (no model loading, no disk I/O)
  - We fully control what the dependencies return
  - We can verify the retriever CALLS the right methods with the right args

WHY MOCK?
---------
Without mocking, a retriever test would also implicitly test:
  - The Embedder's model download and inference
  - ChromaDB's initialization and query logic
  - Disk I/O performance
  - Network connectivity (for first model download)

That's too many responsibilities for one test. Keep unit tests focused.
"""

from unittest.mock import MagicMock

import pytest

from rag.embeddings import Embedder
from rag.retrieval import SemanticRetriever
from rag.vectorstore import ChromaStore


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _make_mock_result(text: str, source: str = "doc.pdf", similarity: float = 0.85) -> dict:
    """Create a fake ChromaStore query result dict."""
    return {
        "text": text,
        "metadata": {"source": source, "page": 1, "chunk_index": 0},
        "similarity": similarity,
        "distance": round(1.0 - similarity, 4),
        "id": "abc123",
    }


def _dummy_vector(dim: int = 384) -> list[float]:
    """Return a valid normalized dummy vector (unit vector along first dimension)."""
    vec = [0.0] * dim
    vec[0] = 1.0
    return vec


# ---------------------------------------------------------------------------
# FIXTURE
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_embedder() -> MagicMock:
    """
    A MagicMock that looks like an Embedder.
    spec=Embedder means the mock will raise AttributeError if you access
    any attribute that doesn't exist on the real Embedder class.
    """
    mock = MagicMock(spec=Embedder)
    mock.embed_query.return_value = _dummy_vector()
    return mock


@pytest.fixture
def mock_store() -> MagicMock:
    """A MagicMock that looks like a ChromaStore."""
    mock = MagicMock(spec=ChromaStore)
    mock.query.return_value = [
        _make_mock_result("First result about machine learning", similarity=0.92),
        _make_mock_result("Second result about neural networks", similarity=0.85),
        _make_mock_result("Third result about optimization", similarity=0.78),
    ]
    return mock


@pytest.fixture
def retriever(mock_embedder: MagicMock, mock_store: MagicMock) -> SemanticRetriever:
    """A SemanticRetriever using mock dependencies."""
    return SemanticRetriever(embedder=mock_embedder, store=mock_store)


# ---------------------------------------------------------------------------
# TESTS: retrieve()
# ---------------------------------------------------------------------------
class TestRetrieve:
    """Tests for SemanticRetriever.retrieve()"""

    def test_retrieve_returns_list(self, retriever: SemanticRetriever) -> None:
        """retrieve() should return a list."""
        result = retriever.retrieve("What is machine learning?")
        assert isinstance(result, list)

    def test_retrieve_calls_embed_query(
        self, retriever: SemanticRetriever, mock_embedder: MagicMock
    ) -> None:
        """
        retrieve() must call embedder.embed_query() exactly once with the query.
        This verifies the retriever correctly delegates to the embedder.
        """
        query = "What is deep learning?"
        retriever.retrieve(query)

        mock_embedder.embed_query.assert_called_once_with(query)

    def test_retrieve_calls_store_query(
        self, retriever: SemanticRetriever, mock_store: MagicMock
    ) -> None:
        """
        retrieve() must call store.query() with the embedding vector.
        The vector from embed_query should be forwarded to the store.
        """
        retriever.retrieve("Some question")

        mock_store.query.assert_called_once()
        # Verify the first positional argument to store.query() is the vector
        call_args = mock_store.query.call_args
        assert call_args.args[0] == _dummy_vector()  # the dummy vector from mock_embedder

    def test_retrieve_returns_results_from_store(self, retriever: SemanticRetriever) -> None:
        """retrieve() should return the results provided by the store (possibly filtered)."""
        results = retriever.retrieve("Any question")
        # mock_store returns 3 results by default; retriever passes them through
        assert len(results) >= 1

    def test_retrieve_empty_query_raises(self, retriever: SemanticRetriever) -> None:
        """An empty query string should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve("")

    def test_retrieve_whitespace_query_raises(self, retriever: SemanticRetriever) -> None:
        """A whitespace-only query should also raise ValueError."""
        with pytest.raises(ValueError):
            retriever.retrieve("   \t  ")

    def test_retrieve_respects_min_similarity_filter(
        self, mock_embedder: MagicMock
    ) -> None:
        """
        Results below min_similarity should be filtered out.

        We configure mock_store to return one low-similarity result
        and verify it gets filtered.
        """
        mock_store = MagicMock(spec=ChromaStore)
        mock_store.query.return_value = [
            _make_mock_result("High relevance chunk", similarity=0.90),
            _make_mock_result("Low relevance chunk", similarity=0.20),  # below filter
        ]
        retriever = SemanticRetriever(embedder=mock_embedder, store=mock_store)

        results = retriever.retrieve("Test query", min_similarity=0.50)

        # Only the high-similarity result should pass the filter
        assert len(results) == 1
        assert results[0]["similarity"] == 0.90

    def test_retrieve_no_filter_returns_all(
        self, mock_embedder: MagicMock
    ) -> None:
        """With min_similarity=0.0 (default), no results should be filtered."""
        mock_store = MagicMock(spec=ChromaStore)
        mock_store.query.return_value = [
            _make_mock_result("A", similarity=0.95),
            _make_mock_result("B", similarity=0.10),  # very low but NOT filtered
        ]
        retriever = SemanticRetriever(embedder=mock_embedder, store=mock_store)

        results = retriever.retrieve("Query", min_similarity=0.0)

        assert len(results) == 2


# ---------------------------------------------------------------------------
# TESTS: retrieve_with_deduplication()
# ---------------------------------------------------------------------------
class TestRetrieveWithDeduplication:
    """Tests for SemanticRetriever.retrieve_with_deduplication()"""

    def test_deduplication_removes_near_duplicates(
        self, mock_embedder: MagicMock
    ) -> None:
        """
        Two chunks with the same starting text (overlap) should be deduplicated.
        """
        # Create two chunks that start with identical text (simulates chunk overlap)
        duplicate_text = "This is the repeated overlap text. " * 10
        unique_text = "This is completely different content. " * 5

        mock_store = MagicMock(spec=ChromaStore)
        mock_store.query.return_value = [
            _make_mock_result(duplicate_text, similarity=0.95),
            _make_mock_result(duplicate_text + " extra", similarity=0.90),  # near-dup
            _make_mock_result(unique_text, similarity=0.80),
        ]
        retriever = SemanticRetriever(embedder=mock_embedder, store=mock_store)

        results = retriever.retrieve_with_deduplication("Test query")

        # The near-duplicate (same first 200 chars) should be removed
        assert len(results) == 2

    def test_deduplication_preserves_unique_chunks(
        self, mock_embedder: MagicMock
    ) -> None:
        """
        Chunks with different text should all be preserved after deduplication.
        """
        mock_store = MagicMock(spec=ChromaStore)
        mock_store.query.return_value = [
            _make_mock_result("Completely unique content A " * 5, similarity=0.95),
            _make_mock_result("Completely unique content B " * 5, similarity=0.90),
            _make_mock_result("Completely unique content C " * 5, similarity=0.85),
        ]
        retriever = SemanticRetriever(embedder=mock_embedder, store=mock_store)

        results = retriever.retrieve_with_deduplication("Test")

        assert len(results) == 3, "All unique chunks should be preserved"

    def test_deduplication_single_result_unchanged(
        self, mock_embedder: MagicMock
    ) -> None:
        """With only one result, deduplication should return it unchanged."""
        mock_store = MagicMock(spec=ChromaStore)
        mock_store.query.return_value = [
            _make_mock_result("Only one result here", similarity=0.88),
        ]
        retriever = SemanticRetriever(embedder=mock_embedder, store=mock_store)

        results = retriever.retrieve_with_deduplication("Query")

        assert len(results) == 1
