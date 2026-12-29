"""
tests/test_vectorstore.py — Unit tests for ChromaStore.

TESTING DATABASES IN UNIT TESTS:
----------------------------------
When testing a component that reads/writes persistent state (like a database),
we need to:
  1. Use a TEMPORARY directory for each test — so tests don't interfere
     with each other or with the real chroma_db/ directory.
  2. Clean up after each test — pytest's `tmp_path` fixture does this
     automatically (the temp dir is deleted after each test function).

We use tmp_path (provided by pytest) as the ChromaDB persistence directory.
This creates an isolated, fresh ChromaDB for each test.

WHAT WE TEST:
-------------
- add_chunks: items are actually stored and the count increases
- query: returns results in the correct format
- query: returns the most similar item first
- clear: empties the collection
- Metadata: source, page, similarity fields survive round-trips
"""

import math

import pytest

from rag.chunking import Chunk
from rag.vectorstore import ChromaStore


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _make_dummy_vector(seed: float, dim: int = 384) -> list[float]:
    """
    Create a normalized dummy embedding vector for testing.

    In production, vectors come from the Embedder. For vectorstore tests,
    we don't need meaningful vectors — just valid ones.

    We create a unit vector by putting all weight on one dimension, which
    gives us a simple, predictable vector we can reason about.
    """
    vec = [0.0] * dim
    # Set one component proportional to seed, then normalize
    vec[0] = math.cos(seed)
    vec[1] = math.sin(seed)
    # Normalize to unit length
    norm = math.sqrt(sum(v ** 2 for v in vec))
    return [v / norm for v in vec]


def _make_chunk(text: str, source: str = "test.pdf", page: int = 1, idx: int = 0) -> Chunk:
    """Create a test Chunk with predictable content."""
    return Chunk(
        text=text,
        metadata={"source": source, "page": page, "chunk_index": idx},
        token_count=len(text.split()),
    )


# ---------------------------------------------------------------------------
# FIXTURE
# ---------------------------------------------------------------------------
@pytest.fixture
def store(tmp_path):
    """
    A fresh ChromaStore backed by a temporary directory.
    `tmp_path` is a pytest built-in fixture that provides a unique
    temporary Path object that is deleted after each test.
    """
    return ChromaStore(
        persist_directory=tmp_path / "chroma_test",
        collection_name="test_collection",
    )


# ---------------------------------------------------------------------------
# TESTS: add_chunks
# ---------------------------------------------------------------------------
class TestAddChunks:
    """Tests for ChromaStore.add_chunks()"""

    def test_add_chunks_increases_count(self, store: ChromaStore) -> None:
        """Adding chunks should increase the stored item count."""
        assert store.count() == 0  # starts empty

        chunk = _make_chunk("Hello world content")
        vector = _make_dummy_vector(0.5)
        store.add_chunks([(chunk, vector)])

        assert store.count() == 1

    def test_add_multiple_chunks(self, store: ChromaStore) -> None:
        """Adding N chunks should result in N items in the store."""
        chunks_with_embeddings = [
            (_make_chunk(f"Content number {i}", idx=i), _make_dummy_vector(float(i) * 0.1))
            for i in range(5)
        ]
        store.add_chunks(chunks_with_embeddings)

        assert store.count() == 5

    def test_add_chunks_empty_input_is_safe(self, store: ChromaStore) -> None:
        """Calling add_chunks with an empty list should not raise an error."""
        count_before = store.count()
        store.add_chunks([])  # should not raise
        assert store.count() == count_before

    def test_add_chunks_is_idempotent(self, store: ChromaStore) -> None:
        """
        Adding the same chunk twice (same source + index + text) should
        NOT create a duplicate — it should upsert (overwrite).
        """
        chunk = _make_chunk("Idempotent content", source="idem.pdf", idx=0)
        vector = _make_dummy_vector(0.3)

        store.add_chunks([(chunk, vector)])
        assert store.count() == 1

        # Add the "same" chunk again (same content → same deterministic ID)
        store.add_chunks([(chunk, vector)])
        assert store.count() == 1, "Upserting same chunk should not create a duplicate"

    def test_add_chunks_returns_total_count(self, store: ChromaStore) -> None:
        """add_chunks should return the total number of items after insertion."""
        chunk = _make_chunk("Return value test")
        vector = _make_dummy_vector(0.7)

        total = store.add_chunks([(chunk, vector)])
        assert total == 1


# ---------------------------------------------------------------------------
# TESTS: query
# ---------------------------------------------------------------------------
class TestQuery:
    """Tests for ChromaStore.query()"""

    @pytest.fixture
    def populated_store(self, store: ChromaStore) -> ChromaStore:
        """
        A ChromaStore pre-populated with 3 chunks for query testing.
        We use vectors that are clearly distinct from each other:
          - Chunk 0: vector pointing at angle 0 (seed=0.0)
          - Chunk 1: vector pointing at angle π/4
          - Chunk 2: vector pointing at angle π/2
        """
        items = [
            (_make_chunk("Machine learning introduction", idx=0), _make_dummy_vector(0.0)),
            (_make_chunk("Deep neural networks overview", idx=1), _make_dummy_vector(1.0)),
            (_make_chunk("Python programming basics", idx=2), _make_dummy_vector(2.0)),
        ]
        store.add_chunks(items)
        return store

    def test_query_returns_list(self, populated_store: ChromaStore) -> None:
        """query() should always return a list."""
        result = populated_store.query(_make_dummy_vector(0.1))
        assert isinstance(result, list)

    def test_query_returns_correct_number(self, populated_store: ChromaStore) -> None:
        """query(top_k=N) should return at most N results."""
        result = populated_store.query(_make_dummy_vector(0.0), top_k=2)
        assert len(result) <= 2

    def test_query_result_has_required_keys(self, populated_store: ChromaStore) -> None:
        """Each result dict should have 'text', 'metadata', 'similarity', 'distance', 'id'."""
        result = populated_store.query(_make_dummy_vector(0.0), top_k=1)
        assert len(result) >= 1

        r = result[0]
        assert "text" in r, "Result must have 'text' key"
        assert "metadata" in r, "Result must have 'metadata' key"
        assert "similarity" in r, "Result must have 'similarity' key"
        assert "distance" in r, "Result must have 'distance' key"
        assert "id" in r, "Result must have 'id' key"

    def test_query_similarity_is_float_between_0_and_1(self, populated_store: ChromaStore) -> None:
        """Similarity scores should be floats in the range [0, 1]."""
        results = populated_store.query(_make_dummy_vector(0.5))
        for r in results:
            sim = r["similarity"]
            assert isinstance(sim, float)
            assert 0.0 <= sim <= 1.0, f"Similarity {sim} out of [0, 1] range"

    def test_query_results_sorted_by_similarity(self, populated_store: ChromaStore) -> None:
        """Results should be sorted from highest similarity to lowest."""
        results = populated_store.query(_make_dummy_vector(0.0), top_k=3)
        similarities = [r["similarity"] for r in results]
        assert similarities == sorted(similarities, reverse=True), (
            "Results should be sorted by descending similarity"
        )

    def test_query_metadata_source_preserved(self, populated_store: ChromaStore) -> None:
        """The 'source' field from chunk metadata should survive storage and retrieval."""
        results = populated_store.query(_make_dummy_vector(0.0), top_k=3)
        sources = {r["metadata"].get("source") for r in results}
        assert "test.pdf" in sources, "Source metadata should be preserved in query results"

    def test_query_empty_store_returns_empty(self, store: ChromaStore) -> None:
        """Querying an empty collection should return an empty list, not raise an error."""
        result = store.query(_make_dummy_vector(0.5))
        assert result == []


# ---------------------------------------------------------------------------
# TESTS: clear
# ---------------------------------------------------------------------------
class TestClear:
    """Tests for ChromaStore.clear()"""

    def test_clear_removes_all_items(self, store: ChromaStore) -> None:
        """After clear(), the collection should be empty."""
        # Add some items
        for i in range(3):
            chunk = _make_chunk(f"Item {i}", idx=i)
            store.add_chunks([(chunk, _make_dummy_vector(float(i)))])

        assert store.count() == 3

        store.clear()

        assert store.count() == 0

    def test_can_add_after_clear(self, store: ChromaStore) -> None:
        """After clearing, the store should still be usable for new items."""
        chunk = _make_chunk("Pre-clear content")
        store.add_chunks([(chunk, _make_dummy_vector(0.1))])
        store.clear()

        new_chunk = _make_chunk("Post-clear content")
        store.add_chunks([(new_chunk, _make_dummy_vector(0.2))])

        assert store.count() == 1


# ---------------------------------------------------------------------------
# TESTS: persistence across restarts
# ---------------------------------------------------------------------------
class TestPersistence:
    """Tests that ChromaStore persists data on disk across client restarts."""

    def test_data_survives_reopen_and_reupsert_does_not_duplicate(
        self, tmp_path
    ) -> None:
        """
        Closing and reopening ChromaStore on the same directory should
        preserve all chunks, metadata, and allow querying; re-upserting
        the same chunks should not create duplicates.
        """
        import gc

        db_dir = tmp_path / "chroma_persist"
        collection = "persist_test"

        chunk_a = _make_chunk("Persistent chunk A", source="alpha.md", page=1, idx=0)
        chunk_b = _make_chunk("Persistent chunk B", source="beta.pdf", page=2, idx=1)
        vec_a = _make_dummy_vector(0.1)
        vec_b = _make_dummy_vector(1.2)

        # First session: create store and add chunks
        store_1 = ChromaStore(persist_directory=db_dir, collection_name=collection)
        store_1.add_chunks([(chunk_a, vec_a), (chunk_b, vec_b)])
        assert store_1.count() == 2

        # Simulate application shutdown
        del store_1
        gc.collect()

        # Second session: reopen store from the same directory
        store_2 = ChromaStore(persist_directory=db_dir, collection_name=collection)
        assert store_2.count() == 2

        results = store_2.query(vec_a, top_k=2)
        assert len(results) == 2
        assert results[0]["text"] == "Persistent chunk A"
        assert results[0]["metadata"]["source"] == "alpha.md"

        # Re-upserting identical chunks after restart must not duplicate
        store_2.add_chunks([(chunk_a, vec_a), (chunk_b, vec_b)])
        assert store_2.count() == 2


# ---------------------------------------------------------------------------
# TESTS: get_all_documents
# ---------------------------------------------------------------------------
class TestGetAllDocuments:
    """Tests for ChromaStore.get_all_documents()"""

    def test_empty_collection_returns_empty_list(self, store: ChromaStore) -> None:
        """get_all_documents() should return [] on an empty collection."""
        assert store.get_all_documents() == []

    def test_returns_all_persisted_chunks_with_ids_and_metadata(
        self, tmp_path
    ) -> None:
        """
        get_all_documents() should return every stored chunk's id, text, and
        metadata, including after reopening PersistentClient.
        """
        import gc

        db_dir = tmp_path / "chroma_get_all"
        store_1 = ChromaStore(
            persist_directory=db_dir,
            collection_name="get_all_test",
        )
        chunk_1 = _make_chunk("First stored chunk", source="one.md", page=1, idx=0)
        chunk_2 = _make_chunk("Second stored chunk", source="two.pdf", page=3, idx=1)

        store_1.add_chunks([
            (chunk_1, _make_dummy_vector(0.2)),
            (chunk_2, _make_dummy_vector(1.1)),
        ])

        del store_1
        gc.collect()

        store_2 = ChromaStore(
            persist_directory=db_dir,
            collection_name="get_all_test",
        )
        docs = store_2.get_all_documents()

        assert len(docs) == 2
        by_text = {doc["text"]: doc for doc in docs}

        assert by_text["First stored chunk"]["metadata"]["source"] == "one.md"
        assert by_text["First stored chunk"]["id"] == ChromaStore._make_chunk_id(chunk_1)
        assert by_text["Second stored chunk"]["metadata"]["source"] == "two.pdf"
        assert by_text["Second stored chunk"]["metadata"]["page"] == 3
        assert by_text["Second stored chunk"]["id"] == ChromaStore._make_chunk_id(chunk_2)
        assert store_2.count() == 2
