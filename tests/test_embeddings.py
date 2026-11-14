"""
tests/test_embeddings.py — Unit tests for the Embedder class.

TESTING STRATEGY FOR ML MODELS:
---------------------------------
We can't easily verify the *quality* of embeddings in unit tests
(that would require a golden dataset). Instead, we test structural
properties that MUST hold regardless of model quality:

  1. Shape: embedding dim matches the model's reported dimension
  2. Type: returns plain Python floats (not numpy arrays)
  3. Length: number of output vectors = number of input texts
  4. Normalization: L2 norm ≈ 1.0 (since we use normalize_embeddings=True)
  5. Similarity direction: "cat" is closer to "dog" than to "spacecraft"

MOCKING vs REAL MODELS:
------------------------
Loading a real Sentence Transformers model takes ~1-2 seconds and
downloads 80+ MB. For fast CI, you'd normally mock the model.
For a learning project, we test with the real model — it's only slow once
(subsequent runs use the cache).

IMPORTANT: These tests require `sentence-transformers` to be installed.
Run them after `pip install -e ".[dev]"`.
"""

import math

import pytest

from rag.embeddings import Embedder


# ---------------------------------------------------------------------------
# FIXTURE: shared embedder instance
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def embedder() -> Embedder:
    """
    Create one Embedder instance shared across all tests in this module.

    `scope="module"` means the fixture runs ONCE per test file (module),
    not once per test function. This avoids loading the model repeatedly
    and makes the test suite much faster.
    """
    return Embedder()  # uses default model from settings


# ---------------------------------------------------------------------------
# TESTS: embed_query
# ---------------------------------------------------------------------------
class TestEmbedQuery:
    """Tests for Embedder.embed_query()"""

    def test_embed_query_returns_list(self, embedder: Embedder) -> None:
        """embed_query should return a Python list, not a numpy array."""
        result = embedder.embed_query("What is machine learning?")
        assert isinstance(result, list)

    def test_embed_query_returns_floats(self, embedder: Embedder) -> None:
        """All elements in the embedding should be plain Python floats."""
        result = embedder.embed_query("Test query")
        assert all(isinstance(v, float) for v in result), (
            "Embedding values should be plain Python floats"
        )

    def test_embed_query_correct_dimension(self, embedder: Embedder) -> None:
        """
        The embedding length should match the model's declared dimension.
        For all-MiniLM-L6-v2, this is 384.
        """
        result = embedder.embed_query("Hello world")
        assert len(result) == embedder.embedding_dim, (
            f"Expected {embedder.embedding_dim} dims, got {len(result)}"
        )

    def test_embed_query_normalized(self, embedder: Embedder) -> None:
        """
        Because we set normalize_embeddings=True, the L2 norm of every
        embedding vector should be ≈ 1.0.

        L2 norm = sqrt(sum of squares of all elements)
        A unit vector has L2 norm = 1.0.

        Why does normalization matter?
        When vectors are normalized, cosine similarity equals their dot product.
        This makes comparison much cheaper computationally.
        """
        vec = embedder.embed_query("A normalized vector test")
        # Compute L2 norm: sqrt(v[0]^2 + v[1]^2 + ... + v[n]^2)
        l2_norm = math.sqrt(sum(v ** 2 for v in vec))
        assert abs(l2_norm - 1.0) < 1e-4, (
            f"Expected L2 norm ≈ 1.0, got {l2_norm:.6f}"
        )

    def test_embed_query_empty_raises(self, embedder: Embedder) -> None:
        """An empty query string should raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            embedder.embed_query("")

    def test_embed_query_whitespace_only_raises(self, embedder: Embedder) -> None:
        """A whitespace-only query should raise ValueError."""
        with pytest.raises(ValueError):
            embedder.embed_query("   ")

    def test_embed_query_deterministic(self, embedder: Embedder) -> None:
        """
        Embedding the same text twice should produce the same vector.
        Sentence Transformers models are deterministic (no dropout at inference).
        """
        text = "Determinism test"
        vec1 = embedder.embed_query(text)
        vec2 = embedder.embed_query(text)
        assert vec1 == vec2, "Same text should always produce the same embedding"


# ---------------------------------------------------------------------------
# TESTS: embed_chunks
# ---------------------------------------------------------------------------
class TestEmbedChunks:
    """Tests for Embedder.embed_chunks()"""

    def test_embed_chunks_returns_list(self, embedder: Embedder) -> None:
        """embed_chunks should return a list."""
        from rag.chunking import Chunk
        chunks = [Chunk(text="Hello", metadata={"source": "a.pdf"}, token_count=1)]
        result = embedder.embed_chunks(chunks, show_progress=False)
        assert isinstance(result, list)

    def test_embed_chunks_length_matches_input(self, embedder: Embedder) -> None:
        """Number of output pairs should equal number of input chunks."""
        from rag.chunking import Chunk
        chunks = [
            Chunk(text="First chunk", metadata={"source": "a.pdf"}, token_count=2),
            Chunk(text="Second chunk", metadata={"source": "a.pdf"}, token_count=2),
            Chunk(text="Third chunk", metadata={"source": "a.pdf"}, token_count=2),
        ]
        result = embedder.embed_chunks(chunks, show_progress=False)
        assert len(result) == 3

    def test_embed_chunks_returns_chunk_vector_pairs(self, embedder: Embedder) -> None:
        """Each element in the result should be a (Chunk, list[float]) tuple."""
        from rag.chunking import Chunk
        chunks = [Chunk(text="Test", metadata={}, token_count=1)]
        result = embedder.embed_chunks(chunks, show_progress=False)

        chunk, vector = result[0]
        assert isinstance(chunk, Chunk)
        assert isinstance(vector, list)

    def test_embed_chunks_vector_correct_dim(self, embedder: Embedder) -> None:
        """Each vector in the output should have the correct embedding dimension."""
        from rag.chunking import Chunk
        chunks = [Chunk(text="Dimension test", metadata={}, token_count=2)]
        result = embedder.embed_chunks(chunks, show_progress=False)

        _, vector = result[0]
        assert len(vector) == embedder.embedding_dim

    def test_embed_chunks_empty_input_returns_empty(self, embedder: Embedder) -> None:
        """Empty input list should return an empty list without errors."""
        result = embedder.embed_chunks([], show_progress=False)
        assert result == []

    def test_embed_chunks_preserves_chunk_reference(self, embedder: Embedder) -> None:
        """
        The Chunk objects returned in the pairs should be the same objects
        as the input (not copies). This ensures metadata is preserved exactly.
        """
        from rag.chunking import Chunk
        original_chunk = Chunk(
            text="Identity test",
            metadata={"source": "identity.pdf", "custom_field": "preserved"},
            token_count=2,
        )
        result = embedder.embed_chunks([original_chunk], show_progress=False)
        returned_chunk, _ = result[0]
        assert returned_chunk is original_chunk, "Chunk object should be the same reference"


# ---------------------------------------------------------------------------
# TESTS: Semantic properties
# ---------------------------------------------------------------------------
class TestSemanticProperties:
    """
    Tests that verify the semantic quality of embeddings.
    These are "sanity checks" — verifying that the model produces
    meaningful vectors, not just that it runs without crashing.
    """

    def test_similar_texts_have_higher_similarity(self, embedder: Embedder) -> None:
        """
        Two semantically similar texts should have higher cosine similarity
        than two semantically unrelated texts.

        Cosine similarity of normalized vectors = dot product.
        dot(v1, v2) = sum(v1[i] * v2[i] for all i)
        """
        vec_ml = embedder.embed_query("machine learning algorithms")
        vec_ai = embedder.embed_query("artificial intelligence methods")
        vec_cooking = embedder.embed_query("how to bake chocolate cake")

        # Dot product as cosine similarity (vectors are normalized)
        sim_related = sum(a * b for a, b in zip(vec_ml, vec_ai, strict=True))
        sim_unrelated = sum(a * b for a, b in zip(vec_ml, vec_cooking, strict=True))

        assert sim_related > sim_unrelated, (
            f"Related texts similarity ({sim_related:.3f}) should be higher "
            f"than unrelated ({sim_unrelated:.3f})"
        )

    def test_identical_texts_have_similarity_one(self, embedder: Embedder) -> None:
        """
        Identical texts embedded twice should have cosine similarity ≈ 1.0.
        (The dot product of a unit vector with itself = 1.0)
        """
        text = "The quick brown fox jumps over the lazy dog"
        vec1 = embedder.embed_query(text)
        vec2 = embedder.embed_query(text)

        similarity = sum(a * b for a, b in zip(vec1, vec2, strict=True))
        assert abs(similarity - 1.0) < 1e-5, f"Identical text similarity = {similarity}"
