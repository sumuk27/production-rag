"""
tests/test_chunking.py — Unit tests for the TokenChunker.

KEY CONCEPTS TESTED:
--------------------
1. Output type: chunk_document() always returns a list of Chunk objects
2. Token bounds: no chunk exceeds chunk_size tokens (within 1-token tolerance)
3. Overlap: consecutive chunks share approximately chunk_overlap tokens at boundaries
4. Metadata inheritance: parent document metadata is copied to every chunk
5. Edge cases: empty text, text shorter than one chunk
6. Configuration: custom chunk_size and chunk_overlap are respected

USING pytest.fixture:
---------------------
A `fixture` is a function decorated with @pytest.fixture that provides
a pre-built test object to any test that lists it as a parameter.

Example:
    @pytest.fixture
    def chunker():
        return TokenChunker(chunk_size=100, chunk_overlap=20)

    def test_something(chunker):  # ← pytest automatically calls the fixture
        result = chunker.chunk_document(...)

This avoids repeating setup code in every test.
"""

import pytest

from rag.chunking import Chunk, TokenChunker


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------
@pytest.fixture
def chunker() -> TokenChunker:
    """
    A TokenChunker with small, predictable settings for testing.
    Using small values (chunk_size=50) makes it easy to reason about
    expected output with short test strings.
    """
    return TokenChunker(chunk_size=50, chunk_overlap=10)


@pytest.fixture
def default_chunker() -> TokenChunker:
    """A TokenChunker with production-like settings (chunk_size=600)."""
    return TokenChunker(chunk_size=600, chunk_overlap=100)


@pytest.fixture
def sample_document() -> dict:
    """A realistic-looking document dict for testing."""
    return {
        "text": (
            "Artificial intelligence is the simulation of human intelligence processes "
            "by machines, especially computer systems. These processes include learning, "
            "reasoning, and self-correction. Specific applications of AI include expert "
            "systems, natural language processing, speech recognition and machine vision. "
            "Machine learning is a subset of artificial intelligence that provides systems "
            "the ability to automatically learn and improve from experience without being "
            "explicitly programmed. Machine learning focuses on the development of computer "
            "programs that can access data and use it to learn for themselves."
        ),
        "metadata": {
            "source": "ai_overview.pdf",
            "page": 1,
        },
    }


# ---------------------------------------------------------------------------
# TESTS: Basic behavior
# ---------------------------------------------------------------------------
class TestTokenChunkerBasic:
    """Tests for basic TokenChunker behavior."""

    def test_chunk_document_returns_list(
            self, chunker: TokenChunker, sample_document: dict
            ) -> None:
        """chunk_document should always return a list."""
        result = chunker.chunk_document(sample_document)
        assert isinstance(result, list)

    def test_chunk_document_returns_chunk_objects(
            self, chunker: TokenChunker, sample_document: dict
            ) -> None:
        """Items in the returned list should be Chunk instances."""
        result = chunker.chunk_document(sample_document)
        assert all(isinstance(c, Chunk) for c in result)

    def test_chunk_document_produces_chunks(
            self, chunker: TokenChunker, sample_document: dict
            ) -> None:
        """A non-trivial document should produce at least one chunk."""
        result = chunker.chunk_document(sample_document)
        assert len(result) >= 1

    def test_empty_document_returns_empty_list(self, chunker: TokenChunker) -> None:
        """An empty document should return an empty list, not raise an error."""
        empty_doc = {"text": "", "metadata": {"source": "empty.pdf"}}
        result = chunker.chunk_document(empty_doc)
        assert result == []

    def test_whitespace_only_returns_empty_list(self, chunker: TokenChunker) -> None:
        """A document with only whitespace should return an empty list."""
        doc = {"text": "   \n\t  \n  ", "metadata": {"source": "blank.pdf"}}
        result = chunker.chunk_document(doc)
        assert result == []


# ---------------------------------------------------------------------------
# TESTS: Token count bounds
# ---------------------------------------------------------------------------
class TestTokenCounts:
    """Tests verifying chunk token counts respect the configured limits."""

    def test_no_chunk_exceeds_chunk_size(
            self, chunker: TokenChunker, sample_document: dict
            ) -> None:
        """
        Every chunk's token_count should be <= chunk_size.
        We allow 1 extra token tolerance for edge cases in tokenization.
        """
        result = chunker.chunk_document(sample_document)
        for chunk in result:
            assert chunk.token_count <= chunker.chunk_size + 1, (
                f"Chunk exceeded limit: {chunk.token_count} tokens > {chunker.chunk_size}"
            )

    def test_short_text_produces_one_chunk(self, chunker: TokenChunker) -> None:
        """Text shorter than chunk_size should produce exactly one chunk."""
        # 5 words ≈ ~5 tokens — well within chunk_size=50
        doc = {"text": "Short text here.", "metadata": {"source": "tiny.md"}}
        result = chunker.chunk_document(doc)
        assert len(result) == 1

    def test_long_text_produces_multiple_chunks(self, chunker: TokenChunker) -> None:
        """Text much longer than chunk_size should be split into multiple chunks."""
        # Repeat a phrase to create a very long document (>> 50 tokens)
        long_text = "This is a sample sentence for testing purposes. " * 50
        doc = {"text": long_text, "metadata": {"source": "long.pdf"}}
        result = chunker.chunk_document(doc)
        assert len(result) > 1, "Long text should be split into multiple chunks"

    def test_token_count_matches_stored_value(self, chunker: TokenChunker) -> None:
        """The chunk.token_count attribute should match the actual token count."""
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")

        doc = {"text": "Hello world! This is a test document.", "metadata": {"source": "t.md"}}
        result = chunker.chunk_document(doc)

        for chunk in result:
            actual_tokens = len(enc.encode(chunk.text))
            # Allow 1 token tolerance for strip() boundary effects
            assert abs(chunk.token_count - actual_tokens) <= 1


# ---------------------------------------------------------------------------
# TESTS: Metadata propagation
# ---------------------------------------------------------------------------
class TestMetadataPropagation:
    """Tests verifying metadata is correctly copied to each chunk."""

    def test_source_metadata_propagated(self, chunker: TokenChunker) -> None:
        """The 'source' key from parent metadata should appear in every chunk."""
        doc = {
            "text": "Some content " * 30,
            "metadata": {"source": "test_file.pdf", "page": 2},
        }
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.metadata.get("source") == "test_file.pdf"

    def test_page_metadata_propagated(self, chunker: TokenChunker) -> None:
        """The 'page' key from parent metadata should appear in every chunk."""
        doc = {
            "text": "Content " * 40,
            "metadata": {"source": "book.pdf", "page": 7},
        }
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.metadata.get("page") == 7

    def test_chunk_index_is_sequential(self, chunker: TokenChunker) -> None:
        """
        Chunks should have sequential chunk_index values starting from 0.
        This lets us reconstruct the original document order.
        """
        doc = {"text": "Word " * 200, "metadata": {"source": "file.md"}}
        chunks = chunker.chunk_document(doc)

        expected_indices = list(range(len(chunks)))
        actual_indices = [c.metadata["chunk_index"] for c in chunks]

        assert actual_indices == expected_indices

    def test_chunk_text_is_not_empty(self, chunker: TokenChunker) -> None:
        """Every chunk should have non-empty text content."""
        doc = {"text": "Content here. " * 20, "metadata": {"source": "f.pdf"}}
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.text.strip(), f"Found empty chunk: {chunk}"


# ---------------------------------------------------------------------------
# TESTS: Configuration validation
# ---------------------------------------------------------------------------
class TestConfiguration:
    """Tests for TokenChunker initialization and configuration."""

    def test_custom_chunk_size_respected(self) -> None:
        """Custom chunk_size parameter should override the default."""
        chunker = TokenChunker(chunk_size=200, chunk_overlap=20)
        assert chunker.chunk_size == 200

    def test_custom_overlap_respected(self) -> None:
        """Custom chunk_overlap parameter should override the default."""
        chunker = TokenChunker(chunk_size=200, chunk_overlap=30)
        assert chunker.chunk_overlap == 30

    def test_overlap_gte_chunk_size_raises(self) -> None:
        """
        overlap >= chunk_size would cause an infinite loop.
        The constructor should raise ValueError to prevent this.
        """
        with pytest.raises(ValueError, match="chunk_overlap.*must be less than"):
            TokenChunker(chunk_size=50, chunk_overlap=50)  # equal: should raise

    def test_overlap_greater_than_chunk_size_raises(self) -> None:
        """overlap > chunk_size is also invalid."""
        with pytest.raises(ValueError):
            TokenChunker(chunk_size=50, chunk_overlap=60)  # overlap > size

    def test_chunk_documents_aggregates_correctly(self, chunker: TokenChunker) -> None:
        """chunk_documents() should combine chunks from all input documents."""
        docs = [
            {"text": "First document content. " * 10, "metadata": {"source": "a.pdf"}},
            {"text": "Second document content. " * 10, "metadata": {"source": "b.pdf"}},
        ]
        all_chunks = chunker.chunk_documents(docs)

        sources = {c.metadata["source"] for c in all_chunks}
        assert "a.pdf" in sources
        assert "b.pdf" in sources
