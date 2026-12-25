"""
tests/test_generation.py — Unit tests for RAGAnswerer and citation validation.

MOCKING STRATEGY:
-----------------
RAGAnswerer uses the Google Gen AI SDK (`google.genai.Client`) to call Gemini.
In unit tests, we never make real network/API calls:
  - `settings.google_api_key` is monkeypatched to a dummy key.
  - `google.genai.Client` is monkeypatched to return a MagicMock whose
    `models.generate_content()` returns a controlled text response.

This lets us test citation parsing, validation, chunk filtering, source
deduplication, and insufficient-evidence handling deterministically and offline.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import rag.generation.answerer as answerer_module
from rag.generation.answerer import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    RAGAnswerer,
    RAGResponse,
)


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _make_chunk(
    text: str,
    source: str = "doc.pdf",
    page: int | None = 1,
    similarity: float = 0.85,
) -> dict:
    """Create a retrieved chunk dict matching SemanticRetriever output."""
    metadata: dict = {"source": source}
    if page is not None:
        metadata["page"] = page

    return {
        "text": text,
        "metadata": metadata,
        "similarity": similarity,
        "distance": round(1.0 - similarity, 4),
        "id": f"id_{source}_{page}_{hash(text)}",
    }


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------
@pytest.fixture
def mock_gemini_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """
    Patch `settings.google_api_key` and `genai.Client` so RAGAnswerer
    initializes without a real API key or network calls.
    """
    monkeypatch.setattr(answerer_module.settings, "google_api_key", "fake-test-key")

    client = MagicMock()
    client.models.generate_content.return_value = SimpleNamespace(
        text="Default answer [Source 1]."
    )

    monkeypatch.setattr(
        answerer_module.genai,
        "Client",
        lambda api_key: client,
    )
    return client


@pytest.fixture
def answerer(mock_gemini_client: MagicMock) -> RAGAnswerer:
    """Return a RAGAnswerer wired to the mocked Gemini client."""
    return RAGAnswerer()


@pytest.fixture
def sample_chunks() -> list[dict]:
    """Three distinct retrieved chunks from different sources."""
    return [
        _make_chunk("Gradient descent minimizes loss.", source="ml.pdf", page=1),
        _make_chunk("Backpropagation computes gradients.", source="dl.pdf", page=4),
        _make_chunk("Transformers use self-attention.", source="nlp.md", page=None),
    ]


# ---------------------------------------------------------------------------
# TESTS: _validate_citations()
# ---------------------------------------------------------------------------
class TestValidateCitations:
    """Unit tests for RAGAnswerer._validate_citations()."""

    def test_valid_single_citation(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """A single in-range citation is returned as valid with no invalid ones."""
        valid, invalid = answerer._validate_citations(
            "Gradient descent minimizes loss [Source 1].",
            sample_chunks,
        )
        assert valid == [1]
        assert invalid == []

    def test_valid_multiple_citations(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Multiple distinct in-range citations are returned sorted."""
        valid, invalid = answerer._validate_citations(
            "See [Source 3] and also [Source 1].",
            sample_chunks,
        )
        assert valid == [1, 3]
        assert invalid == []

    def test_duplicate_citations_are_deduplicated(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Repeated references to the same source appear only once."""
        valid, invalid = answerer._validate_citations(
            "First point [Source 2]. Second point [Source 2].",
            sample_chunks,
        )
        assert valid == [2]
        assert invalid == []

    def test_case_insensitive_citation_matching(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Citation matching should be case-insensitive (e.g., [source 2])."""
        valid, invalid = answerer._validate_citations(
            "Referenced in [source 2].",
            sample_chunks,
        )
        assert valid == [2]
        assert invalid == []

    def test_invalid_citation_out_of_range(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Citation numbers exceeding len(retrieved_chunks) are flagged invalid."""
        valid, invalid = answerer._validate_citations(
            "Claim from nonexistent chunk [Source 99].",
            sample_chunks,
        )
        assert valid == []
        assert invalid == [99]

    def test_invalid_citation_zero(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """[Source 0] is invalid because source numbering is 1-based."""
        valid, invalid = answerer._validate_citations(
            "Zero-indexed citation [Source 0].",
            sample_chunks,
        )
        assert valid == []
        assert invalid == [0]

    def test_mixed_valid_and_invalid_citations(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Valid and invalid citations are separated cleanly."""
        valid, invalid = answerer._validate_citations(
            "Supported [Source 1], hallucinated [Source 5] and [Source 0].",
            sample_chunks,
        )
        assert valid == [1]
        assert invalid == [0, 5]

    def test_answer_with_no_citations(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Answers without [Source N] markers yield empty valid and invalid lists."""
        valid, invalid = answerer._validate_citations(
            "An answer with no citations at all.",
            sample_chunks,
        )
        assert valid == []
        assert invalid == []

    def test_grouped_citations_repeated_source_keyword(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Grouped citations like [Source 1, Source 2] extract all numbers."""
        valid, invalid = answerer._validate_citations(
            "Supported by [Source 1, Source 2].",
            sample_chunks,
        )
        assert valid == [1, 2]
        assert invalid == []

    def test_grouped_citations_shorthand_numbers(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Shorthand grouped citations like [Source 1, 3] and [Sources 1, 2, 3] work."""
        valid, invalid = answerer._validate_citations(
            "See [Source 1, 3] and [Sources 1, 2, 3].",
            sample_chunks,
        )
        assert valid == [1, 2, 3]
        assert invalid == []

    def test_mixed_standalone_and_grouped_citations(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Standalone and grouped citations in the same answer are all extracted."""
        valid, invalid = answerer._validate_citations(
            "First [Source 1], then [Source 2, Source 3].",
            sample_chunks,
        )
        assert valid == [1, 2, 3]
        assert invalid == []

    def test_grouped_citations_with_duplicates(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Duplicate numbers across standalone and grouped citations are deduplicated."""
        valid, invalid = answerer._validate_citations(
            "Point A [Source 1, Source 2] and again [Source 1] and [Source 2, 2].",
            sample_chunks,
        )
        assert valid == [1, 2]
        assert invalid == []

    def test_grouped_citation_with_out_of_range_number(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Out-of-range numbers inside a grouped citation are flagged invalid."""
        valid, invalid = answerer._validate_citations(
            "Claim [Source 1, Source 99, Source 0].",
            sample_chunks,
        )
        assert valid == [1]
        assert invalid == [0, 99]

    @pytest.mark.parametrize(
        "malformed_answer",
        [
            "Missing number [Source] and [Source ].",
            "Non-numeric [Source abc].",
            "Negative number [Source -1].",
            "Decimal number [Source 1.5].",
            "Missing Source keyword [1, 2].",
            "Unbracketed Source 1 reference.",
            "Unclosed bracket [Source 1",
        ],
    )
    def test_malformed_citations_do_not_crash_or_match(
        self,
        answerer: RAGAnswerer,
        sample_chunks: list[dict],
        malformed_answer: str,
    ) -> None:
        """Malformed citation formats are safely ignored."""
        valid, invalid = answerer._validate_citations(
            malformed_answer,
            sample_chunks,
        )
        assert valid == []
        assert invalid == []


# ---------------------------------------------------------------------------
# TESTS: answer() citation integration
# ---------------------------------------------------------------------------
class TestAnswerCitationValidation:
    """Integration tests for citation handling inside RAGAnswerer.answer()."""

    def test_valid_citation_filters_chunks_and_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """Only the cited chunk and its source appear in RAGResponse."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Backpropagation computes gradients [Source 2]."
        )

        response = answerer.answer("How are gradients computed?", sample_chunks)

        assert response.chunks_used == [sample_chunks[1]]
        assert response.sources == [{"source": "dl.pdf", "page": 4}]

    def test_invalid_citation_numbers_are_excluded(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """Invalid [Source N] numbers do not crash and are excluded from response."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Fact [Source 1]. Hallucinated [Source 10] and [Source 0]."
        )

        response = answerer.answer("Explain gradient descent.", sample_chunks)

        assert response.chunks_used == [sample_chunks[0]]
        assert response.sources == [{"source": "ml.pdf", "page": 1}]

    def test_only_invalid_citations_returns_empty_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """If every citation is invalid, chunks_used and sources are empty."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Unsupported claim [Source 42]."
        )

        response = answerer.answer("Explain something.", sample_chunks)

        assert response.chunks_used == []
        assert response.sources == []

    def test_multiple_citations_include_all_cited_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """All valid cited chunks and their unique sources are included."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Combined insight [Source 1] and [Source 3]."
        )

        response = answerer.answer("Compare ML and NLP.", sample_chunks)

        assert response.chunks_used == [sample_chunks[0], sample_chunks[2]]
        assert response.sources == [
            {"source": "ml.pdf", "page": 1},
            {"source": "nlp.md"},
        ]

    def test_duplicate_citations_produce_unique_chunks_and_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """Duplicate [Source 1] references do not duplicate chunks_used or sources."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Point A [Source 1]. Point B [Source 1]. Point C [Source 1]."
        )

        response = answerer.answer("What is gradient descent?", sample_chunks)

        assert response.chunks_used == [sample_chunks[0]]
        assert response.sources == [{"source": "ml.pdf", "page": 1}]

    def test_answer_without_citations_returns_empty_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """An answer with no [Source N] citations returns empty chunks_used and sources."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Gradient descent is an optimization algorithm."
        )

        response = answerer.answer("What is gradient descent?", sample_chunks)

        assert response.chunks_used == []
        assert response.sources == []

    def test_insufficient_evidence_with_empty_chunks(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
    ) -> None:
        """Empty retrieved_chunks returns insufficient-evidence message and empty sources."""
        response = answerer.answer("What is quantum gravity?", [])

        assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert response.sources == []
        assert response.chunks_used == []
        mock_gemini_client.models.generate_content.assert_not_called()

    def test_insufficient_evidence_from_llm_returns_empty_sources(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """When the LLM returns insufficient evidence, sources and chunks_used are empty."""
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text=INSUFFICIENT_EVIDENCE_MESSAGE
        )

        response = answerer.answer("Unrelated question?", sample_chunks)

        assert response.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert response.sources == []
        assert response.chunks_used == []

    def test_multiple_chunks_same_document_page_numbering_and_dedup(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
    ) -> None:
        """
        [Source N] must map to retrieved chunk positions, not deduplicated sources.

        Here chunks 1 and 2 come from the same (source, page), and chunk 3 comes
        from another file. Citing [Source 1] and [Source 2] should keep both
        chunks in chunks_used while deduplicating sources to one entry.
        Citing [Source 3] must resolve to chunk 3 (notes.md), not fail or shift.
        """
        chunks = [
            _make_chunk("First chunk on page 2.", source="guide.pdf", page=2),
            _make_chunk("Second chunk on page 2.", source="guide.pdf", page=2),
            _make_chunk("Third chunk from notes.", source="notes.md", page=None),
        ]

        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="From page 2 [Source 1][Source 2], and from notes [Source 3]."
        )

        response = answerer.answer("Summarize the guide and notes.", chunks)

        assert response.chunks_used == chunks
        assert response.sources == [
            {"source": "guide.pdf", "page": 2},
            {"source": "notes.md"},
        ]

    def test_multiple_chunks_same_page_only_third_chunk_cited(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
    ) -> None:
        """
        Citing [Source 3] when chunks 1 & 2 share a page must still resolve to
        retrieved_chunks[2] (notes.md), proving numbering follows chunk order.
        """
        chunks = [
            _make_chunk("First chunk on page 2.", source="guide.pdf", page=2),
            _make_chunk("Second chunk on page 2.", source="guide.pdf", page=2),
            _make_chunk("Third chunk from notes.", source="notes.md", page=None),
        ]

        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Only notes mention this [Source 3]."
        )

        response = answerer.answer("What do the notes say?", chunks)

        assert response.chunks_used == [chunks[2]]
        assert response.sources == [{"source": "notes.md"}]

    def test_ten_chunks_preserves_original_citation_numbering(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
    ) -> None:
        """
        Regression test: with 10 retrieved chunks and citations [Source 2] and
        [Source 8], RAGResponse preserves original numbering [2, 8] for both
        chunks_used and format_with_sources() without renumbering to [1, 2].
        """
        chunks = [
            _make_chunk(f"Chunk {i} content.", source=f"doc{i}.pdf", page=i)
            for i in range(1, 11)
        ]

        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Evidence from [Source 2] and [Source 8]."
        )

        response = answerer.answer("What does the evidence say?", chunks)

        assert response.chunks_used == [chunks[1], chunks[7]]
        assert response.citation_numbers == [2, 8]
        assert response.sources == [
            {"source": "doc2.pdf", "page": 2},
            {"source": "doc8.pdf", "page": 8},
        ]

        formatted = response.format_with_sources()
        assert "  [2] doc2.pdf, page 2" in formatted
        assert "  [8] doc8.pdf, page 8" in formatted
        assert "  [1] " not in formatted

    def test_grouped_citation_in_answer_preserves_chunks_and_numbering(
        self,
        answerer: RAGAnswerer,
        mock_gemini_client: MagicMock,
        sample_chunks: list[dict],
    ) -> None:
        """
        Grouped citations in answer() extract all valid chunks, exclude
        out-of-range numbers, and preserve original numbering in format_with_sources().
        """
        mock_gemini_client.models.generate_content.return_value = SimpleNamespace(
            text="Combined evidence [Source 2, Source 3] and invalid [Source 99]."
        )

        response = answerer.answer("How do they work?", sample_chunks)

        assert response.chunks_used == [sample_chunks[1], sample_chunks[2]]
        assert response.citation_numbers == [2, 3]
        assert response.sources == [
            {"source": "dl.pdf", "page": 4},
            {"source": "nlp.md"},
        ]
        formatted = response.format_with_sources()
        assert "  [2] dl.pdf, page 4" in formatted
        assert "  [3] nlp.md" in formatted
        assert "  [1] " not in formatted


# ---------------------------------------------------------------------------
# TESTS: RAGResponse & input validation
# ---------------------------------------------------------------------------
class TestRAGResponseAndValidation:
    """Tests for RAGResponse formatting and RAGAnswerer input guards."""

    def test_format_with_sources_includes_sources(self) -> None:
        """format_with_sources() appends numbered source lines when sources exist."""
        response = RAGResponse(
            question="Q?",
            answer="A [Source 1].",
            sources=[{"source": "ml.pdf", "page": 3}, {"source": "notes.md"}],
        )
        formatted = response.format_with_sources()
        assert "**Answer:**" in formatted
        assert "**Sources:**" in formatted
        assert "ml.pdf, page 3" in formatted
        assert "notes.md" in formatted

    def test_format_with_sources_omits_sources_when_empty(self) -> None:
        """format_with_sources() omits the Sources section when sources is empty."""
        response = RAGResponse(
            question="Q?",
            answer=INSUFFICIENT_EVIDENCE_MESSAGE,
            sources=[],
        )
        formatted = response.format_with_sources()
        assert "**Answer:**" in formatted
        assert "**Sources:**" not in formatted

    def test_empty_question_raises(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Empty or whitespace questions raise ValueError."""
        with pytest.raises(ValueError, match="empty"):
            answerer.answer("   ", sample_chunks)

    def test_invalid_temperature_raises(
        self, answerer: RAGAnswerer, sample_chunks: list[dict]
    ) -> None:
        """Temperature outside [0.0, 1.0] raises ValueError."""
        with pytest.raises(ValueError, match="Temperature"):
            answerer.answer("Valid question?", sample_chunks, temperature=1.5)
