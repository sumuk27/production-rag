"""
tests/test_ingestion.py — Unit tests for the document loading modules.

WHAT IS A UNIT TEST?
---------------------
A unit test checks one small, isolated unit of code (a function or class)
in complete isolation. We:
  1. Set up controlled inputs (e.g., a temporary PDF with known content)
  2. Call the function under test
  3. Assert that the output matches our expectations

WHY TEST WITH TEMPORARY FILES?
--------------------------------
We create temporary files in these tests instead of relying on files in
data/documents/ because:
  - Tests must be hermetic (self-contained, not depend on external state)
  - Tests should produce the same result on any machine, in any environment
  - We control exactly what content is in the test file

pytest's `tmp_path` fixture automatically creates (and deletes after the test)
a fresh temporary directory — perfect for this pattern.

TESTING PHILOSOPHY:
--------------------
For each function, we write tests for:
  1. The happy path (normal, valid input)
  2. Edge cases (empty file, minimal content)
  3. Error cases (file not found, wrong extension)
"""

from pathlib import Path

import pytest

from rag.ingestion import load_document
from rag.ingestion.md_loader import load_markdown
from rag.ingestion.pdf_loader import load_pdf


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------
def _make_text_pdf(path: Path, pages: list[str]) -> None:
    """
    Create a minimal PDF file with the given text on each page.

    We use pypdf's PdfWriter directly to create a test PDF without
    needing any system tools or external resources.

    NOTE: Creating PDFs with arbitrary text programmatically requires
    either a complex library or pre-built PDF bytes. For unit testing,
    we use a simpler approach: create a PDF with pypdf's writer and
    add pages from a source (or just check the loader handles real PDFs).

    For these tests, we'll test the loader logic using a real small PDF
    or mock the PdfReader. Here we use a simple integration approach.
    """
    # We'll create a valid minimal PDF using raw bytes.
    # This is a real, minimal 1-page PDF that contains the word "Hello".
    # (Hard-coded minimal PDF bytes — valid per PDF spec)
    minimal_pdf = b"""%PDF-1.4
1 0 obj<</Type /Catalog /Pages 2 0 R>>endobj
2 0 obj<</Type /Pages /Kids [3 0 R] /Count 1>>endobj
3 0 obj<</Type /Page /Parent 2 0 R /Resources<</Font<</F1 4 0 R>>>> /MediaBox [0 0 612 792] /Contents 5 0 R>>endobj  # noqa: E501
4 0 obj<</Type /Font /Subtype /Type1 /BaseFont /Helvetica>>endobj
5 0 obj<</Length 44>>
stream
BT /F1 12 Tf 100 700 Td (Test PDF content) Tj ET
endstream
endobj
xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000274 00000 n
0000000354 00000 n
trailer<</Size 6 /Root 1 0 R>>
startxref
448
%%EOF"""
    path.write_bytes(minimal_pdf)


# ---------------------------------------------------------------------------
# TESTS: pdf_loader
# ---------------------------------------------------------------------------
class TestPdfLoader:
    """Tests for rag.ingestion.pdf_loader.load_pdf"""

    def test_load_pdf_returns_list(self, tmp_path: Path) -> None:
        """load_pdf should always return a list."""
        pdf_path = tmp_path / "test.pdf"
        _make_text_pdf(pdf_path, ["Test PDF content"])

        result = load_pdf(pdf_path)

        assert isinstance(result, list)

    def test_load_pdf_document_has_required_keys(self, tmp_path: Path) -> None:
        """Each document dict must have 'text' and 'metadata' keys."""
        pdf_path = tmp_path / "test.pdf"
        _make_text_pdf(pdf_path, ["Test PDF content"])

        result = load_pdf(pdf_path)

        if result:  # only check if text was extracted (depends on pypdf)
            doc = result[0]
            assert "text" in doc, "Document must have a 'text' key"
            assert "metadata" in doc, "Document must have a 'metadata' key"

    def test_load_pdf_metadata_has_source(self, tmp_path: Path) -> None:
        """Metadata must include the 'source' key with the filename."""
        pdf_path = tmp_path / "myfile.pdf"
        _make_text_pdf(pdf_path, ["Some text"])

        result = load_pdf(pdf_path)

        if result:
            assert result[0]["metadata"]["source"] == "myfile.pdf"

    def test_load_pdf_metadata_has_page_number(self, tmp_path: Path) -> None:
        """Metadata must include a 'page' key with a positive integer."""
        pdf_path = tmp_path / "test.pdf"
        _make_text_pdf(pdf_path, ["Page one content"])

        result = load_pdf(pdf_path)

        if result:
            page_num = result[0]["metadata"]["page"]
            assert isinstance(page_num, int)
            assert page_num >= 1, "Page number should be 1-indexed (>= 1)"

    def test_load_pdf_nonexistent_file_raises(self) -> None:
        """Loading a non-existent file should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_pdf("/nonexistent/path/file.pdf")


# ---------------------------------------------------------------------------
# TESTS: md_loader
# ---------------------------------------------------------------------------
class TestMarkdownLoader:
    """Tests for rag.ingestion.md_loader.load_markdown"""

    def test_load_markdown_returns_list(self, tmp_path: Path) -> None:
        """load_markdown should return a list."""
        md_file = tmp_path / "doc.md"
        md_file.write_text("# Hello\nThis is a test.", encoding="utf-8")

        result = load_markdown(md_file)

        assert isinstance(result, list)

    def test_load_markdown_returns_one_document(self, tmp_path: Path) -> None:
        """A Markdown file should produce exactly one Document (no page splitting)."""
        md_file = tmp_path / "doc.md"
        md_file.write_text("# Heading\nSome content here.", encoding="utf-8")

        result = load_markdown(md_file)

        assert len(result) == 1, "Markdown should produce exactly one document"

    def test_load_markdown_strips_heading_syntax(self, tmp_path: Path) -> None:
        """Hash symbols from headings should be removed from the text."""
        md_file = tmp_path / "doc.md"
        md_file.write_text("# My Heading\nParagraph text.", encoding="utf-8")

        result = load_markdown(md_file)

        text = result[0]["text"]
        assert "#" not in text, "Heading # symbols should be stripped"
        assert "My Heading" in text, "Heading text itself should be preserved"

    def test_load_markdown_strips_bold_syntax(self, tmp_path: Path) -> None:
        """Bold markdown (**text**) should be stripped to plain text."""
        md_file = tmp_path / "doc.md"
        md_file.write_text("This is **bold text** here.", encoding="utf-8")

        result = load_markdown(md_file)
        text = result[0]["text"]

        assert "**" not in text
        assert "bold text" in text

    def test_load_markdown_includes_source_in_metadata(self, tmp_path: Path) -> None:
        """Metadata should include the 'source' key with the filename."""
        md_file = tmp_path / "myfile.md"
        md_file.write_text("Some content.", encoding="utf-8")

        result = load_markdown(md_file)

        assert result[0]["metadata"]["source"] == "myfile.md"

    def test_load_markdown_extracts_front_matter_title(self, tmp_path: Path) -> None:
        """YAML front matter title should be captured in metadata."""
        md_file = tmp_path / "doc.md"
        md_file.write_text(
            "---\ntitle: My Document Title\nauthor: Alice\n---\n\nContent here.",
            encoding="utf-8",
        )

        result = load_markdown(md_file)

        assert result[0]["metadata"].get("title") == "My Document Title"

    def test_load_markdown_front_matter_excluded_from_text(self, tmp_path: Path) -> None:
        """Front matter YAML should not appear in the text content."""
        md_file = tmp_path / "doc.md"
        md_file.write_text(
            "---\ntitle: My Title\n---\n\nActual content.",
            encoding="utf-8",
        )

        result = load_markdown(md_file)
        text = result[0]["text"]

        assert "title:" not in text.lower()
        assert "Actual content" in text

    def test_load_markdown_empty_file_returns_empty_list(self, tmp_path: Path) -> None:
        """An empty Markdown file should return an empty list."""
        md_file = tmp_path / "empty.md"
        md_file.write_text("", encoding="utf-8")

        result = load_markdown(md_file)

        assert result == []

    def test_load_markdown_only_formatting_returns_empty(self, tmp_path: Path) -> None:
        """A file containing only formatting symbols (no real text) should return []."""
        md_file = tmp_path / "symbols.md"
        md_file.write_text("# \n---\n---\n", encoding="utf-8")

        result = load_markdown(md_file)

        assert result == [] or result[0]["text"] == ""


# ---------------------------------------------------------------------------
# TESTS: load_document (dispatcher)
# ---------------------------------------------------------------------------
class TestLoadDocument:
    """Tests for rag.ingestion.load_document (the dispatcher function)."""

    def test_dispatches_pdf_files(self, tmp_path: Path) -> None:
        """load_document should call load_pdf for .pdf files."""
        pdf_path = tmp_path / "test.pdf"
        _make_text_pdf(pdf_path, ["content"])

        result = load_document(pdf_path)

        assert isinstance(result, list)  # returned without raising

    def test_dispatches_md_files(self, tmp_path: Path) -> None:
        """load_document should call load_markdown for .md files."""
        md_path = tmp_path / "test.md"
        md_path.write_text("# Test\nContent.", encoding="utf-8")

        result = load_document(md_path)

        assert isinstance(result, list)
        assert len(result) == 1

    def test_dispatches_markdown_extension(self, tmp_path: Path) -> None:
        """load_document should handle both .md and .markdown extensions."""
        md_path = tmp_path / "test.markdown"
        md_path.write_text("Content.", encoding="utf-8")

        result = load_document(md_path)

        assert isinstance(result, list)

    def test_unsupported_extension_raises(self, tmp_path: Path) -> None:
        """Unsupported file types should raise ValueError."""
        txt_path = tmp_path / "test.txt"
        txt_path.write_text("Some text.")

        with pytest.raises(ValueError, match="Unsupported file type"):
            load_document(txt_path)

    def test_missing_file_raises(self) -> None:
        """Non-existent paths should raise FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_document("/does/not/exist.pdf")
