"""
src/rag/ingestion/pdf_loader.py — Extract text from PDF files.

WHAT IS A PDF?
--------------
A PDF (Portable Document Format) is NOT plain text. It's a binary format
that describes exactly WHERE on a page each character should be drawn.
You can't just open it with open() — you need a library to decode it.

HOW pypdf WORKS:
----------------
pypdf reads the binary PDF structure, extracts all the text content from
each page, and returns it as Python strings. It handles:
  - Multi-column layouts (imperfectly — PDFs are hard)
  - Tables (as raw text, without structure)
  - Headers and footers (included in the extracted text)

LIMITATIONS:
------------
- Scanned PDFs (images of text): pypdf cannot read these — you'd need OCR
  (Optical Character Recognition) via a library like pytesseract.
- Complex tables: lose their structure and become messy text.
- Mathematical formulas: often extracted as gibberish symbols.

METADATA:
---------
Alongside the text, we attach "metadata" — information ABOUT the chunk.
This metadata travels with every chunk through the pipeline and eventually
appears as citations in the generated answer. Key fields:
  - source:    the filename (e.g., "machine_learning.pdf")
  - page:      the page number (1-indexed, human-friendly)
  - file_path: the full path, useful for debugging
"""

from pathlib import Path

from loguru import logger
from pypdf import PdfReader


def load_pdf(path: str | Path) -> list[dict]:
    """
    Extract text from all pages of a PDF file.

    Each page becomes one Document dict. If a page has no extractable
    text (e.g., it's an image-only page), it is skipped with a warning.

    Args:
        path: Path to the .pdf file.

    Returns:
        A list of dicts, one per non-empty page:
        [
            {
                "text": "The text content of the page...",
                "metadata": {
                    "source":    "filename.pdf",
                    "page":      1,           # 1-indexed
                    "file_path": "/absolute/path/to/filename.pdf",
                }
            },
            ...
        ]

    Raises:
        FileNotFoundError: If the file doesn't exist.
        pypdf.errors.PdfReadError: If the file is corrupted or encrypted.
    """
    path = Path(path).resolve()  # resolve() converts to absolute path

    logger.info(f"Loading PDF: {path.name}")

    # PdfReader opens the file and parses the PDF binary structure.
    # The context manager (with ... as) ensures the file is closed
    # properly even if an error occurs halfway through.
    reader = PdfReader(str(path))

    total_pages = len(reader.pages)
    logger.debug(f"  Found {total_pages} pages in {path.name}")

    documents: list[dict] = []

    for page_index, page in enumerate(reader.pages):
        # page_index is 0-based (first page = 0); we convert to 1-based for humans
        page_number = page_index + 1

        # extract_text() does the heavy lifting: decodes the PDF content stream
        # and returns all text on this page as one big string.
        raw_text = page.extract_text()

        # Some pages contain no text (e.g., a full-page image or a blank page).
        # We skip them to avoid adding empty chunks to the pipeline.
        if not raw_text or not raw_text.strip():
            logger.warning(f"  Page {page_number}/{total_pages}: no text extracted — skipping")
            continue

        # Clean up the text slightly:
        # .strip() removes leading/trailing whitespace
        # This doesn't do deep cleaning; the chunker handles further normalization.
        cleaned_text = raw_text.strip()

        documents.append(
            {
                "text": cleaned_text,
                "metadata": {
                    # source: just the filename, not the full path.
                    # This appears in citations: "Source: machine_learning.pdf, page 3"
                    "source": path.name,
                    # page: 1-indexed page number — matches what you see in a PDF viewer
                    "page": page_number,
                    # file_path: full path, useful for debugging or re-opening the file
                    "file_path": str(path),
                },
            }
        )

    logger.success(
        f"  Loaded {len(documents)}/{total_pages} pages from {path.name}"
    )

    return documents
