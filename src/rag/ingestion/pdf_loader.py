
"""
PDF Loader — Extract text and metadata from PDF documents.

Responsibilities:
1. Validate the PDF file path.
2. Open and read the PDF safely.
3. Detect password-protected PDFs.
4. Extract text page by page.
5. Skip pages without extractable text.
6. Preserve source and page metadata.

Phase 1 limitations:
- Password-protected PDFs are not supported.
- Scanned PDFs requiring OCR are not supported.
- Complex tables and mathematical formulas may not extract correctly.
"""

from pathlib import Path

from loguru import logger
from pypdf import PdfReader


def load_pdf(path: str | Path) -> list[dict]:
    """
    Extract text from all readable pages of a PDF file.

    Each non-empty page becomes one document dictionary.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of dictionaries containing:
            - text: Extracted page text.
            - metadata:
                - source: Original PDF filename.
                - page: Page number (1-indexed).
                - file_path: Absolute path to the PDF.

    Raises:
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path points to a directory.
        ValueError: If the file is not a PDF or is password-protected.
        pypdf.errors.PdfReadError: If the PDF cannot be read.
    """

    # ---------------------------------------------------------
    # STEP 1: VALIDATE THE FILE PATH
    # ---------------------------------------------------------

    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")

    if not path.is_file():
        raise IsADirectoryError(
            f"Expected a PDF file, but received a directory: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a .pdf file, but received: {path.name}"
        )

    logger.info(f"Loading PDF: {path.name}")

    # ---------------------------------------------------------
    # STEP 2: OPEN AND READ THE PDF
    # ---------------------------------------------------------

    documents: list[dict] = []

    # Open the PDF in binary mode.
    # The context manager automatically closes the file
    # after extraction, even if an exception occurs.

    with path.open("rb") as pdf_file:

        reader = PdfReader(pdf_file)

        # Password-protected PDFs are outside Phase 1 scope.
        if reader.is_encrypted:
            raise ValueError(
                f"Password-protected PDFs are not supported "
                f"in Phase 1: {path.name}"
            )

        total_pages = len(reader.pages)

        logger.debug(
            f"Found {total_pages} pages in {path.name}"
        )

        # -----------------------------------------------------
        # STEP 3: EXTRACT TEXT FROM EACH PAGE
        # -----------------------------------------------------

        for page_index, page in enumerate(reader.pages):

            # Convert zero-based index into human-readable page number.
            page_number = page_index + 1

            try:
                raw_text = page.extract_text()

            except Exception as exc:
                logger.warning(
                    f"Could not extract text from page "
                    f"{page_number}/{total_pages} of {path.name}: {exc}"
                )
                continue

            # Skip blank pages and pages without extractable text.
            if not raw_text or not raw_text.strip():
                logger.warning(
                    f"Page {page_number}/{total_pages}: "
                    f"No extractable text — skipping"
                )
                continue

            cleaned_text = raw_text.strip()

            # -------------------------------------------------
            # STEP 4: BUILD THE DOCUMENT AND METADATA
            # -------------------------------------------------

            document = {
                "text": cleaned_text,
                "metadata": {
                    "source": path.name,
                    "page": page_number,
                    "file_path": str(path),
                },
            }

            documents.append(document)

    # ---------------------------------------------------------
    # STEP 5: LOG THE FINAL RESULT
    # ---------------------------------------------------------

    logger.success(
        f"Loaded {len(documents)}/{total_pages} pages "
        f"from {path.name}"
    )

    return documents
