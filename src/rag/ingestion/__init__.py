"""
src/rag/ingestion/__init__.py

Makes `ingestion` a Python sub-package and re-exports the public API
so callers can write either:
    from rag.ingestion import load_document        # short form
    from rag.ingestion.pdf_loader import load_pdf  # explicit form

We expose a single `load_document` dispatcher that picks the right
loader based on the file extension — the rest of the pipeline never
needs to know whether the source was a PDF or Markdown file.
"""

from pathlib import Path

from rag.ingestion.md_loader import load_markdown
from rag.ingestion.pdf_loader import load_pdf

# A type alias for what loaders return: a list of dicts, each containing
# a 'text' string and a 'metadata' dict.
# Example:
#   [
#       {"text": "Introduction to ML...", "metadata": {"source": "ml.pdf", "page": 1}},
#       {"text": "Supervised learning...", "metadata": {"source": "ml.pdf", "page": 2}},
#   ]
Document = dict  # We'll keep this simple for Phase 1


def load_document(path: str | Path) -> list[Document]:
    """
    Dispatch to the correct loader based on file extension.

    Args:
        path: Absolute or relative path to a .pdf or .md file.

    Returns:
        A list of Document dicts, one per page (PDF) or one per file (Markdown).

    Raises:
        ValueError: If the file extension is not supported.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return load_pdf(path)
    elif suffix in {".md", ".markdown"}:
        return load_markdown(path)
    else:
        raise ValueError(
            f"Unsupported file type: '{suffix}'. "
            f"Supported types: .pdf, .md, .markdown"
        )


# Public API — what `from rag.ingestion import *` exposes
__all__ = ["load_document", "load_pdf", "load_markdown", "Document"]
