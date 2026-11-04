"""
src/rag/__init__.py — Package initializer for the `rag` module.

When Python sees a folder containing __init__.py, it treats that folder
as a "package" — a collection of related modules you can import together.

This file runs automatically when anyone writes:
    from rag import config
    import rag.ingestion

It's intentionally kept minimal: just expose the version string and
let sub-packages manage their own exports.
"""

# The version of this package.
# We keep it in sync with pyproject.toml manually for now.
# In larger projects this is often auto-read from package metadata.
__version__ = "0.1.0"
