"""
src/rag/vectorstore/__init__.py

Exposes the ChromaStore class as the public API.
"""

from rag.vectorstore.chroma_store import ChromaStore

__all__ = ["ChromaStore"]
