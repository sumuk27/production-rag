"""
src/rag/retrieval/__init__.py

Exposes the SemanticRetriever as the public API for the retrieval layer.
"""

from rag.retrieval.semantic import SemanticRetriever

__all__ = ["SemanticRetriever"]
