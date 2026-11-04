"""
src/rag/generation/__init__.py

Exposes the RAGAnswerer as the public API for the generation layer.
"""

from rag.generation.answerer import RAGAnswerer

__all__ = ["RAGAnswerer"]
