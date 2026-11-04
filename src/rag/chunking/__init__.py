"""
src/rag/chunking/__init__.py

Exposes the token-aware chunker as the public API for this sub-package.
"""

from rag.chunking.token_chunker import Chunk, TokenChunker

__all__ = ["TokenChunker", "Chunk"]
