"""
src/rag/retrieval/__init__.py

Exposes the SemanticRetriever as the public API for the retrieval layer.
"""

from rag.retrieval.bm25 import BM25Retriever
from rag.retrieval.hybrid import HybridRetriever
from rag.retrieval.reranker import CrossEncoderReranker
from rag.retrieval.semantic import SemanticRetriever

__all__ = [
    "SemanticRetriever",
    "BM25Retriever",
    "HybridRetriever",
    "CrossEncoderReranker",
]
