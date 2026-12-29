"""
tests/test_bm25.py — Unit and ChromaStore-backed tests for BM25Retriever.
"""

from __future__ import annotations

import gc
from unittest.mock import MagicMock

import pytest

from rag.chunking import Chunk
from rag.retrieval import BM25Retriever
from rag.vectorstore import ChromaStore


def _dummy_vector(seed: int = 0, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    vec[seed % dim] = 1.0
    return vec


def _make_chunk(
    text: str,
    source: str = "doc.pdf",
    page: int | None = 1,
    idx: int = 0,
) -> Chunk:
    metadata: dict = {"source": source, "chunk_index": idx}
    if page is not None:
        metadata["page"] = page
    return Chunk(text=text, metadata=metadata, token_count=len(text.split()))


@pytest.fixture
def temp_store(tmp_path) -> ChromaStore:
    """Isolated ChromaStore backed by a temporary directory."""
    return ChromaStore(
        persist_directory=tmp_path / "chroma_bm25",
        collection_name="bm25_test",
    )


class TestBM25ValidationAndEmpty:
    """Validation and empty-collection behavior."""

    def test_empty_collection_returns_empty_list(
        self, temp_store: ChromaStore
    ) -> None:
        retriever = BM25Retriever(store=temp_store)
        assert retriever.retrieve("anything") == []

    @pytest.mark.parametrize("bad_query", ["", "   ", "\n\t"])
    def test_empty_query_raises_value_error(
        self, temp_store: ChromaStore, bad_query: str
    ) -> None:
        retriever = BM25Retriever(store=temp_store)
        with pytest.raises(ValueError, match="empty"):
            retriever.retrieve(bad_query)

    @pytest.mark.parametrize(
        ("bad_top_k", "exc_type"),
        [(0, ValueError), (-2, ValueError), (True, TypeError), ("5", TypeError)],
    )
    def test_invalid_top_k_raises(
        self, temp_store: ChromaStore, bad_top_k, exc_type
    ) -> None:
        retriever = BM25Retriever(store=temp_store)
        with pytest.raises(exc_type):
            retriever.retrieve("valid query", top_k=bad_top_k)

    def test_no_match_query_returns_empty_list(
        self, temp_store: ChromaStore
    ) -> None:
        c1 = _make_chunk("Python vector databases store embeddings.", idx=0)
        c2 = _make_chunk("ChromaDB persists collections to disk.", idx=1)
        temp_store.add_chunks([(c1, _dummy_vector(0)), (c2, _dummy_vector(1))])

        retriever = BM25Retriever(store=temp_store)
        assert retriever.retrieve("xylophone astrophysics") == []
        assert retriever.retrieve("??? !!! ---") == []


class TestBM25MatchingAndMetadata:
    """Keyword, entity, code matching, tie-breaking, and metadata preservation."""

    def test_exact_keyword_and_named_entity_and_code_matching(
        self, temp_store: ChromaStore
    ) -> None:
        c_keyword = _make_chunk(
            "They wiped them out with German efficiency: gleichgeschaltet!",
            source="sample.pdf",
            page=9,
            idx=1,
        )
        c_entity = _make_chunk(
            "Abraham Mekheles from Sencimin arranged Sylvia's wedding.",
            source="sample.pdf",
            page=2,
            idx=0,
        )
        c_code = _make_chunk(
            "Python Example: def greet(): print('Hello RAG!')",
            source="sample.md",
            page=None,
            idx=0,
        )
        c_noise = _make_chunk(
            "The snow fell gently over the East River bridge.",
            source="sample.pdf",
            page=6,
            idx=2,
        )
        temp_store.add_chunks([
            (c_keyword, _dummy_vector(0)),
            (c_entity, _dummy_vector(1)),
            (c_code, _dummy_vector(2)),
            (c_noise, _dummy_vector(3)),
        ])

        retriever = BM25Retriever(store=temp_store)

        # Exact rare keyword
        kw_results = retriever.retrieve("gleichgeschaltet", top_k=2)
        assert len(kw_results) == 1
        assert kw_results[0]["id"] == ChromaStore._make_chunk_id(c_keyword)
        assert kw_results[0]["metadata"]["source"] == "sample.pdf"
        assert kw_results[0]["metadata"]["page"] == 9
        assert kw_results[0]["similarity"] is None
        assert isinstance(kw_results[0]["bm25_score"], float)

        # Named entity
        ent_results = retriever.retrieve("Abraham Mekheles", top_k=2)
        assert len(ent_results) >= 1
        assert ent_results[0]["id"] == ChromaStore._make_chunk_id(c_entity)

        # Technical / code keyword
        code_results = retriever.retrieve("greet()", top_k=2)
        assert len(code_results) == 1
        assert code_results[0]["id"] == ChromaStore._make_chunk_id(c_code)
        assert code_results[0]["metadata"]["source"] == "sample.md"

    def test_deterministic_tie_breaking_by_chunk_id(self) -> None:
        """Chunks with identical BM25 scores are ordered deterministically by ID."""
        mock_store = MagicMock(spec=ChromaStore)
        # Identical token structure => identical BM25 scores
        mock_store.get_all_documents.return_value = [
            {"id": "id_c", "text": "alpha beta", "metadata": {"source": "c.md"}},
            {"id": "id_a", "text": "alpha gamma", "metadata": {"source": "a.md"}},
            {"id": "id_b", "text": "alpha delta", "metadata": {"source": "b.md"}},
        ]

        retriever = BM25Retriever(store=mock_store)
        results = retriever.retrieve("alpha", top_k=3)

        assert [r["id"] for r in results] == ["id_a", "id_b", "id_c"]


class TestBM25Lifecycle:
    """Lazy initialization, invalidation, and restart rebuilding."""

    def test_lazy_init_and_invalidation_after_adding_chunks(
        self, temp_store: ChromaStore
    ) -> None:
        c1 = _make_chunk("Initial chunk about retrieval.", source="a.md", idx=0)
        temp_store.add_chunks([(c1, _dummy_vector(0))])

        retriever = BM25Retriever(store=temp_store)
        # Lazy: index not built until retrieve() is called
        assert retriever._initialized is False

        assert len(retriever.retrieve("retrieval")) == 1
        assert retriever._initialized is True
        assert retriever.retrieve("reranking") == []

        # Add a new chunk to ChromaDB
        c2 = _make_chunk("Second chunk about cross-encoder reranking.", source="b.md", idx=0)
        temp_store.add_chunks([(c2, _dummy_vector(1))])

        # Without invalidation, cached index doesn't see c2 yet
        assert retriever.retrieve("reranking") == []

        # After invalidation, next retrieve() rebuilds from ChromaStore
        retriever.invalidate()
        assert retriever._initialized is False

        results = retriever.retrieve("reranking")
        assert len(results) == 1
        assert results[0]["id"] == ChromaStore._make_chunk_id(c2)

    def test_rebuilds_from_persisted_store_after_restart(self, tmp_path) -> None:
        db_dir = tmp_path / "chroma_restart"
        c1 = _make_chunk(
            "Responsum from the rabbi of Tarnow.",
            source="sample.pdf",
            page=4,
            idx=0,
        )

        store_1 = ChromaStore(persist_directory=db_dir, collection_name="restart_bm25")
        store_1.add_chunks([(c1, _dummy_vector(0))])
        del store_1
        gc.collect()

        # Simulated restart: new ChromaStore + new BM25Retriever
        store_2 = ChromaStore(persist_directory=db_dir, collection_name="restart_bm25")
        retriever = BM25Retriever(store=store_2)
        results = retriever.retrieve("Tarnow", top_k=5)

        assert len(results) == 1
        assert results[0]["id"] == ChromaStore._make_chunk_id(c1)
        assert results[0]["metadata"]["page"] == 4
