
from types import SimpleNamespace

import pytest

import rag.pipeline as pipeline_module
from rag.pipeline import RAGPipeline


class FakeStore:
    """In-memory vector store for isolated pipeline tests."""

    collection_name = "test_collection"

    def __init__(self):
        self.items = []
        self.clear_called = False

    def count(self):
        return len(self.items)

    def add_chunks(self, chunks_with_embeddings):
        self.items.extend(chunks_with_embeddings)
        return len(self.items)

    def clear(self):
        self.clear_called = True
        self.items.clear()


class FakeEmbedder:
    """Avoids loading the real sentence-transformer model."""

    model_name = "fake-embedding-model"

    def __init__(self, should_fail=False):
        self.should_fail = should_fail

    def embed_chunks(self, chunks, show_progress=True):
        if self.should_fail:
            raise RuntimeError("Simulated embedding failure")

        return [(chunk, [0.1, 0.2, 0.3]) for chunk in chunks]


class FakeChunker:
    """Returns simple test chunks without real tokenization."""

    def chunk_documents(self, documents):
        return [
            {
                "text": document["text"],
                "metadata": document["metadata"],
            }
            for document in documents
        ]


@pytest.fixture
def fake_store():
    return FakeStore()


@pytest.fixture
def setup_pipeline(monkeypatch, fake_store):
    """Replace heavy pipeline dependencies with test doubles."""

    fake_embedder = FakeEmbedder()

    monkeypatch.setattr(
        pipeline_module,
        "ChromaStore",
        lambda: fake_store,
    )
    monkeypatch.setattr(
        pipeline_module,
        "Embedder",
        lambda: fake_embedder,
    )
    monkeypatch.setattr(
        pipeline_module,
        "TokenChunker",
        FakeChunker,
    )

    return RAGPipeline(), fake_store, fake_embedder


def test_index_pdf_and_markdown(
    tmp_path,
    monkeypatch,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline

    (tmp_path / "sample.pdf").write_bytes(b"fake PDF")
    (tmp_path / "sample.md").write_text(
        "# Sample Markdown",
        encoding="utf-8",
    )

    def fake_load_document(path):
        return [
            {
                "text": f"Content from {path.name}",
                "metadata": {"source": path.name},
            }
        ]

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        fake_load_document,
    )

    result = pipeline.index(tmp_path)

    assert result.files_found == 2
    assert result.files_indexed == 2
    assert result.files_skipped == 0
    assert result.chunks_stored == 2
    assert store.count() == 2


def test_empty_directory_does_not_clear_store(
    tmp_path,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline
    store.items.append(("existing", [0.1, 0.2]))

    result = pipeline.index(
        tmp_path,
        force_reindex=True,
    )

    assert result.files_found == 0
    assert result.files_indexed == 0
    assert result.files_skipped == 0
    assert result.chunks_stored == 1
    assert store.clear_called is False
    assert store.count() == 1


def test_force_reindex_replaces_existing_data(
    tmp_path,
    monkeypatch,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline
    store.items.append(("old data", [0.1, 0.2]))

    (tmp_path / "new.md").write_text(
        "New document content",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        lambda path: [
            {
                "text": "New document content",
                "metadata": {"source": path.name},
            }
        ],
    )

    result = pipeline.index(
        tmp_path,
        force_reindex=True,
    )

    assert store.clear_called is True
    assert result.files_indexed == 1
    assert store.count() == 1
    assert store.items[0][0]["text"] == "New document content"


def test_embedding_failure_preserves_existing_store(
    tmp_path,
    monkeypatch,
    fake_store,
):
    failing_embedder = FakeEmbedder(should_fail=True)

    monkeypatch.setattr(
        pipeline_module,
        "ChromaStore",
        lambda: fake_store,
    )
    monkeypatch.setattr(
        pipeline_module,
        "Embedder",
        lambda: failing_embedder,
    )
    monkeypatch.setattr(
        pipeline_module,
        "TokenChunker",
        FakeChunker,
    )

    fake_store.items.append(("old data", [0.1, 0.2]))

    (tmp_path / "new.md").write_text(
        "New document content",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        lambda path: [
            {
                "text": "New document content",
                "metadata": {"source": path.name},
            }
        ],
    )

    pipeline = RAGPipeline()

    with pytest.raises(RuntimeError, match="embedding failure"):
        pipeline.index(tmp_path, force_reindex=True)

    assert fake_store.clear_called is False
    assert fake_store.count() == 1
    assert fake_store.items[0][0] == "old data"


def test_failed_loading_preserves_existing_store(
    tmp_path,
    monkeypatch,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline
    store.items.append(("old data", [0.1, 0.2]))

    (tmp_path / "broken.md").write_text(
        "Broken document",
        encoding="utf-8",
    )

    def failing_loader(path):
        raise ValueError("Simulated loading failure")

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        failing_loader,
    )

    result = pipeline.index(
        tmp_path,
        force_reindex=True,
    )

    assert result.files_found == 1
    assert result.files_indexed == 0
    assert result.files_skipped == 1
    assert store.clear_called is False
    assert store.count() == 1


def test_indexing_counts_when_file_is_empty(
    tmp_path,
    monkeypatch,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline

    (tmp_path / "valid.md").write_text("Valid", encoding="utf-8")
    (tmp_path / "empty.md").write_text("", encoding="utf-8")

    def fake_loader(path):
        if path.name == "empty.md":
            return []

        return [
            {
                "text": "Valid document content",
                "metadata": {"source": path.name},
            }
        ]

    monkeypatch.setattr(
        pipeline_module,
        "load_document",
        fake_loader,
    )

    result = pipeline.index(tmp_path)

    assert result.files_found == 2
    assert result.files_indexed == 1
    assert result.files_skipped == 1
    assert result.files_found == (
        result.files_indexed + result.files_skipped
    )
    assert store.count() == 1


def test_query_uses_retriever_and_answerer(monkeypatch):
    pipeline = RAGPipeline()

    retrieved_chunks = [
        {
            "text": "Gradient descent updates model parameters.",
            "metadata": {"source": "sample.md"},
            "similarity": 0.9,
        }
    ]

    fake_response = SimpleNamespace(
        question="What is gradient descent?",
        answer="It is an optimization algorithm.",
    )

    class FakeRetriever:
        def retrieve_with_deduplication(
            self,
            query,
            top_k,
            min_similarity,
        ):
            assert query == "What is gradient descent?"
            assert top_k == 3
            assert min_similarity == 0.4
            return retrieved_chunks

    class FakeAnswerer:
        def answer(self, question, retrieved_chunks):
            assert question == "What is gradient descent?"
            assert retrieved_chunks == retrieved_chunks_expected
            return fake_response

    retrieved_chunks_expected = retrieved_chunks

    monkeypatch.setattr(
        pipeline,
        "_get_retriever",
        lambda: FakeRetriever(),
    )
    monkeypatch.setattr(
        pipeline,
        "_get_answerer",
        lambda: FakeAnswerer(),
    )

    response = pipeline.query(
        "What is gradient descent?",
        top_k=3,
        min_similarity=0.4,
    )

    assert response.answer == "It is an optimization algorithm."


@pytest.mark.parametrize(
    ("question", "top_k", "min_similarity", "exception"),
    [
        ("", None, 0.0, ValueError),
        ("   ", None, 0.0, ValueError),
        ("valid question", 0, 0.0, ValueError),
        ("valid question", -1, 0.0, ValueError),
        ("valid question", True, 0.0, TypeError),
        ("valid question", 2.5, 0.0, TypeError),
        ("valid question", None, True, TypeError),
        ("valid question", None, False, TypeError),
        ("valid question", None, -0.1, ValueError),
        ("valid question", None, 1.1, ValueError),
        ("valid question", None, "0.5", TypeError),
    ],
)
def test_query_rejects_invalid_parameters(
    question,
    top_k,
    min_similarity,
    exception,
):
    pipeline = RAGPipeline()

    with pytest.raises(exception):
        pipeline.query(
            question,
            top_k=top_k,
            min_similarity=min_similarity,
        )


def test_status_returns_expected_fields(
    monkeypatch,
    setup_pipeline,
):
    pipeline, store, _ = setup_pipeline

    store.items.append(("stored chunk", [0.1, 0.2]))

    status = pipeline.status()

    assert status["collection_name"] == "test_collection"
    assert status["chunks_stored"] == 1
    assert status["embedding_model"] == "not loaded"
    assert isinstance(status["llm_model"], str)
    assert isinstance(status["data_dir"], str)
    assert isinstance(status["chroma_dir"], str)


def test_pipeline_persistence_across_restarts_and_reindex(
    tmp_path,
    monkeypatch,
):
    """
    End-to-end persistence test using a real ChromaStore in a temporary
    directory:
      1. Index documents with one RAGPipeline instance.
      2. Discard it and create a new RAGPipeline instance (simulating restart).
      3. Verify status() and query() retrieve the previously indexed chunks.
      4. Re-index the same documents and verify no duplicate chunks are created.
    """
    import gc

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    db_dir = tmp_path / "chroma_db"

    (docs_dir / "rag_notes.md").write_text(
        "# Retrieval Augmented Generation\n\n"
        "ChromaDB persists embedding vectors to disk using PersistentClient.",
        encoding="utf-8",
    )

    monkeypatch.setattr(pipeline_module.settings, "chroma_dir", db_dir)
    monkeypatch.setattr(
        pipeline_module.settings,
        "chroma_collection_name",
        "test_pipeline_persistence",
    )

    class DeterministicEmbedder:
        model_name = "deterministic-test-embedder"

        @staticmethod
        def _vec():
            vec = [0.0] * 384
            vec[0] = 1.0
            return vec

        def embed_chunks(self, chunks, show_progress=True):
            return [(chunk, self._vec()) for chunk in chunks]

        def embed_query(self, query):
            return self._vec()

    class FakeAnswerer:
        def answer(self, question, retrieved_chunks):
            return SimpleNamespace(
                question=question,
                answer="ChromaDB persists vectors [Source 1].",
                chunks_used=retrieved_chunks,
                sources=[{"source": "rag_notes.md"}],
            )

    monkeypatch.setattr(pipeline_module, "Embedder", DeterministicEmbedder)
    monkeypatch.setattr(pipeline_module, "RAGAnswerer", FakeAnswerer)

    # First application run: index the markdown file into real ChromaDB
    pipeline_1 = RAGPipeline()
    first_result = pipeline_1.index(docs_dir)

    assert first_result.files_indexed == 1
    assert first_result.chunks_stored >= 1
    assert db_dir.exists()
    stored_count = first_result.chunks_stored

    # Simulate application shutdown
    del pipeline_1
    gc.collect()

    # Second application run: brand-new RAGPipeline reuses persisted ChromaDB
    pipeline_2 = RAGPipeline()
    status = pipeline_2.status()
    assert status["collection_name"] == "test_pipeline_persistence"
    assert status["chunks_stored"] == stored_count

    response = pipeline_2.query("How does ChromaDB persist vectors?")
    assert len(response.chunks_used) == stored_count
    assert "ChromaDB persists embedding vectors" in response.chunks_used[0]["text"]
    assert response.chunks_used[0]["metadata"]["source"] == "rag_notes.md"

    # Re-indexing unchanged documents must not duplicate chunks
    second_result = pipeline_2.index(docs_dir)
    assert second_result.files_indexed == 1
    assert second_result.chunks_stored == stored_count
    assert pipeline_2.status()["chunks_stored"] == stored_count


# ---------------------------------------------------------------------------
# PHASE 2: HYBRID RETRIEVAL, RERANKING & LIFECYCLE INTEGRATION TESTS
# ---------------------------------------------------------------------------

def test_phase2_config_defaults():
    """Default settings preserve Phase 1 semantic-first behavior."""
    from rag.config import Settings

    fresh = Settings(_env_file=None)
    assert fresh.retrieval_mode == "semantic"
    assert fresh.reranking_enabled is False
    assert fresh.retrieval_candidate_k is None
    assert fresh.reranker_model_name == "cross-encoder/ms-marco-MiniLM-L-6-v2"
    assert fresh.reranker_batch_size == 32


@pytest.mark.parametrize(
    ("mode", "reranking", "exc_type"),
    [
        ("invalid_mode", False, ValueError),
        (123, False, TypeError),
        ("hybrid", "yes", TypeError),
    ],
)
def test_query_rejects_invalid_retrieval_mode_or_reranking(
    mode, reranking, exc_type
):
    pipeline = RAGPipeline()
    with pytest.raises(exc_type):
        pipeline.query(
            "valid question",
            retrieval_mode=mode,
            reranking=reranking,
        )


def test_pipeline_bm25_hybrid_reranked_empty_and_citation_preservation(
    tmp_path,
    monkeypatch,
):
    """
    Integration test using real ChromaStore, BM25Retriever, HybridRetriever,
    and RAGAnswerer (with mocked Gemini client and mocked CrossEncoder):
      - Empty collection returns INSUFFICIENT_EVIDENCE_MESSAGE in bm25 & hybrid.
      - Indexing populates ChromaDB and invalidates cached BM25 index.
      - BM25, Hybrid, and Hybrid+Reranking modes all retrieve & cite properly.
      - Reranking is NOT applied when retrieval_mode is 'semantic' or 'bm25'.
      - Reopening ChromaDB in a new RAGPipeline preserves hybrid retrieval.
    """
    import gc
    from unittest.mock import MagicMock

    import rag.generation.answerer as answerer_module
    import rag.retrieval.reranker as reranker_module
    from rag.generation.answerer import INSUFFICIENT_EVIDENCE_MESSAGE

    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    db_dir = tmp_path / "chroma_phase2"

    monkeypatch.setattr(pipeline_module.settings, "chroma_dir", db_dir)
    monkeypatch.setattr(
        pipeline_module.settings,
        "chroma_collection_name",
        "test_phase2_integration",
    )
    monkeypatch.setattr(answerer_module.settings, "google_api_key", "fake-key")

    class DeterministicEmbedder:
        model_name = "deterministic-embedder"

        @staticmethod
        def _vec(seed=0):
            vec = [0.0] * 384
            vec[seed % 384] = 1.0
            return vec

        def embed_chunks(self, chunks, show_progress=True):
            return [(chunk, self._vec(i)) for i, chunk in enumerate(chunks)]

        def embed_query(self, query):
            return self._vec(0)

    fake_gemini_client = MagicMock()
    fake_gemini_client.models.generate_content.return_value = SimpleNamespace(
        text="Answer grounded in [Source 1]."
    )
    monkeypatch.setattr(
        answerer_module.genai, "Client", lambda api_key: fake_gemini_client
    )
    monkeypatch.setattr(pipeline_module, "Embedder", DeterministicEmbedder)

    fake_cross_encoder = MagicMock()
    # Give higher score to second candidate so reranker reorders them
    fake_cross_encoder.predict.side_effect = (
        lambda pairs, batch_size=32: [float(i) for i in range(len(pairs))]
    )
    monkeypatch.setattr(
        reranker_module, "CrossEncoder", lambda name: fake_cross_encoder
    )

    pipeline = RAGPipeline()

    # 1. Empty collection returns insufficient-evidence in both bm25 and hybrid
    for empty_mode in ("bm25", "hybrid"):
        empty_resp = pipeline.query("anything?", retrieval_mode=empty_mode)
        assert empty_resp.answer == INSUFFICIENT_EVIDENCE_MESSAGE
        assert empty_resp.sources == []
        assert empty_resp.chunks_used == []

    # 2. Index first document
    (docs_dir / "doc1.md").write_text(
        "Alpha keyword appears in the first document.",
        encoding="utf-8",
    )
    res1 = pipeline.index(docs_dir)
    assert res1.files_indexed == 1

    # Query in BM25 mode builds index lazily (with similarity=None handled safely)
    bm25_resp = pipeline.query("Alpha keyword", retrieval_mode="bm25", reranking=True)
    assert "Answer grounded in [Source 1]." in bm25_resp.answer
    assert bm25_resp.sources == [{"source": "doc1.md"}]
    # Reranker must NOT be called for bm25 mode
    fake_cross_encoder.predict.assert_not_called()

    # Semantic mode with reranking=True must also ignore reranking
    sem_resp = pipeline.query("Alpha", retrieval_mode="semantic", reranking=True)
    assert sem_resp.sources == [{"source": "doc1.md"}]
    fake_cross_encoder.predict.assert_not_called()

    # 3. Add second document and re-index -> BM25 index must invalidate & see new term
    (docs_dir / "doc2.md").write_text(
        "Zebra unique keyword lives only in doc2.",
        encoding="utf-8",
    )
    res2 = pipeline.index(docs_dir)
    assert res2.files_indexed == 2

    # Querying does NOT invalidate BM25 unnecessarily; new keyword is found
    hyb_resp = pipeline.query("Zebra unique", retrieval_mode="hybrid", reranking=False)
    assert hyb_resp.sources[0]["source"] == "doc2.md"
    fake_cross_encoder.predict.assert_not_called()

    # 4. Hybrid WITH reranking calls CrossEncoder and preserves citations
    reranked_resp = pipeline.query(
        "Alpha Zebra", retrieval_mode="hybrid", reranking=True, top_k=2
    )
    assert fake_cross_encoder.predict.call_count == 1
    assert reranked_resp.citation_numbers == [1]
    assert len(reranked_resp.chunks_used) == 1
    assert "reranker_score" in reranked_resp.chunks_used[0]

    # 5. Restart simulation: new RAGPipeline reopens ChromaDB in hybrid mode
    del pipeline
    gc.collect()

    restarted = RAGPipeline()
    restart_resp = restarted.query("Zebra", retrieval_mode="hybrid")
    assert restart_resp.sources[0]["source"] == "doc2.md"
