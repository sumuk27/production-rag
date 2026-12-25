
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
