
"""
src/rag/vectorstore/chroma_store.py — Store and search embedding vectors with ChromaDB.

WHAT IS A VECTOR DATABASE?
---------------------------
A vector database is a specialized storage system that:
  1. Stores embedding vectors alongside the original text and metadata.
  2. Provides fast approximate nearest-neighbor (ANN) search.

WHY CHROMADB?
-------------
ChromaDB is an open-source, embeddable vector database. It:
  - Runs in-process (no separate server process to start)
  - Persists data to disk automatically
  - Works on all platforms including Windows
  - Has a clean Python API

UPSERT VS INSERT:
-----------------
Upsert = UPDATE + INSERT.
  - Existing ID → update the item.
  - New ID → insert the item.

This makes repeated ingestion of unchanged chunks safe.

UNIQUE IDs:
-----------
Every chunk receives a deterministic ID based on its source,
chunk index, and text prefix.
"""

import hashlib
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

from rag.chunking.token_chunker import Chunk
from rag.config import settings


class ChromaStore:
    """
    Interface to ChromaDB for storing and querying chunk embeddings.

    Usage:
        store = ChromaStore()

        # Index chunks (with their embeddings)
        store.add_chunks(chunks_with_embeddings)

        # Query for similar chunks
        results = store.query(query_vector, top_k=5)
    """

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        """
        Initialize ChromaDB client and open or create a collection.

        Args:
            persist_directory: Where ChromaDB saves its data.
                               Defaults to settings.chroma_dir.
            collection_name: Name of the ChromaDB collection.
                             Defaults to settings.chroma_collection_name.
        """
        persist_dir = Path(persist_directory or settings.chroma_dir)
        self.collection_name = collection_name or settings.chroma_collection_name

        # Ensure the directory exists.
        persist_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Connecting to ChromaDB at: {persist_dir}")

        # Create a persistent ChromaDB client.
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
            ),
        )

        # Open an existing collection or create a new one.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Verify the actual distance configuration.
        # get_or_create_collection does not change the metadata
        # of an existing collection.
        actual_space = (self._collection.metadata or {}).get("hnsw:space")

        if actual_space != "cosine":
            raise ValueError(
                f"Collection '{self.collection_name}' uses '{actual_space}' "
                "distance instead of 'cosine'. Recreate the collection "
                "with the correct configuration."
            )

        logger.success(
            f"ChromaDB ready — collection '{self.collection_name}' "
            f"({self._collection.count()} items)"
        )

    # ------------------------------------------------------------------
    # PUBLIC: add_chunks
    # ------------------------------------------------------------------

    def add_chunks(
        self,
        chunks_with_embeddings: list[tuple[Chunk, list[float]]],
        batch_size: int = 500,
    ) -> int:
        """
        Upsert a list of (Chunk, embedding_vector) pairs into ChromaDB.

        Uses upsert so re-running ingestion is safe for matching IDs.

        Args:
            chunks_with_embeddings: Output of Embedder.embed_chunks().
            batch_size: Number of items to upsert per API call.

        Returns:
            Total number of items now in the collection.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be a positive integer.")

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        if not chunks_with_embeddings:
            logger.warning(
                "add_chunks called with empty list — nothing to do"
            )
            return self._collection.count()

        logger.info(
            f"Upserting {len(chunks_with_embeddings)} chunks into ChromaDB..."
        )

        # Process chunks in batches.
        for batch_start in range(
            0, len(chunks_with_embeddings), batch_size
        ):
            batch = chunks_with_embeddings[
                batch_start : batch_start + batch_size
            ]

            ids: list[str] = []
            documents: list[str] = []
            embeddings: list[list[float]] = []
            metadatas: list[dict] = []

            for chunk, vector in batch:
                chunk_id = self._make_chunk_id(chunk)

                # Sanitize metadata for ChromaDB compatibility.
                safe_metadata = self._sanitize_metadata(chunk.metadata)

                ids.append(chunk_id)
                documents.append(chunk.text)
                embeddings.append(vector)
                metadatas.append(safe_metadata)

            # Insert new items or update existing IDs.
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            logger.debug(
                f"Upserted batch {batch_start // batch_size + 1}: "
                f"{len(batch)} items"
            )

        total = self._collection.count()

        logger.success(
            f"ChromaDB now contains {total} total items"
        )

        return total

    # ------------------------------------------------------------------
    # PUBLIC: query
    # ------------------------------------------------------------------

    def query(
        self,
        query_vector: list[float],
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Find the top-K most similar chunks for a given query vector.

        Args:
            query_vector: Embedding of the user's query.
            top_k: Number of results to return.
                   Defaults to settings.retrieval_top_k.

        Returns:
            Results sorted by similarity, best first.
        """

        # Validate top_k.
        if top_k is None:
            k = settings.retrieval_top_k
        else:
            if isinstance(top_k, bool) or not isinstance(top_k, int):
                raise TypeError("top_k must be a positive integer.")

            if top_k < 1:
                raise ValueError("top_k must be at least 1.")

            k = top_k

        # Check whether the collection contains documents.
        actual_count = self._collection.count()

        if actual_count == 0:
            logger.warning(
                "ChromaDB collection is empty — run ingestion first"
            )
            return []

        # Avoid requesting more results than available.
        k = min(k, actual_count)

        logger.debug(
            f"Querying ChromaDB for top-{k} results..."
        )

        # Perform semantic nearest-neighbor search.
        raw_results = self._collection.query(
            query_embeddings=[query_vector],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        # Extract the results for our single query.
        ids = raw_results["ids"][0]
        documents = raw_results["documents"][0]
        metadatas = raw_results["metadatas"][0]
        distances = raw_results["distances"][0]

        # Handle empty search results safely.
        if not ids:
            logger.warning(
                "ChromaDB returned no matching results."
            )
            return []

        results = []

        # Pair IDs, text, metadata, and distances.
        for chunk_id, text, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
            strict=True,
        ):
            results.append(
                {
                    "text": text,
                    "metadata": metadata,
                    "distance": distance,
                    "similarity": round(1.0 - distance, 4),
                    "id": chunk_id,
                }
            )

        # Log retrieval information safely.
        if results:
            logger.debug(
                f"Retrieved {len(results)} chunks "
                f"(similarity range: "
                f"{results[-1]['similarity']:.3f} – "
                f"{results[0]['similarity']:.3f})"
            )
        else:
            logger.debug("No chunks retrieved.")

        return results

    # ------------------------------------------------------------------
    # PUBLIC: count / clear (utilities)
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return the total number of items in the collection."""
        return self._collection.count()

    def get_all_documents(self) -> list[dict]:
        """
        Return all persisted chunks in the collection with their IDs,
        text, and metadata.

        This is a read-only operation used to build in-memory keyword
        indexes (e.g. BM25) directly from ChromaDB as the single source
        of truth.

        Returns:
            List of dicts, each containing:
              - "id":       Deterministic chunk ID
              - "text":     Stored chunk text
              - "metadata": Stored chunk metadata dict
        """
        if self._collection.count() == 0:
            return []

        raw = self._collection.get(include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        return [
            {
                "id": chunk_id,
                "text": text or "",
                "metadata": metadata or {},
            }
            for chunk_id, text, metadata in zip(
                ids, documents, metadatas, strict=True
            )
        ]

    def clear(self) -> None:
        """
        Delete all items from the collection.

        WARNING:
            This is irreversible without re-running ingestion.
            Useful for testing or when starting fresh.
        """
        logger.warning(
            f"Clearing all items from collection '{self.collection_name}'..."
        )

        self._client.delete_collection(self.collection_name)

        # Re-create the deleted collection.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"Collection '{self.collection_name}' cleared and recreated"
        )

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    @staticmethod
    def _make_chunk_id(chunk: Chunk) -> str:
        """
        Generate a deterministic unique ID for a chunk.

        We hash:
            source + chunk_index + first 50 characters of text.

        Returns:
            A 32-character hexadecimal SHA-256 hash.
        """
        source = chunk.metadata.get("source", "unknown")
        chunk_index = str(chunk.metadata.get("chunk_index", 0))
        text_prefix = chunk.text[:50]

        raw = f"{source}::{chunk_index}::{text_prefix}"

        return hashlib.sha256(
            raw.encode("utf-8")
        ).hexdigest()[:32]

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        """
        ChromaDB accepts str, int, float, and bool metadata values.

        Convert Path objects and other unsupported types to strings.
        """
        sanitized: dict = {}

        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value

            elif isinstance(value, Path):
                sanitized[key] = str(value)

            else:
                sanitized[key] = str(value)

        return sanitized
