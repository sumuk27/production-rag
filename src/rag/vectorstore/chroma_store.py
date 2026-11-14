"""
src/rag/vectorstore/chroma_store.py — Store and search embedding vectors with ChromaDB.

WHAT IS A VECTOR DATABASE?
---------------------------
A vector database is a specialized storage system that:
  1. Stores embedding vectors alongside the original text and metadata.
  2. Provides fast *approximate nearest-neighbor* (ANN) search — given a
     query vector, find the N most similar stored vectors.

"Approximate" means it might miss the absolute closest vector in rare
cases, but it's 100–1000x faster than exact brute-force comparison.

WHY CHROMADB?
-------------
ChromaDB is an open-source, embeddable vector database. It:
  - Runs in-process (no separate server process to start)
  - Persists data to disk automatically
  - Works on all platforms including Windows
  - Has a clean Python API
  - Is free and open source

HOW CHROMADB ORGANIZES DATA:
-----------------------------
ChromaDB uses "collections" — like tables in SQL. Each collection stores:
  - ids:        Unique string identifier for each item (required)
  - documents:  The original text strings
  - embeddings: The float vectors
  - metadatas:  Dicts of metadata (source, page, chunk_index, etc.)

When you query, ChromaDB returns the top-N items whose embeddings are
most similar to your query embedding, along with their texts and metadata.

UPSERT vs INSERT:
-----------------
"Upsert" = UPDATE + INSERT.
  - If an item with that ID already exists → update it.
  - If it doesn't exist → insert it.
This means you can safely re-run ingestion without creating duplicates.

UNIQUE IDs:
-----------
Every item in ChromaDB needs a unique string ID. We generate IDs from
a hash of (source_filename + chunk_index + text_start) so:
  - The same chunk from the same file always gets the same ID (idempotent)
  - Different chunks get different IDs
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
        Initialize ChromaDB client and open (or create) a collection.

        Args:
            persist_directory: Where ChromaDB saves its data on disk.
                               Defaults to settings.chroma_dir ("chroma_db/").
            collection_name:   Name of the ChromaDB collection.
                               Defaults to settings.chroma_collection_name.
        """
        persist_dir = Path(persist_directory or settings.chroma_dir)
        self.collection_name = collection_name or settings.chroma_collection_name

        # Ensure the directory exists; create it if not.
        persist_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Connecting to ChromaDB at: {persist_dir}")

        # Create a persistent ChromaDB client.
        # PersistentClient: data is saved to disk and survives restarts.
        # (Alternative: chromadb.EphemeralClient() keeps data in memory only)
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(
                # Disable ChromaDB's telemetry (usage data collection)
                anonymized_telemetry=False,
            ),
        )

        # get_or_create_collection:
        #   - If a collection named `collection_name` already exists → open it
        #   - If it doesn't exist → create it
        # This means we can safely call this every time without losing data.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            # ChromaDB can compute embeddings internally, but we provide
            # our own pre-computed embeddings from sentence-transformers.
            # metadata={"hnsw:space": "cosine"} tells ChromaDB to use
            # cosine distance (vs. the default squared L2 distance).
            # Our embeddings are L2-normalized, so cosine sim = dot product,
            # which matches what "cosine" distance computes here.
            metadata={"hnsw:space": "cosine"},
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

        Uses upsert (not add) so re-running ingestion is safe and idempotent.

        Args:
            chunks_with_embeddings: Output of Embedder.embed_chunks().
            batch_size:             How many items to upsert per API call.
                                    ChromaDB has limits on batch size.

        Returns:
            The total number of items now in the collection.
        """
        if not chunks_with_embeddings:
            logger.warning("add_chunks called with empty list — nothing to do")
            return self._collection.count()

        logger.info(f"Upserting {len(chunks_with_embeddings)} chunks into ChromaDB...")

        # Process in batches to avoid memory issues with large document sets
        for batch_start in range(0, len(chunks_with_embeddings), batch_size):
            batch = chunks_with_embeddings[batch_start : batch_start + batch_size]

            ids: list[str] = []
            documents: list[str] = []
            embeddings: list[list[float]] = []
            metadatas: list[dict] = []

            for chunk, vector in batch:
                # Generate a deterministic unique ID for this chunk.
                chunk_id = self._make_chunk_id(chunk)

                # ChromaDB's metadata values must be str, int, float, or bool.
                # We sanitize the metadata to ensure compatibility.
                safe_metadata = self._sanitize_metadata(chunk.metadata)

                ids.append(chunk_id)
                documents.append(chunk.text)
                embeddings.append(vector)
                metadatas.append(safe_metadata)

            # upsert() stores the data. If an ID already exists, it updates;
            # if new, it inserts. This is safe to call multiple times.
            self._collection.upsert(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            logger.debug(
                f"  Upserted batch {batch_start // batch_size + 1}: "
                f"{len(batch)} items"
            )

        total = self._collection.count()
        logger.success(f"ChromaDB now contains {total} total items")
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
            query_vector: The embedding of the user's query
                          (from Embedder.embed_query()).
            top_k:        How many results to return.
                          Defaults to settings.retrieval_top_k (5).

        Returns:
            A list of result dicts, sorted by similarity (best first):
            [
                {
                    "text":       "The chunk text...",
                    "metadata":   {"source": "file.pdf", "page": 3, ...},
                    "distance":   0.12,   # lower = more similar (cosine distance)
                    "similarity": 0.88,   # 1 - distance (higher = more similar)
                    "id":         "abc123...",
                },
                ...
            ]
        """
        k = top_k or settings.retrieval_top_k

        # Clamp k to the actual number of stored items to avoid errors
        actual_count = self._collection.count()
        if actual_count == 0:
            logger.warning("ChromaDB collection is empty — run ingestion first")
            return []

        k = min(k, actual_count)

        logger.debug(f"Querying ChromaDB for top-{k} results...")

        # query() performs approximate nearest-neighbor search.
        # ChromaDB uses HNSW (Hierarchical Navigable Small World) indexing —
        # a graph-based ANN algorithm that achieves sub-millisecond queries
        # even with millions of stored vectors.
        raw_results = self._collection.query(
            query_embeddings=[query_vector],  # wrapped in a list (batch query API)
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        # raw_results structure (note: all values are lists-of-lists for batching):
        # {
        #   "ids":        [["id1", "id2", ...]],
        #   "documents":  [["text1", "text2", ...]],
        #   "metadatas":  [[{...}, {...}, ...]],
        #   "distances":  [[0.12, 0.34, ...]],
        # }
        # We sent one query (batch size = 1), so we take [0] to unwrap.

        ids = raw_results["ids"][0]
        documents = raw_results["documents"][0]
        metadatas = raw_results["metadatas"][0]
        distances = raw_results["distances"][0]

        results = []
        for chunk_id, text, metadata, distance in zip(
            ids, documents, metadatas, distances, strict=True
            ):
            results.append(
                {
                    "text": text,
                    "metadata": metadata,
                    # ChromaDB returns "distance" (lower = more similar).
                    # For cosine space: distance = 1 - cosine_similarity.
                    # We convert to similarity for more intuitive reading.
                    "distance": distance,
                    "similarity": round(1.0 - distance, 4),
                    "id": chunk_id,
                }
            )

        logger.debug(
            f"  Retrieved {len(results)} chunks "
            f"(similarity range: {results[-1]['similarity']:.3f} – {results[0]['similarity']:.3f})"
        )
        return results

    # ------------------------------------------------------------------
    # PUBLIC: count / clear (utilities)
    # ------------------------------------------------------------------
    def count(self) -> int:
        """Return the total number of items in the collection."""
        return self._collection.count()

    def clear(self) -> None:
        """
        Delete all items from the collection.

        WARNING: This is irreversible without re-running ingestion!
        Useful for testing or when you want to start fresh.
        """
        logger.warning(f"Clearing all items from collection '{self.collection_name}'...")
        self._client.delete_collection(self.collection_name)
        # Re-create the now-deleted collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"Collection '{self.collection_name}' cleared and recreated")

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------
    @staticmethod
    def _make_chunk_id(chunk: Chunk) -> str:
        """
        Generate a deterministic unique ID for a chunk.

        We hash (source + chunk_index + first 50 chars of text) so:
          - Same chunk always gets the same ID → upsert is idempotent
          - Different chunks get different IDs

        Returns:
            A 16-character hexadecimal string (truncated SHA-256 hash).
        """
        source = chunk.metadata.get("source", "unknown")
        chunk_index = str(chunk.metadata.get("chunk_index", 0))
        text_prefix = chunk.text[:50]  # first 50 chars for uniqueness

        raw = f"{source}::{chunk_index}::{text_prefix}"

        # SHA-256 hash → hexdigest → take first 32 chars
        # 32 hex chars = 128 bits of entropy — collision risk is negligible
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    @staticmethod
    def _sanitize_metadata(metadata: dict) -> dict:
        """
        ChromaDB only accepts str, int, float, or bool as metadata values.
        Convert Path objects and other types to strings.
        """
        sanitized: dict = {}
        for key, value in metadata.items():
            if isinstance(value, (str, int, float, bool)):
                sanitized[key] = value
            elif isinstance(value, Path):
                sanitized[key] = str(value)
            else:
                # Fallback: convert anything else to string
                sanitized[key] = str(value)
        return sanitized
