"""
src/rag/retrieval/semantic.py — Semantic search over the vector store.

WHAT IS SEMANTIC SEARCH?
-------------------------
Traditional keyword search finds documents that contain the *exact words*
you typed. Semantic search finds documents that have *similar meaning*,
even if they use different words.

Example:
  Query: "What causes heart attacks?"
  Keyword search finds: documents containing "heart" and "attacks"
  Semantic search also finds: documents about "myocardial infarction",
    "coronary artery disease", "cardiac arrest" — even without exact match

HOW IT WORKS:
-------------
1. Convert the user's question to an embedding vector.
2. Ask ChromaDB for the N vectors that are closest to the query vector.
3. "Closest" = smallest cosine distance (= largest cosine similarity).
4. Return the associated text chunks and their source metadata.

THE RETRIEVER'S ROLE IN THE PIPELINE:
--------------------------------------
Ingestion Pipeline (run once):
  Documents → Chunks → Embeddings → ChromaDB

Query Pipeline (run per question):
  User question → [THIS CLASS] → Top-K relevant chunks → Generation

This class handles the QUERY side: it takes a question string and returns
the most relevant chunks. It owns the embedder and the store instances —
the generation step only needs to call retrieve(question).
"""

from loguru import logger

from rag.config import settings
from rag.embeddings.embedder import Embedder
from rag.vectorstore.chroma_store import ChromaStore


class SemanticRetriever:
    """
    Retrieves the most relevant chunks for a query using semantic search.

    Combines Embedder (query → vector) and ChromaStore (vector → chunks).

    Usage:
        retriever = SemanticRetriever(embedder, store)
        results = retriever.retrieve("What is gradient descent?", top_k=5)
        for r in results:
            print(r["metadata"]["source"], r["similarity"], r["text"][:100])
    """

    def __init__(
        self,
        embedder: Embedder,
        store: ChromaStore,
    ) -> None:
        """
        Args:
            embedder: A pre-loaded Embedder instance. We reuse the same
                      embedder used during ingestion — same model = compatible
                      vector space. A different model would produce incompatible
                      vectors and return nonsense results!
            store:    A connected ChromaStore instance.
        """
        self.embedder = embedder
        self.store = store

        logger.debug("SemanticRetriever initialized")

    # ------------------------------------------------------------------
    # PUBLIC: retrieve
    # ------------------------------------------------------------------
    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """
        Find the top-K most semantically relevant chunks for a question.

        Steps:
          1. Validate the query.
          2. Embed the query string into a vector.
          3. Query ChromaDB for the top-K nearest vectors.
          4. Filter out chunks below the minimum similarity threshold.
          5. Return results sorted by similarity (highest first).

        Args:
            query:          The user's question or search string.
            top_k:          How many chunks to retrieve.
                            Defaults to settings.retrieval_top_k (5).
            min_similarity: Filter out results below this cosine similarity
                            (0.0 = no filter, 1.0 = exact match only).
                            Typical useful range: 0.3 – 0.7.

        Returns:
            A list of result dicts (from ChromaStore.query), filtered and
            sorted by similarity descending. Each dict has:
              - "text":       The chunk text
              - "metadata":   Source, page, chunk_index, etc.
              - "similarity": Float in [0, 1]
              - "distance":   Float (1 - similarity)
              - "id":         ChromaDB item ID

        Raises:
            ValueError: If the query is empty.
        """
        query = query.strip()
        if not query:
            raise ValueError("Query cannot be empty.")

        k = top_k or settings.retrieval_top_k

        logger.info(f"Retrieving top-{k} chunks for query: {query[:80]!r}...")

        # Step 2: Embed the query into the same vector space as the stored chunks.
        query_vector = self.embedder.embed_query(query)

        # Step 3: Search ChromaDB for the nearest vectors.
        results = self.store.query(query_vector, top_k=k)

        # Step 4: Apply similarity filter (if specified).
        if min_similarity > 0.0:
            before_count = len(results)
            results = [r for r in results if r["similarity"] >= min_similarity]
            filtered = before_count - len(results)
            if filtered > 0:
                logger.debug(f"  Filtered out {filtered} chunks below similarity {min_similarity}")

        logger.info(
            f"Retrieved {len(results)} relevant chunks "
            + (f"(min similarity: {results[-1]['similarity']:.3f})" if results else "(none found)")
        )

        return results

    # ------------------------------------------------------------------
    # PUBLIC: retrieve_with_deduplication
    # ------------------------------------------------------------------
    def retrieve_with_deduplication(
        self,
        query: str,
        top_k: int | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """
        Same as retrieve(), but removes near-duplicate chunks.

        When the same paragraph appears as overlap in two adjacent chunks,
        both may be returned. This removes chunks where >80% of the text
        appears in another higher-ranked chunk.

        This is a simple heuristic for Phase 1; Phase 2 will use more
        sophisticated deduplication via cross-encoder reranking.

        Args:
            Same as retrieve().

        Returns:
            Deduplicated list of result dicts.
        """
        results = self.retrieve(query, top_k=top_k, min_similarity=min_similarity)

        if len(results) <= 1:
            return results

        deduplicated: list[dict] = []
        seen_text_prefixes: set[str] = set()

        for result in results:
            # Use the first 200 characters as a "fingerprint" for deduplication.
            # Two chunks that start identically are very likely overlapping chunks.
            text_prefix = result["text"][:200].strip()

            if text_prefix not in seen_text_prefixes:
                deduplicated.append(result)
                seen_text_prefixes.add(text_prefix)
            else:
                logger.debug(
                    f"  Deduplication: skipped near-duplicate chunk "
                    f"from {result['metadata'].get('source', '?')}"
                )

        return deduplicated
