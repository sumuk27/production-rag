"""
src/rag/embeddings/embedder.py — Convert text into embedding vectors.

WHAT IS AN EMBEDDING?
---------------------
An embedding is a list of floating-point numbers (a "vector") that
represents the *semantic meaning* of a piece of text.

Think of it like GPS coordinates for meaning:
  - "machine learning" might be at coordinates [0.12, -0.45, 0.78, ...]
  - "artificial intelligence" might be at [0.11, -0.43, 0.76, ...]  (nearby!)
  - "chocolate cake recipe" would be at very different coordinates

The "all-MiniLM-L6-v2" model produces 384-dimensional vectors — meaning
each text string becomes a list of 384 floats.

WHY SENTENCE TRANSFORMERS?
---------------------------
Sentence Transformers is a library of pre-trained models specifically
trained to produce good *sentence-level* embeddings. The training process
(contrastive learning on pairs of similar/dissimilar sentences) ensures
that semantically similar sentences end up with similar vectors.

The model runs entirely LOCALLY on your machine:
  - First use: downloads ~80 MB of model weights from HuggingFace Hub
  - Subsequent uses: loads from cache (~/.cache/huggingface/)
  - No API key needed, no rate limits, no cost per query

WHAT IS COSINE SIMILARITY?
---------------------------
To compare two embeddings, we use cosine similarity — it measures the
angle between two vectors:
  - Score = 1.0: vectors point in exactly the same direction (identical meaning)
  - Score = 0.0: vectors are perpendicular (unrelated meaning)
  - Score = -1.0: vectors point in opposite directions (opposite meaning)

For example:
  similarity("What is ML?", "Define machine learning") → ~0.87 (very similar)
  similarity("What is ML?", "How to bake bread?")      → ~0.12 (unrelated)

BATCHING:
---------
Embedding models process text through a neural network. Running 1000
individual texts one by one is slow. Instead, we "batch" them — pack
many texts into one GPU/CPU call — which is dramatically faster.
"""

from loguru import logger
from sentence_transformers import SentenceTransformer

from rag.chunking.token_chunker import Chunk
from rag.config import settings


class Embedder:
    """
    Wraps a Sentence Transformers model to embed text strings and Chunks.

    The model is loaded once at construction time and reused for all calls.
    Loading is expensive (~1-2 seconds); reusing is cheap.

    Usage:
        embedder = Embedder()

        # Embed a single query string
        query_vector = embedder.embed_query("What is machine learning?")
        # → [0.12, -0.45, 0.78, ...]  (384 floats)

        # Embed a list of Chunk objects (for indexing)
        chunks_with_embeddings = embedder.embed_chunks(chunks)
    """

    def __init__(self, model_name: str | None = None) -> None:
        """
        Load the Sentence Transformers model.

        Args:
            model_name: HuggingFace model ID. Defaults to settings.embedding_model_name
                        which is "all-MiniLM-L6-v2".
                        Other options:
                          - "all-mpnet-base-v2": higher quality, ~420 MB, 768 dims
                          - "multi-qa-MiniLM-L6-cos-v1": tuned for Q&A retrieval
        """
        self.model_name = model_name or settings.embedding_model_name

        logger.info(f"Loading embedding model: {self.model_name}")
        logger.info("  (First run downloads ~80 MB from HuggingFace; subsequent runs use cache)")

        # SentenceTransformer() loads the model weights into memory.
        # It automatically uses a GPU if available (via PyTorch), otherwise CPU.
        # On a modern CPU, embedding 100 chunks takes ~2-5 seconds.
        self._model = SentenceTransformer(self.model_name)

        # Store the embedding dimension for reference.
        # all-MiniLM-L6-v2 produces 384-dim vectors.
        # We retrieve it from the model so this works for any model.
        self.embedding_dim: int = self._model.get_sentence_embedding_dimension()  # type: ignore[assignment]

        logger.success(
            f"Embedding model loaded: {self.model_name} "
            f"(output dimension: {self.embedding_dim})"
        )

    # ------------------------------------------------------------------
    # PUBLIC: embed_query
    # ------------------------------------------------------------------
    def embed_query(self, query: str) -> list[float]:
        """
        Embed a single query string into a vector.

        This is called at retrieval time — the user's question becomes
        a vector and we search for nearby chunk vectors.

        Args:
            query: The user's question or search string.

        Returns:
            A list of `self.embedding_dim` floats (e.g., 384 floats for MiniLM).

        Raises:
            ValueError: If the query is empty.
        """
        if not query.strip():
            raise ValueError("Query string cannot be empty.")

        logger.debug(f"Embedding query: {query[:80]!r}...")

        # encode() runs the query through the neural network.
        # convert_to_python_types=True returns a plain Python list[float]
        # instead of a numpy array — easier to work with and JSON-serializable.
        vector = self._model.encode(
            query,
            convert_to_tensor=False,  # return numpy array (we convert below)
            normalize_embeddings=True,  # L2-normalize → cosine sim = dot product
        )

        # Convert numpy array to plain Python list of floats.
        # .tolist() is a numpy method that does this conversion.
        return vector.tolist()

    # ------------------------------------------------------------------
    # PUBLIC: embed_chunks
    # ------------------------------------------------------------------
    def embed_chunks(
        self,
        chunks: list[Chunk],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> list[tuple[Chunk, list[float]]]:
        """
        Embed a list of Chunks in batches for efficiency.

        Args:
            chunks:        The chunks to embed (from TokenChunker).
            batch_size:    How many chunks to embed in one forward pass.
                           Larger = faster (up to GPU memory limit).
                           Default of 64 works well on CPU and modest GPUs.
            show_progress: Whether to display a progress bar in the terminal.

        Returns:
            A list of (Chunk, vector) tuples — each chunk paired with its
            embedding vector.

        Example:
            results = embedder.embed_chunks(chunks)
            for chunk, vector in results:
                print(f"{chunk.metadata['source']}: {vector[:3]}...")
        """
        if not chunks:
            logger.warning("embed_chunks called with empty chunk list")
            return []

        logger.info(f"Embedding {len(chunks)} chunks (batch_size={batch_size})...")

        # Extract just the text strings from the Chunk objects.
        # encode() takes a list of strings.
        texts = [chunk.text for chunk in chunks]

        # Batch encode all texts.
        # `show_progress_bar=True` prints a tqdm progress bar — useful for
        # large document sets where embedding takes 30+ seconds.
        vectors_array = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_tensor=False,
            normalize_embeddings=True,  # normalize for cosine similarity
        )
        # vectors_array is a 2D numpy array of shape (len(chunks), embedding_dim)
        # e.g., (1000, 384) for 1000 chunks with MiniLM

        # Pair each Chunk with its corresponding vector.
        # zip() pairs elements by position: chunks[0] with vectors_array[0], etc.
        results = [
            (chunk, vector.tolist())
            for chunk, vector in zip(chunks, vectors_array, strict=True)
        ]

        logger.success(f"Embedded {len(results)} chunks → {self.embedding_dim}-dim vectors")
        return results

    # ------------------------------------------------------------------
    # PUBLIC: embed_texts (convenience method for raw strings)
    # ------------------------------------------------------------------
    def embed_texts(self, texts: list[str], batch_size: int = 64) -> list[list[float]]:
        """
        Embed a list of raw text strings (not Chunk objects).

        Useful for embedding query candidates, testing, or evaluation.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        if not texts:
            return []

        vectors_array = self._model.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=False,
            normalize_embeddings=True,
        )

        return [v.tolist() for v in vectors_array]
