"""
src/rag/chunking/token_chunker.py — Split text into token-aware overlapping chunks.

THE CORE PROBLEM:
-----------------
LLMs have a "context window" — a hard limit on how many tokens they can
process at once. GPT-4 supports 128K tokens; Gemini 1.5 Flash supports 1M.
But *embedding models* (like all-MiniLM-L6-v2) are much smaller — they
only support up to 512 tokens per input.

Even with large LLMs, sending a 300-page document as one prompt is wasteful
and expensive. RAG's design is: retrieve only the RELEVANT 5 chunks and send
those — much cheaper and often more accurate.

WHAT IS A TOKEN?
----------------
A token is the basic unit a language model processes. Roughly:
  - 1 token ≈ 4 characters in English
  - 1 token ≈ ¾ of a word
  - "ChatGPT is great!" ≈ 5 tokens

We use tiktoken to count tokens accurately rather than guessing from
character count, because the relationship varies by model and language.

THE SLIDING WINDOW ALGORITHM:
------------------------------
Imagine the text as a long strip:

  [word1 word2 word3 word4 word5 word6 word7 word8 word9 word10]

With chunk_size=4 and overlap=1:
  Chunk 1: [word1 word2 word3 word4]
  Chunk 2: [word4 word5 word6 word7]   ← backs up 1 token (overlap)
  Chunk 3: [word7 word8 word9 word10]  ← backs up 1 token (overlap)

The overlap ensures context isn't lost at boundaries.

DATA STRUCTURES:
----------------
We work directly on *token IDs* (integers), not strings.
tiktoken converts text → [101, 2054, 3455, ...] (token IDs).
We slice these lists efficiently (no re-scanning the string).
Then we decode each slice back to a string for the final chunk text.
"""

from dataclasses import dataclass, field
from pathlib import Path

import tiktoken
from loguru import logger

from rag.config import settings


# ---------------------------------------------------------------------------
# DATA CLASS: Chunk
# ---------------------------------------------------------------------------
# A dataclass is like a regular class but Python auto-generates __init__,
# __repr__, and __eq__ for you. It's perfect for data containers.
@dataclass
class Chunk:
    """
    Represents one piece of text from a source document.

    Attributes:
        text:       The actual text content of this chunk.
        metadata:   Information about where this chunk came from.
                    Always includes 'source' (filename) and 'chunk_index'.
        token_count: How many tokens this chunk contains.
    """

    text: str
    metadata: dict = field(default_factory=dict)
    token_count: int = 0

    def __repr__(self) -> str:
        # Custom repr: shows a preview rather than the full (potentially huge) text
        preview = self.text[:60].replace("\n", " ")
        return (
            f"Chunk(tokens={self.token_count}, "
            f"source={self.metadata.get('source', '?')!r}, "
            f"text={preview!r}...)"
        )


# ---------------------------------------------------------------------------
# CHUNKER CLASS
# ---------------------------------------------------------------------------
class TokenChunker:
    """
    Splits raw document text into overlapping, token-bounded chunks.

    Usage:
        chunker = TokenChunker()
        chunks = chunker.chunk_document(document)
        # document = {"text": "...", "metadata": {...}}
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_name: str | None = None,
    ) -> None:
        """
        Args:
            chunk_size:    Max tokens per chunk. Defaults to settings.chunk_size (600).
            chunk_overlap: Token overlap between consecutive chunks.
                           Defaults to settings.chunk_overlap (100).
            encoding_name: The tiktoken encoding to use.
                           Defaults to settings.tiktoken_encoding ("cl100k_base").
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # Validate that overlap is smaller than chunk size.
        # (If overlap >= chunk_size, the sliding window never moves forward!)
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        # Load the tiktoken encoding.
        # get_encoding() downloads the encoding file on first use (a few KB),
        # then caches it locally in ~/.tiktoken.
        enc_name = encoding_name or settings.tiktoken_encoding
        self.encoding = tiktoken.get_encoding(enc_name)

        logger.debug(
            f"TokenChunker initialized: "
            f"chunk_size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, "
            f"encoding={enc_name}"
        )

    # ------------------------------------------------------------------
    # PUBLIC METHOD: chunk_document
    # ------------------------------------------------------------------
    def chunk_document(self, document: dict) -> list[Chunk]:
        """
        Split one document dict into a list of Chunk objects.

        Args:
            document: A dict with keys 'text' (str) and 'metadata' (dict).
                      This is the format returned by the ingestion loaders.

        Returns:
            A list of Chunk objects, in order of appearance in the document.
            Returns an empty list if the document text is empty.
        """
        text: str = document.get("text", "")
        metadata: dict = document.get("metadata", {})

        if not text.strip():
            logger.warning(f"Empty document from {metadata.get('source', 'unknown')} — skipping")
            return []

        chunks = self._split_into_chunks(text, metadata)

        logger.debug(
            f"  {metadata.get('source', '?')} → {len(chunks)} chunks "
            f"(avg {sum(c.token_count for c in chunks) // max(len(chunks), 1)} tokens each)"
        )

        return chunks

    def chunk_documents(self, documents: list[dict]) -> list[Chunk]:
        """
        Convenience wrapper: chunk a whole list of documents at once.

        Args:
            documents: List of document dicts (output of the ingestion step).

        Returns:
            Flat list of all chunks from all documents, in order.
        """
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))

        logger.info(f"Total chunks produced: {len(all_chunks)}")
        return all_chunks

    # ------------------------------------------------------------------
    # PRIVATE METHOD: _split_into_chunks
    # ------------------------------------------------------------------
    def _split_into_chunks(self, text: str, metadata: dict) -> list[Chunk]:
        """
        Core sliding-window algorithm. Works on token ID lists for efficiency.

        Steps:
          1. Encode the full text into a list of token IDs.
          2. Slide a window of size `chunk_size` over the list.
          3. After each window, step forward by (chunk_size - chunk_overlap).
          4. Decode each window's token IDs back to a string.
          5. Wrap in a Chunk dataclass with inherited + new metadata.

        Args:
            text:     The raw text string to split.
            metadata: The source metadata dict (will be copied into each chunk).

        Returns:
            List of Chunk objects.
        """
        # Step 1: Tokenize the entire text at once.
        # encode() returns a list of integers (token IDs).
        # Encoding once and slicing is much faster than re-encoding substrings.
        all_token_ids: list[int] = self.encoding.encode(text)
        total_tokens = len(all_token_ids)

        if total_tokens == 0:
            return []

        logger.debug(f"    Total tokens in document: {total_tokens}")

        chunks: list[Chunk] = []

        # Step 2 & 3: Sliding window
        # `start` is the index of the first token of the current window.
        # We advance by (chunk_size - overlap) each iteration.
        start = 0
        chunk_index = 0  # sequential index within this document

        while start < total_tokens:
            # The window ends at start + chunk_size, but can't go past the end
            end = min(start + self.chunk_size, total_tokens)

            # Slice the token ID list for this window
            window_ids = all_token_ids[start:end]

            # Step 4: Decode token IDs back to a text string.
            # decode() is the inverse of encode().
            chunk_text = self.encoding.decode(window_ids)

            # Step 5: Build the Chunk object.
            # We copy the parent metadata and add chunk-specific fields.
            chunk_metadata = {
                **metadata,           # spread: copies all fields from parent metadata
                "chunk_index": chunk_index,   # 0-based position within this document
                "token_count": len(window_ids),
            }

            chunks.append(
                Chunk(
                    text=chunk_text.strip(),
                    metadata=chunk_metadata,
                    token_count=len(window_ids),
                )
            )

            chunk_index += 1

            # If we've already consumed all tokens, stop.
            if end == total_tokens:
                break

            # Advance the window start by (chunk_size - overlap).
            # This is what creates the overlap: we "step back" by overlap tokens.
            start += self.chunk_size - self.chunk_overlap

        return chunks
