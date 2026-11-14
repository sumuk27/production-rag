
"""
Token Chunker — Split documents into token-aware overlapping chunks.

Responsibilities:
1. Tokenize document text using tiktoken.
2. Split text into chunks of a configured maximum size.
3. Maintain overlap between consecutive chunks.
4. Preserve source document metadata.
5. Track the token count of each final chunk.

Each chunk is represented by a Chunk dataclass.
"""

from dataclasses import dataclass, field

import tiktoken
from loguru import logger

from rag.config import settings


@dataclass
class Chunk:
    """
    Represents one piece of text from a source document.

    Attributes:
        text: Actual text content of this chunk.
        metadata: Source information and chunk-specific metadata.
        token_count: Number of tokens in the final chunk text.
    """

    text: str
    metadata: dict = field(default_factory=dict)
    token_count: int = 0

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")

        return (
            f"Chunk(tokens={self.token_count}, "
            f"source={self.metadata.get('source', '?')!r}, "
            f"text={preview!r}...)"
        )


class TokenChunker:
    """
    Splits document text into overlapping token-based chunks.

    Usage:
        chunker = TokenChunker()
        chunks = chunker.chunk_document(document)
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_name: str | None = None,
    ) -> None:

        # STEP 1: LOAD CONFIGURATION

        self.chunk_size = (
            settings.chunk_size if chunk_size is None else chunk_size
        )

        self.chunk_overlap = (
            settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )

        # STEP 2: VALIDATE CONFIGURATION

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})"
            )

        # STEP 3: LOAD TOKENIZER

        enc_name = (
            settings.tiktoken_encoding
            if encoding_name is None
            else encoding_name
        )

        self.encoding = tiktoken.get_encoding(enc_name)

        logger.debug(
            f"TokenChunker initialized: "
            f"chunk_size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}, "
            f"encoding={enc_name}"
        )

    def chunk_document(self, document: dict) -> list[Chunk]:
        """
        Split one ingested document into overlapping chunks.

        Args:
            document: Dictionary containing text and metadata.

        Returns:
            List of Chunk objects.
        """

        text: str = document.get("text", "")
        metadata: dict = document.get("metadata", {})

        if not text.strip():
            logger.warning(
                f"Empty document from "
                f"{metadata.get('source', 'unknown')} — skipping"
            )
            return []

        chunks = self._split_into_chunks(text, metadata)

        if chunks:
            average_tokens = sum(
                chunk.token_count for chunk in chunks
            ) // len(chunks)
        else:
            average_tokens = 0

        logger.debug(
            f"{metadata.get('source', '?')} → {len(chunks)} chunks "
            f"(average {average_tokens} tokens each)"
        )

        return chunks

    def chunk_documents(self, documents: list[dict]) -> list[Chunk]:
        """
        Chunk multiple documents into one flat list.

        Args:
            documents: List of ingested document dictionaries.

        Returns:
            Flat list of chunks in document order.
        """

        all_chunks: list[Chunk] = []

        for document in documents:
            all_chunks.extend(self.chunk_document(document))

        logger.info(f"Total chunks produced: {len(all_chunks)}")

        return all_chunks

    def _split_into_chunks(
        self,
        text: str,
        metadata: dict,
    ) -> list[Chunk]:
        """
        Split text using a sliding token window.

        Each window advances by:
            chunk_size - chunk_overlap

        The final chunk may contain fewer tokens than chunk_size.
        """

        # STEP 1: TOKENIZE THE COMPLETE DOCUMENT

        all_token_ids = self.encoding.encode(text)
        total_tokens = len(all_token_ids)

        if total_tokens == 0:
            return []

        logger.debug(f"Total tokens in document: {total_tokens}")

        chunks: list[Chunk] = []

        start = 0
        chunk_index = 0

        # STEP 2: CREATE SLIDING WINDOWS

        while start < total_tokens:

            end = min(start + self.chunk_size, total_tokens)

            window_ids = all_token_ids[start:end]

            # STEP 3: CONVERT TOKEN IDs BACK INTO TEXT

            chunk_text = self.encoding.decode(window_ids).strip()

            # Skip chunks containing only whitespace.
            if chunk_text:

                # Count tokens in the actual stored text.
                actual_token_count = len(window_ids)

                # STEP 4: PRESERVE SOURCE METADATA

                chunk_metadata = {
                    **metadata,
                    "chunk_index": chunk_index,
                    "token_count": actual_token_count,
                }

                chunks.append(
                    Chunk(
                        text=chunk_text,
                        metadata=chunk_metadata,
                        token_count=actual_token_count,
                    )
                )

                chunk_index += 1

            # STEP 5: STOP WHEN THE DOCUMENT IS CONSUMED

            if end == total_tokens:
                break

            # STEP 6: ADVANCE THE SLIDING WINDOW

            start += self.chunk_size - self.chunk_overlap

        return chunks
