"""
src/rag/config.py — Central configuration for the entire RAG pipeline.

WHY HAVE A CENTRAL CONFIG?
---------------------------
Imagine you want to change the chunk size from 600 tokens to 700 tokens.
Without central config, you'd have to hunt through 5 different files.
With central config, you change ONE value here and everything updates.

HOW IT WORKS:
-------------
We use Pydantic's `BaseSettings` class. It:
  1. Defines all settings as typed class attributes (like a dataclass).
  2. Automatically reads values from environment variables.
  3. Automatically reads values from a .env file on disk.
  4. Validates types: if RETRIEVAL_TOP_K="hello" (not a number), it raises
     a clear error immediately rather than crashing later in a confusing way.

PRIORITY ORDER (highest to lowest):
  1. Actual environment variables (e.g., set in the shell)
  2. Values in the .env file
  3. Default values defined right here in this file
"""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# ---------------------------------------------------------------------------
# DIRECTORY LAYOUT (absolute paths, computed relative to this file)
# ---------------------------------------------------------------------------
# __file__ is the absolute path to THIS file (config.py).
# .parent goes up one directory:  config.py → rag/
# .parent again:                  rag/ → src/
# .parent again:                  src/ → production-rag/  (the project root)
PROJECT_ROOT = Path(__file__).parent.parent.parent

# Where users drop their source documents
DATA_DIR = PROJECT_ROOT / "data" / "documents"

# Where ChromaDB will persist its vector index on disk
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Where prompt template text files live
PROMPTS_DIR = PROJECT_ROOT / "prompts"


# ---------------------------------------------------------------------------
# SETTINGS CLASS
# ---------------------------------------------------------------------------
class Settings(BaseSettings):
    """
    All runtime configuration for the RAG pipeline.

    Each field can be overridden by an environment variable of the same name
    (case-insensitive). For example, to change the model:
        export GEMINI_MODEL_NAME=gemini-1.5-pro
    or add GEMINI_MODEL_NAME=gemini-1.5-pro to your .env file.
    """

    # ---- Pydantic-settings meta-configuration ----
    model_config = SettingsConfigDict(
        # Look for a .env file in the project root directory
        env_file=str(PROJECT_ROOT / ".env"),
        # If .env doesn't exist, that's fine — just use defaults
        env_file_encoding="utf-8",
        # Ignore any extra keys in .env that don't match a field here
        extra="ignore",
    )

    # ---- LLM Provider ----
    # The API key for Google Gemini. MUST be set in .env — no default value.
    # `Field(default=...)` with no default means this field is REQUIRED unless
    # provided by an env var. We use an empty string default so the app can
    # still import without crashing; the generation step will fail gracefully.
    google_api_key: str = Field(default="", description="Google Gemini API key")

    # Which Gemini model to use for answer generation.
    # gemini-1.5-flash: fast, cheap, great for development
    # gemini-1.5-pro:   slower, more capable, costs more
    gemini_model_name: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini model identifier",
    )

    # ---- Embedding Model ----
    # The Sentence Transformers model for converting text to vectors.
    # all-MiniLM-L6-v2 produces 384-dimensional vectors.
    # It's small (~80 MB), fast, and surprisingly good for its size.
    embedding_model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence Transformers model name (HuggingFace Hub ID)",
    )

    # ---- Chunking Parameters ----
    # Target number of tokens per chunk.
    # Why 180? It's a good balance: big enough to hold a complete thought,
    # small enough to fit many chunks in an LLM's context window.
    chunk_size: int = Field(default=180, ge=100, le=2000, description="Target tokens per chunk")

    # How many tokens the end of one chunk shares with the start of the next.
    # Why overlap? A sentence may be split right at a chunk boundary. Without
    # overlap, neither chunk would contain the full sentence. With 25-token
    # overlap, the next chunk "backs up" 25 tokens to capture that context.
    chunk_overlap: int = Field(default=25, ge=0, le=500, description="Token overlap between chunks")
    # The tiktoken encoding to use for counting tokens.
    # "cl100k_base" is the encoding used by GPT-4 and Gemini (approximately).
    tiktoken_encoding: str = Field(default="cl100k_base", description="Tiktoken encoding name")

    # ---- Retrieval Parameters ----
    # How many chunks to retrieve for each query.
    # Top-5 is a common default: enough context without overwhelming the LLM.
    retrieval_top_k: int = Field(default=5, ge=1, le=20, description="Number of chunks to retrieve")
    retrieval_mode: Literal["semantic", "bm25", "hybrid"] = Field(
        default="semantic",
        description="Retrieval strategy: semantic, bm25, or hybrid",
    )
    reranking_enabled: bool = Field(
        default=False,
        description="Enable cross-encoder reranking after hybrid retrieval",
    )
    retrieval_candidate_k: int | None = Field(
        default=None,
        ge=1,
        le=100,
        description="Candidate pool size before fusion/reranking (None = auto)",
    )
    reranker_model_name: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder model identifier for reranking",
    )
    reranker_batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description="Batch size for cross-encoder reranking",
    )

    # ---- ChromaDB ----
    # The name of the ChromaDB collection (like a table in a relational database).
    chroma_collection_name: str = Field(
        default="rag_documents",
        description="ChromaDB collection name",
    )

    # ---- Paths (re-exposed for easy import) ----
    data_dir: Path = DATA_DIR
    chroma_dir: Path = CHROMA_DIR
    prompts_dir: Path = PROMPTS_DIR


# ---------------------------------------------------------------------------
# SINGLETON INSTANCE
# ---------------------------------------------------------------------------
# We create ONE shared instance of Settings so that every module that does:
#     from rag.config import settings
# gets the SAME object — no redundant .env file reads, no inconsistency.
settings = Settings()
