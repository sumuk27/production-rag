"""
src/rag/ingestion/md_loader.py — Extract text from Markdown files.

WHAT IS MARKDOWN?
-----------------
Markdown is a lightweight markup language. Text like:
    # Heading
    This is **bold** and this is _italic_.
    - Item one
    - Item two

...is Markdown syntax. When rendered in a browser or editor, it looks
formatted. But for our RAG system, we want the *meaning* of the text,
not the formatting symbols.

TWO APPROACHES:
---------------
1. Simple approach (used here): Read the file as plain text and use
   a regex or markdown-it-py to strip the syntax characters. Fast and
   good enough for most documents.

2. Parse-then-render: Use markdown-it-py to parse into an AST (Abstract
   Syntax Tree), which lets you do smarter things like treating headings
   as section boundaries for chunking. We'll keep it simple for Phase 1.

FRONT MATTER:
-------------
Many Markdown files start with YAML "front matter" — metadata between
triple-dashes:
    ---
    title: My Document
    author: Alice
    ---
We strip this from the text content but could use it as metadata.

DIFFERENCE FROM PDF LOADING:
-----------------------------
- One Markdown file → ONE Document (not one per "page", since Markdown
  has no concept of pages).
- The whole file is the text unit; chunking splits it later.
"""

import re
from pathlib import Path

from loguru import logger


# ---------------------------------------------------------------------------
# FRONT MATTER PATTERN
# ---------------------------------------------------------------------------
# This regex matches YAML front matter: content between two lines of "---"
# at the very start of the file.
#
# Pattern breakdown:
#   ^       = start of string (with re.DOTALL, ^ matches file start)
#   ---\n   = opening "---" followed by a newline
#   (.*?)   = any content (non-greedy: stops at the FIRST match)
#   ---     = closing "---"
#   \n?     = optional newline after the closing dashes
#
# re.DOTALL makes "." match newlines too (by default "." skips newlines).
_FRONT_MATTER_RE = re.compile(r"^---\n(.*?)---\n?", re.DOTALL)


# ---------------------------------------------------------------------------
# MARKDOWN SYNTAX STRIPPING PATTERNS
# ---------------------------------------------------------------------------
# We strip common Markdown formatting so the LLM sees clean prose.
# Each tuple is (compiled_regex, replacement_string).
_MARKDOWN_CLEAN_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Headings: "# Title" or "## Section" → "Title" or "Section"
    # The pattern matches 1–6 # signs followed by a space.
    (re.compile(r"^#{1,6}\s+", re.MULTILINE), ""),

    # Bold: **text** or __text__ → text
    (re.compile(r"\*\*(.*?)\*\*|__(.*?)__", re.DOTALL), r"\1\2"),

    # Italic: *text* or _text_ → text
    (re.compile(r"\*(.*?)\*|_(.*?)_", re.DOTALL), r"\1\2"),

    # Inline code: `code` → code  (keep the text, remove backticks)
    (re.compile(r"`([^`]+)`"), r"\1"),

    # Code blocks: ```...``` or ~~~...~~~ → keep content, remove fences
    # We keep the code text because it may contain valuable information.
    (re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL), r"\1"),
    (re.compile(r"~~~[^\n]*\n(.*?)~~~", re.DOTALL), r"\1"),

    # Links: [text](url) → text  (keep the visible text, drop the URL)
    (re.compile(r"\[([^\]]+)\]\([^\)]+\)"), r"\1"),

    # Images: ![alt](url) → alt  (keep alt text)
    (re.compile(r"!\[([^\]]*)\]\([^\)]+\)"), r"\1"),

    # Blockquotes: "> text" → "text"
    (re.compile(r"^>\s+", re.MULTILINE), ""),

    # Horizontal rules: --- or *** or ___ → empty string
    (re.compile(r"^[-*_]{3,}\s*$", re.MULTILINE), ""),

    # Unordered list markers: "- item" or "* item" or "+ item" → "item"
    (re.compile(r"^[-*+]\s+", re.MULTILINE), ""),

    # Ordered list markers: "1. item" → "item"
    (re.compile(r"^\d+\.\s+", re.MULTILINE), ""),

    # HTML tags: <br>, <div>, etc. → empty string
    (re.compile(r"<[^>]+>"), ""),

    # Collapse 3+ consecutive blank lines into 2 (paragraph break)
    (re.compile(r"\n{3,}"), "\n\n"),
]


def load_markdown(path: str | Path) -> list[dict]:
    """
    Load a Markdown file, strip formatting syntax, and return as one Document.

    Unlike the PDF loader (which returns one Document per page), Markdown
    has no pages — the whole file is one Document. The chunking step will
    later split it into appropriately-sized pieces.

    Args:
        path: Path to the .md or .markdown file.

    Returns:
        A list with exactly ONE dict:
        [
            {
                "text": "The cleaned plain-text content...",
                "metadata": {
                    "source":    "filename.md",
                    "file_path": "/absolute/path/to/filename.md",
                    "title":     "My Document",  # from front matter if present
                }
            }
        ]

    Raises:
        FileNotFoundError: If the file doesn't exist.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """
    path = Path(path).resolve()

    logger.info(f"Loading Markdown: {path.name}")

    # Read the entire file as a UTF-8 string.
    # errors="replace" substitutes ? for any bytes that aren't valid UTF-8
    # instead of crashing — defensive programming for real-world files.
    raw_content = path.read_text(encoding="utf-8", errors="replace")

    # --- Extract front matter (if present) ---
    title = ""
    front_matter_match = _FRONT_MATTER_RE.match(raw_content)
    if front_matter_match:
        front_matter_text = front_matter_match.group(1)

        # Try to extract the 'title' field from the front matter YAML.
        # We use a simple regex instead of a full YAML parser to avoid
        # an extra dependency (pyyaml) for this one use case.
        title_match = re.search(r"^title:\s*(.+)$", front_matter_text, re.MULTILINE)
        if title_match:
            title = title_match.group(1).strip()

        # Remove the front matter block from the content we'll clean
        raw_content = raw_content[front_matter_match.end():]

    # --- Strip Markdown syntax ---
    cleaned_text = raw_content
    for pattern, replacement in _MARKDOWN_CLEAN_PATTERNS:
        cleaned_text = pattern.sub(replacement, cleaned_text)

    # Final strip of leading/trailing whitespace
    cleaned_text = cleaned_text.strip()

    if not cleaned_text:
        logger.warning(f"  {path.name}: file is empty after stripping Markdown syntax")
        return []

    # Build the metadata dict
    metadata: dict = {
        "source": path.name,
        "file_path": str(path),
    }
    if title:
        metadata["title"] = title

    logger.success(f"  Loaded {len(cleaned_text):,} characters from {path.name}")

    return [{"text": cleaned_text, "metadata": metadata}]
