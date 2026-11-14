
"""
Markdown Loader — Extract clean text and metadata from Markdown files.

Responsibilities:
1. Validate the Markdown file path.
2. Read the file as UTF-8.
3. Extract YAML front matter title when available.
4. Remove common Markdown formatting.
5. Preserve code block contents.
6. Return one document per Markdown file.

Phase 1 limitations:
- Only the title field is extracted from YAML front matter.
- Complex Markdown structures may not be perfectly preserved.
"""

import re
from pathlib import Path

from loguru import logger

# ---------------------------------------------------------------------------
# FRONT MATTER
# ---------------------------------------------------------------------------

_FRONT_MATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(.*?)^---[ \t]*(?:\r?\n|\Z)",
    re.DOTALL | re.MULTILINE,
)


# ---------------------------------------------------------------------------
# MARKDOWN CLEANUP PATTERNS
# ---------------------------------------------------------------------------

_MARKDOWN_CLEAN_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Headings: ## Heading -> Heading
    (re.compile(r"^#{1,6}\s+", re.MULTILINE), ""),

    # Images: ![description](url) -> description
    (re.compile(r"!\[([^\]]*)\]\([^)]+\)"), r"\1"),

    # Links: [text](url) -> text
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),

    # Bold: **text** or __text__ -> text
    (re.compile(r"\*\*(.*?)\*\*|__(.*?)__", re.DOTALL), r"\1\2"),

    # Italic: *text* or _text_ -> text
    (re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)"), r"\1\2"),

    # Inline code: `code` -> code
    (re.compile(r"`([^`]+)`"), r"\1"),

    # Blockquotes: > text -> text
    (re.compile(r"^>\s?", re.MULTILINE), ""),

    # Horizontal rules
    (re.compile(r"^[-*_]{3,}\s*$", re.MULTILINE), ""),

    # Unordered list markers
    (re.compile(r"^[-*+]\s+", re.MULTILINE), ""),

    # Ordered list markers
    (re.compile(r"^\d+\.\s+", re.MULTILINE), ""),

    # HTML tags
    (re.compile(r"<[^>]+>"), ""),

    # Collapse excessive blank lines
    (re.compile(r"\n{3,}"), "\n\n"),
]


def load_markdown(path: str | Path) -> list[dict]:
    """
    Load a Markdown file and return its cleaned text as one document.

    Args:
        path: Path to a .md or .markdown file.

    Returns:
        A list containing one document dictionary:
        {
            "text": "Cleaned document text",
            "metadata": {
                "source": "filename.md",
                "file_path": "/absolute/path/filename.md",
                "title": "Document title"  # if available
            }
        }

    Raises:
        FileNotFoundError: If the file does not exist.
        IsADirectoryError: If the path points to a directory.
        ValueError: If the file is not Markdown.
        UnicodeDecodeError: If the file is not valid UTF-8.
    """

    # STEP 1: VALIDATE FILE PATH

    path = Path(path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Markdown file not found: {path}")

    if not path.is_file():
        raise IsADirectoryError(
            f"Expected a Markdown file, but received a directory: {path}"
        )

    if path.suffix.lower() not in {".md", ".markdown"}:
        raise ValueError(
            f"Expected a .md or .markdown file, but received: {path.name}"
        )

    logger.info(f"Loading Markdown: {path.name}")

    # STEP 2: READ FILE

    raw_content = path.read_text(encoding="utf-8")

    # Normalize Windows and old Mac line endings.
    raw_content = raw_content.replace("\r\n", "\n").replace("\r", "\n")

    # STEP 3: EXTRACT FRONT MATTER

    title = ""

    front_matter_match = _FRONT_MATTER_RE.match(raw_content)

    if front_matter_match:
        front_matter_text = front_matter_match.group(1)

        title_match = re.search(
            r"^title:\s*(.+)$",
            front_matter_text,
            re.MULTILINE,
        )

        if title_match:
            title = title_match.group(1).strip().strip("\"'")

        raw_content = raw_content[front_matter_match.end():]

    # STEP 4: PROTECT CODE BLOCKS

    # Store code block contents temporarily so Markdown cleanup
    # does not accidentally modify the code inside them.

    code_blocks: list[str] = []

    code_block_pattern = re.compile(
    r"(?m)^[ \t]*(?P<fence>`{3,}|~{3,})[^\n]*\n"
    r"(?P<content>.*?)"
    r"^[ \t]*(?P=fence)[ \t]*(?:\n|\Z)",
    re.DOTALL,
)

    def preserve_code_block(match: re.Match) -> str:
        code_blocks.append(match.group("content"))
        return f"\x00CODEBLOCK{len(code_blocks) - 1}\x00"

    cleaned_text = code_block_pattern.sub(
        preserve_code_block,
        raw_content,
    )

    # STEP 5: REMOVE MARKDOWN FORMATTING

    for pattern, replacement in _MARKDOWN_CLEAN_PATTERNS:
        cleaned_text = pattern.sub(replacement, cleaned_text)

    # STEP 6: RESTORE CODE BLOCKS

    for index, code in enumerate(code_blocks):
        placeholder = f"\x00CODEBLOCK{index}\x00"
        cleaned_text = cleaned_text.replace(placeholder, code)

    # STEP 7: FINAL CLEANUP

    cleaned_text = cleaned_text.strip()

    if not cleaned_text:
        logger.warning(
            f"{path.name}: file is empty after Markdown cleanup"
        )
        return []

    # STEP 8: BUILD DOCUMENT METADATA

    metadata: dict = {
        "source": path.name,
        "file_path": str(path),
    }

    if title:
        metadata["title"] = title

    logger.success(
        f"Loaded {len(cleaned_text):,} characters from {path.name}"
    )

    return [
        {
            "text": cleaned_text,
            "metadata": metadata,
        }
    ]
