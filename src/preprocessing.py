# src/preprocessing.py
import html
import re
from typing import Tuple

_TAG_RE = re.compile(r"<[^>]+>")
_LATEX_CMD_WRAPPER_RE = re.compile(
    r"\\(?:textbf|textit|emph|textrm|mathrm|mathcal|mathbf|mathbb)\{([^{}]*)\}"
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Clean markup, conservative LaTeX formatting, and excess whitespace."""
    if not text:
        return ""

    cleaned = html.unescape(text)
    cleaned = _TAG_RE.sub(" ", cleaned)

    # Unwrap common LaTeX text styling commands while keeping inner scientific tokens
    for _ in range(3):
        cleaned = _LATEX_CMD_WRAPPER_RE.sub(r"\1", cleaned)

    # Remove inline/display math delimiters ($) without deleting mathematical content
    cleaned = cleaned.replace("$$", " ").replace("$", "")
    cleaned = cleaned.replace("\\(", " ").replace("\\)", " ")
    cleaned = cleaned.replace("\\[", " ").replace("\\]", " ")

    # Normalize whitespace (arXiv abstracts often contain embedded line breaks)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def validate_record(
    arxiv_id: str,
    title: str,
    abstract: str,
    min_abstract_chars: int = 20,
    min_abstract_words: int = 5,
) -> Tuple[bool, str]:
    """Validate cleaned metadata before persistence (FR2, T03)."""
    if not arxiv_id or not arxiv_id.strip():
        return False, "Missing arXiv identifier"
    if not title or len(title.strip()) < 3:
        return False, "Empty or invalid title"
    if not abstract or not abstract.strip():
        return False, "Empty abstract"
    if len(abstract.strip()) < min_abstract_chars or len(abstract.split()) < min_abstract_words:
        return False, f"Abstract too short (< {min_abstract_chars} chars / {min_abstract_words} words)"
    return True, "OK"