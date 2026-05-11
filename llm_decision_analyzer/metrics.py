"""Lightweight metrics for comparing generated branches."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_WORD_RE = re.compile(r"[\wёЁ]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize text for rough lexical comparison."""
    return " ".join(_WORD_RE.findall(text.lower()))


def token_set(text: str) -> set[str]:
    """Return a set of normalized word-like tokens."""
    normalized = normalize_text(text)
    if not normalized:
        return set()
    return set(normalized.split())


def sequence_similarity(a: str, b: str) -> float:
    """Character/sequence similarity in [0, 1]."""
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity over normalized word sets in [0, 1]."""
    set_a = token_set(a)
    set_b = token_set(b)
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def combined_similarity(a: str, b: str) -> float:
    """A simple similarity proxy for a course project.

    It is intentionally lightweight and does not require sentence-transformers.
    For a stronger version, this function can be replaced with embedding cosine
    similarity.
    """
    seq = sequence_similarity(a, b)
    jac = jaccard_similarity(a, b)
    return max(0.0, min(1.0, 0.6 * seq + 0.4 * jac))


def lexical_stats(text: str) -> dict[str, float | int]:
    """Return basic statistics for generated text."""
    words = normalize_text(text).split()
    if not words:
        return {
            "word_count": 0,
            "unique_word_count": 0,
            "unique_ratio": 0.0,
            "repeat_count": 0,
        }
    unique = set(words)
    return {
        "word_count": len(words),
        "unique_word_count": len(unique),
        "unique_ratio": len(unique) / len(words),
        "repeat_count": len(words) - len(unique),
    }
