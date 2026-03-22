"""Configurable text preprocessing pipeline.

Each step is a callable ``str -> str``.  Steps are composed in order and
can be toggled via a configuration dict.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Callable


# ---------------------------------------------------------------------------
# Individual preprocessing steps
# ---------------------------------------------------------------------------


def lowercase(text: str) -> str:
    return text.lower()


def strip_html(text: str) -> str:
    """Remove HTML tags and decode entities."""
    text = re.sub(r"<[^>]+>", " ", text)
    return html.unescape(text)


def remove_urls(text: str) -> str:
    return re.sub(r"https?://\S+|www\.\S+", "", text)


def remove_emails(text: str) -> str:
    return re.sub(r"\S+@\S+\.\S+", "", text)


def remove_punctuation(text: str) -> str:
    return re.sub(r"[^\w\s]", " ", text)


def remove_numbers(text: str) -> str:
    return re.sub(r"\b\d+\b", "", text)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


def remove_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def remove_stopwords(text: str) -> str:
    """Remove common English stopwords (lightweight, no NLTK needed)."""
    stops = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "can", "could", "of", "in", "to", "for",
        "on", "with", "at", "by", "from", "as", "into", "about", "between",
        "through", "during", "before", "after", "above", "below", "and",
        "but", "or", "nor", "not", "so", "yet", "both", "either", "neither",
        "each", "every", "all", "any", "few", "more", "most", "other",
        "some", "such", "no", "only", "own", "same", "than", "too", "very",
        "it", "its", "i", "me", "my", "we", "our", "you", "your", "he",
        "him", "his", "she", "her", "they", "them", "their", "this", "that",
        "these", "those", "what", "which", "who", "whom",
    }
    return " ".join(w for w in text.split() if w.lower() not in stops)


# ---------------------------------------------------------------------------
# Registry of built-in steps
# ---------------------------------------------------------------------------

BUILTIN_STEPS: dict[str, Callable[[str], str]] = {
    "lowercase": lowercase,
    "strip_html": strip_html,
    "remove_urls": remove_urls,
    "remove_emails": remove_emails,
    "remove_punctuation": remove_punctuation,
    "remove_numbers": remove_numbers,
    "normalize_whitespace": normalize_whitespace,
    "normalize_unicode": normalize_unicode,
    "remove_accents": remove_accents,
    "remove_stopwords": remove_stopwords,
}


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class PreprocessingPipeline:
    """Composable, configurable text preprocessing pipeline.

    Usage::

        pipe = PreprocessingPipeline(["lowercase", "strip_html", "normalize_whitespace"])
        clean = pipe("Hello <b>World</b>!")
    """

    def __init__(
        self,
        steps: list[str | Callable[[str], str]] | None = None,
    ) -> None:
        self._steps: list[Callable[[str], str]] = []
        if steps is None:
            # Sensible default chain.
            steps = [
                "normalize_unicode",
                "strip_html",
                "remove_urls",
                "remove_emails",
                "lowercase",
                "remove_punctuation",
                "normalize_whitespace",
            ]
        for step in steps:
            self.add_step(step)

    def add_step(self, step: str | Callable[[str], str]) -> None:
        if isinstance(step, str):
            if step not in BUILTIN_STEPS:
                raise ValueError(
                    f"Unknown step '{step}'. Available: {list(BUILTIN_STEPS)}"
                )
            self._steps.append(BUILTIN_STEPS[step])
        elif callable(step):
            self._steps.append(step)
        else:
            raise TypeError(f"Step must be str or callable, got {type(step)}")

    def __call__(self, text: str) -> str:
        for fn in self._steps:
            text = fn(text)
        return text

    def process_batch(self, texts: list[str]) -> list[str]:
        return [self(t) for t in texts]

    def __repr__(self) -> str:
        names = [getattr(fn, "__name__", str(fn)) for fn in self._steps]
        return f"PreprocessingPipeline(steps={names})"
