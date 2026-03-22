"""Keyword extraction: TF-IDF, RAKE, and YAKE implementations."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Sequence


# ---------------------------------------------------------------------------
# TF-IDF
# ---------------------------------------------------------------------------


class TFIDFExtractor:
    """Keyword extraction via TF-IDF scoring."""

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._fitted = False

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def fit(self, documents: Sequence[str]) -> None:
        n = len(documents)
        df: Counter[str] = Counter()
        for doc in documents:
            words = set(self._tokenize(doc))
            for w in words:
                df[w] += 1
        self._idf = {w: math.log((n + 1) / (c + 1)) + 1 for w, c in df.items()}
        self._fitted = True

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        if not self._fitted:
            raise RuntimeError("Call fit() on a document corpus first.")
        tf = Counter(self._tokenize(text))
        total = sum(tf.values())
        scores = {w: (c / total) * self._idf.get(w, 1.0) for w, c in tf.items()}
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# ---------------------------------------------------------------------------
# RAKE (Rapid Automatic Keyword Extraction)
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "a an the is are was were be been being have has had do does did will would "
    "shall should may might can could of in to for on with at by from as into about "
    "between through during before after above below and but or nor not so yet both "
    "either neither each every all any few more most other some such no only own same "
    "than too very it its i me my we our you your he him his she her they them their "
    "this that these those what which who whom".split()
)


class RAKEExtractor:
    """Simplified RAKE implementation.

    1. Split text into candidate phrases using stopwords/punctuation as delimiters.
    2. Build a word co-occurrence graph from those phrases.
    3. Score each word by degree(w) / frequency(w).
    4. Score each phrase as the sum of its word scores.
    """

    def __init__(self, stopwords: frozenset[str] | None = None) -> None:
        self.stopwords = stopwords or _STOPWORDS

    def _split_phrases(self, text: str) -> list[list[str]]:
        # Split on stopwords and punctuation.
        words = re.findall(r"\w+", text.lower())
        phrases: list[list[str]] = []
        current: list[str] = []
        for w in words:
            if w in self.stopwords:
                if current:
                    phrases.append(current)
                    current = []
            else:
                current.append(w)
        if current:
            phrases.append(current)
        return phrases

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        phrases = self._split_phrases(text)
        freq: Counter[str] = Counter()
        degree: Counter[str] = Counter()

        for phrase in phrases:
            d = len(phrase) - 1
            for word in phrase:
                freq[word] += 1
                degree[word] += d

        word_score = {w: (degree[w] + freq[w]) / freq[w] for w in freq}
        phrase_scores: dict[str, float] = {}
        for phrase in phrases:
            key = " ".join(phrase)
            phrase_scores[key] = sum(word_score[w] for w in phrase)

        return sorted(phrase_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# ---------------------------------------------------------------------------
# YAKE wrapper
# ---------------------------------------------------------------------------


class YAKEExtractor:
    """Thin wrapper around the ``yake`` library."""

    def __init__(self, language: str = "en", max_ngram: int = 3) -> None:
        self.language = language
        self.max_ngram = max_ngram

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        import yake

        kw_extractor = yake.KeywordExtractor(
            lan=self.language,
            n=self.max_ngram,
            top=top_k,
        )
        keywords = kw_extractor.extract_keywords(text)
        # YAKE returns (keyword, score) where lower is better.
        return [(kw, score) for kw, score in keywords]


# ---------------------------------------------------------------------------
# Unified interface
# ---------------------------------------------------------------------------


class KeywordExtractor:
    """Facade that dispatches to TF-IDF, RAKE, or YAKE."""

    def __init__(self, method: str = "rake") -> None:
        if method == "tfidf":
            self._extractor = TFIDFExtractor()
        elif method == "rake":
            self._extractor = RAKEExtractor()
        elif method == "yake":
            self._extractor = YAKEExtractor()
        else:
            raise ValueError(f"Unknown method: {method}")
        self.method = method

    def fit(self, documents: Sequence[str]) -> None:
        if hasattr(self._extractor, "fit"):
            self._extractor.fit(documents)

    def extract(self, text: str, top_k: int = 10) -> list[tuple[str, float]]:
        return self._extractor.extract(text, top_k=top_k)
