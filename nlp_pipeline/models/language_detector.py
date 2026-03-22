"""Language detection using character n-gram profiles."""

from __future__ import annotations

import math
from collections import Counter


class LanguageDetector:
    """N-gram based language identification.

    Training:
    - For each language, build a character n-gram frequency profile from sample texts.

    Inference:
    - Build the n-gram profile for the input text.
    - Compare against all stored profiles using cosine similarity.
    - Return the language with the highest similarity.
    """

    def __init__(self, n: int = 3, top_ngrams: int = 300) -> None:
        self.n = n
        self.top_ngrams = top_ngrams
        self._profiles: dict[str, dict[str, float]] = {}

    @staticmethod
    def _extract_ngrams(text: str, n: int) -> Counter[str]:
        text = text.lower().strip()
        ngrams: Counter[str] = Counter()
        for i in range(len(text) - n + 1):
            ngrams[text[i : i + n]] += 1
        return ngrams

    def _build_profile(self, text: str) -> dict[str, float]:
        ngrams = self._extract_ngrams(text, self.n)
        total = sum(ngrams.values())
        top = ngrams.most_common(self.top_ngrams)
        return {ng: count / total for ng, count in top}

    def train(self, data: dict[str, list[str]]) -> None:
        """Train from a dict mapping language codes to lists of sample texts."""
        for lang, texts in data.items():
            merged = " ".join(texts)
            self._profiles[lang] = self._build_profile(merged)

    def detect(self, text: str) -> tuple[str, float]:
        """Return (language_code, confidence) for the input text."""
        if not self._profiles:
            raise RuntimeError("No language profiles loaded. Call train() first.")

        query = self._build_profile(text)
        best_lang = ""
        best_score = -1.0

        for lang, profile in self._profiles.items():
            score = self._cosine(query, profile)
            if score > best_score:
                best_score = score
                best_lang = lang

        return best_lang, best_score

    def detect_top_k(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        """Return top-k language predictions sorted by confidence."""
        query = self._build_profile(text)
        scores = [(lang, self._cosine(query, prof)) for lang, prof in self._profiles.items()]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a) & set(b)
        if not common:
            return 0.0
        num = sum(a[k] * b[k] for k in common)
        den_a = math.sqrt(sum(v * v for v in a.values()))
        den_b = math.sqrt(sum(v * v for v in b.values()))
        if den_a == 0 or den_b == 0:
            return 0.0
        return num / (den_a * den_b)

    # Persistence ---------------------------------------------------------

    def get_state(self) -> dict:
        return {"n": self.n, "top_ngrams": self.top_ngrams, "profiles": self._profiles}

    def load_state(self, state: dict) -> None:
        self.n = state["n"]
        self.top_ngrams = state["top_ngrams"]
        self._profiles = state["profiles"]
