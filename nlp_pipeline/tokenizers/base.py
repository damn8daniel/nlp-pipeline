"""Abstract base class for tokenizers."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path


class BaseTokenizer(ABC):
    """Interface that every tokenizer must implement."""

    @abstractmethod
    def train(self, corpus: list[str], vocab_size: int) -> None:
        """Learn vocabulary from a corpus of texts."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convert text to a list of token ids."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Convert token ids back to text."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Return the current vocabulary size."""

    def save(self, path: str | Path) -> None:
        """Persist tokenizer state to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = self._get_state()
        path.write_text(json.dumps(state, ensure_ascii=False, indent=2))

    def load(self, path: str | Path) -> None:
        """Load tokenizer state from JSON."""
        path = Path(path)
        state = json.loads(path.read_text())
        self._set_state(state)

    @abstractmethod
    def _get_state(self) -> dict:
        """Return serializable state dict."""

    @abstractmethod
    def _set_state(self, state: dict) -> None:
        """Restore state from dict."""
