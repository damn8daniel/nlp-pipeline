"""Byte-Pair Encoding tokenizer implemented from scratch.

Algorithm:
1. Initialize vocabulary with all individual characters in the corpus.
2. Count all adjacent symbol pairs.
3. Merge the most frequent pair into a new symbol.
4. Repeat until *vocab_size* is reached.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterator

from nlp_pipeline.tokenizers.base import BaseTokenizer


_SPLIT_PATTERN = re.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+""",
)


def _get_pairs(word: tuple[str, ...]) -> Iterator[tuple[str, str]]:
    """Yield all adjacent symbol pairs in *word*."""
    for i in range(len(word) - 1):
        yield word[i], word[i + 1]


class BPETokenizer(BaseTokenizer):
    """BPE tokenizer trained on raw text."""

    def __init__(self) -> None:
        self._merges: list[tuple[str, str]] = []
        self._vocab: dict[str, int] = {}
        self._inverse_vocab: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self, corpus: list[str], vocab_size: int = 8000) -> None:
        """Learn BPE merges from *corpus* until we reach *vocab_size* tokens."""
        # Tokenize into words, represent each word as a tuple of characters.
        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in corpus:
            for token in _SPLIT_PATTERN.findall(text):
                word_freqs[tuple(token)] += 1

        # Seed vocabulary with all individual characters.
        vocab: set[str] = set()
        for word in word_freqs:
            vocab.update(word)

        # Special tokens occupy ids 0-2.
        special = ["<pad>", "<unk>", "<eos>"]
        merges: list[tuple[str, str]] = []
        target = vocab_size - len(special)

        while len(vocab) + len(merges) < target:
            # Count pairs.
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                for pair in _get_pairs(word):
                    pair_counts[pair] += freq

            if not pair_counts:
                break

            best_pair = pair_counts.most_common(1)[0][0]
            merges.append(best_pair)

            # Merge best pair across the word frequency dict.
            merged_symbol = best_pair[0] + best_pair[1]
            vocab.add(merged_symbol)

            new_word_freqs: Counter[tuple[str, ...]] = Counter()
            for word, freq in word_freqs.items():
                new_word = self._apply_merge(word, best_pair)
                new_word_freqs[new_word] += freq
            word_freqs = new_word_freqs

        self._merges = merges
        self._build_vocab(special, vocab)

    @staticmethod
    def _apply_merge(
        word: tuple[str, ...], pair: tuple[str, str]
    ) -> tuple[str, ...]:
        """Merge every occurrence of *pair* in *word*."""
        new_word: list[str] = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(pair[0] + pair[1])
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)

    def _build_vocab(self, special: list[str], symbols: set[str]) -> None:
        self._vocab = {}
        for idx, tok in enumerate(special):
            self._vocab[tok] = idx
        for idx, tok in enumerate(sorted(symbols), start=len(special)):
            self._vocab[tok] = idx
        self._inverse_vocab = {v: k for k, v in self._vocab.items()}

    # ------------------------------------------------------------------
    # Encode / Decode
    # ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Encode *text* into a list of token ids."""
        ids: list[int] = []
        unk_id = self._vocab.get("<unk>", 1)
        for token in _SPLIT_PATTERN.findall(text):
            symbols = tuple(token)
            for pair in self._merges:
                symbols = self._apply_merge(symbols, pair)
            for s in symbols:
                ids.append(self._vocab.get(s, unk_id))
        return ids

    def decode(self, ids: list[int]) -> str:
        """Decode a list of token ids back into text."""
        tokens = [self._inverse_vocab.get(i, "<unk>") for i in ids]
        return "".join(tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _get_state(self) -> dict:
        return {
            "merges": self._merges,
            "vocab": self._vocab,
        }

    def _set_state(self, state: dict) -> None:
        self._merges = [tuple(p) for p in state["merges"]]
        self._vocab = state["vocab"]
        self._inverse_vocab = {v: k for k, v in self._vocab.items()}
