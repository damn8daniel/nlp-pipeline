"""Tests for the BPE tokenizer."""

import json
import tempfile
from pathlib import Path

from nlp_pipeline.tokenizers.bpe import BPETokenizer


def _sample_corpus() -> list[str]:
    return [
        "the cat sat on the mat",
        "the dog sat on the log",
        "the cat and the dog are friends",
        "the mat is on the floor",
        "the cat sat on the mat again",
    ]


class TestBPETokenizer:
    def test_train_creates_vocab(self):
        tok = BPETokenizer()
        tok.train(_sample_corpus(), vocab_size=50)
        assert tok.vocab_size > 0
        assert tok.vocab_size <= 50

    def test_encode_decode_roundtrip(self):
        tok = BPETokenizer()
        tok.train(_sample_corpus(), vocab_size=60)
        text = "the cat sat"
        ids = tok.encode(text)
        assert isinstance(ids, list)
        assert all(isinstance(i, int) for i in ids)
        decoded = tok.decode(ids)
        assert decoded == text

    def test_save_and_load(self, tmp_path: Path):
        tok = BPETokenizer()
        tok.train(_sample_corpus(), vocab_size=50)

        path = tmp_path / "tok.json"
        tok.save(path)
        assert path.exists()

        tok2 = BPETokenizer()
        tok2.load(path)
        assert tok2.vocab_size == tok.vocab_size

        text = "the dog"
        assert tok2.encode(text) == tok.encode(text)

    def test_unknown_tokens(self):
        tok = BPETokenizer()
        tok.train(["aaa bbb ccc"], vocab_size=20)
        ids = tok.encode("zzz")
        # Should not crash; unknown chars get mapped to <unk>.
        assert len(ids) > 0
