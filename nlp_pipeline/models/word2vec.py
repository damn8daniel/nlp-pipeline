"""Word2Vec (Skip-gram with negative sampling) from scratch + pretrained loading."""

from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Word2VecModel(nn.Module):
    """Skip-gram model with negative sampling."""

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        super().__init__()
        self.center = nn.Embedding(vocab_size, embedding_dim)
        self.context = nn.Embedding(vocab_size, embedding_dim)
        # Initialize with small values.
        nn.init.xavier_uniform_(self.center.weight)
        nn.init.zeros_(self.context.weight)

    def forward(
        self,
        center_ids: torch.Tensor,
        context_ids: torch.Tensor,
        negative_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Compute negative sampling loss.

        Parameters
        ----------
        center_ids   : (batch,)
        context_ids  : (batch,)
        negative_ids : (batch, num_negatives)
        """
        center_emb = self.center(center_ids)          # (batch, dim)
        context_emb = self.context(context_ids)        # (batch, dim)
        neg_emb = self.context(negative_ids)           # (batch, neg, dim)

        pos_score = (center_emb * context_emb).sum(dim=-1)
        pos_loss = F.logsigmoid(pos_score)

        neg_score = torch.bmm(neg_emb, center_emb.unsqueeze(-1)).squeeze(-1)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=-1)

        return -(pos_loss + neg_loss).mean()


class Word2Vec:
    """Full Word2Vec pipeline: vocabulary, training, and similarity queries."""

    def __init__(
        self,
        embedding_dim: int = 100,
        window_size: int = 5,
        min_count: int = 5,
        num_negatives: int = 5,
        subsample_threshold: float = 1e-5,
    ) -> None:
        self.embedding_dim = embedding_dim
        self.window_size = window_size
        self.min_count = min_count
        self.num_negatives = num_negatives
        self.subsample_threshold = subsample_threshold

        self.word2idx: dict[str, int] = {}
        self.idx2word: dict[int, str] = {}
        self._word_freqs: np.ndarray | None = None
        self._noise_dist: np.ndarray | None = None
        self.model: Word2VecModel | None = None

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def build_vocab(self, corpus: list[str]) -> None:
        counter: Counter[str] = Counter()
        for text in corpus:
            counter.update(self._tokenize(text))

        vocab = [(w, c) for w, c in counter.items() if c >= self.min_count]
        vocab.sort(key=lambda x: -x[1])

        self.word2idx = {w: i for i, (w, _) in enumerate(vocab)}
        self.idx2word = {i: w for w, i in self.word2idx.items()}

        freqs = np.array([c for _, c in vocab], dtype=np.float64)
        self._word_freqs = freqs
        # Noise distribution: unigram^0.75.
        powered = freqs ** 0.75
        self._noise_dist = powered / powered.sum()

        self.model = Word2VecModel(len(self.word2idx), self.embedding_dim)

    def _generate_pairs(self, corpus: list[str]) -> Iterator[tuple[int, int]]:
        total = self._word_freqs.sum()
        for text in corpus:
            indices = [self.word2idx[w] for w in self._tokenize(text) if w in self.word2idx]
            # Subsampling of frequent words.
            kept = []
            for idx in indices:
                freq_ratio = self._word_freqs[idx] / total
                prob_keep = (
                    (self.subsample_threshold / freq_ratio) ** 0.5
                    + self.subsample_threshold / freq_ratio
                )
                if random.random() < min(prob_keep, 1.0):
                    kept.append(idx)

            for i, center in enumerate(kept):
                window = random.randint(1, self.window_size)
                for j in range(max(0, i - window), min(len(kept), i + window + 1)):
                    if j != i:
                        yield center, kept[j]

    def train(
        self,
        corpus: list[str],
        epochs: int = 5,
        batch_size: int = 512,
        lr: float = 0.025,
        device: str = "cpu",
    ) -> list[float]:
        """Train and return per-epoch average losses."""
        if self.model is None:
            self.build_vocab(corpus)
        assert self.model is not None

        self.model.to(device)
        optimizer = torch.optim.SparseAdam(self.model.parameters(), lr=lr)
        # Make embeddings sparse-compatible.
        self.model.center.weight.requires_grad = True
        self.model.context.weight.requires_grad = True
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        epoch_losses: list[float] = []
        vocab_size = len(self.word2idx)

        for epoch in range(epochs):
            pairs = list(self._generate_pairs(corpus))
            random.shuffle(pairs)
            total_loss = 0.0
            n_batches = 0

            for start in range(0, len(pairs), batch_size):
                batch = pairs[start : start + batch_size]
                centers = torch.tensor([p[0] for p in batch], device=device)
                contexts = torch.tensor([p[1] for p in batch], device=device)
                negatives = torch.tensor(
                    np.random.choice(vocab_size, size=(len(batch), self.num_negatives), p=self._noise_dist),
                    device=device,
                )

                loss = self.model(centers, contexts, negatives)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            avg = total_loss / max(n_batches, 1)
            epoch_losses.append(avg)

        return epoch_losses

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_vector(self, word: str) -> np.ndarray:
        idx = self.word2idx.get(word)
        if idx is None:
            raise KeyError(f"'{word}' not in vocabulary")
        return self.model.center.weight[idx].detach().cpu().numpy()

    def most_similar(self, word: str, top_k: int = 10) -> list[tuple[str, float]]:
        vec = torch.tensor(self.get_vector(word)).unsqueeze(0)
        all_vecs = self.model.center.weight.detach().cpu()
        sims = F.cosine_similarity(vec, all_vecs, dim=-1)
        # Exclude the word itself.
        idx = self.word2idx[word]
        sims[idx] = -1
        top_ids = sims.argsort(descending=True)[:top_k]
        return [(self.idx2word[i.item()], sims[i].item()) for i in top_ids]

    # ------------------------------------------------------------------
    # Pretrained loading (GloVe / word2vec text format)
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(cls, path: str | Path, limit: int | None = None) -> Word2Vec:
        """Load embeddings from a text-format file (GloVe / word2vec txt).

        Each line: ``word dim1 dim2 ... dimN``
        """
        path = Path(path)
        obj = cls()
        vectors: list[np.ndarray] = []
        word2idx: dict[str, int] = {}

        with open(path) as f:
            for i, line in enumerate(f):
                if limit and i >= limit:
                    break
                parts = line.rstrip().split(" ")
                if len(parts) < 3:
                    continue  # skip header line if present
                word = parts[0]
                vec = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                word2idx[word] = len(word2idx)
                vectors.append(vec)

        obj.word2idx = word2idx
        obj.idx2word = {i: w for w, i in word2idx.items()}
        obj.embedding_dim = vectors[0].shape[0]

        weight = torch.tensor(np.stack(vectors))
        obj.model = Word2VecModel(len(word2idx), obj.embedding_dim)
        obj.model.center.weight.data.copy_(weight)
        obj.model.context.weight.data.copy_(weight)

        return obj
