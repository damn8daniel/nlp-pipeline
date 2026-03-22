"""Extractive (TextRank) and abstractive (Seq2Seq with attention) summarization."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Extractive: TextRank
# ---------------------------------------------------------------------------


def _sentence_tokenize(text: str) -> list[str]:
    """Naive sentence splitter (avoids NLTK dependency at import time)."""
    import re
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _word_tokenize(sentence: str) -> list[str]:
    import re
    return re.findall(r"\w+", sentence.lower())


def _cosine_similarity(a: Counter, b: Counter) -> float:
    common = set(a) & set(b)
    num = sum(a[w] * b[w] for w in common)
    den_a = math.sqrt(sum(v ** 2 for v in a.values()))
    den_b = math.sqrt(sum(v ** 2 for v in b.values()))
    if den_a == 0 or den_b == 0:
        return 0.0
    return num / (den_a * den_b)


class TextRankSummarizer:
    """Extractive summarization using the TextRank algorithm.

    Steps:
    1. Split text into sentences.
    2. Build a similarity graph (cosine similarity of bag-of-words).
    3. Run PageRank to score sentences.
    4. Return the top-k highest scoring sentences in document order.
    """

    def __init__(self, ratio: float = 0.3, min_sentences: int = 1) -> None:
        self.ratio = ratio
        self.min_sentences = min_sentences

    def summarize(self, text: str) -> str:
        sentences = _sentence_tokenize(text)
        if len(sentences) <= self.min_sentences:
            return text

        bow = [Counter(_word_tokenize(s)) for s in sentences]
        n = len(sentences)

        graph = nx.Graph()
        graph.add_nodes_from(range(n))
        for i in range(n):
            for j in range(i + 1, n):
                sim = _cosine_similarity(bow[i], bow[j])
                if sim > 0:
                    graph.add_edge(i, j, weight=sim)

        scores = nx.pagerank(graph, weight="weight")
        k = max(self.min_sentences, int(n * self.ratio))
        top_indices = sorted(sorted(scores, key=scores.get, reverse=True)[:k])
        return " ".join(sentences[i] for i in top_indices)


# ---------------------------------------------------------------------------
# Abstractive: Seq2Seq with Bahdanau Attention
# ---------------------------------------------------------------------------


class BahdanauAttention(nn.Module):
    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.W_enc = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_dec = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # decoder_hidden: (batch, dec_dim)
        # encoder_outputs: (batch, src_len, enc_dim)
        scores = self.v(torch.tanh(
            self.W_enc(encoder_outputs) + self.W_dec(decoder_hidden).unsqueeze(1)
        )).squeeze(-1)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        context = (weights.unsqueeze(-1) * encoder_outputs).sum(dim=1)
        return context, weights


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.rnn = nn.GRU(emb_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0, bidirectional=True)
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeds = self.embedding(x)
        outputs, hidden = self.rnn(embeds)
        # Merge bidirectional hidden states.
        hidden = hidden.view(self.rnn.num_layers, 2, -1, self.rnn.hidden_size)
        hidden = torch.cat([hidden[:, 0], hidden[:, 1]], dim=-1)
        hidden = torch.tanh(self.projection(hidden))
        return outputs, hidden


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden_dim: int, enc_dim: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.attention = BahdanauAttention(enc_dim, hidden_dim)
        self.rnn = nn.GRU(emb_dim + enc_dim, hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.out = nn.Linear(hidden_dim + enc_dim + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # input_token: (batch,)
        emb = self.dropout(self.embedding(input_token.unsqueeze(1)))  # (batch, 1, emb)
        context, attn_w = self.attention(hidden[-1], encoder_outputs, mask)
        rnn_input = torch.cat([emb, context.unsqueeze(1)], dim=-1)
        output, hidden = self.rnn(rnn_input, hidden)
        pred = self.out(torch.cat([output.squeeze(1), context, emb.squeeze(1)], dim=-1))
        return pred, hidden


class Seq2SeqSummarizer(nn.Module):
    """Encoder-Decoder with attention for abstractive summarization."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        emb_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        sos_token_id: int = 1,
        eos_token_id: int = 2,
        max_decode_len: int = 100,
    ) -> None:
        super().__init__()
        enc_dim = hidden_dim * 2  # bidirectional
        self.encoder = Encoder(src_vocab_size, emb_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(tgt_vocab_size, emb_dim, hidden_dim, enc_dim, num_layers, dropout)
        self.sos_token_id = sos_token_id
        self.eos_token_id = eos_token_id
        self.max_decode_len = max_decode_len

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        batch, tgt_len = tgt.shape
        vocab_size = self.decoder.out.out_features
        outputs = torch.zeros(batch, tgt_len, vocab_size, device=src.device)

        enc_out, hidden = self.encoder(src)
        input_tok = tgt[:, 0]

        for t in range(1, tgt_len):
            pred, hidden = self.decoder(input_tok, hidden, enc_out, src_mask)
            outputs[:, t] = pred
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            input_tok = tgt[:, t] if use_teacher else pred.argmax(dim=-1)

        return outputs

    @torch.no_grad()
    def generate(
        self, src: torch.Tensor, src_mask: torch.Tensor | None = None
    ) -> list[list[int]]:
        self.eval()
        batch = src.size(0)
        enc_out, hidden = self.encoder(src)
        input_tok = torch.full((batch,), self.sos_token_id, device=src.device, dtype=torch.long)

        sequences: list[list[int]] = [[] for _ in range(batch)]
        for _ in range(self.max_decode_len):
            pred, hidden = self.decoder(input_tok, hidden, enc_out, src_mask)
            next_tok = pred.argmax(dim=-1)
            for b in range(batch):
                tok = next_tok[b].item()
                if tok != self.eos_token_id:
                    sequences[b].append(tok)
            input_tok = next_tok
            if all(next_tok[b].item() == self.eos_token_id for b in range(batch)):
                break

        return sequences
