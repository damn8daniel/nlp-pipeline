"""Multi-class sentiment analysis with self-attention visualization."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Additive (Bahdanau-style) self-attention over a sequence."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.energy = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        hidden_states : (batch, seq_len, hidden_dim)
        mask          : (batch, seq_len)  — 1 for real, 0 for pad

        Returns
        -------
        context   : (batch, hidden_dim)
        weights   : (batch, seq_len)
        """
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        scores = self.energy(torch.tanh(q + k)).squeeze(-1)  # (batch, seq)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)  # (batch, seq)
        context = (weights.unsqueeze(-1) * hidden_states).sum(dim=1)
        return context, weights


class SentimentAnalyzer(nn.Module):
    """BiLSTM + Self-Attention for multi-class sentiment classification.

    Classes typically: negative, neutral, positive  (configurable).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_classes: int = 3,
        padding_idx: int = 0,
        num_layers: int = 2,
        dropout: float = 0.3,
        pretrained_embeddings: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = SelfAttention(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        embeds = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embeds)
        context, attn_weights = self.attention(lstm_out, mask)
        logits = self.classifier(self.dropout(context))

        if return_attention:
            return logits, attn_weights
        return logits

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[list[int], torch.Tensor]:
        """Return predicted classes **and** attention weights for visualization."""
        self.eval()
        logits, attn = self.forward(x, mask, return_attention=True)
        preds = logits.argmax(dim=-1).cpu().tolist()
        return preds, attn.cpu()
