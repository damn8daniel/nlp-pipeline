"""Named Entity Recognition with BiLSTM-CRF.

Architecture
------------
Embedding -> BiLSTM -> Linear -> CRF

The CRF layer is implemented from scratch using the forward algorithm
for computing the partition function and Viterbi for decoding.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CRF(nn.Module):
    """Linear-chain CRF layer.

    Parameters
    ----------
    num_tags : int
        Number of output tags (including BIO variants).
    """

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        self.num_tags = num_tags

        # Transition scores: transitions[i][j] = score of j -> i.
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))

        # Start / end sentinel scores.
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    # ---- log-likelihood (training) ----

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the **negative** log-likelihood (lower is better).

        Parameters
        ----------
        emissions : (batch, seq_len, num_tags)
        tags       : (batch, seq_len)  ground-truth tag indices
        mask       : (batch, seq_len)  1 for real tokens, 0 for padding
        """
        log_numerator = self._score_sentence(emissions, tags, mask)
        log_denominator = self._forward_algorithm(emissions, mask)
        return (log_denominator - log_numerator).mean()

    def _score_sentence(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, seq_len, _ = emissions.shape
        score = self.start_transitions[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, 0:1]).squeeze(1)

        for t in range(1, seq_len):
            m = mask[:, t]
            emit = emissions[:, t].gather(1, tags[:, t:t+1]).squeeze(1)
            trans = self.transitions[tags[:, t], tags[:, t - 1]]
            score = score + (trans + emit) * m

        # End transition.
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        score = score + self.end_transitions[last_tags]
        return score

    def _forward_algorithm(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, seq_len, num_tags = emissions.shape
        alpha = self.start_transitions + emissions[:, 0]  # (batch, tags)

        for t in range(1, seq_len):
            emit = emissions[:, t].unsqueeze(2)  # (batch, tags, 1)
            trans = self.transitions.unsqueeze(0)  # (1, tags, tags)
            next_alpha = torch.logsumexp(alpha.unsqueeze(1) + emit + trans, dim=2)
            m = mask[:, t].unsqueeze(1)
            alpha = next_alpha * m + alpha * (1 - m)

        alpha = alpha + self.end_transitions
        return torch.logsumexp(alpha, dim=1)

    # ---- decoding (inference) ----

    def viterbi_decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> list[list[int]]:
        """Return best tag sequences via Viterbi."""
        batch, seq_len, num_tags = emissions.shape
        alpha = self.start_transitions + emissions[:, 0]
        backpointers: list[torch.Tensor] = []

        for t in range(1, seq_len):
            emit = emissions[:, t].unsqueeze(2)
            trans = self.transitions.unsqueeze(0)
            scores = alpha.unsqueeze(1) + emit + trans
            best_scores, best_ids = scores.max(dim=2)
            m = mask[:, t].unsqueeze(1)
            alpha = best_scores * m + alpha * (1 - m)
            backpointers.append(best_ids)

        alpha = alpha + self.end_transitions
        best_last = alpha.argmax(dim=1)

        # Traceback.
        result: list[list[int]] = []
        lengths = mask.long().sum(dim=1).tolist()
        for b in range(batch):
            path = [int(best_last[b])]
            for t in reversed(range(lengths[b] - 1)):
                path.append(int(backpointers[t][b, path[-1]]))
            path.reverse()
            result.append(path)

        return result


class BiLSTMCRF(nn.Module):
    """BiLSTM-CRF for sequence labelling.

    Parameters
    ----------
    vocab_size     : int
    embedding_dim  : int
    hidden_dim     : int
    num_tags       : int  — number of BIO tags
    padding_idx    : int
    num_layers     : int
    dropout        : float
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_tags: int = 9,
        padding_idx: int = 0,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_dim, num_tags)
        self.crf = CRF(num_tags)

    def _get_emissions(self, x: torch.Tensor) -> torch.Tensor:
        embeds = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embeds)
        return self.projection(self.dropout(lstm_out))

    def forward(
        self,
        x: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the CRF negative log-likelihood loss."""
        emissions = self._get_emissions(x)
        return self.crf(emissions, tags, mask)

    @torch.no_grad()
    def predict(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> list[list[int]]:
        """Viterbi-decode the best tag sequence."""
        self.eval()
        emissions = self._get_emissions(x)
        return self.crf.viterbi_decode(emissions, mask)
