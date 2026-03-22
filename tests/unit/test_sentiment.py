"""Tests for the sentiment analysis model."""

import torch

from nlp_pipeline.models.sentiment import SentimentAnalyzer


class TestSentimentAnalyzer:
    def test_forward_shape(self):
        model = SentimentAnalyzer(vocab_size=200, num_classes=3)
        x = torch.randint(1, 200, (4, 20))
        mask = torch.ones(4, 20)

        logits = model(x, mask)
        assert logits.shape == (4, 3)

    def test_attention_weights(self):
        model = SentimentAnalyzer(vocab_size=200, num_classes=3)
        x = torch.randint(1, 200, (2, 15))
        mask = torch.ones(2, 15)

        logits, attn = model(x, mask, return_attention=True)
        assert attn.shape == (2, 15)
        # Attention should sum to ~1 along seq dim.
        sums = attn.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(2), atol=1e-5)

    def test_predict(self):
        model = SentimentAnalyzer(vocab_size=200, num_classes=5)
        x = torch.randint(1, 200, (3, 10))
        preds, attn = model.predict(x)
        assert len(preds) == 3
        assert all(0 <= p < 5 for p in preds)
