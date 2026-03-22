"""Tests for BiLSTM-CRF NER model."""

import torch

from nlp_pipeline.models.ner import BiLSTMCRF, CRF


class TestCRF:
    def test_forward_returns_scalar(self):
        crf = CRF(num_tags=5)
        emissions = torch.randn(2, 10, 5)
        tags = torch.randint(0, 5, (2, 10))
        mask = torch.ones(2, 10)
        loss = crf(emissions, tags, mask)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_viterbi_decode_shapes(self):
        crf = CRF(num_tags=5)
        emissions = torch.randn(3, 8, 5)
        mask = torch.ones(3, 8)
        paths = crf.viterbi_decode(emissions, mask)
        assert len(paths) == 3
        assert all(len(p) == 8 for p in paths)


class TestBiLSTMCRF:
    def test_forward_and_predict(self):
        model = BiLSTMCRF(vocab_size=100, num_tags=7)
        x = torch.randint(1, 100, (4, 12))
        tags = torch.randint(0, 7, (4, 12))
        mask = torch.ones(4, 12)

        loss = model(x, tags, mask)
        assert loss.shape == ()

        preds = model.predict(x, mask)
        assert len(preds) == 4
        assert all(len(p) == 12 for p in preds)
        assert all(0 <= tag < 7 for p in preds for tag in p)
