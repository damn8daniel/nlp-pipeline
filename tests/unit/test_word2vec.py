"""Tests for Word2Vec."""

from nlp_pipeline.models.word2vec import Word2Vec


def _sample_corpus() -> list[str]:
    return [
        "the king and the queen ruled the kingdom",
        "the prince and the princess lived in the castle",
        "the king was a wise and just ruler",
        "the queen was kind and fair to all",
        "the prince trained to become a great warrior",
    ] * 20  # Repeat for sufficient training signal.


class TestWord2Vec:
    def test_build_vocab(self):
        w2v = Word2Vec(embedding_dim=32, min_count=2, window_size=3)
        w2v.build_vocab(_sample_corpus())
        assert len(w2v.word2idx) > 0
        assert "king" in w2v.word2idx

    def test_train_returns_losses(self):
        w2v = Word2Vec(embedding_dim=32, min_count=2, window_size=3)
        losses = w2v.train(_sample_corpus(), epochs=2, batch_size=64)
        assert len(losses) == 2
        assert all(isinstance(l, float) for l in losses)

    def test_get_vector(self):
        w2v = Word2Vec(embedding_dim=32, min_count=2, window_size=3)
        w2v.train(_sample_corpus(), epochs=2, batch_size=64)
        vec = w2v.get_vector("king")
        assert vec.shape == (32,)

    def test_most_similar(self):
        w2v = Word2Vec(embedding_dim=32, min_count=2, window_size=3)
        w2v.train(_sample_corpus(), epochs=3, batch_size=64)
        similar = w2v.most_similar("king", top_k=3)
        assert len(similar) == 3
        words = [w for w, _ in similar]
        assert "king" not in words  # Itself should be excluded.
