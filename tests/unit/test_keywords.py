"""Tests for keyword extraction."""

from nlp_pipeline.models.keywords import KeywordExtractor, RAKEExtractor, TFIDFExtractor


SAMPLE_TEXT = (
    "Machine learning is a subset of artificial intelligence. "
    "It enables systems to learn and improve from experience. "
    "Machine learning algorithms build mathematical models."
)


class TestRAKE:
    def test_extract_returns_phrases(self):
        ext = RAKEExtractor()
        results = ext.extract(SAMPLE_TEXT, top_k=5)
        assert len(results) <= 5
        assert all(isinstance(kw, str) and isinstance(score, float) for kw, score in results)


class TestTFIDF:
    def test_fit_and_extract(self):
        corpus = [
            "the cat sat on the mat",
            "the dog played in the yard",
            SAMPLE_TEXT,
        ]
        ext = TFIDFExtractor()
        ext.fit(corpus)
        results = ext.extract(SAMPLE_TEXT, top_k=5)
        assert len(results) <= 5


class TestKeywordExtractor:
    def test_rake_facade(self):
        kw = KeywordExtractor("rake")
        results = kw.extract(SAMPLE_TEXT, top_k=3)
        assert len(results) <= 3

    def test_invalid_method(self):
        try:
            KeywordExtractor("invalid")
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
