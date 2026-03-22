"""Tests for summarization modules."""

from nlp_pipeline.models.summarizer import TextRankSummarizer


class TestTextRankSummarizer:
    def test_short_text_unchanged(self):
        s = TextRankSummarizer(ratio=0.3, min_sentences=1)
        text = "Hello world."
        assert s.summarize(text) == text

    def test_summarize_reduces_length(self):
        text = (
            "Natural language processing is a field of AI. "
            "It deals with the interaction between computers and humans. "
            "NLP enables machines to understand text. "
            "Applications include translation and summarization. "
            "Deep learning has greatly advanced this field. "
            "Transformers are a key architecture in modern NLP. "
            "BERT and GPT are popular transformer models. "
            "They have achieved state of the art results. "
            "Fine tuning allows adaptation to specific tasks. "
            "The field continues to evolve rapidly."
        )
        summary = s = TextRankSummarizer(ratio=0.3).summarize(text)
        assert len(summary) < len(text)
        assert len(summary) > 0
