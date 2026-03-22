"""Tests for the preprocessing pipeline."""

from nlp_pipeline.preprocessing.pipeline import PreprocessingPipeline


class TestPreprocessingPipeline:
    def test_default_pipeline(self):
        pipe = PreprocessingPipeline()
        result = pipe("  Hello <b>World</b>!  Visit https://example.com  ")
        assert "<b>" not in result
        assert "https" not in result
        assert result == "hello world visit"

    def test_custom_steps(self):
        pipe = PreprocessingPipeline(["lowercase", "normalize_whitespace"])
        assert pipe("  HELLO   WORLD  ") == "hello world"

    def test_custom_callable(self):
        pipe = PreprocessingPipeline([])
        pipe.add_step(lambda text: text.replace("foo", "bar"))
        assert pipe("foo baz") == "bar baz"

    def test_batch_processing(self):
        pipe = PreprocessingPipeline(["lowercase"])
        results = pipe.process_batch(["HELLO", "WORLD"])
        assert results == ["hello", "world"]

    def test_remove_stopwords(self):
        pipe = PreprocessingPipeline(["remove_stopwords"])
        result = pipe("the cat is on the mat")
        assert "the" not in result.split()
        assert "cat" in result.split()

    def test_unknown_step_raises(self):
        try:
            PreprocessingPipeline(["nonexistent_step"])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass
