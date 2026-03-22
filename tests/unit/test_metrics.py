"""Tests for evaluation metrics."""

from nlp_pipeline.evaluation.metrics import (
    accuracy,
    bleu_score,
    classification_report,
    precision_recall_f1,
    rouge_scores,
)


class TestAccuracy:
    def test_perfect(self):
        assert accuracy([1, 2, 3], [1, 2, 3]) == 1.0

    def test_zero(self):
        assert accuracy([1, 2, 3], [4, 5, 6]) == 0.0

    def test_partial(self):
        assert accuracy([1, 2, 3, 4], [1, 2, 0, 0]) == 0.5


class TestPrecisionRecallF1:
    def test_macro(self):
        result = precision_recall_f1([0, 0, 1, 1], [0, 1, 1, 1], average="macro")
        assert 0 <= result["f1"] <= 1
        assert "precision" in result
        assert "recall" in result

    def test_micro(self):
        result = precision_recall_f1([0, 0, 1, 1], [0, 1, 1, 1], average="micro")
        assert 0 <= result["f1"] <= 1


class TestBLEU:
    def test_perfect(self):
        ref = "the cat sat on the mat".split()
        score = bleu_score(ref, ref)
        assert score > 0.99

    def test_no_overlap(self):
        ref = "the cat sat on the mat".split()
        hyp = "dog run yard fast now".split()
        assert bleu_score(ref, hyp) == 0.0

    def test_empty_hypothesis(self):
        assert bleu_score("hello world".split(), []) == 0.0


class TestROUGE:
    def test_basic(self):
        ref = "the cat sat on the mat"
        hyp = "the cat on the mat"
        scores = rouge_scores(ref, hyp)
        assert "rouge1" in scores
        assert "rougeL" in scores
        assert 0 < scores["rouge1"]["fmeasure"] <= 1


class TestClassificationReport:
    def test_report_format(self):
        report = classification_report(
            [0, 0, 1, 1, 2, 2],
            [0, 1, 1, 1, 2, 0],
            label_names={0: "neg", 1: "neu", 2: "pos"},
        )
        assert "neg" in report
        assert "macro avg" in report
