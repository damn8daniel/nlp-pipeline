"""Evaluation metrics: accuracy, precision/recall/F1, BLEU, ROUGE."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    if len(y_true) == 0:
        return 0.0
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true)


def precision_recall_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    average: str = "macro",
) -> dict[str, float]:
    """Compute precision, recall, and F1 (micro / macro / per-class).

    Returns a dict with keys ``precision``, ``recall``, ``f1``.
    """
    labels = sorted(set(y_true) | set(y_pred))

    per_class: dict[int, dict[str, float]] = {}
    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        per_class[label] = {"precision": p, "recall": r, "f1": f}

    if average == "macro":
        return {
            "precision": sum(v["precision"] for v in per_class.values()) / max(len(labels), 1),
            "recall": sum(v["recall"] for v in per_class.values()) / max(len(labels), 1),
            "f1": sum(v["f1"] for v in per_class.values()) / max(len(labels), 1),
        }
    elif average == "micro":
        tp_total = sum(
            sum(1 for a, b in zip(y_true, y_pred) if a == l and b == l) for l in labels
        )
        fp_total = sum(
            sum(1 for a, b in zip(y_true, y_pred) if a != l and b == l) for l in labels
        )
        fn_total = sum(
            sum(1 for a, b in zip(y_true, y_pred) if a == l and b != l) for l in labels
        )
        p = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
        r = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": p, "recall": r, "f1": f}
    else:
        raise ValueError(f"average must be 'macro' or 'micro', got '{average}'")


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    label_names: dict[int, str] | None = None,
) -> str:
    """Return a human-readable classification report string."""
    labels = sorted(set(y_true) | set(y_pred))
    lines = [f"{'Label':>15s}  {'Prec':>6s}  {'Rec':>6s}  {'F1':>6s}  {'Sup':>5s}"]
    lines.append("-" * 48)

    for label in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == label and b == label)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != label and b == label)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == label and b != label)
        support = sum(1 for a in y_true if a == label)
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        name = label_names.get(label, str(label)) if label_names else str(label)
        lines.append(f"{name:>15s}  {p:6.3f}  {r:6.3f}  {f:6.3f}  {support:5d}")

    macro = precision_recall_f1(y_true, y_pred, average="macro")
    lines.append("-" * 48)
    lines.append(
        f"{'macro avg':>15s}  {macro['precision']:6.3f}  {macro['recall']:6.3f}  {macro['f1']:6.3f}  {len(y_true):5d}"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Generation metrics
# ---------------------------------------------------------------------------


def bleu_score(
    reference: list[str],
    hypothesis: list[str],
    max_n: int = 4,
    weights: list[float] | None = None,
) -> float:
    """Corpus-level BLEU score (simplified single-reference).

    Parameters
    ----------
    reference  : tokenized reference sentence (list of words)
    hypothesis : tokenized hypothesis sentence
    max_n      : maximum n-gram order
    weights    : weights per n-gram (default: uniform)
    """
    if weights is None:
        weights = [1.0 / max_n] * max_n

    if len(hypothesis) == 0:
        return 0.0

    # Brevity penalty.
    bp = math.exp(1 - len(reference) / len(hypothesis)) if len(hypothesis) < len(reference) else 1.0

    log_avg = 0.0
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(_get_ngrams(reference, n))
        hyp_ngrams = Counter(_get_ngrams(hypothesis, n))
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = max(sum(hyp_ngrams.values()), 1)
        precision = clipped / total
        if precision == 0:
            return 0.0
        log_avg += weights[n - 1] * math.log(precision)

    return bp * math.exp(log_avg)


def _get_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def rouge_scores(
    reference: str,
    hypothesis: str,
) -> dict[str, dict[str, float]]:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L.

    Uses the ``rouge_score`` library if available, otherwise falls back to
    a lightweight implementation.
    """
    try:
        from rouge_score import rouge_scorer

        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return {
            k: {"precision": s.precision, "recall": s.recall, "fmeasure": s.fmeasure}
            for k, s in scores.items()
        }
    except ImportError:
        pass

    # Fallback: simple overlap-based ROUGE.
    ref_tokens = reference.lower().split()
    hyp_tokens = hypothesis.lower().split()

    def _overlap(ref_ng: Counter, hyp_ng: Counter) -> dict[str, float]:
        common = sum((ref_ng & hyp_ng).values())
        p = common / max(sum(hyp_ng.values()), 1)
        r = common / max(sum(ref_ng.values()), 1)
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        return {"precision": p, "recall": r, "fmeasure": f}

    rouge1 = _overlap(Counter(ref_tokens), Counter(hyp_tokens))
    rouge2 = _overlap(
        Counter(_get_ngrams(ref_tokens, 2)),
        Counter(_get_ngrams(hyp_tokens, 2)),
    )

    # ROUGE-L via LCS length.
    lcs_len = _lcs_length(ref_tokens, hyp_tokens)
    p = lcs_len / max(len(hyp_tokens), 1)
    r = lcs_len / max(len(ref_tokens), 1)
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    rougeL = {"precision": p, "recall": r, "fmeasure": f}

    return {"rouge1": rouge1, "rouge2": rouge2, "rougeL": rougeL}


def _lcs_length(a: list[str], b: list[str]) -> int:
    m, n = len(a), len(b)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(prev[j], curr[j - 1])
        prev = curr
    return prev[n]
