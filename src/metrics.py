"""Evaluation metrics, weighted by person weights to reflect Texas.

"Budget" is the share of the (weighted) population an outreach team
can contact. People are contacted in order of score; ties are broken
randomly with a fixed seed.
"""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

TIE_SEED = 0


def contact_order(scores: np.ndarray) -> np.ndarray:
    """Order people by score, highest first, breaking ties randomly.

    Args:
        scores (numpy.ndarray): Risk score per person; higher is
            contacted first.

    Returns:
        numpy.ndarray: Row indices in contact order. Ties are broken by
            a random draw seeded with ``TIE_SEED``.
    """
    tiebreak = np.random.default_rng(TIE_SEED).random(len(scores))
    return np.lexsort((tiebreak, -scores))


def at_budget(y: np.ndarray, scores: np.ndarray, w: np.ndarray, budget: float) -> dict:
    """Compute metrics when contacting the top ``budget`` share.

    People are added in contact order while their cumulative weight
    stays at or below ``budget`` times the total weight.

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        scores (numpy.ndarray): Risk score per person; higher is
            contacted first.
        w (numpy.ndarray): Census person weights (PWGTP).
        budget (float): Share of the weighted population contacted,
            from 0 to 1.

    Returns:
        dict: Measures from ``_confusion`` for the contacted set.
    """
    order = contact_order(scores)
    cum_w = np.cumsum(w[order])
    selected = np.zeros(len(y), dtype=bool)
    selected[order[cum_w <= budget * w.sum()]] = True
    return _confusion(y, selected, w)


def at_threshold(y: np.ndarray, prob: np.ndarray, w: np.ndarray, cutoff: float = 0.5) -> dict:
    """Compute metrics when flagging everyone at or above ``cutoff``.

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        prob (numpy.ndarray): Predicted probability of being uninsured.
        w (numpy.ndarray): Census person weights (PWGTP).
        cutoff (float): Lowest probability that is flagged.

    Returns:
        dict: Measures from ``_confusion`` for the flagged set.
    """
    return _confusion(y, prob >= cutoff, w)


def _safe(num: float, den: float) -> float:
    """Divide, returning NaN instead of failing on a zero denominator.

    Args:
        num (float): Numerator.
        den (float): Denominator.

    Returns:
        float: ``num / den``, or NaN if ``den`` is not positive.
    """
    return num / den if den > 0 else float("nan")


def _confusion(y: np.ndarray, selected: np.ndarray, w: np.ndarray) -> dict:
    """Compute the weighted confusion matrix and the measures from it.

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        selected (numpy.ndarray): Boolean mask of people flagged.
        w (numpy.ndarray): Census person weights (PWGTP).

    Returns:
        dict: ``tp``, ``fp``, ``fn``, ``tn`` and ``flagged_share`` as
            shares of total weight; ``precision``, ``recall``,
            ``specificity``, ``f1``, ``accuracy``,
            ``balanced_accuracy``, ``mcc``, and ``lift`` (precision
            divided by the uninsured rate). ``f1`` is 0 when no
            uninsured person is flagged and ``mcc`` is 0 when its
            denominator is 0; other undefined ratios are NaN.
    """
    total = w.sum()
    tp = w[selected & (y == 1)].sum() / total   # flagged, truly uninsured
    fp = w[selected & (y == 0)].sum() / total   # flagged, actually insured
    fn = w[~selected & (y == 1)].sum() / total  # missed uninsured
    tn = w[~selected & (y == 0)].sum() / total  # correctly left alone
    precision, recall = _safe(tp, tp + fp), _safe(tp, tp + fn)
    specificity = _safe(tn, tn + fp)
    mcc_den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "flagged_share": tp + fp,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": _safe(2 * precision * recall, precision + recall) if tp > 0 else 0.0,
        "accuracy": tp + tn,
        "balanced_accuracy": (recall + specificity) / 2,
        "mcc": _safe(tp * tn - fp * fn, mcc_den) if mcc_den > 0 else 0.0,
        "lift": _safe(precision, tp + fn),
    }


def brier_score(y: np.ndarray, prob: np.ndarray, w: np.ndarray) -> float:
    """Compute the weighted Brier score (lower is better).

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        prob (numpy.ndarray): Predicted probability of being uninsured.
        w (numpy.ndarray): Census person weights (PWGTP).

    Returns:
        float: Weighted mean squared error of ``prob`` against ``y``.
    """
    return float(np.average((prob - y) ** 2, weights=w))


def treat_no_one_metrics(y: np.ndarray, w: np.ndarray) -> dict:
    """Compute metrics for contacting nobody (everyone "insured").

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        w (numpy.ndarray): Census person weights (PWGTP).

    Returns:
        dict: Measures from ``_confusion`` with nobody flagged.
    """
    return _confusion(y, np.zeros(len(y), dtype=bool), w)


def ranking_metrics(y: np.ndarray, scores: np.ndarray, w: np.ndarray) -> dict:
    """Compute weighted overall ranking quality.

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        scores (numpy.ndarray): Risk score per person; higher is
            riskier.
        w (numpy.ndarray): Census person weights (PWGTP).

    Returns:
        dict: ``pr_auc`` (average precision) and ``roc_auc``.
    """
    return {
        "pr_auc": average_precision_score(y, scores, sample_weight=w),
        "roc_auc": roc_auc_score(y, scores, sample_weight=w),
    }
