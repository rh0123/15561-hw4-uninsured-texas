"""Confidence ranges by resampling test-set households (a bootstrap).

Each round draws households with replacement, so family members stay
together, recomputes the measure, and the middle 95% of rounds gives
the range.
"""

import numpy as np
import pandas as pd

from src.failures import selected_at_budget

N_ROUNDS = 500
SEED = 561


def _household_index(households: pd.Series) -> list:
    """Group row positions by household.

    Args:
        households (pandas.Series): Household ID (SERIALNO) per row.

    Returns:
        list[numpy.ndarray]: Row positions for each household.
    """
    positions = pd.Series(np.arange(len(households)))
    return list(positions.groupby(households.to_numpy()).indices.values())


def _precision_recall(y, w, sel):
    """Compute weighted precision and recall for a selected set.

    Args:
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        w (numpy.ndarray): Census person weights (PWGTP).
        sel (numpy.ndarray): Boolean mask of people contacted.

    Returns:
        tuple[float, float]: Weighted precision and recall.
    """
    hit = w[sel & (y == 1)].sum()
    return hit / w[sel].sum(), hit / w[y == 1].sum()


def bootstrap(test: pd.DataFrame, scores: dict, budget: float, groups: dict) -> dict:
    """Compute 95% household-bootstrap ranges for the main measures.

    Covers precision and recall of each approach, recall gaps between
    the pairs in ``_GAPS``, and the trees model's recall in each group.

    Args:
        test (pandas.DataFrame): Test people with ``uninsured``, PWGTP
            and SERIALNO.
        scores (dict[str, numpy.ndarray]): Risk scores per approach,
            aligned with ``test`` rows.
        budget (float): Share of the weighted population contacted.
        groups (dict[str, numpy.ndarray]): Label mapped to a boolean
            mask over test rows (e.g. "Children 0-18").

    Returns:
        dict[str, dict[str, float]]: For keys such as
            "gradient_boosting|recall", "gap|a-b|recall" and
            "group|<label>|recall", the 2.5th and 97.5th percentiles
            as ``low`` and ``high``.
    """
    y = test["uninsured"].to_numpy()
    w = test["PWGTP"].to_numpy(dtype=float)
    hh = _household_index(test["SERIALNO"])
    rng = np.random.default_rng(SEED)
    draws = {f"{k}|{m}": [] for k in scores for m in ("precision", "recall")}
    draws.update({f"gap|{a}-{b}|recall": [] for a, b in _GAPS if a in scores and b in scores})
    draws.update({f"group|{g}|recall": [] for g in groups})

    for _ in range(N_ROUNDS):
        idx = np.concatenate([hh[i] for i in rng.integers(0, len(hh), len(hh))])
        yb, wb = y[idx], w[idx]
        recall = {}
        for name, s in scores.items():
            sel = selected_at_budget(s[idx], wb, budget)
            p, r = _precision_recall(yb, wb, sel)
            draws[f"{name}|precision"].append(p)
            draws[f"{name}|recall"].append(r)
            recall[name] = r
            if name == "gradient_boosting":
                for g, mask in groups.items():
                    m = mask[idx] & (yb == 1)
                    draws[f"group|{g}|recall"].append(wb[m & sel].sum() / wb[m].sum())
        for a, b in _GAPS:
            if a in scores and b in scores:
                draws[f"gap|{a}-{b}|recall"].append(recall[a] - recall[b])

    return {k: {"low": float(np.percentile(v, 2.5)), "high": float(np.percentile(v, 97.5))}
            for k, v in draws.items()}


_GAPS = [
    ("gradient_boosting", "points_rule"),
    ("logistic_regression", "points_rule"),
    ("gradient_boosting", "logistic_regression"),
    ("points_rule", "lowest_income"),
]
