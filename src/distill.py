"""Distill the trees model into one small tree to follow on paper.

Two versions are compared:
- "distilled": a small tree trained to copy the trees model's
  predicted probabilities (the "teacher"). This is model
  distillation, also called a surrogate model.
- "direct": a small tree trained on the true labels, for comparison.

The result is a checklist of yes/no questions. It is designed by ML
but can be used with no model or computer, so it sits between the
hand-written rule and full ML.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from src import metrics, models

SEED = 561
MIN_LEAF_SHARE = 0.01  # every checklist group holds at least 1% of people

# Readable yes/no columns for the codes that matter most. Ordered codes (education,
# English ability) and amounts stay as numbers, so splits read as "at most / more than".
_FLAGS = {
    "not_citizen": lambda d: d["CIT"] == 5,
    "unemployed": lambda d: d["ESR"] == 3,
    "not_in_labor_force": lambda d: d["ESR"] == 6,
    "self_employed": lambda d: d["COW"].isin([6, 7]),
    "government_worker": lambda d: d["COW"].isin([3, 4, 5]),
    "private_employee": lambda d: d["COW"].isin([1, 2]),
    "has_disability": lambda d: d["DIS"] == 1,
    "veteran": lambda d: d["MIL"] == 2,
    "married": lambda d: d["MAR"] == 1,
    "moved_from_abroad": lambda d: d["MIG"] == 2,
    "works_construction": lambda d: d["INDUSTRY"] == "23",
    "works_agriculture": lambda d: d["INDUSTRY"] == "11",
    "works_food_service": lambda d: d["INDUSTRY"] == "72",
    "works_retail": lambda d: d["INDUSTRY"].isin(["44", "45", "4M"]),
}
_NAMES = {"AGEP": "age", "POVPIP": "income_pct_of_poverty", "PINCP": "personal_income",
          "WKHP": "hours_per_week", "WKWN": "weeks_worked", "SCHL": "education_level",
          "ENG": "english_difficulty"}


def readable_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Build inputs a person can check: amounts, codes and flags.

    Blanks are filled with -1 (lower than any real value except
    negative incomes), so "does not apply" falls on the "at most" side
    of a split.

    Args:
        df (pandas.DataFrame): People with the ACS input columns.

    Returns:
        pandas.DataFrame: Renamed amount and ordered-code columns as
            floats, plus 0/1 flag columns, on ``df``'s index.
    """
    out = df[list(_NAMES)].rename(columns=_NAMES).astype(float).fillna(-1)
    for name, rule in _FLAGS.items():
        out[name] = rule(df).astype(int)
    return out


def _tree(kind: str, depth: int):
    """Create an unfitted small tree.

    Args:
        kind (str): "distilled" for a regression tree that copies
            probabilities; anything else gives a classifier on labels.
        depth (int): Maximum tree depth.

    Returns:
        DecisionTreeRegressor | DecisionTreeClassifier: Tree whose
            leaves each hold at least ``MIN_LEAF_SHARE`` of the rows.
    """
    cls = DecisionTreeRegressor if kind == "distilled" else DecisionTreeClassifier
    return cls(max_depth=depth, min_weight_fraction_leaf=MIN_LEAF_SHARE, random_state=SEED)


def _fit_tree(kind: str, depth: int, X, y, teacher):
    """Fit the small tree on teacher scores or on true labels.

    Args:
        kind (str): "distilled" fits ``teacher``; anything else fits
            ``y``.
        depth (int): Maximum tree depth.
        X (pandas.DataFrame): Inputs from ``readable_inputs``.
        y (numpy.ndarray): True labels, 1 = uninsured, 0 = insured.
        teacher (numpy.ndarray): Trees model's probabilities for the
            same rows.

    Returns:
        DecisionTreeRegressor | DecisionTreeClassifier: Fitted tree.
    """
    return _tree(kind, depth).fit(X, teacher if kind == "distilled" else y)


def tree_scores(tree, X) -> np.ndarray:
    """Score people with a small tree: the value of their leaf.

    Args:
        tree (DecisionTreeRegressor | DecisionTreeClassifier): Fitted
            small tree.
        X (pandas.DataFrame): Inputs from ``readable_inputs``.

    Returns:
        numpy.ndarray: Per row, the leaf's mean teacher probability
            (regressor) or its share uninsured (classifier).
    """
    return tree.predict(X) if isinstance(tree, DecisionTreeRegressor) else tree.predict_proba(X)[:, 1]


def teacher_scores(fit_rows: pd.DataFrame, params: dict, feature_set: str) -> np.ndarray:
    """Fit the trees model (the teacher) and score the same rows.

    Args:
        fit_rows (pandas.DataFrame): People to fit on and score.
        params (dict): Settings for the trees model.
        feature_set (str): Input set, a key in
            ``models.FEATURE_SETS``.

    Returns:
        numpy.ndarray: In-sample probability of being uninsured, one
            per row.
    """
    model = models.fit("gradient_boosting", params, fit_rows, feature_set)
    return models.predict_scores(model, fit_rows, feature_set)


def compare_sizes(train: pd.DataFrame, params: dict, feature_set: str, depths,
                  budget: float) -> list:
    """Compare tree depths and kinds with household-grouped CV.

    In each fold the teacher is refit on the fold's training part only,
    so the held-out households never influence the small tree.

    Args:
        train (pandas.DataFrame): Training people.
        params (dict): Settings for the trees model (teacher).
        feature_set (str): Teacher's input set, a key in
            ``models.FEATURE_SETS``.
        depths (Iterable[int]): Tree depths to try.
        budget (float): Share of the weighted population contacted.

    Returns:
        list[dict]: One row per kind and depth with ``kind``,
            ``depth``, ``groups`` (2 ** depth), and the 3-fold mean
            ``recall``, ``recall_sd``, mean ``precision`` and mean
            ``pr_auc``.
    """
    X, y = readable_inputs(train), train["uninsured"].to_numpy()
    w = train["PWGTP"].to_numpy(dtype=float)
    folds = list(GroupKFold(n_splits=3).split(X, y, train["SERIALNO"]))
    teachers = [teacher_scores(train.iloc[f], params, feature_set) for f, _ in folds]
    rows = []
    for kind in ("distilled", "direct"):
        for depth in depths:
            recalls, precisions, pr_aucs = [], [], []
            for (fit_idx, val_idx), teacher in zip(folds, teachers):
                tree = _fit_tree(kind, depth, X.iloc[fit_idx], y[fit_idx], teacher)
                s = tree_scores(tree, X.iloc[val_idx])
                at = metrics.at_budget(y[val_idx], s, w[val_idx], budget)
                recalls.append(at["recall"])
                precisions.append(at["precision"])
                pr_aucs.append(metrics.ranking_metrics(y[val_idx], s, w[val_idx])["pr_auc"])
            rows.append({"kind": kind, "depth": depth, "groups": 2 ** depth,
                         "recall": float(np.mean(recalls)), "recall_sd": float(np.std(recalls)),
                         "precision": float(np.mean(precisions)), "pr_auc": float(np.mean(pr_aucs))})
    return rows


def fit_final(train: pd.DataFrame, teacher: np.ndarray, kind: str, depth: int):
    """Fit the chosen small tree on all training data.

    Args:
        train (pandas.DataFrame): Training people.
        teacher (numpy.ndarray): Trees model's probabilities for the
            ``train`` rows.
        kind (str): "distilled" or "direct".
        depth (int): Maximum tree depth.

    Returns:
        tuple[DecisionTreeRegressor | DecisionTreeClassifier, str]: The
            fitted tree and its rules as checklist text.
    """
    X = readable_inputs(train)
    tree = _fit_tree(kind, depth, X, train["uninsured"].to_numpy(), teacher)
    return tree, export_text(tree, feature_names=list(X.columns), decimals=2)

