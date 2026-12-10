"""The two ML models and their tuning, on training households only.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src import metrics
from src.data import (CATEGORICAL_FEATURES, HOUSEHOLD_CATEGORICAL, HOUSEHOLD_NUMERIC,
                      NUMERIC_FEATURES)

SEED = 561
N_FOLDS = 3

# Named input sets: (numeric columns, categorical columns).
FEATURE_SETS = {
    "base": (NUMERIC_FEATURES, CATEGORICAL_FEATURES),
    "base_plus_household": (NUMERIC_FEATURES + HOUSEHOLD_NUMERIC,
                            CATEGORICAL_FEATURES + HOUSEHOLD_CATEGORICAL),
    # Same as base, minus race and Hispanic origin (ethics comparison).
    "base_no_race_ethnicity": (NUMERIC_FEATURES,
                               [c for c in CATEGORICAL_FEATURES if c not in ("RAC1P", "HISP")]),
}


def category_codes(values: pd.Series) -> pd.Series:
    """Convert category codes to text: 5, 5.0 and "5" all become "5".

    Args:
        values (pandas.Series): Category codes as numbers or text.

    Returns:
        pandas.Series: String codes with a trailing ".0" removed;
            blanks stay blank.
    """
    return values.astype("string").str.replace(r"\.0$", "", regex=True)


def _prepare(df: pd.DataFrame, num: list, cat: list) -> pd.DataFrame:
    """Select model inputs and turn categories into text.

    Args:
        df (pandas.DataFrame): People with the input columns.
        num (list[str]): Numeric column names.
        cat (list[str]): Categorical column names.

    Returns:
        pandas.DataFrame: Copy of the ``num`` then ``cat`` columns;
            categories as text, with blank ("does not apply") as its
            own "NA" level.
    """
    out = df[num + cat].copy()
    for col in cat:
        out[col] = category_codes(out[col]).fillna("NA").astype(str)
    return out


def logistic_regression(num: list, cat: list, C: float) -> object:
    """Build a logistic regression pipeline.

    Categories are one-hot encoded, with levels seen fewer than 20
    times grouped together; numbers get median imputation, a missing
    flag and scaling.

    Args:
        num (list[str]): Numeric column names.
        cat (list[str]): Categorical column names.
        C (float): Inverse regularization strength.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted preprocessing and model.
    """
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat),
    ])
    return make_pipeline(prep, LogisticRegression(C=C, max_iter=2000))


def gradient_boosting(num: list, cat: list, learning_rate: float, max_leaf_nodes: int) -> object:
    """Build a gradient-boosted trees pipeline (300 trees).

    Blanks and categories are handled natively; unseen categories are
    treated as blank.

    Args:
        num (list[str]): Numeric column names.
        cat (list[str]): Categorical column names.
        learning_rate (float): Shrinkage applied to each tree.
        max_leaf_nodes (int): Maximum leaves per tree.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted preprocessing and model.
    """
    prep = ColumnTransformer([
        ("num", "passthrough", num),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cat),
    ])
    model = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, max_iter=300,
        categorical_features=[False] * len(num) + [True] * len(cat),
        early_stopping=False, random_state=SEED,
    )
    return make_pipeline(prep, model)


CANDIDATES = {
    "logistic_regression": [{"C": c} for c in (0.1, 1.0)],
    "gradient_boosting": [
        {"learning_rate": lr, "max_leaf_nodes": n} for lr in (0.05, 0.1) for n in (15, 31)
    ],
}
BUILDERS = {"logistic_regression": logistic_regression, "gradient_boosting": gradient_boosting}


def cross_validate(name: str, params: dict, train: pd.DataFrame, feature_set: str,
                   budget: float) -> dict:
    """Run household-grouped CV on training data for one setting.

    Each fold is scored on households the model was not fit on.

    Args:
        name (str): Model key in ``BUILDERS``.
        params (dict): Keyword settings for the model builder.
        train (pandas.DataFrame): Training people with inputs,
            ``uninsured``, PWGTP and SERIALNO.
        feature_set (str): Input set, a key in ``FEATURE_SETS``.
        budget (float): Share of the weighted population contacted.

    Returns:
        dict: Mean across folds of ``pr_auc_unweighted``, ``pr_auc``,
            ``roc_auc``, ``precision``, ``recall`` and ``mcc``, plus
            each one's standard deviation under ``<measure>_sd``.
    """
    num, cat = FEATURE_SETS[feature_set]
    X = _prepare(train, num, cat)
    y, w = train["uninsured"].to_numpy(), train["PWGTP"].to_numpy(dtype=float)
    folds = []
    for fit_idx, val_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, train["SERIALNO"]):
        model = BUILDERS[name](num, cat, **params).fit(X.iloc[fit_idx], y[fit_idx])
        p = model.predict_proba(X.iloc[val_idx])[:, 1]
        yv, wv = y[val_idx], w[val_idx]
        at = metrics.at_budget(yv, p, wv, budget)
        folds.append({
            "pr_auc_unweighted": average_precision_score(yv, p),
            **metrics.ranking_metrics(yv, p, wv),
            "precision": at["precision"], "recall": at["recall"], "mcc": at["mcc"],
        })
    keys = folds[0].keys()
    return {k: float(np.mean([f[k] for f in folds])) for k in keys} | {
        f"{k}_sd": float(np.std([f[k] for f in folds])) for k in keys
    }


def out_of_fold_scores(name: str, params: dict, train: pd.DataFrame, feature_set: str) -> np.ndarray:
    """Score training people using models fit without their household.

    Args:
        name (str): Model key in ``BUILDERS``.
        params (dict): Keyword settings for the model builder.
        train (pandas.DataFrame): Training people with inputs,
            ``uninsured`` and SERIALNO.
        feature_set (str): Input set, a key in ``FEATURE_SETS``.

    Returns:
        numpy.ndarray: Out-of-fold probability of being uninsured, one
            per training row.
    """
    num, cat = FEATURE_SETS[feature_set]
    X, y = _prepare(train, num, cat), train["uninsured"].to_numpy()
    scores = np.empty(len(train))
    for fit_idx, val_idx in GroupKFold(n_splits=N_FOLDS).split(X, y, train["SERIALNO"]):
        model = BUILDERS[name](num, cat, **params).fit(X.iloc[fit_idx], y[fit_idx])
        scores[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return scores


def tune(name: str, train: pd.DataFrame, feature_set: str, budget: float) -> tuple[dict, list]:
    """Try each candidate setting with CV and pick the best.

    Args:
        name (str): Model key in ``CANDIDATES``.
        train (pandas.DataFrame): Training people.
        feature_set (str): Input set, a key in ``FEATURE_SETS``.
        budget (float): Share of the weighted population contacted,
            for the at-budget measures in the log.

    Returns:
        tuple[dict, list[dict]]: The settings with the highest
            unweighted PR-AUC, and one CV log row per candidate (its
            ``params`` plus the ``cross_validate`` measures).
    """
    log = [{"params": p, **cross_validate(name, p, train, feature_set, budget)}
           for p in CANDIDATES[name]]
    best = max(log, key=lambda r: r["pr_auc_unweighted"])
    return best["params"], log


def fit(name: str, params: dict, train: pd.DataFrame, feature_set: str) -> object:
    """Fit one model on all training data, without person weights.

    Args:
        name (str): Model key in ``BUILDERS``.
        params (dict): Keyword settings for the model builder.
        train (pandas.DataFrame): Training people with inputs and
            ``uninsured``.
        feature_set (str): Input set, a key in ``FEATURE_SETS``.

    Returns:
        sklearn.pipeline.Pipeline: The fitted model.
    """
    num, cat = FEATURE_SETS[feature_set]
    return BUILDERS[name](num, cat, **params).fit(
        _prepare(train, num, cat), train["uninsured"].to_numpy())


def predict_scores(model: object, df: pd.DataFrame, feature_set: str) -> np.ndarray:
    """Predict each person's probability of being uninsured.

    Args:
        model (sklearn.pipeline.Pipeline): Fitted model from ``fit``.
        df (pandas.DataFrame): People to score.
        feature_set (str): Input set the model was fit with.

    Returns:
        numpy.ndarray: Probability per row.
    """
    num, cat = FEATURE_SETS[feature_set]
    return model.predict_proba(_prepare(df, num, cat))[:, 1]
