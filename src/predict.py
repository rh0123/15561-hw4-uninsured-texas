"""Score new people safely: check every input before the model sees it.

Rules:
- Whole-batch problems (empty input, missing required columns) raise
  ``ValueError``.
- Row problems never crash the batch. Each row gets a status:
  - ``ok``: scored normally.
  - ``warning``: scored, but something was unusual (e.g. an unknown
    category code, which the model treats as "unknown").
  - ``rejected``: not scored (score is blank), with the reason. Used
    for values that are impossible or outside what the model was
    trained on.
"""

import numpy as np
import pandas as pd

from src import models

# Allowed ranges for numeric inputs (from the 2024 ACS PUMS data dictionary).
# Age is limited to 0-64 because the model was only trained on people under 65.
NUMERIC_RANGES = {
    "AGEP": (0, 64),
    "POVPIP": (0, 501),
    "PINCP": (-19_998, 5_000_000),
    "WKHP": (1, 99),
    "WKWN": (1, 52),
}


class UninsuredScorer:
    """A trained model plus the input checks that guard it.

    Attributes:
        model_name (str): Model key in ``models.BUILDERS``.
        params (dict): Keyword settings for the model builder.
        feature_set (str): Input set, a key in ``models.FEATURE_SETS``.
        numeric (list[str]): Numeric input columns.
        categorical (list[str]): Categorical input columns.
        model (sklearn.pipeline.Pipeline | None): Fitted model, or None
            before ``fit``.
        known_codes (dict[str, set[str]]): Category codes seen in
            training, per categorical column.
    """

    def __init__(self, model_name: str, params: dict, feature_set: str):
        """Set up an unfitted scorer.

        Args:
            model_name (str): Model key in ``models.BUILDERS``.
            params (dict): Keyword settings for the model builder.
            feature_set (str): Input set, a key in
                ``models.FEATURE_SETS``.

        Returns:
            None.
        """
        self.model_name, self.params, self.feature_set = model_name, params, feature_set
        self.numeric, self.categorical = models.FEATURE_SETS[feature_set]
        self.model = None
        self.known_codes = {}

    def fit(self, train: pd.DataFrame) -> "UninsuredScorer":
        """Train the model and remember the category codes it saw.

        Args:
            train (pandas.DataFrame): Training people with inputs and
                ``uninsured``.

        Returns:
            UninsuredScorer: This scorer, now fitted.
        """
        self.model = models.fit(self.model_name, self.params, train, self.feature_set)
        self.known_codes = {
            c: set(models.category_codes(train[c]).dropna()) for c in self.categorical
        }
        return self

    def check(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Validate inputs and give each row a status and messages.

        Args:
            df (pandas.DataFrame): People to score; extra columns are
                ignored.

        Returns:
            tuple[pandas.DataFrame, pandas.DataFrame]: Cleaned required
                inputs (numbers coerced, unseen codes set to "UNSEEN"),
                and a report with ``status`` ("ok", "warning" or
                "rejected") and ``message`` per row, on ``df``'s index.

        Raises:
            ValueError: If ``df`` is not a non-empty DataFrame or lacks
                a required column.
        """
        if not isinstance(df, pd.DataFrame) or len(df) == 0:
            raise ValueError("Input must be a non-empty table of people.")
        required = self.numeric + self.categorical
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")

        clean = df[required].copy()
        problems = [[] for _ in range(len(df))]
        rejected = np.zeros(len(df), dtype=bool)

        for col in self.numeric:
            as_num = pd.to_numeric(clean[col], errors="coerce")
            not_numeric = clean[col].notna() & as_num.isna()
            lo, hi = NUMERIC_RANGES[col]
            out_of_range = as_num.notna() & ~as_num.between(lo, hi)
            for i in np.flatnonzero(not_numeric.to_numpy()):
                problems[i].append(f"{col} is not a number ({clean[col].iloc[i]!r})")
            for i in np.flatnonzero(out_of_range.to_numpy()):
                problems[i].append(f"{col}={as_num.iloc[i]:g} is outside {lo}-{hi}")
            rejected |= (not_numeric | out_of_range).to_numpy()
            clean[col] = as_num

        age_blank = clean["AGEP"].isna().to_numpy()
        for i in np.flatnonzero(age_blank):
            problems[i].append("AGEP is blank (age is required)")
        rejected |= age_blank

        warned = np.zeros(len(df), dtype=bool)
        for col in self.categorical:
            text = models.category_codes(clean[col])
            unknown = text.notna() & ~text.isin(self.known_codes[col])
            for i in np.flatnonzero(unknown.to_numpy()):
                problems[i].append(f"{col} code {text.iloc[i]!r} not seen in training; "
                                   "treated as unknown")
            warned |= unknown.to_numpy()
            clean[col] = text.where(~unknown, other="UNSEEN")

        status = np.where(rejected, "rejected", np.where(warned, "warning", "ok"))
        report = pd.DataFrame({"status": status,
                               "message": ["; ".join(p) for p in problems]}, index=df.index)
        return clean, report

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check inputs, then predict for every row not rejected.

        Args:
            df (pandas.DataFrame): People to score.

        Returns:
            pandas.DataFrame: The ``check`` report plus
                ``probability_uninsured``, blank for rejected rows.

        Raises:
            RuntimeError: If called before ``fit``.
            ValueError: From ``check``, for whole-batch problems.
        """
        if self.model is None:
            raise RuntimeError("Call fit() before score().")
        clean, report = self.check(df)
        report["probability_uninsured"] = np.nan
        ok = report["status"] != "rejected"
        if ok.any():
            report.loc[ok, "probability_uninsured"] = models.predict_scores(
                self.model, clean[ok], self.feature_set)
        return report


def demo_cases(scorer: UninsuredScorer, person: pd.DataFrame) -> list:
    """Score one real person plus broken copies of them.

    The results fill the webpage's error-handling table.

    Args:
        scorer (UninsuredScorer): Fitted scorer.
        person (pandas.DataFrame): One-row table with a real person.

    Returns:
        list[dict]: One entry per case with ``case`` (description),
            ``status``, ``score`` (None if rejected) and ``message``.
    """
    def variant(**changes):
        """Copy ``person`` with some columns set to new values.

        Args:
            **changes (Any): New value per column name; missing columns
                are added.

        Returns:
            pandas.DataFrame: Changed one-row copy; changed columns have
                object dtype.
        """
        row = person.copy()
        for col, value in changes.items():
            row[col] = pd.Series([value], index=row.index, dtype=object)
        return row

    cases = [
        ("None (a real test-set person)", person),
        ("Age 70 (outside the training range)", variant(AGEP=70)),
        ("Age left blank", variant(AGEP=np.nan)),
        ('Hours worked typed as "forty"', variant(WKHP="forty")),
        ("Citizenship code 9 (does not exist)", variant(CIT=9)),
        (f"Citizenship code written as text (\"{int(person['CIT'].iloc[0])}\") instead of a number",
         variant(CIT=str(int(person["CIT"].iloc[0])))),
        ("Extra columns, including the insurance answer and race",
         variant(HICOV=2, RAC1P=1, HISP=2)),
    ]
    out = []
    for label, row in cases:
        r = scorer.score(row.reset_index(drop=True)).iloc[0]
        p = r["probability_uninsured"]
        out.append({"case": label, "status": r["status"],
                    "score": None if pd.isna(p) else float(p), "message": r["message"]})
    return out
