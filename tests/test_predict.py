"""Tests for input checking and error handling.

Run with: python -m pytest. Uses a small made-up training table, so
the tests run in seconds without the Census download.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import LEAKAGE_COLUMNS  # noqa: E402
from src.experiment import FINAL_FEATURE_SET, split_by_household  # noqa: E402
from src.models import FEATURE_SETS  # noqa: E402
from src.predict import UninsuredScorer  # noqa: E402

NUM, CAT = FEATURE_SETS[FINAL_FEATURE_SET]


def fake_people(n: int, seed: int = 0) -> pd.DataFrame:
    """Make a fake table with the real data's columns and code types.

    Args:
        n (int): Number of people, three per household.
        seed (int): Seed for the random generator.

    Returns:
        pandas.DataFrame: Fake people; ``uninsured`` is 1 for
            non-citizens and for income below the poverty line.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "SERIALNO": [f"H{i // 3}" for i in range(n)],
        "PWGTP": rng.integers(10, 200, n),
        "AGEP": rng.integers(0, 65, n),
        "POVPIP": rng.integers(0, 502, n).astype(float),
        "PINCP": rng.normal(40_000, 20_000, n),
        "WKHP": rng.integers(1, 99, n).astype(float),
        "WKWN": rng.integers(1, 53, n).astype(float),
        "SEX": rng.integers(1, 3, n),
        "CIT": rng.integers(1, 6, n),
        "ENG": rng.choice([1.0, 2.0, 3.0, 4.0, np.nan], n),
        "MAR": rng.integers(1, 6, n),
        "SCHL": rng.integers(1, 25, n).astype(float),
        "ESR": rng.choice([1.0, 3.0, 6.0, np.nan], n),
        "COW": rng.choice([1.0, 2.0, 6.0, np.nan], n),
        "MIL": rng.choice([2.0, 4.0, np.nan], n),
        "DIS": rng.integers(1, 3, n),
        "MIG": rng.choice([1.0, 3.0], n),
        "INDUSTRY": rng.choice(["23", "44", "72", None], n),
        "OCCUPATION": rng.choice(["11", "47", "53", None], n),
        "PUMA": rng.choice(["04601", "04602", "04603"], n),
    })
    df["uninsured"] = ((df["CIT"] == 5) | (df["POVPIP"] < 100)).astype(int)
    return df


@pytest.fixture(scope="module")
def scorer():
    """Train a fast logistic-regression scorer on made-up data.

    Args:
        None.

    Returns:
        UninsuredScorer: Scorer fitted on 600 fake people, shared by
            all tests in the module.
    """
    return UninsuredScorer("logistic_regression", {"C": 1.0}, FINAL_FEATURE_SET).fit(
        fake_people(600))


def one_person(**changes) -> pd.DataFrame:
    """Make one valid fake person, with optional changes to columns.

    Args:
        **changes (Any): New value per column name, stored with
            object dtype.

    Returns:
        pandas.DataFrame: One-row table.
    """
    row = fake_people(1, seed=1).iloc[[0]].copy()
    for col, value in changes.items():
        row[col] = pd.Series([value], index=row.index, dtype=object)
    return row


def test_valid_person_is_scored(scorer):
    """Check a valid person gets status ok and a probability.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    out = scorer.score(one_person())
    assert out["status"].iloc[0] == "ok"
    assert 0 <= out["probability_uninsured"].iloc[0] <= 1


def test_empty_input_raises(scorer):
    """Check an empty table raises ValueError.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    with pytest.raises(ValueError, match="non-empty"):
        scorer.score(fake_people(0))


def test_missing_column_raises(scorer):
    """Check a missing required column raises ValueError naming it.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    with pytest.raises(ValueError, match="Missing required columns: POVPIP"):
        scorer.score(one_person().drop(columns="POVPIP"))


def test_score_before_fit_raises():
    """Check scoring before fitting raises RuntimeError.

    Args:
        None.

    Returns:
        None.
    """
    with pytest.raises(RuntimeError, match="fit"):
        UninsuredScorer("logistic_regression", {"C": 1.0}, FINAL_FEATURE_SET).score(one_person())


@pytest.mark.parametrize("age, reason", [(70, "outside 0-64"), (-3, "outside 0-64"),
                                         (np.nan, "age is required")])
def test_bad_age_is_rejected(scorer, age, reason):
    """Check a bad or blank age is rejected and left unscored.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.
        age (float): Age to try: 70, -3 or NaN.
        reason (str): Text expected in the message.

    Returns:
        None.
    """
    out = scorer.score(one_person(AGEP=age))
    assert out["status"].iloc[0] == "rejected"
    assert reason in out["message"].iloc[0]
    assert np.isnan(out["probability_uninsured"].iloc[0])


def test_text_in_number_column_rejects_only_that_row(scorer):
    """Check text in a number column rejects only that row.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    batch = pd.concat([one_person(), one_person(WKHP="forty"), one_person()])
    out = scorer.score(batch.reset_index(drop=True))
    assert list(out["status"]) == ["ok", "rejected", "ok"]
    assert "WKHP is not a number" in out["message"].iloc[1]
    assert out["probability_uninsured"].notna().sum() == 2


def test_unknown_code_is_warned_but_scored(scorer):
    """Check an unseen category code is warned about but scored.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    out = scorer.score(one_person(CIT=9))
    assert out["status"].iloc[0] == "warning"
    assert "CIT code '9' not seen in training" in out["message"].iloc[0]
    assert 0 <= out["probability_uninsured"].iloc[0] <= 1


def test_same_code_written_differently_gives_same_score(scorer):
    """Check codes 5, 5.0 and "5" give the same score.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    scores = [scorer.score(one_person(CIT=v))["probability_uninsured"].iloc[0]
              for v in (5, 5.0, "5")]
    assert scores[0] == pytest.approx(scores[1]) == pytest.approx(scores[2])


def test_extra_columns_are_ignored(scorer):
    """Check extra columns do not change the score.

    Args:
        scorer (UninsuredScorer): Fitted scorer fixture.

    Returns:
        None.
    """
    base = scorer.score(one_person())["probability_uninsured"].iloc[0]
    extra = one_person(HICOV=2, RAC1P=1, HISP=2)
    assert scorer.score(extra)["probability_uninsured"].iloc[0] == pytest.approx(base)


def test_no_label_or_race_columns_are_model_inputs():
    """Check label, race and Hispanic-origin columns are not inputs.

    Args:
        None.

    Returns:
        None.
    """
    assert not set(LEAKAGE_COLUMNS) & set(NUM + CAT)
    assert not {"RAC1P", "HISP"} & set(NUM + CAT)


def test_split_keeps_households_together():
    """Check the split keeps households together and loses no rows.

    Args:
        None.

    Returns:
        None.
    """
    train, test = split_by_household(fake_people(900))
    assert not set(train["SERIALNO"]) & set(test["SERIALNO"])
    assert len(train) + len(test) == 900
