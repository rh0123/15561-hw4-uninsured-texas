"""Non-AI baselines: each returns a risk score per person.

Higher scores are contacted first. The points rule was written from
common knowledge about who lacks insurance in Texas, before any
test-set results were seen. It is not fit to the data.
"""

import numpy as np
import pandas as pd

# Industries known for low rates of employer coverage (NAICS sectors):
# agriculture, construction, accommodation and food services.
LOW_COVERAGE_INDUSTRIES = {"11", "23", "72"}


def treat_no_one(df: pd.DataFrame) -> np.ndarray:
    """Flag nobody: give every person the same score of zero.

    Args:
        df (pandas.DataFrame): People to score; only its length is used.

    Returns:
        numpy.ndarray: Zeros, one per row.
    """
    return np.zeros(len(df))


def random_scores(df: pd.DataFrame, seed: int) -> np.ndarray:
    """Score randomly: contacting the top k% is a random k% sample.

    Args:
        df (pandas.DataFrame): People to score; only its length is used.
        seed (int): Seed for the random generator.

    Returns:
        numpy.ndarray: Uniform random scores in [0, 1), one per row.
    """
    return np.random.default_rng(seed).random(len(df))


def lowest_income(df: pd.DataFrame) -> np.ndarray:
    """Score poorest first, by income-to-poverty ratio.

    Args:
        df (pandas.DataFrame): People with a POVPIP column.

    Returns:
        numpy.ndarray: Minus POVPIP per row; unknown income scores
            -1000, so it is contacted last.
    """
    # POVPIP runs 0-501; unknown gets -1000, below everyone else.
    return -df["POVPIP"].fillna(1000).to_numpy(dtype=float)


def points_rule(df: pd.DataFrame) -> np.ndarray:
    """Score with a hand-written rule that adds points for risk factors.

    +2  income below 138% of poverty (+1 if 138-249%)
    +2  not a U.S. citizen
    +1  adult aged 19-64 (children qualify for CHIP/Medicaid at
        higher incomes)
    +1  adult who is unemployed or works in agriculture,
        construction or food service
    +1  speaks English "not well" or "not at all"

    Unknown income (blank POVPIP) earns no income points.

    Args:
        df (pandas.DataFrame): People with POVPIP, AGEP, CIT, ESR,
            INDUSTRY and ENG columns.

    Returns:
        numpy.ndarray: Total points per person, 0 to 7.
    """
    pov = df["POVPIP"]
    adult = df["AGEP"].between(19, 64)
    score = (
        2 * (pov < 138)
        + 1 * pov.between(138, 249)
        + 2 * (df["CIT"] == 5)
        + 1 * adult
        + 1 * (adult & ((df["ESR"] == 3) | df["INDUSTRY"].isin(LOW_COVERAGE_INDUSTRIES)))
        + 1 * df["ENG"].isin([3, 4])
    )
    return score.to_numpy(dtype=float)
