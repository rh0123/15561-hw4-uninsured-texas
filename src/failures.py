"""Where the model fails: who it catches and who it misses, by group.

Works on any set of people with scores: out-of-fold scores on
training data while the test set is sealed, and test-set scores for
the final page.
"""

import numpy as np
import pandas as pd

from src.metrics import contact_order


def _bands(df: pd.DataFrame) -> pd.DataFrame:
    """Give each person readable group labels for the breakdown.

    Args:
        df (pandas.DataFrame): People with AGEP, POVPIP, CIT, HISP,
            RAC1P, ESR and DIS.

    Returns:
        pandas.DataFrame: One column per breakdown (age, income,
            citizenship, Hispanic origin, race, employment,
            disability), on ``df``'s index. Unknown income is blank.
    """
    pov = df["POVPIP"]
    return pd.DataFrame({
        "Age": pd.cut(df["AGEP"], [-1, 18, 25, 34, 49, 64],
                      labels=["0-18", "19-25", "26-34", "35-49", "50-64"]),
        "Income vs. poverty line": pd.cut(pov, [-1, 99, 137, 199, 399, 10_000],
                                          labels=["<100%", "100-137%", "138-199%",
                                                  "200-399%", "400%+"]),
        "Citizenship": np.where(df["CIT"] == 5, "Not a citizen", "Citizen"),
        "Hispanic origin": np.where(df["HISP"] == 1, "Not Hispanic", "Hispanic"),
        "Race": df["RAC1P"].map({1: "White alone", 2: "Black alone", 6: "Asian alone"})
                           .fillna("Other or multiple"),
        "Employment": df["ESR"].map({1: "Employed", 2: "Employed", 3: "Unemployed",
                                     6: "Not in labor force"}).fillna("Under 16"),
        "Disability": np.where(df["DIS"] == 1, "Disability", "No disability"),
    }, index=df.index)


def selected_at_budget(scores: np.ndarray, w: np.ndarray, budget: float) -> np.ndarray:
    """Mark the people contacted within the top ``budget`` share.

    Args:
        scores (numpy.ndarray): Risk score per person; higher is
            contacted first.
        w (numpy.ndarray): Census person weights (PWGTP).
        budget (float): Share of the weighted population contacted.

    Returns:
        numpy.ndarray: Boolean mask, True for people contacted.
    """
    order = contact_order(scores)
    selected = np.zeros(len(scores), dtype=bool)
    selected[order[np.cumsum(w[order]) <= budget * w.sum()]] = True
    return selected


def breakdown(df: pd.DataFrame, scores: dict, budget: float) -> dict:
    """Compare groups: uninsured rate, share of uninsured, and recall.

    Args:
        df (pandas.DataFrame): People with ``uninsured``, PWGTP and the
            columns used by ``_bands``.
        scores (dict[str, numpy.ndarray]): Risk scores per approach,
            aligned with ``df`` rows.
        budget (float): Share of the weighted population contacted.

    Returns:
        dict[str, list[dict]]: Per breakdown, one row per group with
            ``group``, ``population_share``, ``uninsured_rate``,
            ``share_of_all_uninsured``, and for each approach
            ``recall_<name>`` (NaN if the group has no uninsured) and
            ``missed_share_<name>`` (the group's missed uninsured as a
            share of all uninsured). All are weighted.
    """
    w = df["PWGTP"].to_numpy(dtype=float)
    y = df["uninsured"].to_numpy()
    picked = {name: selected_at_budget(s, w, budget) for name, s in scores.items()}
    groups = _bands(df)
    total_unins = w[y == 1].sum()
    out = {}
    for col in groups.columns:
        rows = []
        for level, idx in groups.groupby(col, observed=True).groups.items():
            m = df.index.isin(idx)
            unins_w = w[m & (y == 1)].sum()
            row = {
                "group": str(level),
                "population_share": w[m].sum() / w.sum(),
                "uninsured_rate": unins_w / w[m].sum(),
                "share_of_all_uninsured": unins_w / total_unins,
            }
            for name, sel in picked.items():
                row[f"recall_{name}"] = w[m & (y == 1) & sel].sum() / unins_w if unins_w else np.nan
                row[f"missed_share_{name}"] = w[m & (y == 1) & ~sel].sum() / total_unins
            rows.append(row)
        out[col] = rows
    return out
