"""Load the Texas ACS PUMS person file and build the modeling dataset.

Applies the four agreed data choices:
1. Keep only real insurance answers (drop rows the Census filled in).
2. Keep only people under 65.
3. Match the official uninsured universe: no institutionalized
   people, no active-duty military.
4. Keep the household ID so train/test can be split by household.
"""

import gzip
import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "raw" / "psam_p48.csv"
# Cleaned modeling dataset, committed to the repository so the evaluation data
# ships with the code. Rebuilt from RAW_FILE whenever the raw file is present.
PROCESSED_FILE = DATA_DIR / "processed" / "texas_under65_2024.csv.gz"
COUNTS_FILE = DATA_DIR / "processed" / "row_counts.json"
_TEXT_COLUMNS = {"SERIALNO": str, "PUMA": str, "INDUSTRY": str, "OCCUPATION": str}

# Columns that make up the label. They must never be used as inputs.
LEAKAGE_COLUMNS = [
    "HICOV", "HINS1", "HINS2", "HINS3", "HINS4", "HINS5", "HINS6", "HINS7",
    "PRIVCOV", "PUBCOV", "HIMRKS",
]

# Inputs, as ACS codes. Numeric columns are amounts; the rest are categories.
NUMERIC_FEATURES = ["AGEP", "POVPIP", "PINCP", "WKHP", "WKWN"]
CATEGORICAL_FEATURES = [
    "SEX", "RAC1P", "HISP", "CIT", "ENG", "MAR", "SCHL", "ESR", "COW",
    "MIL", "DIS", "MIG", "INDUSTRY", "OCCUPATION", "PUMA",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Extra inputs being tested: household context and years in the US.
# Built from other household members' non-insurance answers only.
HOUSEHOLD_NUMERIC = ["YEARS_IN_US", "HH_SIZE", "HH_KIDS", "HH_OTHER_FT_WORKERS"]
HOUSEHOLD_CATEGORICAL = ["RELATIONSHIP", "HEAD_COW"]
HOUSEHOLD_FEATURES = HOUSEHOLD_NUMERIC + HOUSEHOLD_CATEGORICAL

SURVEY_YEAR = 2024

_READ_COLUMNS = [
    "SERIALNO", "PWGTP", "ADJINC", "HICOV", "FHICOVP", "RELSHIPP",
    "NAICSP", "SOCP", "YOEP",
] + [c for c in FEATURES if c not in ("INDUSTRY", "OCCUPATION")]

# Relationship to the head of household, grouped (ACS RELSHIPP codes).
_RELATIONSHIP_GROUPS = {
    20: "head", 21: "spouse_partner", 22: "spouse_partner", 23: "spouse_partner",
    24: "spouse_partner", 25: "child", 26: "child", 27: "child", 35: "child",
    28: "other_relative", 29: "other_relative", 30: "other_relative",
    31: "other_relative", 32: "other_relative", 33: "other_relative",
    34: "nonrelative", 36: "nonrelative", 38: "group_quarters",
}


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Read the needed columns from the raw person file.

    Args:
        path (pathlib.Path): Raw Texas PUMS person CSV.

    Returns:
        pandas.DataFrame: One row per person; SERIALNO, NAICSP, SOCP
            and PUMA are read as text.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_data.py` first."
        )
    return pd.read_csv(
        path,
        usecols=_READ_COLUMNS,
        dtype={"SERIALNO": str, "NAICSP": str, "SOCP": str, "PUMA": str},
    )


def add_household_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Add household-context columns, using every household member.

    Runs before any rows are dropped, so household size and other
    members' work reflect the whole household. No insurance column is
    used.

    Args:
        raw (pandas.DataFrame): Person rows from ``load_raw``.

    Returns:
        pandas.DataFrame: Copy of ``raw`` with HH_SIZE, HH_KIDS,
            HH_OTHER_FT_WORKERS, HEAD_COW, RELATIONSHIP and YEARS_IN_US
            added.
    """
    df = raw.copy()
    hh = df.groupby("SERIALNO")
    full_time = (df["WKHP"] >= 35).astype(int)
    df["HH_SIZE"] = hh["SERIALNO"].transform("size")
    df["HH_KIDS"] = (df["AGEP"] < 18).groupby(df["SERIALNO"]).transform("sum")
    df["HH_OTHER_FT_WORKERS"] = full_time.groupby(df["SERIALNO"]).transform("sum") - full_time
    head_cow = df.loc[df["RELSHIPP"] == 20].set_index("SERIALNO")["COW"]
    df["HEAD_COW"] = df["SERIALNO"].map(head_cow)
    df["RELATIONSHIP"] = df["RELSHIPP"].map(_RELATIONSHIP_GROUPS)
    df["YEARS_IN_US"] = SURVEY_YEAR - df["YOEP"]  # blank for people born in the US
    return df


def build_dataset(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the four data choices and build the label and inputs.

    Args:
        raw (pandas.DataFrame): Person rows from ``load_raw``.

    Returns:
        tuple[pandas.DataFrame, dict]: The modeling dataset (SERIALNO,
            PWGTP, inputs and the 0/1 ``uninsured`` label), and the row
            count after each step plus a weighted all-ages uninsured
            rate to check against the official Census figure.
    """
    counts = {"all_people": len(raw)}
    raw = add_household_features(raw)

    df = raw[(raw["RELSHIPP"] != 37) & (~raw["ESR"].isin([4, 5]))]
    counts["civilian_noninstitutional"] = len(df)
    # Sanity check against the official Census figure (all ages, filled-in answers kept).
    counts["check_uninsured_rate_all_ages"] = float(
        (df["PWGTP"] * (df["HICOV"] == 2)).sum() / df["PWGTP"].sum())

    df = df[df["AGEP"] < 65]
    counts["under_65"] = len(df)

    counts["filled_in_dropped"] = int((df["FHICOVP"] == 1).sum())
    df = df[df["FHICOVP"] == 0].copy()
    counts["final"] = len(df)

    # Income in 2024 dollars (ADJINC is the Census inflation factor x 1e6).
    df["PINCP"] = df["PINCP"] * df["ADJINC"] / 1_000_000
    # Broad industry (2-character sector) and occupation (2-digit major group).
    df["INDUSTRY"] = df["NAICSP"].str[:2]
    df["OCCUPATION"] = df["SOCP"].str[:2]

    df["uninsured"] = (df["HICOV"] == 2).astype(int)
    out = df[["SERIALNO", "PWGTP"] + FEATURES + HOUSEHOLD_FEATURES + ["uninsured"]]
    out = out.reset_index(drop=True)

    assert not set(LEAKAGE_COLUMNS) & set(FEATURES + HOUSEHOLD_FEATURES), \
        "label column used as input"
    return out, counts


def load_dataset() -> tuple[pd.DataFrame, dict]:
    """Return the modeling dataset, from the raw Census file if present.

    With the raw file: rebuild the dataset and save the cleaned copy and
    row counts. Without it: use the committed cleaned copy. Both paths
    read the same saved file, so the results are identical either way.

    Args:
        None.

    Returns:
        tuple[pandas.DataFrame, dict]: The modeling dataset and the row
            counts from ``build_dataset``.

    Raises:
        FileNotFoundError: If neither the raw nor the cleaned file
            exists.
    """
    if RAW_FILE.exists():
        df, counts = build_dataset(load_raw())
        PROCESSED_FILE.parent.mkdir(parents=True, exist_ok=True)
        # mtime=0 keeps the compressed file byte-identical across rebuilds.
        with gzip.GzipFile(PROCESSED_FILE, "wb", mtime=0) as f:
            f.write(df.to_csv(index=False).encode())
        COUNTS_FILE.write_text(json.dumps(counts, indent=2) + "\n")
    elif not (PROCESSED_FILE.exists() and COUNTS_FILE.exists()):
        raise FileNotFoundError(
            "No data found. Run `python scripts/download_data.py` first."
        )
    df = pd.read_csv(PROCESSED_FILE, dtype=_TEXT_COLUMNS)
    return df, json.loads(COUNTS_FILE.read_text())
