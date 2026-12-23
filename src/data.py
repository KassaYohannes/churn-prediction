"""
data.py
-------
Load and clean the Telco Customer Churn dataset.

The Telco CSV can have blank TotalCharges for new customers who have never
been billed. Only zero tenure supports filling in a blank with zero. Reject
unexplained missing charges before training.
"""

import pandas as pd

# Columns that carry no predictive signal and must be dropped to avoid leakage
# or noise. customerID is a unique identifier; keeping it would let a model
# "memorise" individual customers rather than learn general patterns.
ID_COLUMNS = ["customerID"]

TARGET = "Churn"


def load_raw(path: str) -> pd.DataFrame:
    """Read the raw CSV exactly as distributed, with no transformations."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a cleaned copy of the dataframe:
      1. Fill blank TotalCharges only when tenure is zero.
      2. Drop identifier columns.
      3. Map the target to a 0/1 integer (No -> 0, Yes -> 1).
    """
    df = df.copy()

    # 1. Only unbilled new customers have a known value for a blank total.
    totals = df["TotalCharges"].astype("string").str.strip()
    blank = totals.isna() | totals.eq("")
    new_customer = pd.to_numeric(df["tenure"], errors="coerce").eq(0).fillna(False)
    if (blank & ~new_customer).any():
        raise ValueError("Blank TotalCharges requires tenure of 0 months.")
    df["TotalCharges"] = pd.to_numeric(totals.mask(blank, "0"), errors="raise")

    # 2. Drop identifiers.
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns])

    # 3. Encode the target as 0/1. Reject anything except Yes/No, because a bad
    #    label would otherwise be counted silently as "No churn".
    n_bad = (~df[TARGET].isin(["Yes", "No"])).sum()
    if n_bad:
        raise ValueError(f"{n_bad} rows have a {TARGET} value that is not Yes or No")
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    return df


def load_clean(path: str) -> pd.DataFrame:
    """Convenience wrapper: load the raw CSV and return the cleaned frame."""
    return clean(load_raw(path))
