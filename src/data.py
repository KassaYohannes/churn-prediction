"""
data.py
-------
Load and clean the Telco Customer Churn dataset.

The one real data-quality issue in this dataset: the `TotalCharges` column is
stored as text and contains blank strings for customers whose tenure is 0
(i.e. brand-new customers who have not been billed yet). Left untreated, this
silently breaks any model that expects numeric input. We coerce it to numeric
and impute the small number of resulting missing values with 0, which is the
correct interpretation (a customer with 0 tenure has paid nothing).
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
      1. Coerce TotalCharges to numeric (blanks -> NaN -> 0).
      2. Drop identifier columns.
      3. Map the target to a 0/1 integer (No -> 0, Yes -> 1).
    """
    df = df.copy()

    # 1. Fix the TotalCharges text/blank issue.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    n_missing = df["TotalCharges"].isna().sum()
    if n_missing:
        print(
            f"[data] Imputing {n_missing} missing TotalCharges values with 0 "
            f"(these are customers with tenure 0)."
        )
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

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
