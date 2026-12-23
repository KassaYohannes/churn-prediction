"""Shared fixtures. The real CSV is not in the repo, so tests use synthetic data."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_df():
    """A small table with the same quirks as the Telco churn CSV."""
    rng = np.random.default_rng(0)
    n = 200
    tenure = rng.integers(1, 72, n)
    monthly = rng.uniform(20, 110, n).round(2)
    total = (tenure * monthly).round(2).astype(str).astype(object)
    tenure[:3] = 0
    total[:3] = " "  # new customers have a blank TotalCharges
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    churn_prob = np.where(contract == "Month-to-month", 0.6, 0.1)
    return pd.DataFrame(
        {
            "customerID": [f"C{i:04d}" for i in range(n)],
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Contract": contract,
            "Churn": np.where(rng.random(n) < churn_prob, "Yes", "No"),
        }
    )
