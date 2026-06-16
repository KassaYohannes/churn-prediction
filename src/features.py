"""
features.py
-----------
Build the preprocessing pipeline that turns the cleaned dataframe into a
numeric feature matrix suitable for scikit-learn models.

Design choices and the reasoning behind them:

* Numeric features (tenure, MonthlyCharges, TotalCharges) are standardised.
  Tree-based models do not need scaling, but logistic regression does, and
  scaling never hurts the trees, so a single shared pipeline keeps the code
  simple and the comparison fair.

* Categorical features are one-hot encoded. We use
  `handle_unknown="ignore"` so that if an unseen category ever appears at
  inference time the pipeline degrades gracefully instead of crashing.

* All preprocessing is fitted on the training split ONLY and then applied to
  the test split. This is enforced by wrapping everything in a single
  ColumnTransformer and fitting inside the modelling pipeline, which prevents
  information from the test set leaking into the training process.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]


def build_preprocessor(df, target: str = "Churn") -> ColumnTransformer:
    """
    Construct a ColumnTransformer given the cleaned dataframe.

    Numeric columns are listed explicitly; every other non-target column is
    treated as categorical. Deriving the categorical list this way means the
    pipeline adapts automatically if the schema changes.
    """
    feature_cols = [c for c in df.columns if c != target]
    categorical_features = [c for c in feature_cols if c not in NUMERIC_FEATURES]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
