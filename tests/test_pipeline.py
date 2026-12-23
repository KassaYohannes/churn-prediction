import json
import sys

import pytest

from src import run
from src.data import clean
from src.features import build_preprocessor


def test_preprocessor_accepts_unseen_category(raw_df):
    df = clean(raw_df)
    features = df.drop(columns=["Churn"])
    prep = build_preprocessor(df).fit(features)
    new_customer = features.head(1).assign(Contract="Five year")
    assert prep.transform(new_customer).shape[0] == 1


def test_full_pipeline_writes_results(raw_df, tmp_path, monkeypatch):
    data = tmp_path / "telco.csv"
    results = tmp_path / "results"
    raw_df.to_csv(data, index=False)
    monkeypatch.setattr(
        sys, "argv", ["run", "--data", str(data), "--results", str(results)]
    )

    run.main()

    metrics = json.loads((results / "metrics.json").read_text())
    assert [m["model"] for m in metrics] == ["Logistic Regression", "Gradient Boosting"]
    for m in metrics:
        assert 0.5 < m["roc_auc"] <= 1.0
    assert (results / "roc_curves.png").stat().st_size > 0
    assert (results / "feature_importance.png").stat().st_size > 0


def test_models_give_same_result_every_run(raw_df):
    df = clean(raw_df)
    X, y = df.drop(columns=["Churn"]), df["Churn"]
    first, second = (
        run.build_models(build_preprocessor(df))["Gradient Boosting"].fit(X, y)
        for _ in range(2)
    )
    assert first.predict_proba(X) == pytest.approx(second.predict_proba(X))
