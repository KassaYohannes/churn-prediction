"""
run.py
------
End-to-end pipeline: load -> clean -> split -> train two models -> evaluate ->
save results and figures.

Models compared:
  1. Logistic Regression  — an interpretable, linear baseline. With
     `class_weight="balanced"` it accounts for the churn imbalance by
     up-weighting the minority class during training.
  2. Gradient Boosting    — a stronger non-linear model. We expect it to win
     on ROC-AUC; the point of keeping the baseline is to show how much (or how
     little) the extra complexity actually buys.

Everything that learns from data (the preprocessor and the model) lives inside
a single sklearn Pipeline, and that pipeline is fitted only on the training
split. This is the mechanism that prevents test-set leakage.

Run from the repo root:
    python -m src.run --data telco.csv
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend so the script runs without a display
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import TARGET, load_clean
from .evaluate import evaluate
from .features import build_preprocessor

RANDOM_STATE = 42


def build_models(preprocessor):
    """Return a dict of {name: unfitted pipeline} sharing one preprocessor spec."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", preprocessor),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", preprocessor),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        ),
    }


def save_roc(models, X_test, y_test, out_path):
    """Overlay ROC curves for all fitted models and save to disk."""
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in models.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC curves — churn prediction")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_feature_importance(model, X_test, y_test, out_path, top_n=15):
    """
    Permutation importance on the fitted gradient-boosting pipeline.

    Permutation importance is model-agnostic and measures the drop in score
    when a feature's values are shuffled, so it reflects what the model
    actually relies on at prediction time rather than internal split counts.
    """
    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
    )
    importances = pd.Series(result.importances_mean, index=X_test.columns)
    importances = importances.sort_values(ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(8, 6))
    importances[::-1].plot.barh(ax=ax)
    ax.set_title(f"Top {top_n} features by permutation importance (ROC-AUC drop)")
    ax.set_xlabel("Mean importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return importances


def main():
    parser = argparse.ArgumentParser(description="Telco churn prediction pipeline")
    parser.add_argument("--data", default="telco.csv", help="path to the CSV")
    parser.add_argument("--results", default="results", help="output directory")
    args = parser.parse_args()

    os.makedirs(args.results, exist_ok=True)

    # --- Load and clean -----------------------------------------------------
    df = load_clean(args.data)
    print(f"[run] Cleaned dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Stratified split preserves the churn ratio in both train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(
        f"[run] Train: {len(X_train)}  Test: {len(X_test)}  "
        f"(churn rate train={y_train.mean():.3f}, test={y_test.mean():.3f})"
    )

    # --- Train and evaluate -------------------------------------------------
    preprocessor = build_preprocessor(df, target=TARGET)
    models = build_models(preprocessor)

    all_metrics = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        all_metrics.append(evaluate(name, model, X_test, y_test))

    # --- Save artefacts -----------------------------------------------------
    metrics_path = os.path.join(args.results, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[run] Saved metrics -> {metrics_path}")

    save_roc(models, X_test, y_test, os.path.join(args.results, "roc_curves.png"))
    print(f"[run] Saved ROC curves -> {args.results}/roc_curves.png")

    importances = save_feature_importance(
        models["Gradient Boosting"],
        X_test,
        y_test,
        os.path.join(args.results, "feature_importance.png"),
    )
    print(f"[run] Saved feature importance -> {args.results}/feature_importance.png")
    print("\n[run] Top churn drivers:")
    print(importances.head(8).round(4).to_string())


if __name__ == "__main__":
    main()
