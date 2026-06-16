"""
evaluate.py
-----------
Evaluation utilities focused on the metrics that actually matter for an
imbalanced churn problem.

Why not accuracy? With ~26.5% churn, a model that predicts "nobody churns"
scores ~73.5% accuracy while being completely useless to the business. We
therefore report precision, recall and F1 for the churn (positive) class, plus
ROC-AUC, which measures ranking quality independent of the decision threshold.

For a retention team, *recall on churners* is usually the most important single
number: missing a customer who is about to leave (a false negative) is more
costly than flagging a loyal customer by mistake (a false positive).
"""

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate(name, model, X_test, y_test):
    """
    Score a fitted model on the test set and return a metrics dict.

    `model` is expected to be a fitted pipeline exposing both `predict` and
    `predict_proba`. ROC-AUC is computed from predicted probabilities, the
    other metrics from the default 0.5-threshold class predictions.
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_churn": round(precision_score(y_test, y_pred), 4),
        "recall_churn": round(recall_score(y_test, y_pred), 4),
        "f1_churn": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
    }

    print(f"\n=== {name} ===")
    print(classification_report(y_test, y_pred, target_names=["No churn", "Churn"]))
    print("Confusion matrix [rows=true, cols=pred]:")
    print(confusion_matrix(y_test, y_pred))
    print(f"ROC-AUC: {metrics['roc_auc']}")

    return metrics
