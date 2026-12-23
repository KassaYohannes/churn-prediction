# Customer Churn Prediction

Predicting which telecom customers are about to cancel their service, using
classic machine learning on tabular business data. The emphasis is on a
correct, honest workflow: proper train/test discipline, metrics appropriate
for an imbalanced target, a baseline-versus-stronger-model comparison, and an
interpretation of *which* model a retention team should actually deploy and
why.

This is not a leaderboard chase. The interesting result here is that the more
complex model does **not** win in the way you might expect — and understanding
that tradeoff is the point.

## Problem

The dataset describes 7,043 telecom customers, each labelled as having churned
(left) or stayed. About **26.5%** churned, so the classes are imbalanced. The
task is binary classification: predict churn from customer attributes
(contract type, tenure, services subscribed, billing, charges, etc.).

## Approach

```
load -> clean -> stratified split -> preprocess -> train 2 models -> evaluate
```

- **Cleaning.** A blank `TotalCharges` becomes zero only when `tenure` is
  zero (a new customer who has never been billed). Otherwise training stops
  because the total is unknown. A recorded numeric zero is valid. Invalid
  non-numeric charges raise an error. The pipeline accepts only `Yes` and
  `No` for `Churn` and drops `customerID` before training.
- **Preprocessing.** Numeric features are standardised; categorical features
  are one-hot encoded. All preprocessing is fitted on the training split only,
  inside a single scikit-learn `Pipeline`, which prevents test-set leakage.
- **Models.**
  - *Logistic Regression* with `class_weight="balanced"` — an interpretable
    linear baseline that up-weights the minority (churn) class.
  - *Gradient Boosting* — a stronger non-linear model.
- **Evaluation.** Because the target is imbalanced, accuracy is misleading (a
  "nobody churns" model scores ~73.5%). The report focuses on precision,
  recall and F1 for the churn class, plus ROC-AUC.

## Results

Held-out test set (20%, stratified, 1,409 customers):

| Model | ROC-AUC | Churn recall | Churn precision | Churn F1 | Accuracy |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression (balanced) | 0.842 | **0.783** | 0.504 | 0.614 | 0.738 |
| Gradient Boosting | 0.843 | 0.516 | **0.666** | 0.581 | 0.803 |

## The honest finding

The two models have **almost identical ranking ability** (ROC-AUC 0.842 vs
0.843). The extra complexity of gradient boosting buys essentially nothing in
terms of how well the model *orders* customers by risk.

What differs is the operating point:

- The **balanced logistic regression catches 78% of customers who actually
  churn** (recall 0.78), at the cost of more false alarms (precision 0.50).
- The **gradient-boosting model is more precise when it does flag someone**
  (0.67) but **misses almost half of all churners** (recall 0.52).

For a retention team, the cost of a false negative — letting a customer leave
unnoticed — is usually far higher than the cost of a false positive — offering
a retention incentive to someone who would have stayed anyway. Under that
logic, the *simpler* model is the better business choice here, despite the
gradient-boosting model's higher headline accuracy. The accuracy gap is partly
an artefact of the imbalance, not a sign of a better model.

The lesson the project is built to demonstrate: model selection is a business
decision about which errors you can tolerate, not just a number to maximise.

## What drives churn

Permutation importance (measuring the ROC-AUC drop when each feature is
shuffled) ranks the top drivers as:

1. **Contract type** — by a wide margin the strongest signal
2. **Tenure** — how long the customer has been with the company
3. Internet service type, online security, total charges

The picture is consistent and intuitive: **new customers on month-to-month
contracts are the highest churn risk**, which points to a clear, actionable
retention strategy.

## Repository structure

```
.
├── src/
│   ├── data.py       # load + clean (handles the TotalCharges issue)
│   ├── features.py   # preprocessing pipeline (scaling + one-hot)
│   ├── evaluate.py   # imbalance-aware metrics
│   └── run.py        # end-to-end: train, evaluate, save figures
├── results/
│   ├── metrics.json
│   ├── roc_curves.png
│   └── feature_importance.png
├── requirements.txt
└── README.md
```

## Data

This project uses the **Telco Customer Churn** dataset (7,043 rows, 21
columns). It is publicly available — search for "Telco Customer Churn"; the
file (`Telco-Customer-Churn.csv`) is published by IBM and mirrored on Kaggle.
The CSV is not redistributed here. Download it, place it in the repo root as
`telco.csv`, and run the pipeline.

## Running it

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m src.run --data telco.csv
```

This trains both models, prints per-class metrics and confusion matrices, and
writes `metrics.json`, `roc_curves.png` and `feature_importance.png` to
`results/`.

## End-to-end check

With the project dependencies and pytest installed, run
`python -m pytest e2e/ -v --tb=short` from the repository root.
The test runs `python -m src.run` on two synthetic CSVs in separate temporary
directories. Only one customer's tenure changes. With blank total charges,
zero months must produce both models' scores and plots, and 48 months must
stop with a validation error and no output files.

## Tech stack

- **pandas / NumPy** — data handling
- **scikit-learn** — pipelines, models, metrics, permutation importance
- **matplotlib** — ROC and feature-importance figures
