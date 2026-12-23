"""Run the public command on two CSVs that differ in one customer's tenure."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run_cli(tmp_path, months):
    data = tmp_path / "customers.csv"
    results = tmp_path / "results"
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "customerID",
                "tenure",
                "MonthlyCharges",
                "TotalCharges",
                "Contract",
                "Churn",
            ]
        )
        # Only this row has a blank charge. All other inputs are identical.
        writer.writerow(["C0", months, 55, " ", "Month-to-month", "No"])
        for i in range(1, 101):
            tenure = i % 60 + 1
            rate = 30 + i % 40
            contract = "One year" if i % 2 else "Month-to-month"
            churn = "Yes" if i % 5 in (0, 2) else "No"
            writer.writerow([f"C{i}", tenure, rate, tenure * rate, contract, churn])

    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.run",
            "--data",
            str(data),
            "--results",
            str(results),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return process, results


def test_blank_charges_at_0_months_produces_metrics_and_plots(tmp_path):
    process, results = run_cli(tmp_path, months=0)
    assert process.returncode == 0, process.stderr
    scores = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    assert sorted(m["model"] for m in scores) == [
        "Gradient Boosting",
        "Logistic Regression",
    ]
    assert all(0 <= m["roc_auc"] <= 1 for m in scores)
    for name in ("roc_curves.png", "feature_importance.png"):
        assert (results / name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_blank_charges_at_48_months_rejected_without_results(tmp_path):
    process, results = run_cli(tmp_path, months=48)
    if process.returncode == 0:
        pytest.fail("CLI accepted a blank TotalCharges value at 48 months of tenure.")
    # A crash for an unrelated reason must never pass this test.
    assert "TotalCharges" in process.stderr and "tenure" in process.stderr, (
        process.stderr
    )
    assert not list(results.glob("*")), "Rejected data must produce no model outputs."
