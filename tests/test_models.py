"""Regression tests: the shipped model must reproduce the published numbers."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from business_value import best_threshold, campaign
from models import evaluate, model_specs


@pytest.fixture(scope="module")
def artifact(root):
    return joblib.load(root / "app" / "artifacts" / "xgboost.joblib")


def test_artifact_reproduces_saved_predictions(artifact, split, root):
    """Catches platform / library-version drift (the original Linux deployment bug)."""
    _, X_test, _, _ = split
    saved = np.load(root / "app" / "artifacts" / "test_proba.npy")
    np.testing.assert_allclose(artifact.predict_proba(X_test)[:, 1], saved, atol=1e-6)


def test_artifact_matches_published_metrics(artifact, split, root):
    _, X_test, _, y_test = split
    published = pd.read_csv(root / "reports" / "metrics.csv", index_col=0).loc["XGBoost"]
    got = evaluate(artifact, X_test, y_test)
    for metric in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]:
        assert got[metric] == pytest.approx(published[metric], abs=1e-4), metric


def test_published_campaign_profit(artifact, split, root):
    X_train, X_test, y_train, y_test = split
    oof = np.load(root / "app" / "artifacts" / "oof_xgboost.npy")
    t, oof_profit = best_threshold(oof, y_train.values, X_train["MonthlyCharges"].values)
    assert t == 0.44
    assert oof_profit == pytest.approx(218378.30, abs=0.01)

    r = campaign(artifact.predict_proba(X_test)[:, 1], y_test, X_test["MonthlyCharges"], t)
    published = pd.read_csv(root / "reports" / "business_results.csv").set_index("strategy")
    row = published.loc["XGBoost @ profit threshold"]
    assert r["contacted"] == row["contacted"] == 645
    assert r["profit"] == pytest.approx(row["profit"], abs=0.01)
    assert r["profit"] == pytest.approx(57931.80, abs=0.01)


def test_retraining_gives_equivalent_model(split, root):
    """Training code still works. Trees may differ slightly by platform, so AUC within 0.005."""
    X_train, X_test, y_train, y_test = split
    params = json.load(open(root / "reports" / "extra_results.json"))["best_params"]["XGBoost"]
    pipe = model_specs(y_train)["XGBoost"][0].set_params(**params).fit(X_train, y_train)
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    assert auc == pytest.approx(0.8676, abs=0.005)


def test_all_three_models_build(split):
    _, _, y_train, _ = split
    specs = model_specs(y_train)
    assert list(specs) == ["Logistic Regression", "Random Forest", "XGBoost"]
    for pipe, grid in specs.values():
        assert grid and all(k.startswith("clf__") for k in grid)
        assert pipe.named_steps["clf"].get_params()  # constructible


def test_evaluate_metrics_are_valid(artifact, split):
    _, X_test, _, y_test = split
    m = evaluate(artifact, X_test, y_test)
    assert all(0.0 <= v <= 1.0 for v in m.values())
    assert evaluate(artifact, X_test, y_test, threshold=0.0)["Recall"] == 1.0
