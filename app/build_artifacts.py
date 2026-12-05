"""Freeze the exact model the reported results come from, for the demo app.

Retraining XGBoost on another machine (e.g. Streamlit Cloud's Linux servers) can
give slightly different trees because of platform floating-point differences.
To make the demo show exactly the published numbers everywhere, this script saves:
  app/artifacts/xgboost.joblib   - the fitted pipeline from train_compare.py
  app/artifacts/oof_xgboost.npy  - its out-of-fold training scores (business_value.py)
  app/artifacts/test_proba.npy   - its test-set predictions (the app checks it reproduces them)
  app/artifacts/meta.json        - reference metrics + versions it was built with

Run after train_compare.py:  python app/build_artifacts.py
"""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from business_value import best_threshold, oof_probabilities  # noqa: E402
from data_prep import load_and_split  # noqa: E402

OUT = ROOT / "app" / "artifacts"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X_train, X_test, y_train, y_test = load_and_split(verbose=False)
    pipe = joblib.load(ROOT / "models" / "xgboost.joblib")
    oof = oof_probabilities(pipe, X_train, y_train)

    test_proba = pipe.predict_proba(X_test)[:, 1]
    joblib.dump(pipe, OUT / "xgboost.joblib")
    np.save(OUT / "oof_xgboost.npy", oof)
    np.save(OUT / "test_proba.npy", test_proba)  # the app re-predicts and compares

    t, profit = best_threshold(oof, y_train.values, X_train["MonthlyCharges"].values)
    meta = {
        "test_roc_auc": round(float(roc_auc_score(y_test, test_proba)), 6),
        "default_threshold": t,
        "oof_profit_at_default": round(profit, 2),
        "built_with": {"python": platform.python_version(), "os": platform.system(),
                       "xgboost": xgboost.__version__, "scikit-learn": sklearn.__version__},
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
