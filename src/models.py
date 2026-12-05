"""Model definitions, hyperparameter grids, training and evaluation.

Class imbalance (~26% churners) is handled with cost-sensitive learning
(class_weight / scale_pos_weight) applied inside training only, instead of
resampling the whole dataset. This keeps the test set untouched and realistic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data_prep import SEED, build_preprocessor


def model_specs(y_train: pd.Series) -> dict:
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    return {
        "Logistic Regression": (
            Pipeline([("prep", build_preprocessor(scale=True)),
                      ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Random Forest": (
            Pipeline([("prep", build_preprocessor(scale=False)),
                      ("clf", RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                                     n_jobs=-1, random_state=SEED))]),
            {"clf__max_depth": [6, 10, None],
             "clf__min_samples_leaf": [1, 5, 10],
             "clf__max_features": ["sqrt", 0.3]},
        ),
        "XGBoost": (
            Pipeline([("prep", build_preprocessor(scale=False)),
                      ("clf", XGBClassifier(subsample=0.8, colsample_bytree=0.8,
                                            scale_pos_weight=spw, eval_metric="logloss",
                                            n_jobs=-1, random_state=SEED))]),
            {"clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [3, 4, 6],
             "clf__n_estimators": [100, 300]},
        ),
    }


def tune(name, pipe, grid, X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=-1, refit=True)
    gs.fit(X, y)
    std = gs.cv_results_["std_test_score"][gs.best_index_]
    print(f"  {name:<20} CV ROC-AUC {gs.best_score_:.3f} ± {std:.3f}  best={gs.best_params_}")
    return gs.best_estimator_, gs.best_score_, std, gs.best_params_


def evaluate(model, X, y, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred),
        "Recall": recall_score(y, pred),
        "F1": f1_score(y, pred),
        "ROC-AUC": roc_auc_score(y, proba),
        "PR-AUC": average_precision_score(y, proba),
    }


def bootstrap_auc_ci(model, X, y, n: int = 1000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    proba = model.predict_proba(X)[:, 1]
    y = np.asarray(y)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        scores.append(roc_auc_score(y[idx], proba[idx]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
