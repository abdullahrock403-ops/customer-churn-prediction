"""Step 1-3: clean data, tune & compare LR / RF / XGBoost, save metrics and figures.

Run:  python src/train_compare.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

from data_prep import ROOT, SEED, clean, load_raw, load_and_split, NUMERIC, CATEGORICAL, TARGET
from models import bootstrap_auc_ci, evaluate, model_specs, tune
from plotting import INK, INK_2, MODEL_COLORS, SEQ_BLUE, plt

OUT = ROOT / "reports"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)


def eda_figures(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, col in zip(axes, ["Contract", "InternetService", "PaymentMethod"]):
        rate = df.groupby(col)[TARGET].mean().sort_values()
        ax.barh(rate.index, rate.values, color=MODEL_COLORS["Logistic Regression"], height=0.6)
        for i, v in enumerate(rate.values):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", color=INK_2, fontsize=9)
        ax.set_xlim(0, 0.6)
        ax.set_title(f"Churn rate by {col}")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "01_churn_rate_by_segment.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.arange(0, 75, 6)
    df["tenure_bin"] = pd.cut(df["tenure"], bins, right=False)
    rate = df.groupby("tenure_bin", observed=True)[TARGET].mean()
    ax.plot(bins[:-1] + 3, rate.values, marker="o", markersize=6,
            color=MODEL_COLORS["Logistic Regression"])
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Churn falls sharply with tenure")
    fig.savefig(FIG / "02_churn_vs_tenure.png")
    plt.close(fig)
    df = df.drop(columns="tenure_bin")


def comparison_figures(results: pd.DataFrame, models: dict, X_test, y_test):
    # Grouped bar chart of test metrics
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    w = 0.26
    x = np.arange(len(metrics))
    for i, name in enumerate(results.index):
        vals = results.loc[name, metrics].values
        ax.bar(x + (i - 1) * w, vals, w - 0.02, color=MODEL_COLORS[name], label=name)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.set_title("Test-set performance (held-out 20%, threshold 0.5)", pad=28)
    fig.savefig(FIG / "03_model_comparison.png")
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, m in models.items():
        fpr, tpr, _ = roc_curve(y_test, m.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, color=MODEL_COLORS[name],
                label=f"{name} (AUC {results.loc[name, 'ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK_2)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "04_roc_curves.png")
    plt.close(fig)

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (name, m) in zip(axes, models.items()):
        cm = confusion_matrix(y_test, m.predict(X_test))
        ax.imshow(cm, cmap=plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQ_BLUE))
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, f"{v}", ha="center", va="center", fontsize=13,
                    color="white" if v > cm.max() * 0.5 else INK)
        ax.set_xticks([0, 1], ["Stay", "Churn"])
        ax.set_yticks([0, 1], ["Stay", "Churn"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(FIG / "05_confusion_matrices.png")
    plt.close(fig)


def leakage_experiment(df: pd.DataFrame, best_params: dict) -> dict:
    """Show why balancing BEFORE the split inflates scores.

    The paper balanced the data with ROSE. If oversampling happens before the
    train/test split, copies of the same churner land in both sets and the model
    is graded on customers it has already memorised.
    """
    from xgboost import XGBClassifier
    from sklearn.pipeline import Pipeline
    from data_prep import build_preprocessor

    churn = df[df[TARGET] == 1]
    stay = df[df[TARGET] == 0]
    over = churn.sample(len(stay), replace=True, random_state=SEED)
    balanced = pd.concat([stay, over]).sample(frac=1, random_state=SEED)
    X, y = balanced[NUMERIC + CATEGORICAL], balanced[TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    params = {k.replace("clf__", ""): v for k, v in best_params.items()}
    # deep trees memorise duplicated rows most visibly
    params.update(max_depth=10, n_estimators=300)
    pipe = Pipeline([("prep", build_preprocessor(scale=False)),
                     ("clf", XGBClassifier(subsample=0.8, colsample_bytree=0.8,
                                           eval_metric="logloss", random_state=SEED, **params))])
    pipe.fit(Xtr, ytr)
    return evaluate(pipe, Xte, yte)


def main():
    df = clean(load_raw())
    eda_figures(df.copy())
    X_train, X_test, y_train, y_test = load_and_split(verbose=False)
    print(f"Train {len(X_train)}  Test {len(X_test)}  (churn rate {y_train.mean():.1%})\n")

    print("Hyperparameter tuning (5-fold stratified CV, ROC-AUC):")
    models, rows, best_params = {}, {}, {}
    for name, (pipe, grid) in model_specs(y_train).items():
        est, cv_mean, cv_std, params = tune(name, pipe, grid, X_train, y_train)
        models[name] = est
        best_params[name] = params
        m = evaluate(est, X_test, y_test)
        lo, hi = bootstrap_auc_ci(est, X_test, y_test)
        rows[name] = {"CV ROC-AUC": cv_mean, "CV std": cv_std, **m,
                      "AUC 95% CI": f"[{lo:.3f}, {hi:.3f}]"}
        joblib.dump(est, ROOT / "models" / f"{name.lower().replace(' ', '_')}.joblib")

    results = pd.DataFrame(rows).T
    num_cols = [c for c in results.columns if c != "AUC 95% CI"]
    results[num_cols] = results[num_cols].astype(float)
    results.to_csv(OUT / "metrics.csv", float_format="%.4f")
    print("\nTest-set results:")
    print(results.round(3).to_string())

    comparison_figures(results, models, X_test, y_test)

    leak = leakage_experiment(df, best_params["XGBoost"])
    print("\nLeakage check - XGBoost when oversampling is done BEFORE the split:")
    print("  " + "  ".join(f"{k} {v:.3f}" for k, v in leak.items()))
    json.dump({"leaky_xgboost": leak, "best_params": best_params},
              open(OUT / "extra_results.json", "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
