"""Step 4: explain the XGBoost model with SHAP.

Outputs (reports/figures):
  06_shap_beeswarm.png      - global: every customer, every feature, direction of effect
  07_shap_importance.png    - global: mean |SHAP| grouped back to the original 19 features
  08_shap_dependence_*.png  - how tenure / monthly charges push risk up or down
  09_shap_waterfall_top.png - local: why the single highest-risk test customer was flagged
  reports/shap_importance.csv, reports/top10_high_risk.csv

Run after train_compare.py:  python src/explain_shap.py
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap

from data_prep import CATEGORICAL, NUMERIC, ROOT, load_and_split
from plotting import INK_2, MODEL_COLORS, plt

FIG = ROOT / "reports" / "figures"


def original_feature(name: str) -> str:
    """Map a one-hot column (e.g. 'Contract_Two year') back to 'Contract'."""
    for col in NUMERIC + sorted(CATEGORICAL, key=len, reverse=True):
        if name == col or name.startswith(col + "_"):
            return col
    return name


def main():
    X_train, X_test, y_train, y_test = load_and_split(verbose=False)
    pipe = joblib.load(ROOT / "models" / "xgboost.joblib")
    prep, model = pipe.named_steps["prep"], pipe.named_steps["clf"]

    names = list(prep.get_feature_names_out())
    Xt = pd.DataFrame(prep.transform(X_test), columns=names, index=X_test.index)
    Xbg = pd.DataFrame(prep.transform(X_train), columns=names).sample(300, random_state=0)

    explainer = shap.TreeExplainer(model, data=Xbg, model_output="probability")
    sv = explainer(Xt)  # SHAP values in probability units

    # 1. Beeswarm (global, directional)
    plt.figure()
    shap.plots.beeswarm(sv, max_display=15, show=False)
    plt.title("SHAP values - XGBoost (impact on churn probability)")
    plt.gcf().set_size_inches(9, 6.5)
    plt.savefig(FIG / "06_shap_beeswarm.png")
    plt.close()

    # 2. Importance grouped back to original features
    abs_mean = pd.Series(np.abs(sv.values).mean(0), index=names)
    grouped = abs_mean.groupby(original_feature).sum().sort_values()
    grouped.sort_values(ascending=False).to_csv(ROOT / "reports" / "shap_importance.csv",
                                                header=["mean_abs_shap"])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(grouped.index, grouped.values, color=MODEL_COLORS["XGBoost"], height=0.65)
    for i, v in enumerate(grouped.values):
        ax.text(v + 0.001, i, f"{v:.3f}", va="center", color=INK_2, fontsize=8)
    ax.set_xlabel("Mean |SHAP| (change in churn probability)")
    ax.set_title("Which customer attributes drive churn predictions")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "07_shap_importance.png")
    plt.close(fig)

    # 3. Dependence plots
    for feat, color_by in [("tenure", "Contract_Month-to-month"),
                           ("MonthlyCharges", "InternetService_Fiber optic")]:
        shap.plots.scatter(sv[:, feat], color=sv[:, color_by], show=False)
        plt.title(f"SHAP dependence: {feat} (colour = {color_by})")
        plt.gcf().set_size_inches(7.5, 4.5)
        plt.savefig(FIG / f"08_shap_dependence_{feat}.png")
        plt.close()

    # 4. Local explanation: highest-risk customer + top-10 table
    proba = pipe.predict_proba(X_test)[:, 1]
    order = np.argsort(-proba)
    top = order[0]
    shap.plots.waterfall(sv[top], max_display=12, show=False)
    plt.title(f"Why this customer was flagged (churn probability {proba[top]:.0%})")
    plt.gcf().set_size_inches(9, 6)
    plt.savefig(FIG / "09_shap_waterfall_top.png")
    plt.close()

    rows = []
    for i in order[:10]:
        contrib = pd.Series(sv.values[i], index=names).sort_values(ascending=False)
        reasons = ", ".join(f"{k} ({v:+.2f})" for k, v in contrib.head(3).items())
        r = X_test.iloc[i]
        rows.append({"test_row": int(X_test.index[i]), "churn_prob": round(float(proba[i]), 3),
                     "actual": int(y_test.iloc[i]), "Contract": r.Contract,
                     "InternetService": r.InternetService, "PaymentMethod": r.PaymentMethod,
                     "tenure": r.tenure, "MonthlyCharges": r.MonthlyCharges,
                     "top_3_reasons": reasons})
    top10 = pd.DataFrame(rows)
    top10.to_csv(ROOT / "reports" / "top10_high_risk.csv", index=False)

    print("Global SHAP importance (grouped):")
    print(grouped.sort_values(ascending=False).round(4).to_string())
    print("\nTop-10 high-risk test customers:")
    print(top10.drop(columns="top_3_reasons").to_string(index=False))
    print("\nReasons for #1:", top10.top_3_reasons[0])


if __name__ == "__main__":
    main()
