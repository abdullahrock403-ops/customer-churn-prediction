"""Step 5: turn churn scores into a retention campaign that maximises profit.

Question answered: "Which customers should get a retention offer, and how much
money does that make compared with doing nothing or contacting everyone?"

Business model (every number is an explicit, editable assumption):
  - Each contacted customer costs OFFER_COST (incentive + contact cost),
    whether or not they would have churned.
  - A contacted customer who WOULD have churned accepts and stays with
    probability ACCEPT_RATE.
  - A saved customer is worth their MonthlyCharges x HORIZON_MONTHS of revenue.
  - Customers who would have stayed anyway bring no extra revenue when contacted.

  Expected profit of contacting customer i:
      churner     ->  ACCEPT_RATE * MonthlyCharges_i * HORIZON_MONTHS - OFFER_COST
      non-churner ->  - OFFER_COST

No-leakage protocol:
  1. Out-of-fold (5-fold CV) churn probabilities are computed on the TRAINING set.
  2. The decision threshold (and the best model) is chosen on those OOF scores only.
  3. The chosen threshold is applied once to the untouched TEST set and reported.

Run after train_compare.py:  python src/business_value.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from data_prep import ROOT, SEED, load_and_split
from plotting import INK, INK_2, MODEL_COLORS, SEQ_BLUE, plt

# ---- Business assumptions (edit these) -------------------------------------
OFFER_COST = 50.0      # USD per contacted customer
ACCEPT_RATE = 0.30     # share of would-be churners who accept the offer and stay
HORIZON_MONTHS = 12    # months of revenue kept per saved customer
# ---------------------------------------------------------------------------

THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.01), 2)
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
}
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"


def campaign(proba, y, monthly, threshold, cost=OFFER_COST, accept=ACCEPT_RATE,
             horizon=HORIZON_MONTHS) -> dict:
    """Expected outcome of contacting every customer with proba >= threshold."""
    y = np.asarray(y)
    monthly = np.asarray(monthly)
    target = np.asarray(proba) >= threshold
    caught = target & (y == 1)
    revenue = accept * horizon * monthly[caught].sum()
    spend = cost * target.sum()
    return {
        "threshold": float(threshold),
        "contacted": int(target.sum()),
        "contacted_pct": float(target.mean()),
        "churners_reached": int(caught.sum()),
        "churners_reached_pct": float(caught.sum() / max(y.sum(), 1)),
        "expected_saved": float(accept * caught.sum()),
        "revenue_saved": float(revenue),
        "campaign_cost": float(spend),
        "profit": float(revenue - spend),
        "roi": float((revenue - spend) / spend) if spend else 0.0,
    }


def profit_curve(proba, y, monthly, **kw) -> np.ndarray:
    return np.array([campaign(proba, y, monthly, t, **kw)["profit"] for t in THRESHOLDS])


def best_threshold(proba, y, monthly, **kw) -> tuple[float, float]:
    curve = profit_curve(proba, y, monthly, **kw)
    i = int(np.argmax(curve))
    return float(THRESHOLDS[i]), float(curve[i])


def oof_probabilities(model, X, y) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


def main():
    X_train, X_test, y_train, y_test = load_and_split(verbose=False)
    m_train, m_test = X_train["MonthlyCharges"].values, X_test["MonthlyCharges"].values
    print(f"Assumptions: offer cost ${OFFER_COST:.0f}, acceptance {ACCEPT_RATE:.0%}, "
          f"value = MonthlyCharges x {HORIZON_MONTHS} months\n")

    models = {n: joblib.load(ROOT / "models" / f) for n, f in MODEL_FILES.items()}
    oof, test_proba, chosen = {}, {}, {}
    for name, model in models.items():
        oof[name] = oof_probabilities(model, X_train, y_train)
        test_proba[name] = model.predict_proba(X_test)[:, 1]
        t, p = best_threshold(oof[name], y_train, m_train)
        chosen[name] = t
        print(f"  {name:<20} threshold chosen on train OOF = {t:.2f} "
              f"(OOF profit ${p:,.0f} on {len(y_train)} customers)")

    best_model = max(chosen, key=lambda n: best_threshold(oof[n], y_train, m_train)[1])
    print(f"\nModel selected on OOF profit: {best_model}")

    # ---- Test-set evaluation (threshold fixed beforehand) -------------------
    rows = []
    for name in models:
        r = campaign(test_proba[name], y_test, m_test, chosen[name])
        r_default = campaign(test_proba[name], y_test, m_test, 0.5)
        rows.append({"strategy": f"{name} @ profit threshold", **r})
        rows.append({"strategy": f"{name} @ 0.5", **r_default})
    rows.append({"strategy": "Contact everyone", **campaign(np.ones(len(y_test)), y_test, m_test, 0.5)})
    rows.append({"strategy": "Contact no one", **campaign(np.zeros(len(y_test)), y_test, m_test, 0.5)})

    # Random targeting with the same budget as the selected model (averaged)
    n_contact = rows[[r["strategy"] for r in rows].index(f"{best_model} @ profit threshold")]["contacted"]
    rng = np.random.default_rng(SEED)
    rand_profits = []
    for _ in range(1000):
        pick = np.zeros(len(y_test))
        pick[rng.choice(len(y_test), n_contact, replace=False)] = 1
        rand_profits.append(campaign(pick, y_test, m_test, 0.5)["profit"])
    rows.append({"strategy": f"Random {n_contact} customers (mean of 1000 draws)",
                 "threshold": np.nan, "contacted": n_contact,
                 "churners_reached": round(n_contact * float(np.mean(y_test))),
                 "campaign_cost": OFFER_COST * n_contact,
                 "profit": float(np.mean(rand_profits))})

    results = pd.DataFrame(rows)
    results.to_csv(REPORTS / "business_results.csv", index=False, float_format="%.4f")
    show = results[["strategy", "threshold", "contacted", "churners_reached",
                    "revenue_saved", "campaign_cost", "profit", "roi"]]
    print(f"\nTest set ({len(y_test)} customers, {int(y_test.sum())} churners):")
    print(show.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))

    # ---- Sensitivity: does the conclusion survive other assumptions? --------
    costs = [25, 50, 100, 150, 200]
    accepts = [0.10, 0.20, 0.30, 0.40, 0.50]
    grid = np.zeros((len(accepts), len(costs)))
    grid_05 = np.zeros_like(grid)
    thr_grid = np.zeros_like(grid)
    contacted_grid = np.zeros_like(grid)
    long_rows = []
    for i, a in enumerate(accepts):
        for j, c in enumerate(costs):
            t, _ = best_threshold(oof[best_model], y_train, m_train, cost=c, accept=a)
            thr_grid[i, j] = t
            res = campaign(test_proba[best_model], y_test, m_test, t, cost=c, accept=a)
            grid[i, j] = res["profit"]
            contacted_grid[i, j] = res["contacted"]
            grid_05[i, j] = campaign(test_proba[best_model], y_test, m_test, 0.5,
                                     cost=c, accept=a)["profit"]
            long_rows.append({"accept_rate": a, "offer_cost": c, "chosen_threshold": t,
                              "test_contacted": int(contacted_grid[i, j]),
                              "test_profit_chosen": grid[i, j],
                              "test_profit_at_0.5": grid_05[i, j],
                              "gain_vs_0.5": grid[i, j] - grid_05[i, j]})
    pd.DataFrame(long_rows).to_csv(REPORTS / "business_sensitivity.csv", index=False,
                                   float_format="%.2f")
    idx, cols = [f"{a:.0%}" for a in accepts], [f"${c}" for c in costs]
    print(f"\nSensitivity ({best_model}) - test profit with threshold chosen on train OOF "
          "(rows = acceptance, cols = offer cost):")
    print(pd.DataFrame(grid, idx, cols).round(0).to_string())
    print("\nChosen threshold:")
    print(pd.DataFrame(thr_grid, idx, cols).to_string())
    print("\nGain vs fixed 0.5 threshold ($):")
    print(pd.DataFrame(grid - grid_05, idx, cols).round(0).to_string())

    # ---- Figures ------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name in models:
        curve = profit_curve(test_proba[name], y_test, m_test)
        ax.plot(THRESHOLDS, curve / 1000, color=MODEL_COLORS[name], label=name)
        t = chosen[name]
        ax.plot(t, curve[np.where(THRESHOLDS == t)[0][0]] / 1000, "o", markersize=9,
                color=MODEL_COLORS[name], markeredgecolor="white", markeredgewidth=2,
                zorder=5)
    ax.axhline(0, color=INK_2, lw=1)
    ax.set_ylim(bottom=-3)
    ax.set_xlabel("Decision threshold (contact if churn probability ≥ threshold)")
    ax.set_ylabel("Expected profit on test set ($ thousands)")
    ax.set_title(f"Campaign profit vs threshold (offer ${OFFER_COST:.0f}, "
                 f"{ACCEPT_RATE:.0%} acceptance)\ndots = threshold chosen on training data",
                 fontsize=10)
    ax.legend(loc="upper right")
    fig.savefig(FIG / "10_profit_curve.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("b", SEQ_BLUE)
    im = ax.imshow(grid / 1000, cmap=cmap, aspect="auto")
    for (i, j), v in np.ndenumerate(grid):
        label = (f"${v / 1000:,.1f}k\nt={thr_grid[i, j]:.2f}" if contacted_grid[i, j] > 0
                 else "$0\n(skip)")
        ax.text(j, i, label, ha="center", va="center",
                fontsize=8, color="white" if v > grid.max() * 0.55 else INK)
    ax.set_xticks(range(len(costs)), [f"${c}" for c in costs])
    ax.set_yticks(range(len(accepts)), [f"{a:.0%}" for a in accepts])
    ax.set_xlabel("Offer cost per contacted customer")
    ax.set_ylabel("Offer acceptance rate")
    ax.grid(False)
    ax.set_title(f"Test profit under different assumptions ({best_model})\n"
                 "t = threshold chosen on training data; skip = no customer worth contacting",
                 fontsize=10)
    fig.colorbar(im, ax=ax, label="Profit ($ thousands)")
    fig.savefig(FIG / "11_profit_sensitivity.png")
    plt.close(fig)

    json.dump({"assumptions": {"offer_cost": OFFER_COST, "accept_rate": ACCEPT_RATE,
                               "horizon_months": HORIZON_MONTHS},
               "chosen_thresholds": chosen, "selected_model": best_model},
              open(REPORTS / "business_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
