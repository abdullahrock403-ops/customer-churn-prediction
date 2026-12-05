"""Interactive churn-risk demo.

Score one customer, see WHY (SHAP), and get a contact / don't-contact decision
that follows the same profit rule as src/business_value.py.

Run locally:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import platform  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from business_value import (ACCEPT_RATE, HORIZON_MONTHS, OFFER_COST,  # noqa: E402
                            best_threshold, oof_probabilities)
from data_prep import CATEGORICAL, NUMERIC, load_and_split  # noqa: E402
from models import model_specs  # noqa: E402
from plotting import plt  # noqa: E402

st.set_page_config(page_title="Customer Churn Risk", page_icon="📉", layout="wide")

# ---- Options exactly as they appear in the dataset ------------------------
YES_NO = ["No", "Yes"]
ADDONS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
          "StreamingTV", "StreamingMovies"]
OPTIONS = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": YES_NO, "Partner": YES_NO, "Dependents": YES_NO,
    "PhoneService": YES_NO, "MultipleLines": YES_NO,
    "InternetService": ["DSL", "Fiber optic", "No"],
    **{a: YES_NO for a in ADDONS},
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": YES_NO,
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}
LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has partner",
    "Dependents": "Has dependents", "tenure": "Tenure (months)",
    "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract",
    "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
    "MonthlyCharges": "Monthly charges ($)", "TotalCharges": "Total charges ($)",
}


# ---- Model (trained once per server, cached) ------------------------------
ARTIFACTS = ROOT / "app" / "artifacts"


@st.cache_resource(show_spinner="Loading the model (one time only)...")
def load_model():
    X_train, X_test, y_train, y_test = load_and_split(verbose=False)
    if (ARTIFACTS / "xgboost.joblib").exists():
        # Exact model + OOF scores behind the reported results (see app/build_artifacts.py)
        pipe = joblib.load(ARTIFACTS / "xgboost.joblib")
        oof = np.load(ARTIFACTS / "oof_xgboost.npy")
        source = "published artifact"
    else:
        # Fallback: retrain with the tuned hyperparameters (may differ slightly by platform)
        params = json.load(open(ROOT / "reports" / "extra_results.json"))["best_params"]["XGBoost"]
        pipe = model_specs(y_train)["XGBoost"][0].set_params(**params)
        pipe.fit(X_train, y_train)
        oof = oof_probabilities(pipe, X_train, y_train)
        source = "retrained at start-up"
    test_proba = pipe.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, test_proba)
    ref_path = ARTIFACTS / "test_proba.npy"
    max_diff = (float(np.abs(test_proba - np.load(ref_path)).max())
                if ref_path.exists() else None)

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    # 100 rows = SHAP's own cap for interventional TreeExplainer; fixed seed keeps it deterministic
    background = pd.DataFrame(prep.transform(X_train), columns=names).sample(100, random_state=0)
    explainer = shap.TreeExplainer(clf, data=background, model_output="probability")
    return {"pipe": pipe, "oof": oof, "y_train": y_train.values,
            "m_train": X_train["MonthlyCharges"].values, "test_auc": test_auc,
            "explainer": explainer, "names": names, "X_test": X_test,
            "source": source, "max_diff": max_diff}


def threshold_for(m: dict, cost: float, accept: float, horizon: int) -> float:
    # Not cached on purpose: it takes milliseconds, and a cache keyed only on these
    # arguments would survive a model change on hot-reload and serve a stale threshold.
    t, _ = best_threshold(m["oof"], m["y_train"], m["m_train"],
                          cost=cost, accept=accept, horizon=horizon)
    return t


def similar_churn_rate(score: float, oof: np.ndarray, y: np.ndarray):
    """Observed churn rate among training customers with a similar OOF score."""
    width = 0.05
    while True:
        mask = np.abs(oof - score) <= width
        if mask.sum() >= 50 or width >= 0.5:
            return float(y[mask].mean()), int(mask.sum())
        width += 0.05


def original_feature(encoded_name: str) -> str:
    """Map a one-hot column (e.g. 'Contract_Two year') back to 'Contract'."""
    for col in NUMERIC + sorted(CATEGORICAL, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(col + "_"):
            return col
    return encoded_name


def readable(col: str, raw: pd.Series) -> str:
    """Plain-English description of this customer's value for one original column."""
    if col == "tenure":
        n = int(raw["tenure"])
        return f"Tenure: {n} month{'' if n == 1 else 's'}"
    if col == "MonthlyCharges":
        return f"Monthly charges: ${raw[col]:,.2f}"
    if col == "TotalCharges":
        return f"Total charges: ${raw[col]:,.2f}"
    return f"{LABELS[col]}: {raw[col]}"


# ---- Example customers -----------------------------------------------------
def load_example():
    kind = st.session_state["example"]
    m = load_model()
    X = m["X_test"]
    scores = m["pipe"].predict_proba(X)[:, 1]
    idx = {"Highest-risk test customer": int(np.argmax(scores)),
           "Lowest-risk test customer": int(np.argmin(scores)),
           "Random test customer": int(np.random.default_rng().integers(len(X)))}[kind]
    row = X.iloc[idx]
    for col in CATEGORICAL:
        val = row[col]
        if val in ("No phone service", "No internet service"):
            val = "No"
        st.session_state[col] = val
    st.session_state["tenure"] = int(row["tenure"])
    st.session_state["MonthlyCharges"] = float(row["MonthlyCharges"])
    st.session_state["TotalCharges"] = float(
        row["TotalCharges"] if pd.notna(row["TotalCharges"]) else 0.0)


DEFAULTS = {"gender": "Female", "SeniorCitizen": "No", "Partner": "No", "Dependents": "No",
            "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
            "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
            "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
            "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check", "tenure": 3, "MonthlyCharges": 80.0,
            "TotalCharges": 240.0}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

# ---- Sidebar: customer profile --------------------------------------------
with st.sidebar:
    st.header("Customer profile")
    st.selectbox("Load an example", ["Highest-risk test customer",
                                     "Lowest-risk test customer", "Random test customer"],
                 key="example")
    st.button("Load", on_click=load_example, width="stretch")

    st.subheader("Account")
    st.selectbox(LABELS["Contract"], OPTIONS["Contract"], key="Contract")
    st.number_input(LABELS["tenure"], min_value=0, max_value=72, step=1, key="tenure")
    st.number_input(LABELS["MonthlyCharges"], min_value=18.0, max_value=120.0, step=1.0,
                    key="MonthlyCharges")
    st.number_input(LABELS["TotalCharges"], min_value=0.0, max_value=9000.0, step=10.0,
                    key="TotalCharges",
                    help="Usually close to tenure × monthly charges.")
    st.selectbox(LABELS["PaymentMethod"], OPTIONS["PaymentMethod"], key="PaymentMethod")
    st.selectbox(LABELS["PaperlessBilling"], YES_NO, key="PaperlessBilling")

    st.subheader("Services")
    st.selectbox(LABELS["PhoneService"], YES_NO, key="PhoneService")
    st.selectbox(LABELS["MultipleLines"], YES_NO, key="MultipleLines",
                 disabled=st.session_state["PhoneService"] == "No")
    st.selectbox(LABELS["InternetService"], OPTIONS["InternetService"], key="InternetService")
    no_net = st.session_state["InternetService"] == "No"
    for a in ADDONS:
        st.selectbox(LABELS[a], YES_NO, key=a, disabled=no_net)

    st.subheader("Demographics")
    for c in ["gender", "SeniorCitizen", "Partner", "Dependents"]:
        st.selectbox(LABELS[c], OPTIONS[c], key=c)

# Build the model input exactly as the dataset encodes it
s = st.session_state
row = {c: s[c] for c in CATEGORICAL}
row.update({"tenure": s["tenure"], "MonthlyCharges": s["MonthlyCharges"],
            "TotalCharges": s["TotalCharges"]})
if s["PhoneService"] == "No":
    row["MultipleLines"] = "No phone service"
if s["InternetService"] == "No":
    for a in ADDONS:
        row[a] = "No internet service"
X_one = pd.DataFrame([row])[NUMERIC + CATEGORICAL]

# ---- Main panel -----------------------------------------------------------
st.title("Customer churn risk")
st.caption("Tuned XGBoost from the "
           "[customer-churn-prediction](https://github.com/abdullahrock403-ops/customer-churn-prediction)"
           " project, trained on the IBM Telco dataset.")

m = load_model()
score = float(m["pipe"].predict_proba(X_one)[:, 1][0])
rate, n_similar = similar_churn_rate(score, m["oof"], m["y_train"])

with st.expander("Campaign assumptions (used for the contact decision)", expanded=False):
    c1, c2, c3 = st.columns(3)
    cost = c1.number_input("Offer cost per customer ($)", 5.0, 500.0, float(OFFER_COST), 5.0)
    accept = c2.slider("Acceptance rate of would-be churners", 0.05, 0.90,
                       float(ACCEPT_RATE), 0.05)
    horizon = c3.slider("Months of revenue kept", 1, 36, int(HORIZON_MONTHS))
t = threshold_for(m, cost, accept, horizon)
contact = score >= t

k1, k2, k3 = st.columns(3)
k1.metric("Risk score", f"{score:.0%}")
k2.metric("Similar churned", f"{rate:.0%}",
          help=f"Observed churn among {n_similar} training customers whose out-of-fold "
               "score is close to this one. Use this as the probability estimate: the model "
               "is trained with class weights, so the raw score overstates churn.")
k3.metric("Send offer?", "Yes ✅" if contact else "No",
          help=f"Contact if risk score ≥ {t:.2f}. This threshold maximises expected campaign "
               "profit on training data under the assumptions above.")
st.caption(f"Profit-maximising threshold for these assumptions: **{t:.2f}** · "
           f"model test ROC-AUC: **{m['test_auc']:.3f}**")

# ---- Explanation -----------------------------------------------------------
st.subheader("Why this score?")
Xt = pd.DataFrame(m["pipe"].named_steps["prep"].transform(X_one), columns=m["names"])
sv = m["explainer"](Xt)[0]
raw = X_one.iloc[0]
# Sum one-hot pieces back into the customer's original attributes
contrib = pd.Series(sv.values, index=m["names"]).groupby(original_feature).sum()

left, right = st.columns([1, 1.4])
with left:
    up = contrib[contrib > 0.005].sort_values(ascending=False).head(4)
    down = contrib[contrib < -0.005].sort_values().head(4)
    st.markdown("**Raises risk**")
    st.markdown("\n".join(f"- {readable(c, raw)} (+{v * 100:.1f} pts)" for c, v in up.items())
                or "- nothing significant")
    st.markdown("**Lowers risk**")
    st.markdown("\n".join(f"- {readable(c, raw)} (−{abs(v) * 100:.1f} pts)"
                          for c, v in down.items())
                or "- nothing significant")
    st.caption(f"Average risk score across customers: {sv.base_values:.0%}. Each factor "
               "moves this customer's score up or down from that average (SHAP values).")
with right:
    shap.plots.waterfall(sv, max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(7, 4.8)
    st.pyplot(fig, clear_figure=True)
    plt.close("all")

st.divider()
with st.expander("Reproducibility"):
    match = m["max_diff"]
    status = ("✅ identical to the published results" if match is not None and match < 1e-6
              else "⚠️ differs from the published results" if match is not None
              else "no reference predictions found")
    st.markdown(
        f"- Model: **{m['source']}**, test predictions {status}"
        + (f" (max difference {match:.1e})" if match is not None else "") + "\n"
        f"- Test ROC-AUC: {m['test_auc']:.4f}\n"
        f"- Python {platform.python_version()} on {platform.system()} · "
        f"xgboost {xgboost.__version__} · scikit-learn {sklearn.__version__} · "
        f"shap {shap.__version__}")
st.caption("Demo for a portfolio project. The risk score supports decisions; it does not make "
           "them. The campaign economics are illustrative assumptions.")
