"""Data loading and cleaning for the Telco Customer Churn dataset.

Cleaning steps (mirrors and tightens the paper's Table 4):
  1. Drop customerID (identifier, no predictive signal).
  2. TotalCharges is stored as text; 11 new customers (tenure = 0) have a blank
     value. Convert to numeric; the blanks become NaN and are imputed with the
     median *inside the pipeline*, so the median is learned on training data only.
  3. Target Churn Yes/No -> 1/0.
  4. Remove exact duplicate rows (if any).
  5. Stratified 80/20 train/test split, seed 123 (same as the paper).

Encoding (one-hot for categoricals, scaling for numerics) lives in
`build_preprocessor()` so it is fitted on the training fold only - no leakage.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "telco_churn.csv"
SEED = 123

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    df = df.copy()
    log = []

    df = df.drop(columns=["customerID"])
    log.append("dropped customerID")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    n_blank = int(df["TotalCharges"].isna().sum())
    log.append(f"TotalCharges: {n_blank} blank values -> NaN (median-imputed in pipeline)")

    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"removed {n_dup} exact duplicate rows")

    if verbose:
        print("Cleaning log:")
        for line in log:
            print("  -", line)
        print(f"  final shape: {df.shape}, churn rate: {df[TARGET].mean():.1%}")
    return df


def split(df: pd.DataFrame, test_size: float = 0.2):
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def build_preprocessor(scale: bool = True) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def load_and_split(verbose: bool = True):
    return split(clean(load_raw(), verbose=verbose))
