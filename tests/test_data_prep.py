"""Data cleaning, splitting and leak-free preprocessing."""
import numpy as np
import pandas as pd
import pytest

from data_prep import CATEGORICAL, NUMERIC, TARGET, build_preprocessor, clean, load_raw


def test_raw_dataset_is_the_expected_file():
    raw = load_raw()
    assert raw.shape == (7043, 21)
    assert raw["customerID"].is_unique


def test_clean_fixes_known_problems():
    raw = load_raw()
    df = clean(raw, verbose=False)
    assert "customerID" not in df.columns
    # TotalCharges arrives as text; 11 brand-new customers have a blank value
    assert not pd.api.types.is_numeric_dtype(raw["TotalCharges"])
    assert pd.api.types.is_float_dtype(df["TotalCharges"])
    assert df["TotalCharges"].isna().sum() == 11
    assert (df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all()
    # 22 exact duplicate rows are removed
    assert len(df) == 7043 - 22
    assert not df.duplicated().any()
    # Target is 0/1 with the known ~26.4% churn rate
    assert set(df[TARGET].unique()) == {0, 1}
    assert abs(df[TARGET].mean() - 0.264) < 0.001


def test_clean_does_not_modify_its_input():
    raw = load_raw()
    before = raw.copy()
    clean(raw, verbose=False)
    pd.testing.assert_frame_equal(raw, before)


def test_split_is_stratified_disjoint_and_reproducible(split):
    X_train, X_test, y_train, y_test = split
    assert (len(X_train), len(X_test)) == (5616, 1405)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.005
    assert list(X_train.columns) == NUMERIC + CATEGORICAL

    from data_prep import load_and_split
    X_train2, X_test2, _, _ = load_and_split(verbose=False)
    assert X_train.index.equals(X_train2.index)
    assert X_test.index.equals(X_test2.index)


def test_preprocessor_learns_from_training_data_only(split):
    X_train, X_test, _, _ = split
    prep = build_preprocessor(scale=False).fit(X_train)
    imputer = prep.named_transformers_["num"].named_steps["impute"]
    expected = X_train[NUMERIC].median().values
    np.testing.assert_allclose(imputer.statistics_, expected)
    # A missing value in new data is filled with the TRAINING median
    row = X_test.iloc[[0]].copy()
    row["TotalCharges"] = np.nan
    out = prep.transform(row)
    col = list(prep.get_feature_names_out()).index("TotalCharges")
    assert out[0, col] == X_train["TotalCharges"].median()


def test_preprocessor_handles_unseen_category(split):
    X_train, X_test, _, _ = split
    prep = build_preprocessor().fit(X_train)
    row = X_test.iloc[[0]].copy()
    row["PaymentMethod"] = "Crypto"  # never seen in training
    with pytest.warns(UserWarning, match="unknown categories"):
        out = prep.transform(row)
    assert np.isfinite(out).all()
