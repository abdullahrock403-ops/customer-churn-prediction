"""Campaign profit maths, checked against hand-computed values."""
import numpy as np
import pytest

from business_value import THRESHOLDS, best_threshold, campaign, profit_curve

# Four customers: scores, true outcome, monthly bill
PROBA = np.array([0.9, 0.7, 0.4, 0.1])
Y = np.array([1, 0, 1, 0])
MONTHLY = np.array([100.0, 50.0, 80.0, 30.0])
ECON = dict(cost=50.0, accept=0.5, horizon=12)


def test_contacting_top_customer_only():
    r = campaign(PROBA, Y, MONTHLY, 0.8, **ECON)
    # one churner reached: 0.5 * 12 * 100 = 600 revenue, 50 cost
    assert r["contacted"] == 1
    assert r["churners_reached"] == 1
    assert r["revenue_saved"] == pytest.approx(600.0)
    assert r["campaign_cost"] == pytest.approx(50.0)
    assert r["profit"] == pytest.approx(550.0)
    assert r["roi"] == pytest.approx(11.0)
    assert r["churners_reached_pct"] == pytest.approx(0.5)


def test_contacting_everyone():
    r = campaign(PROBA, Y, MONTHLY, 0.0, **ECON)
    # churners: 0.5 * 12 * (100 + 80) = 1080; cost 4 * 50 = 200
    assert r["contacted"] == 4
    assert r["profit"] == pytest.approx(880.0)


def test_contacting_no_one_is_zero():
    r = campaign(PROBA, Y, MONTHLY, 0.95, **ECON)
    assert r["contacted"] == 0
    assert r["profit"] == 0.0
    assert r["roi"] == 0.0  # no division by zero


def test_threshold_is_inclusive():
    assert campaign(PROBA, Y, MONTHLY, 0.7, **ECON)["contacted"] == 2


def test_best_threshold_finds_the_optimum():
    # Contacting customer 2 (non-churner, 0.7) costs 50, so the best cut skips them
    # but includes customer 3 (churner, 0.4): profit 550 - 50 + (480 - 50) = 930
    t, profit = best_threshold(PROBA, Y, MONTHLY, **ECON)
    assert profit == pytest.approx(930.0)
    assert 0.1 < t <= 0.4
    assert campaign(PROBA, Y, MONTHLY, t, **ECON)["profit"] == pytest.approx(profit)


def test_unprofitable_offer_contacts_no_one():
    # Saving a churner is worth 0.1 * 1 * 100 = 10 < 50 cost
    t, profit = best_threshold(PROBA, Y, MONTHLY, cost=50, accept=0.1, horizon=1)
    assert profit == 0.0
    assert campaign(PROBA, Y, MONTHLY, t, cost=50, accept=0.1, horizon=1)["contacted"] == 0


def test_profit_curve_matches_campaign():
    curve = profit_curve(PROBA, Y, MONTHLY, **ECON)
    assert len(curve) == len(THRESHOLDS)
    for i in [0, 25, 50, 75, 100]:
        expected = campaign(PROBA, Y, MONTHLY, THRESHOLDS[i], **ECON)["profit"]
        assert curve[i] == pytest.approx(expected)
