"""Accuracy metrics, checked against scikit-learn and the formulas."""

import numpy as np
import pytest
from sklearn import metrics as skm

import gannet_ts as gt


@pytest.fixture(scope="module")
def scored(monthly):
    rng = np.random.default_rng(5)
    train, actual = monthly[:216], monthly[216:]
    forecast = actual + rng.normal(size=24)
    lower, upper = forecast - 1.5, forecast + 1.5
    return train, actual, forecast, lower, upper


def test_point_metrics_match_sklearn(scored):
    _, a, f, _, _ = scored
    assert gt.mae(a, f) == pytest.approx(skm.mean_absolute_error(a, f))
    assert gt.mse(a, f) == pytest.approx(skm.mean_squared_error(a, f))
    assert gt.rmse(a, f) == pytest.approx(skm.root_mean_squared_error(a, f))
    # gannet reports percentages. scikit-learn reports fractions.
    assert gt.mape(a, f) == pytest.approx(100 * skm.mean_absolute_percentage_error(a, f))
    assert gt.r2_score(a, f) == pytest.approx(skm.r2_score(a, f))
    assert gt.pinball_loss(a, f, 0.9) == pytest.approx(skm.mean_pinball_loss(a, f, alpha=0.9))
    assert gt.smape(a, f) == pytest.approx(
        100 * np.mean(2 * np.abs(a - f) / (np.abs(a) + np.abs(f)))
    )


def test_scaled_metrics_match_the_definitions(scored):
    train, a, f, _, _ = scored
    for period in (1, 12):
        scale = np.mean(np.abs(train[period:] - train[:-period]))
        assert gt.mase(a, f, train, period=period) == pytest.approx(np.mean(np.abs(a - f)) / scale)
        scale = np.mean((train[period:] - train[:-period]) ** 2)
        assert gt.rmsse(a, f, train, period=period) == pytest.approx(
            np.sqrt(np.mean((a - f) ** 2) / scale)
        )


def test_interval_metrics_match_the_definitions(scored):
    _, a, _, lo, hi = scored
    inside = (a >= lo) & (a <= hi)
    assert 0 < inside.mean() < 1
    assert gt.coverage(a, lo, hi) == pytest.approx(inside.mean())
    alpha = 0.1
    want = (hi - lo) + (2 / alpha) * np.maximum(lo - a, 0) + (2 / alpha) * np.maximum(a - hi, 0)
    assert gt.winkler_score(a, lo, hi, level=90) == pytest.approx(want.mean())


def test_metrics_check_their_inputs(scored):
    _, a, f, _, _ = scored
    with pytest.raises(ValueError):
        gt.mae(a, f[:-1])
    with pytest.raises(ValueError):
        gt.pinball_loss(a, f, 1.5)
    with pytest.raises(ValueError):
        gt.winkler_score(a, f, f, level=0.95 * 200)
