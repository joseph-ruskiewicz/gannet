"""Predictor order, validation and grouped schedules across forecast APIs."""

import numpy as np
import pytest

import gannet_ts as gt

pl = pytest.importorskip("polars")
import gannet_ts.polars as gp


def history():
    t = np.arange(48)
    x = pl.DataFrame({"promo": t % 5, "price": t % 7})
    return 3 * (t % 5) - 2 * (t % 7) + np.sin(t), x


@pytest.mark.parametrize("model, opts", [
    ("arima", {"order": (0, 0, 0)}),
    ("lag_regression", {"lags": [1, 2]}),
])
def test_named_order_and_group_schedules(model, opts, tmp_path):
    y, x = history()
    fit = gt.fit(y, model, predictors=x, **opts)
    path = tmp_path / "model.gnt"
    fit.save(path)
    fit = gt.load_model(path, trusted=True)
    frame = x.with_columns(y=y)
    stores = pl.concat([frame.with_columns(shop=pl.lit(k)) for k in ("a", "b")])
    future = pl.DataFrame({"shop": ["b", "a"] * 2, "price": [0, 3, 2, 1], "promo": [1, 2, 0, 4]})
    args = dict(steps=2, predictors=x.columns, future_predictors=future, group_by="shop", **opts)
    with pytest.raises(ValueError, match="per group"):
        gp.forecast("y", model, **{**args, "future_predictors": future.head(3)})
    for expr in [gp.forecast("y", model, **args), getattr(gp, model + "_forecast")("y", **args)]:
        out = stores.lazy().group_by("shop").agg(expr.alias("fc")).explode("fc").unnest("fc").collect()
        for key in ("a", "b"):
            schedule = future.filter(pl.col("shop") == key).drop("shop")
            expected = gt.forecast(y, 2, model, predictors=x.to_numpy(),
                                   future_predictors=schedule.select(x.columns).to_numpy(), **opts)
            actual = fit.forecast(2, future_predictors=schedule)
            for field in ("mean", "lower", "upper"):
                np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))
                np.testing.assert_allclose(out.filter(pl.col("shop") == key)[field], getattr(expected, field))
    with pytest.raises(ValueError, match="price"):
        fit.forecast(2, future_predictors=future.head(2).drop("price"))


def test_lag_named_and_invalid_inputs():
    y, x = history()
    fit = gt.lag_regression(y, lags=[1], predictors=x)
    future = x.tail(3)
    expected = fit.forecast(future_predictors=future.to_numpy())
    np.testing.assert_allclose(fit.forecast(future_predictors=future.select("price", "promo")).mean,
                               expected.mean)
    for bad in (np.empty((len(y), 0)), np.r_[np.nan, y[1:]], np.r_[np.inf, y[1:]]):
        with pytest.raises(ValueError):
            gt.lag_regression(y, lags=[1], predictors=bad)
    for bad in (["promo", "promo"], [], [1]):
        with pytest.raises(ValueError, match="distinct"):
            gp.lag_regression_forecast("y", lags=[1], steps=3, predictors=bad, future_predictors=future)
    with pytest.raises(ValueError, match="missing"):
        gp.lag_regression_forecast("y", lags=[1], steps=3, predictors="unknown", future_predictors=future)


@pytest.mark.parametrize("bad", [None, np.nan, np.inf, -np.inf])
def test_lag_schedule_requires_finite_values(bad):
    y, x = history()
    future = pl.DataFrame({"promo": [1., bad]})
    with pytest.raises(ValueError, match="finite"):
        gp.lag_regression_forecast("y", lags=[1], steps=2, predictors="promo", future_predictors=future)
    fit = gt.fit(y, "lag_regression", lags=[1], predictors={"promo": x["promo"]})
    with pytest.raises(ValueError, match="finite"):
        fit.forecast(2, future_predictors=future)


def test_lag_coefficient_names_are_unique_and_keep_legacy_keys():
    y, x = history()
    fit = gt.lag_regression(y, lags=[1], predictors=x.rename({"promo": "lag_1"}))
    assert len(fit.coefficients) == 3
    with pytest.warns(DeprecationWarning):
        legacy = gt.lag_regression(y, lags=[1], exog=x)
    assert set(legacy.coefficients) == {"lag_1", "exog_0", "exog_1"}
