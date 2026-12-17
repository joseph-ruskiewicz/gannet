"""ARIMA with external predictors, including reusable fits."""

import numpy as np
import pytest

import gannet_ts as gt


def data():
    rng = np.random.default_rng(1729)
    x = rng.normal(size=(84, 2))
    errors = rng.normal(scale=0.25, size=80)
    for i in range(1, 80):
        errors[i] += 0.7 * errors[i - 1]
    return 5 + x[:80] @ [2, -3] + errors, x[:80], x[80:]


def test_reuse_fit_and_change_future_schedule():
    y, x, future = data()
    model = gt.Model("arima", order=(1, 0, 0))
    fit = gt.fit(y, model, predictors=x)
    assert fit.params["order"] == [1, 0, 0]
    np.testing.assert_allclose(fit.params["beta"], [2, -3], atol=0.15)
    assert len(fit.params["beta_se"]) == 2
    np.testing.assert_allclose(fit.fitted + fit.residuals, y)
    fc = fit.forecast(4, future_predictors=future, level=80)
    direct = gt.forecast(y, 4, model, predictors=x, future_predictors=future, level=80)
    for name in ("mean", "lower", "upper"):
        np.testing.assert_allclose(getattr(fc, name), getattr(direct, name))
    changed = fit.forecast(2, future_predictors=future[:2] + [0, 1])
    np.testing.assert_allclose(changed.mean - fc.mean[:2], fit.params["beta"][1])


@pytest.mark.parametrize("seasonal_order", [None, (1, 0, 0, 4)])
def test_vector_predictor_and_intervals_match_polars(seasonal_order):
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    y, x, future = data()
    opts = dict(
        order=(1, 1, 1), seasonal_order=seasonal_order, level=90, include_constant=False
    )
    fc = gt.arima_forecast(
        y, 4, predictors=x[:, 0], future_predictors=future[:, 0], **opts
    )
    frame = pl.DataFrame({"y": y, "x": x[:, 0]})
    result = frame.select(
        gp.arima_forecast(
            "y",
            steps=4,
            predictors=["x"],
            future_predictors=pl.DataFrame({"x": future[:, 0]}),
            **opts,
        )
    ).to_series()
    for name in ("mean", "lower", "upper"):
        np.testing.assert_allclose(
            getattr(fc, name), result.struct.field(name).to_numpy()
        )


def test_predictor_validation():
    y, x, future = data()
    opts = dict(order=(1, 0, 0))
    for partial in (dict(predictors=x), dict(future_predictors=future)):
        with pytest.raises(ValueError, match="go together"):
            gt.arima_forecast(y, 4, **opts, **partial)
    for invalid, message in [
        (x[:-1], "80 rows"),
        (x[:, :0], "one column"),
        (x * np.nan, "non-finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            gt.fit(y, "arima", predictors=invalid, **opts)
    with pytest.raises(ValueError, match="arima"):
        gt.fit(y, "naive", predictors=x)
    fit = gt.fit(y, "arima", predictors=x, **opts)
    for invalid, message in [
        (None, "columns"),
        (future[:, 0], "columns"),
        (future[:-1], "4 rows"),
        (future * np.inf, "non-finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit.forecast(4, future_predictors=invalid)
    with pytest.raises(ValueError, match="columns"):
        gt.fit(y, "arima", **opts).forecast(4, future_predictors=future)
