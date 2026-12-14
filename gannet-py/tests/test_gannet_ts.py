import datetime as dt
import math

import numpy as np
import polars as pl
import pytest

import gannet_ts as gt
import gannet_ts.polars as gp


def monthly(n=72, level=100.0):
    """A trending series with a 12-month cycle and a little noise."""
    t = np.arange(n)
    noise = ((t * 7919) % 13 - 6) / 10.0
    return level + 0.5 * t + 8.0 * np.sin(2 * math.pi * t / 12) + noise


def frame(stores=("A", "B"), n=72):
    months = pl.date_range(dt.date(2020, 1, 1), dt.date(2020, 1, 1), "1mo", eager=True)
    months = pl.date_range(
        dt.date(2020, 1, 1), months[0] + dt.timedelta(days=31 * n), "1mo", eager=True
    )[:n]
    parts = [
        pl.DataFrame({"store": s, "month": months, "sales": monthly(n, 100.0 * (i + 1))})
        for i, s in enumerate(stores)
    ]
    return pl.concat(parts)


# ---- NumPy functions -----------------------------------------------------


def test_forecast_shapes_and_order():
    f = gt.auto_arima_forecast(monthly(), 12, period=12)
    assert f.mean.shape == f.lower.shape == f.upper.shape == (12,)
    assert np.all(f.lower < f.mean) and np.all(f.mean < f.upper)
    # The series climbs about 6 a year, so next year sits above last year.
    assert f.mean.mean() > monthly()[-12:].mean()


def test_seasonal_naive_repeats_last_season():
    y = monthly()
    f = gt.seasonal_naive_forecast(y, 18, period=12)
    np.testing.assert_array_equal(f.mean[:12], y[-12:])
    np.testing.assert_array_equal(f.mean[12:], y[-12:-6])
    wide = gt.seasonal_naive_forecast(y, 3, period=12, level=99)
    assert np.all(wide.upper - wide.lower > f.upper[:3] - f.lower[:3])


def test_stl_reconstructs():
    y = monthly()
    d = gt.stl(y, 12)
    np.testing.assert_allclose(d.trend + d.seasonal + d.residual, y, atol=1e-9)


def test_adf():
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(size=500))
    noise = rng.normal(size=500)
    assert not gt.adf(walk).reject_unit_root
    r = gt.adf(noise)
    assert r.reject_unit_root and r.p_value < 0.01
    assert r.critical_values["1%"] < r.critical_values["5%"] < r.critical_values["10%"]


def test_accepts_lists_and_other_dtypes():
    y = monthly()
    a = gt.seasonal_naive_forecast(list(y), 4, period=12)
    b = gt.seasonal_naive_forecast(y.astype(np.float32).astype(np.float64)[::1], 4, period=12)
    np.testing.assert_allclose(a.mean, b.mean, rtol=1e-6)
    ints = gt.seasonal_naive_forecast(np.arange(30), 2, period=5)
    np.testing.assert_array_equal(ints.mean, [25.0, 26.0])


def test_errors_are_value_errors():
    with pytest.raises(ValueError, match="too short"):
        gt.seasonal_naive_forecast([1.0, 2.0], 3, period=12)
    with pytest.raises(ValueError, match="level"):
        gt.seasonal_naive_forecast(monthly(), 3, period=12, level=120)
    with pytest.raises(ValueError, match="one-dimensional"):
        gt.stl(np.zeros((4, 4)), 2)
    with pytest.raises(ValueError, match="non-finite"):
        gt.stl([1.0, float("nan")] * 20, 4)


# ---- Polars expressions --------------------------------------------------


def test_grouped_forecast_with_dates():
    df = frame()
    out = (
        df.lazy()
        .group_by("store")
        .agg(gp.auto_arima_forecast("sales", by="month", every="1mo", period=12, steps=6).alias("fc"))
        .explode("fc")
        .unnest("fc")
        .sort("store", "month")
        .collect()
    )
    assert out.columns == ["store", "month", "mean", "lower", "upper"]
    assert out.schema["month"] == pl.Date
    assert out.height == 12
    a = out.filter(pl.col("store") == "A")
    assert a["month"].to_list() == [dt.date(2026, m, 1) for m in range(1, 7)]
    # Each group matches the plain function on that group's values.
    want = gt.auto_arima_forecast(df.filter(pl.col("store") == "A")["sales"], 6, period=12)
    np.testing.assert_allclose(a["mean"], want.mean)
    np.testing.assert_allclose(a["upper"], want.upper)


def test_by_sorts_rows():
    df = frame(stores=("A",))
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=1)
    expr = gp.seasonal_naive_forecast("sales", by="month", every="1mo", period=12, steps=12)
    got = shuffled.select(expr.alias("fc")).unnest("fc")
    np.testing.assert_array_equal(got["mean"], df["sales"][-12:])
    assert got["month"][0] == dt.date(2026, 1, 1)


def test_without_by_uses_a_step_counter():
    df = frame(stores=("A",))
    got = df.select(gp.seasonal_naive_forecast("sales", period=12, steps=3).alias("fc")).unnest("fc")
    assert got.columns == ["step", "mean", "lower", "upper"]
    assert got["step"].to_list() == [1, 2, 3]


def test_gaps_and_duplicates_are_errors():
    df = frame(stores=("A",))
    expr = gp.seasonal_naive_forecast("sales", by="month", every="1mo", period=12, steps=3)
    holed = df.filter(pl.col("month") != dt.date(2022, 5, 1))
    with pytest.raises(pl.exceptions.ComputeError, match="not regular.*2022-04-01.*2022-05-01.*2022-06-01"):
        holed.select(expr)
    doubled = pl.concat([df, df.head(1)])
    with pytest.raises(pl.exceptions.ComputeError, match="more than once"):
        doubled.select(expr)
    with pytest.raises(pl.exceptions.ComputeError, match="nulls"):
        df.with_columns(pl.when(pl.col("sales") > 110).then(pl.col("sales")).alias("sales")).select(expr)


def test_datetime_axis():
    n = 96
    start = dt.datetime(2026, 3, 1)
    df = pl.DataFrame(
        {
            "ts": [start + dt.timedelta(minutes=15 * i) for i in range(n)],
            "load": monthly(n),
        }
    )
    got = df.select(
        gp.seasonal_naive_forecast("load", by="ts", every="15m", period=4, steps=2).alias("fc")
    ).unnest("fc")
    assert got["ts"].to_list() == [start + dt.timedelta(minutes=15 * (n + k)) for k in range(2)]
    assert got.schema["ts"] == df.schema["ts"]


def test_stl_over_groups_keeps_row_order():
    df = frame().sample(fraction=1.0, shuffle=True, seed=3)
    out = df.with_columns(
        gp.stl("sales", by="month", every="1mo", period=12).over("store").alias("stl")
    ).unnest("stl")
    assert out.height == df.height
    assert out["month"].to_list() == df["month"].to_list()
    np.testing.assert_allclose(out["trend"] + out["seasonal"] + out["residual"], out["sales"], atol=1e-9)
    # Same numbers as decomposing the sorted group directly.
    a = out.filter(pl.col("store") == "A").sort("month")
    want = gt.stl(frame(stores=("A",))["sales"], 12)
    np.testing.assert_allclose(a["trend"], want.trend)


def test_adf_per_group():
    rng = np.random.default_rng(0)
    df = pl.DataFrame(
        {
            "id": ["walk"] * 400 + ["noise"] * 400,
            "y": np.concatenate([np.cumsum(rng.normal(size=400)), rng.normal(size=400)]),
        }
    )
    out = df.group_by("id").agg(gp.adf("y").alias("adf")).unnest("adf").sort("id")
    assert out.columns == ["id", "statistic", "p_value", "lags_used", "reject_unit_root"]
    assert out["reject_unit_root"].to_list() == [True, False]


def test_argument_checks():
    with pytest.raises(ValueError, match="needs `by`"):
        gp.adf("y", every="1d")
    with pytest.raises(ValueError, match="needs `every`"):
        gp.auto_arima_forecast("y", by="t", steps=3)


# ---- period detection and OCSB -------------------------------------------


def seasonal_walk(n=120, m=4):
    """Each point adds a shock to the value one season before."""
    y = np.zeros(n)
    x = 1
    for t in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        y[t] = (y[t - m] if t >= m else 0.0) + x / 2147483648.0 - 0.5
    return y


def test_detect_period():
    assert gt.detect_period(monthly(240)) == 12
    assert gt.detect_period(monthly(240), max_period=8) is None
    assert gt.detect_period(np.arange(100.0)) is None


def test_ocsb():
    r = gt.ocsb(seasonal_walk(), 4)
    # Reference values from tests/golden/ocsb_reference.py in the crate.
    assert r.statistic == pytest.approx(0.2881153889220932, abs=1e-8)
    assert r.critical_5pct == pytest.approx(-1.8926999246557656)
    assert r.lags_used == 0
    assert r.seasonal_unit_root
    with pytest.raises(ValueError, match="period"):
        gt.ocsb(seasonal_walk(), 1)


def test_detect_period_per_group():
    df = frame(n=240).sample(fraction=1.0, shuffle=True, seed=3)
    out = df.group_by("store").agg(gp.detect_period("sales", by="month", every="1mo").alias("m"))
    assert out.schema["m"] == pl.UInt32
    assert out["m"].to_list() == [12, 12]
    # Broadcast back to the rows with `over`.
    wide = df.with_columns(gp.detect_period("sales", by="month").over("store").alias("m"))
    assert wide["m"].unique().to_list() == [12]


def test_detect_period_is_null_when_nothing_repeats():
    df = pl.DataFrame({"y": np.arange(100.0)})
    assert df.select(gp.detect_period("y"))["y"].to_list() == [None]


def test_ocsb_per_group():
    walk = seasonal_walk()
    df = pl.DataFrame({"g": ["a"] * 120 + ["b"] * 120, "y": np.concatenate([walk, walk[::-1]])})
    out = df.group_by("g", maintain_order=True).agg(gp.ocsb("y", period=4).alias("t")).unnest("t")
    assert out.columns == ["g", "statistic", "critical_5pct", "lags_used", "seasonal_unit_root"]
    assert out["statistic"][0] == pytest.approx(gt.ocsb(walk, 4).statistic)
    assert out["statistic"][1] == pytest.approx(gt.ocsb(walk[::-1], 4).statistic)


def _regression_data(n=80):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 3))
    y = 1.5 + x @ np.array([2.0, 0.0, -1.0]) + 0.1 * rng.normal(size=n)
    return y, x


def test_linear_regression_matches_numpy():
    y, x = _regression_data()
    fit = gt.linear_regression(y, x)
    design = np.column_stack([np.ones(len(y)), x])
    want, *_ = np.linalg.lstsq(design, y, rcond=None)
    assert fit.intercept == pytest.approx(want[0], abs=1e-10)
    np.testing.assert_allclose(fit.coefficients, want[1:], atol=1e-10)
    np.testing.assert_allclose(fit.fitted + fit.residuals, y, atol=1e-12)
    np.testing.assert_allclose(fit.predict(x), fit.fitted, atol=1e-12)
    assert fit.df_residual == 76 and 0.99 < fit.r_squared <= 1.0
    # The regressor with no effect is the one with a large p-value.
    assert fit.p_values[0] < 1e-6 and fit.p_values[2] < 1e-6 < fit.p_values[1]
    np.testing.assert_allclose(fit.t_statistics, fit.coefficients / fit.std_errors)
    # One regressor can be given as a plain series.
    one = gt.linear_regression(y, x[:, 0], fit_intercept=False)
    assert one.coefficients.shape == (1,) and one.intercept == 0.0


def test_ridge_and_lasso():
    y, x = _regression_data()
    ols = gt.linear_regression(y, x)
    # Ridge has a closed form on centred data.
    xc, yc = x - x.mean(axis=0), y - y.mean()
    want = np.linalg.solve(xc.T @ xc + 2.0 * np.eye(3), xc.T @ yc)
    fit = gt.ridge(y, x, 2.0)
    np.testing.assert_allclose(fit.coefficients, want, atol=1e-10)
    assert np.isnan(fit.std_errors).all() and np.isnan(fit.p_values).all()
    np.testing.assert_allclose(gt.ridge(y, x, 0.0).coefficients, ols.coefficients, atol=1e-12)
    # Lasso drops the regressor with no effect and keeps the others.
    fit = gt.lasso(y, x, 0.1)
    assert fit.coefficients[1] == 0.0
    assert fit.coefficients[0] > 1.5 and fit.coefficients[2] < -0.5
    assert np.abs(fit.coefficients).sum() < np.abs(ols.coefficients).sum()


def test_regression_errors():
    y, x = _regression_data()
    with pytest.raises(ValueError, match="rows"):
        gt.linear_regression(y[:10], x)
    with pytest.raises(ValueError):
        gt.linear_regression(y, np.column_stack([x, x[:, 0]]))  # collinear
    with pytest.raises(ValueError):
        gt.ridge(y, x, -1.0)
    with pytest.raises(ValueError, match="columns"):
        gt.linear_regression(y, x).predict(x[:, :2])


def _ar_series(n=200):
    rng = np.random.default_rng(5)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 3.0 + 0.6 * y[t - 1] - 0.2 * y[t - 2] + 0.3 * rng.normal()
    return y


def test_lag_regression_forecast_is_the_recursion():
    y = _ar_series()
    fc = gt.lag_regression_forecast(y, 8, lags=[1, 2])
    # The same model by hand: least squares on the lag columns.
    fit = gt.linear_regression(y[2:], np.column_stack([y[1:-1], y[:-2]]))
    history = list(y)
    for _ in range(8):
        history.append(fit.intercept + fit.coefficients @ [history[-1], history[-2]])
    np.testing.assert_allclose(fc.mean, history[len(y):], atol=1e-9)
    assert (fc.lower < fc.mean).all() and (fc.mean < fc.upper).all()
    width = fc.upper - fc.lower
    assert width[-1] > width[0]
    assert fc.upper[0] - fc.mean[0] == pytest.approx(1.959964 * math.sqrt(fit.sigma2), rel=1e-5)


def test_lag_regression_forecast_options():
    y = _ar_series() + 2.0 * np.tile([0.0, 1.0, -1.0, 0.5], 50) + 0.05 * np.arange(200)
    seasonal = gt.lag_regression_forecast(y, 8, lags=[1], trend=True, seasonal_dummies=4)
    plain = gt.lag_regression_forecast(y, 8, lags=[1])
    assert (seasonal.upper - seasonal.lower)[0] < (plain.upper - plain.lower)[0]
    # A full set of Fourier terms is the same seasonal model as dummies.
    fourier = gt.lag_regression_forecast(y, 8, lags=[1], trend=True, fourier=(4, 2))
    np.testing.assert_allclose(fourier.mean, seasonal.mean, atol=1e-7)
    for kwargs in ({"rolling_means": [4]}, {"ridge": 1.0}, {"lasso": 0.01, "lags": range(1, 9)}):
        fc = gt.lag_regression_forecast(y, 5, **{"lags": [1, 2], **kwargs})
        assert fc.mean.shape == (5,) and np.isfinite(fc.mean).all()

    # Outside regressors: the trend and dummies passed in by hand.
    t = np.arange(208)
    predictors = np.column_stack([t + 1.0] + [(t % 4 == s) * 1.0 for s in (1, 2, 3)])
    by_hand = gt.lag_regression_forecast(y, lags=[1], predictors=predictors[:200], future_predictors=predictors[200:])
    np.testing.assert_allclose(by_hand.mean, seasonal.mean, atol=1e-7)

    with pytest.raises(ValueError, match="go together"):
        gt.lag_regression_forecast(y, 5, lags=[1], predictors=predictors[:200])
    with pytest.raises(ValueError, match="steps"):
        gt.lag_regression_forecast(y, lags=[1])
    with pytest.raises(ValueError, match="not both"):
        gt.lag_regression_forecast(y, 5, lags=[1], ridge=1.0, lasso=1.0)
    with pytest.raises(ValueError):
        gt.lag_regression_forecast(y, 5, lags=[0])
    with pytest.raises(ValueError):
        gt.lag_regression_forecast(y, 5, lags=[1], fourier=(4, 3))


def test_lag_regression_forecast_per_group():
    y = _ar_series(120)
    start = dt.date(2020, 1, 1)
    days = [start + dt.timedelta(days=i) for i in range(120)]
    df = pl.DataFrame(
        {"id": ["a"] * 120 + ["b"] * 120, "day": days * 2, "v": np.concatenate([y, y[::-1]])}
    ).sample(fraction=1.0, shuffle=True, seed=1)
    out = (
        df.group_by("id")
        .agg(
            gp.lag_regression_forecast(
                "v", by="day", every="1d", steps=4, lags=[1, 2], seasonal_dummies=7
            ).alias("fc")
        )
        .explode("fc")
        .unnest("fc")
        .sort("id", "day")
    )
    assert out.columns == ["id", "day", "mean", "lower", "upper"]
    assert out["day"].to_list()[:4] == [start + dt.timedelta(days=120 + i) for i in range(4)]
    want = gt.lag_regression_forecast(y, 4, lags=[1, 2], seasonal_dummies=7)
    np.testing.assert_allclose(out.filter(pl.col("id") == "a")["mean"], want.mean, atol=1e-10)
    np.testing.assert_allclose(out.filter(pl.col("id") == "a")["upper"], want.upper, atol=1e-10)


def test_lag_regression_model():
    y = _ar_series() + 2.0 * np.tile([0.0, 1.0, -1.0, 0.5], 50)
    model = gt.lag_regression(y, lags=[1, 2], rolling_means=[6], trend=True, seasonal_dummies=4)
    assert model.terms == [
        "lag_1", "lag_2", "rolling_mean_6", "trend", "season_1", "season_2", "season_3",
    ]
    assert list(model.coefficients) == model.terms
    assert model.coefficients["lag_1"] == model.regression.coefficients[0]
    assert model.intercept == model.regression.intercept
    assert model.regression.fitted.shape == (194,)  # the first 6 rows have no full history
    assert np.isfinite(model.regression.p_values).all()
    assert "lag_1" in repr(model)

    # One fit, many forecasts, and the one-call form agrees.
    short, long = model.forecast(3), model.forecast(10)
    np.testing.assert_array_equal(short.mean, long.mean[:3])
    one_call = gt.lag_regression_forecast(
        y, 10, lags=[1, 2], rolling_means=[6], trend=True, seasonal_dummies=4
    )
    np.testing.assert_array_equal(one_call.mean, long.mean)
    wide, narrow = model.forecast(3, level=99.0), model.forecast(3, level=80.0)
    assert ((wide.upper - wide.lower) > (narrow.upper - narrow.lower)).all()

    # Fourier names skip the sine that is zero at every row.
    names = gt.lag_regression(y, lags=[1], fourier=(4, 2)).terms
    assert names == ["lag_1", "sin_1", "cos_1", "cos_2"]

    with pytest.raises(ValueError, match="steps"):
        model.forecast()
    with pytest.raises(ValueError, match="without `predictors`"):
        model.forecast(3, future_predictors=np.ones((3, 1)))


def test_lag_regression_model_with_predictors():
    y = _ar_series()
    rng = np.random.default_rng(9)
    promo = (rng.random(206) < 0.2) * 1.0
    y = y + 2.0 * promo[:200]
    model = gt.lag_regression(y, lags=[1, 2], predictors=promo[:200])
    assert model.terms == ["lag_1", "lag_2", "predictor_0"]
    assert model.coefficients["predictor_0"] == pytest.approx(2.0, abs=0.3)
    fc = model.forecast(future_predictors=promo[200:])
    assert fc.mean.shape == (6,)
    # A promotion in a step lifts that step by about the coefficient.
    flipped = promo[200:].copy()
    flipped[0] = 1.0 - flipped[0]
    other = model.forecast(future_predictors=flipped)
    assert abs(other.mean[0] - fc.mean[0]) == pytest.approx(model.coefficients["predictor_0"])
    with pytest.raises(ValueError, match="needs `future_predictors`"):
        model.forecast(6)
    with pytest.raises(ValueError, match="steps is 4"):
        model.forecast(4, future_predictors=promo[200:])
    with pytest.raises(ValueError, match="rows"):
        gt.lag_regression(y, lags=[1], predictors=promo[:50])


def test_regression_expressions():
    y, x = _regression_data()
    df = pl.DataFrame({"g": ["a"] * 40 + ["b"] * 40, "y": y, "x0": x[:, 0], "x1": x[:, 1], "x2": x[:, 2]})
    out = (
        df.group_by("g")
        .agg(gp.linear_regression("y", "x0", "x1", "x2").alias("fit"))
        .unnest("fit")
        .sort("g")
    )
    assert out.columns == [
        "g", "intercept", "coefficients", "std_errors", "p_values", "r_squared", "sigma2", "df_residual",
    ]
    want = gt.linear_regression(y[:40], x[:40])
    row = out.row(0, named=True)
    assert row["intercept"] == pytest.approx(want.intercept, abs=1e-12)
    np.testing.assert_allclose(row["coefficients"], want.coefficients, atol=1e-12)
    np.testing.assert_allclose(row["std_errors"], want.std_errors, atol=1e-12)
    np.testing.assert_allclose(row["p_values"], want.p_values, atol=1e-12)
    assert row["df_residual"] == 36 and row["r_squared"] == pytest.approx(want.r_squared)

    whole = df.select(
        gp.ridge("y", "x0", "x1", "x2", alpha=2.0).alias("ridge"),
        gp.lasso("y", pl.col("x0"), "x1", "x2", alpha=0.1, fit_intercept=True).alias("lasso"),
    )
    assert whole.height == 1
    np.testing.assert_allclose(
        whole["ridge"].struct.field("coefficients")[0], gt.ridge(y, x, 2.0).coefficients, atol=1e-12
    )
    lasso = whole["lasso"].struct.field("coefficients")[0].to_list()
    assert lasso == gt.lasso(y, x, 0.1).coefficients.tolist() and lasso[1] == 0.0
    assert all(math.isnan(v) for v in whole["ridge"].struct.field("std_errors")[0])

    with pytest.raises(ValueError, match="at least one"):
        gp.linear_regression("y")
    with pytest.raises(pl.exceptions.ComputeError, match="nulls"):
        df.with_columns(pl.when(pl.col("x0") > 0).then("x0").alias("x0")).select(
            gp.linear_regression("y", "x0")
        )
    with pytest.raises(pl.exceptions.ComputeError):
        df.select(gp.linear_regression("y", "x0", "x0"))  # collinear


def test_lag_regression_expression():
    y = _ar_series(120)
    start = dt.date(2020, 1, 1)
    days = [start + dt.timedelta(days=i) for i in range(120)]
    df = pl.DataFrame(
        {"id": ["a"] * 120 + ["b"] * 120, "day": days * 2, "v": np.concatenate([y, y[::-1]])}
    ).sample(fraction=1.0, shuffle=True, seed=2)
    out = (
        df.group_by("id")
        .agg(gp.lag_regression("v", by="day", every="1d", lags=[1, 2], seasonal_dummies=3).alias("m"))
        .unnest("m")
        .sort("id")
    )
    assert out.columns == ["id", "intercept", "terms", "coefficients", "r_squared", "sigma2", "df_residual"]
    want = gt.lag_regression(y, lags=[1, 2], seasonal_dummies=3)
    row = out.row(0, named=True)
    assert row["terms"] == want.terms == ["lag_1", "lag_2", "season_1", "season_2"]
    np.testing.assert_allclose(row["coefficients"], want.regression.coefficients, atol=1e-12)
    assert row["intercept"] == pytest.approx(want.intercept, abs=1e-12)
    assert row["sigma2"] == pytest.approx(want.regression.sigma2)
    # One row per coefficient.
    long = out.select("id", "terms", "coefficients").explode("terms", "coefficients")
    assert long.height == 8


@pytest.mark.parametrize("start", [dt.datetime(2026, 3, 5, 12), dt.datetime(2026, 10, 29, 12)])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_zoned_forecast_across_dst(start, unit):
    times = pl.datetime_range(
        start, start + dt.timedelta(days=6), "1d",
        time_unit=unit, time_zone="America/New_York", eager=True,
    ).alias("ts")
    # Put the offset change in the forecast, then in the training history.
    for n in (3, 5):
        df = pl.DataFrame({"ts": times[:n], "y": range(n)})
        query = df.lazy().select(
            gp.naive_forecast("y", by="ts", every="1d", steps=2).alias("fc")
        ).unnest("fc")
        assert query.collect_schema()["ts"] == times.dtype
        result = query.collect()["ts"]
        assert result.dtype == times.dtype
        assert result.equals(times[n:n + 2])


def test_legacy_predictor_keywords():
    y = monthly()
    x = np.arange(len(y)) % 5
    future = np.array([1., 2.])
    expected = gt.lag_regression_forecast(y, lags=[1], predictors=x, future_predictors=future)
    with pytest.warns(DeprecationWarning, match="exog"):
        model = gt.lag_regression(y, lags=[1], exog=x)
    assert "exog_0" in model.coefficients
    with pytest.warns(DeprecationWarning, match="exog_future"):
        np.testing.assert_allclose(model.forecast(exog_future=future).mean, expected.mean)
    with pytest.warns(DeprecationWarning):
        legacy = gt.lag_regression_forecast(y, lags=[1], exog=x, exog_future=future)
    np.testing.assert_allclose(legacy.mean, expected.mean)
    with pytest.raises(TypeError, match="only one"):
        gt.lag_regression(y, lags=[1], exog=x, predictors=x)
    for test in (gt.white, gt.breusch_pagan):
        with pytest.warns(DeprecationWarning):
            assert test(y, exog=x) == test(y, predictors=x)


def test_arima_predictors_polars():
    t = np.arange(120)
    df = pl.DataFrame({
        "day": pl.date_range(dt.date(2025, 1, 1), dt.date(2025, 4, 30), eager=True),
        "sales": t % 7 + 10 * (t % 2) + 4 * (t % 3),
        "promo": t % 2, "holiday": t % 3, "shop": t // 60,
    })
    future = pl.DataFrame({"holiday": [0, 0, 1], "promo": [0, 1, 1]})
    def forecast(**kwargs):
        return gp.arima_forecast(
            "sales", order=(0, 0, 0), steps=3, predictors=["promo", "holiday"],
            future_predictors=future, **kwargs,
        ).alias("fc")
    result = df.lazy().select(forecast()).unnest("fc").collect()
    assert result.columns == ["step", "mean", "lower", "upper"]
    np.testing.assert_allclose(np.diff(result["mean"]), [10, 4], atol=0.2)
    dated = df.reverse().lazy().select(forecast(by="day", every="1d")).unnest("fc").collect()
    assert dated["day"][0] == dt.date(2025, 5, 1)
    np.testing.assert_allclose(dated["mean"], result["mean"])
    grouped = df.group_by("shop").agg(forecast()).explode("fc").unnest("fc")
    assert grouped.height == 6
    for invalid in (future.head(1), future.drop("promo"), future.with_columns(promo=pl.lit(None))):
        with pytest.raises(ValueError, match="future_predictors"):
            gp.arima_forecast("sales", order=(0, 0, 0), steps=3, predictors=["promo"],
                              future_predictors=invalid)


@pytest.mark.parametrize("keys", [("east", "west"), (10, 20)])
def test_arima_store_schedules(keys):
    t = np.arange(120)
    history = pl.DataFrame({
        "sales": t % 7 + 10 * (t % 2) + 4 * (t % 3),
        "promo": t % 2, "holiday": t % 3,
        "day": pl.date_range(dt.date(2025, 1, 1), dt.date(2025, 4, 30), eager=True),
    })
    stores = pl.concat([history.with_columns(store=pl.lit(key)) for key in keys])
    future = pl.DataFrame({
        "store": list(reversed(keys)) * 3,
        "promo": [1, 0, 1, 1, 0, 1], "holiday": [0, 0, 1, 0, 1, 1],
    })

    def forecast(schedule, group_by=None):
        return gp.arima_forecast(
            "sales", order=(1, 1, 1), steps=3, predictors=["holiday", "promo"],
            future_predictors=schedule, group_by=group_by, by="day", every="1d",
        ).alias("fc")

    query = (stores.reverse().lazy().group_by("store").agg(forecast(future, "store"))
             .explode("fc").unnest("fc"))
    assert query.collect_schema()["day"] == pl.Date
    result = query.collect()
    for key in keys:
        expected = history.select(forecast(future.filter(pl.col("store") == key))).unnest("fc")
        assert result.filter(pl.col("store") == key).drop("store").equals(expected)
    with pytest.raises(ValueError, match="per group"):
        forecast(future.head(5), "store")
    with pytest.raises(ValueError, match="null"):
        forecast(future.with_columns(store=pl.lit(None)), "store")
    with pytest.raises(pl.exceptions.PolarsError, match="one future schedule"):
        stores.group_by("store").agg(forecast(future.filter(pl.col("store") == keys[0]), "store"))
    with pytest.raises(pl.exceptions.PolarsError, match="one future schedule"):
        stores.select(forecast(future, "store"))

    with pytest.raises(pl.exceptions.PolarsError, match="one future schedule"):
        stores.with_columns(store=pl.lit(None, dtype=stores.schema["store"])).select(
            forecast(future, "store")
        )


def test_single_store_schedule_without_dates():
    history = pl.DataFrame({"sales": monthly(), "promo": np.arange(72) % 2}).with_columns(
        store=pl.lit("west")
    )
    future = pl.DataFrame({"store": ["west"], "promo": [1]})
    fc = gp.arima_forecast(
        "sales", order=(1, 1, 1), steps=1, predictors="promo",
        future_predictors=future, group_by="store",
    ).alias("fc")
    result = history.lazy().select(fc).unnest("fc").collect()
    assert result.columns == ["step", "mean", "lower", "upper"]
    assert result["step"].to_list() == [1]
