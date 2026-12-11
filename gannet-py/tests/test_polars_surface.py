"""The Polars expressions return what the NumPy functions return."""

import dataclasses
import datetime as dt

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose

import gannet_ts as gt
import gannet_ts.polars as gp


@pytest.fixture(scope="module")
def frame(monthly, ar1, intermittent) -> pl.DataFrame:
    """200 months, one series per column, in time order."""
    rng = np.random.default_rng(21)
    months = pl.date_range(dt.date(2005, 1, 1), dt.date(2021, 8, 1), "1mo", eager=True)
    y = monthly[:200]
    return pl.DataFrame(
        {
            "month": months,
            "y": y,
            "ar": ar1,
            "x": 0.5 * np.roll(ar1, 1) + rng.normal(size=200),
            "demand": intermittent,
            "fc": y + rng.normal(size=200),
            "lo": y - 1.2,
            "hi": y + 1.5,
        }
    )


@pytest.fixture(scope="module")
def shuffled(frame) -> pl.DataFrame:
    return frame.sample(fraction=1.0, shuffle=True, seed=5)


def one(frame: pl.DataFrame, expr: pl.Expr):
    """Evaluate an aggregating expression and return its single value."""
    return frame.select(expr.alias("out"))["out"][0]


def column(frame: pl.DataFrame, expr: pl.Expr) -> np.ndarray:
    """Evaluate a same-length expression. Nulls come back as NaN."""
    out = frame.select(expr.alias("out"))["out"]
    return out.fill_null(float("nan")).to_numpy()


# ---- transforms ------------------------------------------------------------

SAME_LENGTH = [
    ("center", lambda c: gp.center(c), gt.center),
    ("standardize", lambda c: gp.standardize(c), gt.standardize),
    ("min_max_scale", lambda c: gp.min_max_scale(c), gt.min_max_scale),
    ("robust_scale", lambda c: gp.robust_scale(c), gt.robust_scale),
    ("quantile_uniform", lambda c: gp.quantile_transform(c), gt.quantile_transform),
    (
        "quantile_normal",
        lambda c: gp.quantile_transform(c, output="normal"),
        lambda y: gt.quantile_transform(y, output="normal"),
    ),
    ("box_cox", lambda c: gp.box_cox(c), lambda y: gt.box_cox(y)[0]),
    ("box_cox_fixed", lambda c: gp.box_cox(c, 0.5), lambda y: gt.box_cox(y, 0.5)[0]),
    (
        "box_cox_guerrero",
        lambda c: gp.box_cox(c, "guerrero", period=12),
        lambda y: gt.box_cox(y, "guerrero", period=12)[0],
    ),
    ("inv_box_cox", lambda c: gp.inv_box_cox(c, 0.5), lambda y: gt.inv_box_cox(y, 0.5)),
    ("yeo_johnson", lambda c: gp.yeo_johnson(c), lambda y: gt.yeo_johnson(y)[0]),
    ("inv_yeo_johnson", lambda c: gp.inv_yeo_johnson(c, 0.5), lambda y: gt.inv_yeo_johnson(y, 0.5)),
]

ORDERED = [
    ("sma", lambda c, **o: gp.sma(c, 12, **o), lambda y: gt.sma(y, 12)),
    ("ewma", lambda c, **o: gp.ewma(c, 0.3, **o), lambda y: gt.ewma(y, 0.3)),
    ("ewma_span", lambda c, **o: gp.ewma(c, span=10, **o), lambda y: gt.ewma(y, span=10)),
    (
        "ewma_half_life",
        lambda c, **o: gp.ewma(c, half_life=4, **o),
        lambda y: gt.ewma(y, half_life=4),
    ),
    ("loess", lambda c, **o: gp.loess(c, 0.3, **o), lambda y: gt.loess(y, 0.3)),
    ("detrend", lambda c, **o: gp.detrend(c, 2, **o), lambda y: gt.detrend(y, 2)),
    ("deseasonalize", lambda c, **o: gp.deseasonalize(c, 12, **o), lambda y: gt.deseasonalize(y, 12)),
    (
        "deseasonalize_mult",
        lambda c, **o: gp.deseasonalize(c, 12, mode="multiplicative", **o),
        lambda y: gt.deseasonalize(y, 12, mode="multiplicative"),
    ),
    ("forward_fill", lambda c, **o: gp.forward_fill(c, **o), gt.forward_fill),
    ("backward_fill", lambda c, **o: gp.backward_fill(c, **o), gt.backward_fill),
    ("linear_interpolate", lambda c, **o: gp.linear_interpolate(c, **o), gt.linear_interpolate),
]


@pytest.mark.parametrize("name, expr, numpy", SAME_LENGTH, ids=[c[0] for c in SAME_LENGTH])
def test_scalers_and_power_transforms_agree(frame, shuffled, name, expr, numpy):
    assert_allclose(column(frame, expr("y")), numpy(frame["y"].to_numpy()), atol=1e-12)
    # These don't depend on row order, so a shuffled frame gives the
    # same values, each on its own row.
    if name == "box_cox_guerrero":
        # Guerrero's method reads the series in order.
        expr = lambda c: gp.box_cox(c, "guerrero", period=12, by="month")  # noqa: E731
    got = shuffled.with_columns(expr("y").alias("out")).sort("month")["out"].to_numpy()
    # An estimated lambda moves in its sixth digit with the order the
    # likelihood is summed in.
    estimated = name in ("box_cox", "yeo_johnson")
    assert_allclose(got, numpy(frame["y"].to_numpy()), rtol=1e-4 if estimated else 1e-9, atol=1e-9)


@pytest.mark.parametrize("name, expr, numpy", ORDERED, ids=[c[0] for c in ORDERED])
def test_ordered_transforms_agree(frame, shuffled, name, expr, numpy):
    want = numpy(frame["y"].to_numpy())
    assert_allclose(column(frame, expr("y")), want, atol=1e-12, equal_nan=True)
    # `by` puts shuffled rows in time order and hands the results back
    # on the rows they came from.
    got = shuffled.with_columns(expr("y", by="month").alias("out")).sort("month")["out"]
    assert_allclose(got.fill_null(float("nan")).to_numpy(), want, atol=1e-12, equal_nan=True)


def test_differences_pad_with_nulls(frame, shuffled):
    y = frame["y"].to_numpy()
    cases = [
        (gp.difference("y"), gt.difference(y), 1),
        (gp.difference("y", 2), gt.difference(y, 2), 2),
        (gp.seasonal_difference("y", 12), gt.seasonal_difference(y, 12), 12),
        (gp.seasonal_difference("y", 12, 2), gt.seasonal_difference(y, 12, 2), 24),
    ]
    for expr, want, lost in cases:
        out = frame.select(expr.alias("out"))["out"]
        assert len(out) == len(y)
        assert out.null_count() == lost and out[:lost].null_count() == lost
        assert_allclose(out[lost:].to_numpy(), want, atol=1e-12)

    out = shuffled.with_columns(gp.difference("y", by="month").alias("out")).sort("month")["out"]
    assert out[0] is None
    assert_allclose(out[1:].to_numpy(), np.diff(y), atol=1e-12)


def test_moving_average_ends_are_null(frame):
    out = frame.select(gp.sma("y", 12))["y"]
    assert out.null_count() == 12
    assert out[:6].null_count() == 6 and out[-6:].null_count() == 6
    assert np.isnan(gt.sma(frame["y"].to_numpy(), 12)[[0, -1]]).all()


def test_fills_take_nulls_and_nan():
    nan = float("nan")
    df = pl.DataFrame({"v": [None, 1.0, None, None, 4.0, nan, None]})
    out = df.select(
        gp.forward_fill("v").alias("ff"),
        gp.backward_fill("v").alias("bf"),
        gp.linear_interpolate("v").alias("li"),
    )
    assert out["ff"].to_list() == [None, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0]
    bf = out["bf"].to_list()
    assert bf[:5] == [1.0, 1.0, 4.0, 4.0, 4.0] and np.isnan(bf[5]) and bf[6] is None
    assert out["li"].to_list() == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0]
    # The NumPy functions see the same gaps as NaN.
    v = np.array([nan, 1.0, nan, nan, 4.0, nan, nan])
    assert_allclose(gt.forward_fill(v), [nan, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0], equal_nan=True)
    assert_allclose(gt.linear_interpolate(v), [1.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0])


def test_nulls_elsewhere_are_an_error():
    df = pl.DataFrame({"v": [1.0, None, 3.0, 4.0, 5.0, 6.0], "w": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0]})
    for expr in (
        gp.standardize("v"),
        gp.ewma("v", 0.5),
        gp.difference("v"),
        gp.acf("v", 2),
        gp.mae("v", "w"),
        gp.mae("w", "v"),
        gp.naive_forecast("v", steps=2),
    ):
        with pytest.raises(pl.exceptions.ComputeError, match="null"):
            df.select(expr)


# ---- decompositions --------------------------------------------------------


def test_decompositions_agree(frame, shuffled):
    y = frame["y"].to_numpy()

    got = frame.select(gp.seasonal_decompose("y", period=12).alias("d")).unnest("d")
    want = gt.seasonal_decompose(y, 12)
    assert got.columns == ["trend", "seasonal", "residual"]
    assert got["trend"].null_count() == 12 and got["residual"].null_count() == 12
    assert_allclose(got["trend"].fill_null(np.nan).to_numpy(), want.trend, atol=1e-12, equal_nan=True)
    assert_allclose(got["seasonal"].to_numpy(), want.seasonal, atol=1e-12)
    assert_allclose(got["residual"].fill_null(np.nan).to_numpy(), want.residual, atol=1e-12, equal_nan=True)

    got = frame.select(gp.stl("y", period=12).alias("d")).unnest("d")
    want = gt.stl(y, 12)
    for field in ("trend", "seasonal", "residual"):
        assert_allclose(got[field].to_numpy(), getattr(want, field), atol=1e-12)

    got = (
        shuffled.with_columns(gp.mstl("y", periods=[12, 4], by="month").alias("d"))
        .sort("month")
        .unnest("d")
    )
    want = gt.mstl(y, [12, 4])
    assert [c for c in got.columns if c.startswith(("trend", "seasonal", "residual"))] == [
        "trend",
        "seasonal_4",
        "seasonal_12",
        "residual",
    ]
    assert want.periods == (4, 12)
    assert_allclose(got["trend"].to_numpy(), want.trend, atol=1e-12)
    assert_allclose(got["seasonal_4"].to_numpy(), want.seasonal[0], atol=1e-12)
    assert_allclose(got["seasonal_12"].to_numpy(), want.seasonal[1], atol=1e-12)
    assert_allclose(got["residual"].to_numpy(), want.residual, atol=1e-12)


# ---- forecasts -------------------------------------------------------------

FORECASTS = [
    (
        "arima",
        lambda **o: gp.arima_forecast("y", steps=6, order=(1, 1, 1), **o),
        lambda y: gt.arima_forecast(y, 6, order=(1, 1, 1)),
    ),
    (
        "sarima_mle",
        lambda **o: gp.arima_forecast(
            "y", steps=6, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), method="css-mle", level=80, **o
        ),
        lambda y: gt.arima_forecast(
            y, 6, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), method="css-mle", level=80
        ),
    ),
    (
        "auto_arima",
        lambda **o: gp.auto_arima_forecast("y", steps=6, period=12, **o),
        lambda y: gt.auto_arima_forecast(y, 6, period=12),
    ),
    (
        "holt_winters",
        lambda **o: gp.holt_winters_forecast("y", steps=6, period=12, **o),
        lambda y: gt.holt_winters_forecast(y, 6, period=12),
    ),
    (
        "holt_fixed",
        lambda **o: gp.holt_winters_forecast("y", steps=6, alpha=0.3, beta=0.1, damped=True, phi=0.9, **o),
        lambda y: gt.holt_winters_forecast(y, 6, alpha=0.3, beta=0.1, damped=True, phi=0.9),
    ),
    (
        "theta",
        lambda **o: gp.theta_forecast("y", steps=6, period=12, **o),
        lambda y: gt.theta_forecast(y, 6, period=12),
    ),
    (
        "dynamic_theta",
        lambda **o: gp.theta_forecast("y", steps=6, dynamic=True, **o),
        lambda y: gt.theta_forecast(y, 6, dynamic=True),
    ),
    ("naive", lambda **o: gp.naive_forecast("y", steps=6, **o), lambda y: gt.naive_forecast(y, 6)),
    (
        "seasonal_naive",
        lambda **o: gp.seasonal_naive_forecast("y", steps=6, period=12, **o),
        lambda y: gt.seasonal_naive_forecast(y, 6, period=12),
    ),
    ("drift", lambda **o: gp.drift_forecast("y", steps=6, **o), lambda y: gt.drift_forecast(y, 6)),
    (
        "historic_average",
        lambda **o: gp.historic_average_forecast("y", steps=6, level=90, **o),
        lambda y: gt.historic_average_forecast(y, 6, level=90),
    ),
    (
        "stl",
        lambda **o: gp.stl_forecast("y", steps=6, period=12, **o),
        lambda y: gt.stl_forecast(y, 6, period=12),
    ),
    (
        "stl_inner",
        lambda **o: gp.stl_forecast("y", steps=6, period=12, model="arima", order=(1, 1, 0), robust=True, **o),
        lambda y: gt.stl_forecast(y, 6, period=12, model="arima", order=(1, 1, 0), robust=True),
    ),
    (
        "lag_regression",
        lambda **o: gp.lag_regression_forecast("y", steps=6, lags=[1, 12], trend=True, **o),
        lambda y: gt.lag_regression_forecast(y, 6, lags=[1, 12], trend=True),
    ),
    (
        "by_name",
        lambda **o: gp.forecast("y", "theta", steps=6, period=12, **o),
        lambda y: gt.forecast(y, 6, "theta", period=12),
    ),
    (
        "by_model",
        lambda **o: gp.forecast("y", gp.Model("stl", period=12, model="drift"), steps=6, **o),
        lambda y: gt.forecast(y, 6, gt.Model("stl", period=12, model="drift")),
    ),
]


@pytest.mark.parametrize("name, expr, numpy", FORECASTS, ids=[c[0] for c in FORECASTS])
def test_forecasts_agree(frame, shuffled, name, expr, numpy):
    want = numpy(frame["y"].to_numpy())

    got = frame.select(expr().alias("fc")).unnest("fc")
    assert got.columns == ["step", "mean", "lower", "upper"]
    assert got["step"].to_list() == [1, 2, 3, 4, 5, 6]
    for field in ("mean", "lower", "upper"):
        assert_allclose(got[field].to_numpy(), getattr(want, field), atol=1e-10)

    # With `by` and `every` the steps carry their timestamps.
    got = shuffled.select(expr(by="month", every="1mo").alias("fc")).unnest("fc")
    assert got.columns == ["month", "mean", "lower", "upper"]
    assert got["month"][0] == dt.date(2021, 9, 1) and got["month"][-1] == dt.date(2022, 2, 1)
    assert_allclose(got["mean"].to_numpy(), want.mean, atol=1e-10)


@pytest.mark.parametrize("variant", ["classic", "sba", "tsb"])
def test_croston_agrees_and_has_no_interval(frame, variant):
    got = frame.select(
        gp.croston_forecast("demand", steps=3, variant=variant, alpha=0.2).alias("fc")
    ).unnest("fc")
    assert got.columns == ["step", "mean"]
    want = gt.croston_forecast(frame["demand"].to_numpy(), 3, variant=variant, alpha=0.2)
    assert_allclose(got["mean"].to_numpy(), want, atol=1e-12)


# ---- tests and statistics --------------------------------------------------

TESTS = [
    ("kpss", lambda **o: gp.kpss("ar", regression="ct", **o), lambda d: gt.kpss(d["ar"], regression="ct")),
    (
        "phillips_perron",
        lambda **o: gp.phillips_perron("ar", lags=4, **o),
        lambda d: gt.phillips_perron(d["ar"], lags=4),
    ),
    (
        "zivot_andrews",
        lambda **o: gp.zivot_andrews("ar", regression="ct", max_lag=4, lag_selection="bic", **o),
        lambda d: gt.zivot_andrews(d["ar"], regression="ct", max_lag=4, lag_selection="bic"),
    ),
    ("ocsb", lambda **o: gp.ocsb("y", period=12, **o), lambda d: gt.ocsb(d["y"], 12)),
    (
        "ljung_box",
        lambda **o: gp.ljung_box("ar", lags=10, fitted_params=1, **o),
        lambda d: gt.ljung_box(d["ar"], 10, fitted_params=1),
    ),
    ("arch_lm", lambda **o: gp.arch_lm("ar", lags=5, **o), lambda d: gt.arch_lm(d["ar"], lags=5)),
    ("qs_test", lambda **o: gp.qs_test("y", period=12, **o), lambda d: gt.qs_test(d["y"], 12)),
    (
        "friedman_test",
        lambda **o: gp.friedman_test("y", period=12, **o),
        lambda d: gt.friedman_test(d["y"], 12),
    ),
    (
        "kruskal_wallis_test",
        lambda **o: gp.kruskal_wallis_test("y", period=12, **o),
        lambda d: gt.kruskal_wallis_test(d["y"], 12),
    ),
    (
        "canova_hansen",
        lambda **o: gp.canova_hansen("y", period=12, **o),
        lambda d: gt.canova_hansen(d["y"], 12),
    ),
    (
        "granger_causality",
        lambda **o: gp.granger_causality("x", "ar", lags=2, **o),
        lambda d: gt.granger_causality(d["x"], d["ar"], 2),
    ),
    (
        "engle_granger",
        lambda **o: gp.engle_granger("y", "fc", max_lag=3, **o),
        lambda d: gt.engle_granger(d["y"], d["fc"], max_lag=3),
    ),
]

ORDER_FREE_TESTS = [
    ("jarque_bera", gp.jarque_bera("ar"), lambda d: gt.jarque_bera(d["ar"])),
    ("shapiro_wilk", gp.shapiro_wilk("ar"), lambda d: gt.shapiro_wilk(d["ar"])),
    ("lilliefors", gp.lilliefors("ar"), lambda d: gt.lilliefors(d["ar"])),
]


def flat(result) -> dict:
    """A result dataclass as the struct a Polars expression returns:
    critical values become fields of their own."""
    out = {}
    for key, value in dataclasses.asdict(result).items():
        if isinstance(value, dict):
            for level, critical in value.items():
                out[f"critical_{level.rstrip('%')}pct"] = critical
        else:
            out[key] = value
    return out


def same(got: dict, want: dict) -> None:
    assert list(got) == list(want)
    for key, value in want.items():
        if isinstance(value, float):
            assert got[key] == pytest.approx(value, rel=1e-12, abs=1e-300, nan_ok=True), key
        else:
            assert got[key] == value, key


@pytest.mark.parametrize("name, expr, numpy", TESTS, ids=[c[0] for c in TESTS])
def test_tests_agree(frame, shuffled, name, expr, numpy):
    arrays = {c: frame[c].to_numpy() for c in frame.columns if c != "month"}
    want = flat(numpy(arrays))
    same(one(frame, expr()), want)
    same(one(shuffled, expr(by="month")), want)


@pytest.mark.parametrize("name, expr, numpy", ORDER_FREE_TESTS, ids=[c[0] for c in ORDER_FREE_TESTS])
def test_normality_tests_agree(frame, shuffled, name, expr, numpy):
    arrays = {c: frame[c].to_numpy() for c in frame.columns if c != "month"}
    want = flat(numpy(arrays))
    same(one(frame, expr), want)
    got = one(shuffled, expr)
    for key, value in want.items():
        assert got[key] == pytest.approx(value, rel=1e-9), key


def test_statistics_agree(frame, shuffled):
    y, ar, x = (frame[c].to_numpy() for c in ("y", "ar", "x"))
    for df, order in ((frame, {}), (shuffled, {"by": "month"})):
        # The ADF struct keeps its four fields from the first release.
        adf, want_adf = one(df, gp.adf("ar", **order)), gt.adf(ar)
        assert adf == {
            "statistic": want_adf.statistic,
            "p_value": want_adf.p_value,
            "lags_used": want_adf.lags_used,
            "reject_unit_root": want_adf.reject_unit_root,
        }
        assert_allclose(one(df, gp.acf("ar", 10, **order)).to_numpy(), gt.acf(ar, 10), atol=1e-14)
        assert_allclose(one(df, gp.acf("ar", **order)).to_numpy(), gt.acf(ar), atol=1e-14)
        assert_allclose(one(df, gp.pacf("ar", 10, **order)).to_numpy(), gt.pacf(ar, 10), atol=1e-14)
        assert_allclose(one(df, gp.ccf("ar", "x", 5, **order)).to_numpy(), gt.ccf(ar, x, 5), atol=1e-14)
        assert one(df, gp.ndiffs("y", **order)) == gt.ndiffs(y)
        assert one(df, gp.ndiffs("ar", max_d=1, **order)) == gt.ndiffs(ar, max_d=1)
        assert one(df, gp.nsdiffs("y", period=12, **order)) == gt.nsdiffs(y, 12)
        assert one(df, gp.nsdiffs("y", period=12, test="ocsb", **order)) == gt.nsdiffs(y, 12, test="ocsb")
        assert one(df, gp.detect_period("y", **order)) == gt.detect_period(y)
        assert one(df, gp.seasonal_strength("y", period=12, **order)) == pytest.approx(
            gt.seasonal_strength(y, 12), rel=1e-12
        )
        found = one(df, gp.find_periods("y", max_period=40, **order))
        want = gt.find_periods(y, max_period=40)
        assert found["periods"] == [w.period for w in want]
        assert_allclose(found["acf"], [w.acf for w in want], atol=1e-14)

    assert one(frame, gp.box_cox_lambda("y")) == pytest.approx(gt.box_cox(y)[1], rel=1e-12)
    assert one(frame, gp.box_cox_lambda("y", "guerrero", period=12)) == pytest.approx(
        gt.box_cox(y, "guerrero", period=12)[1], rel=1e-12
    )
    assert one(frame, gp.yeo_johnson_lambda("y")) == pytest.approx(gt.yeo_johnson(y)[1], rel=1e-12)


def test_catch22_agrees(frame, shuffled):
    y = frame["y"].to_numpy()
    got = one(shuffled, gp.catch22("y", by="month"))
    want = gt.catch22(y)
    assert list(got) == list(want) == list(gt.CATCH22_NAMES)
    assert_allclose(list(got.values()), list(want.values()), rtol=1e-12)

    got = one(frame, gp.catch24("y", short_names=True))
    want = gt.catch24(y, short_names=True)
    assert list(got) == list(want) and len(got) == 24
    assert_allclose(list(got.values()), list(want.values()), rtol=1e-12)


# ---- regression ------------------------------------------------------------


def test_regressions_agree(frame):
    y, ar, x = (frame[c].to_numpy() for c in ("y", "ar", "x"))
    features = np.column_stack([ar, x])
    for expr, want in (
        (gp.linear_regression("y", "ar", "x"), gt.linear_regression(y, features)),
        (gp.ridge("y", "ar", "x", alpha=0.5), gt.ridge(y, features, 0.5)),
        (gp.lasso("y", "ar", "x", alpha=0.1), gt.lasso(y, features, 0.1)),
    ):
        got = one(frame, expr)
        assert got["intercept"] == pytest.approx(want.intercept, rel=1e-12)
        assert_allclose(got["coefficients"], want.coefficients, rtol=1e-12)

    got = one(frame, gp.lag_regression("y", lags=[1, 12], trend=True))
    want = gt.lag_regression(y, lags=[1, 12], trend=True)
    assert got["intercept"] == pytest.approx(want.intercept, rel=1e-12)
    assert got["terms"] == list(want.coefficients)
    assert_allclose(got["coefficients"], list(want.coefficients.values()), rtol=1e-12)


# ---- metrics ---------------------------------------------------------------


def test_metrics_agree(frame, shuffled):
    y, fc, lo, hi = (frame[c].to_numpy() for c in ("y", "fc", "lo", "hi"))
    cases = [
        (gp.mae("y", "fc"), gt.mae(y, fc)),
        (gp.mse("y", "fc"), gt.mse(y, fc)),
        (gp.rmse("y", "fc"), gt.rmse(y, fc)),
        (gp.mape("y", "fc"), gt.mape(y, fc)),
        (gp.smape("y", "fc"), gt.smape(y, fc)),
        (gp.r2_score("y", "fc"), gt.r2_score(y, fc)),
        (gp.pinball_loss("y", "fc", 0.9), gt.pinball_loss(y, fc, 0.9)),
        (gp.coverage("y", "lo", "hi"), gt.coverage(y, lo, hi)),
        (gp.winkler_score("y", "lo", "hi", level=90), gt.winkler_score(y, lo, hi, level=90)),
    ]
    for expr, want in cases:
        assert one(frame, expr) == pytest.approx(want, rel=1e-12)
        # Row order doesn't matter as long as the columns stay paired.
        assert one(shuffled, expr) == pytest.approx(want, rel=1e-9)

    # The training series is longer than the scored ones.
    test = pl.col("month") >= dt.date(2020, 1, 1)
    train = pl.col("y").filter(~test)
    n = int(frame.select((~test).sum()).item())
    for expr, numpy in (
        (gp.mase(pl.col("y").filter(test), pl.col("fc").filter(test), train, period=12), gt.mase),
        (gp.rmsse(pl.col("y").filter(test), pl.col("fc").filter(test), train), gt.rmsse),
    ):
        period = 12 if numpy is gt.mase else 1
        assert one(frame, expr) == pytest.approx(numpy(y[n:], fc[n:], y[:n], period=period), rel=1e-12)


# ---- groups ----------------------------------------------------------------


@pytest.fixture(scope="module")
def panel(frame) -> pl.DataFrame:
    """Two stores with different series, rows shuffled together."""
    a = frame.select("month", pl.lit("A").alias("store"), pl.col("y").alias("sales"), "fc")
    b = frame.select(
        "month",
        pl.lit("B").alias("store"),
        (pl.col("y") * 2 + pl.col("ar")).alias("sales"),
        (pl.col("fc") * 2).alias("fc"),
    )
    return pl.concat([a, b]).sample(fraction=1.0, shuffle=True, seed=9)


def series(panel: pl.DataFrame, store: str, name: str = "sales") -> np.ndarray:
    return panel.filter(pl.col("store") == store).sort("month")[name].to_numpy()


def test_group_by_runs_each_series_on_its_own(panel):
    out = (
        panel.group_by("store")
        .agg(
            gp.forecast("sales", "theta", steps=4, period=12, by="month", every="1mo").alias("fc"),
            gp.kpss("sales", by="month").alias("kpss"),
            gp.acf("sales", 5, by="month").alias("acf"),
            gp.seasonal_strength("sales", period=12, by="month").alias("strength"),
            gp.mae("sales", "fc").alias("mae"),
            gp.croston_forecast("sales", steps=2, by="month", every="1mo").alias("croston"),
        )
        .sort("store")
    )
    assert out.height == 2
    for row in out.iter_rows(named=True):
        y = series(panel, row["store"])
        want = gt.theta_forecast(y, 4, period=12)
        assert [step["month"] for step in row["fc"]] == [dt.date(2021, m, 1) for m in (9, 10, 11, 12)]
        assert_allclose([step["mean"] for step in row["fc"]], want.mean, atol=1e-10)
        assert_allclose([step["upper"] for step in row["fc"]], want.upper, atol=1e-10)
        same(row["kpss"], flat(gt.kpss(y)))
        assert_allclose(row["acf"], gt.acf(y, 5), atol=1e-14)
        assert row["strength"] == pytest.approx(gt.seasonal_strength(y, 12), rel=1e-12)
        assert row["mae"] == pytest.approx(gt.mae(y, series(panel, row["store"], "fc")), rel=1e-9)
        assert_allclose([step["mean"] for step in row["croston"]], gt.croston_forecast(y, 2), atol=1e-12)

    tidy = (
        panel.group_by("store")
        .agg(gp.naive_forecast("sales", steps=3, by="month", every="1mo").alias("fc"))
        .explode("fc")
        .unnest("fc")
    )
    assert tidy.columns == ["store", "month", "mean", "lower", "upper"] and tidy.height == 6


def test_over_keeps_every_row_in_place(panel):
    out = panel.with_columns(
        gp.standardize("sales").over("store").alias("z"),
        gp.difference("sales", by="month").over("store").alias("d1"),
        gp.ewma("sales", span=6, by="month").over("store").alias("ewma"),
        gp.deseasonalize("sales", 12, by="month").over("store").alias("adjusted"),
        gp.mstl("sales", periods=[12], by="month").over("store").alias("parts"),
        gp.seasonal_decompose("sales", period=12, by="month").over("store").alias("classical"),
    )
    # Nothing moved: the frame's own columns are as they were.
    assert out.select(panel.columns).equals(panel)

    for store in ("A", "B"):
        y = series(panel, store)
        got = out.filter(pl.col("store") == store).sort("month")
        assert_allclose(got["z"].to_numpy(), gt.standardize(y), atol=1e-9)
        assert got["d1"][0] is None
        assert_allclose(got["d1"][1:].to_numpy(), gt.difference(y), atol=1e-12)
        assert_allclose(got["ewma"].to_numpy(), gt.ewma(y, span=6), atol=1e-12)
        assert_allclose(got["adjusted"].to_numpy(), gt.deseasonalize(y, 12), atol=1e-12)
        parts = got["parts"].struct.unnest()
        assert_allclose(parts["seasonal_12"].to_numpy(), gt.mstl(y, [12]).seasonal[0], atol=1e-12)
        classical = got["classical"].struct.unnest()
        assert_allclose(
            classical["trend"].fill_null(np.nan).to_numpy(),
            gt.seasonal_decompose(y, 12).trend,
            atol=1e-12,
            equal_nan=True,
        )


def test_lazy_schemas_match_what_comes_back(frame):
    exprs = [
        gp.kpss("ar").alias("kpss"),
        gp.acf("ar", 3).alias("acf"),
        gp.ndiffs("ar").alias("ndiffs"),
        gp.mae("y", "fc").alias("mae"),
        gp.find_periods("y").alias("periods"),
        gp.granger_causality("x", "ar", lags=2).alias("granger"),
        gp.catch22("y", short_names=True).alias("features"),
        gp.box_cox_lambda("y").alias("lmbda"),
    ]
    lazy = frame.lazy().select(exprs)
    assert lazy.collect_schema() == lazy.collect().schema

    for expr in (
        gp.theta_forecast("y", steps=3, by="month", every="1mo"),
        gp.croston_forecast("demand", steps=3),
        gp.mstl("y", periods=[12, 4]),
        gp.seasonal_decompose("y", period=12),
        gp.difference("y"),
    ):
        lazy = frame.lazy().select(expr.alias("out"))
        assert lazy.collect_schema() == lazy.collect().schema


def test_both_surfaces_cover_the_same_functions():
    numpy_only = {
        # Fitted on one series and applied to another. In Polars the
        # transforms take `train=` and `inverse_transform` undoes them.
        "StandardScaler", "MinMaxScaler", "RobustScaler", "QuantileTransformer", "BoxCox",
        "YeoJohnson", "Differencer", "SeasonalDifferencer", "Detrender", "Deseasonalizer",
        # Index arithmetic, and the backtest's result types.
        "expanding_window_split", "sliding_window_split", "Backtest", "BacktestFold",
        # A whole matrix at once: in Polars use `catch22` in `group_by`.
        "catch22_batch", "CATCH22_NAMES", "CATCH24_NAMES",
        # Result types.
        "Forecast", "Decomposition", "MstlDecomposition", "Regression", "LagRegression",
        "Fit", "Spectrum", "LagMatrix",
        # Drops rows, and a lag is `pl.col(...).shift(k)` already.
        "lag_matrix",
        # Clustering works on whole collections: matrices, barycenters,
        # scores, and fit objects. The row-wise distances and the three
        # models are on both surfaces.
        "KMeans", "KMedoids", "KMedoidsAssignment", "KShape", "adjusted_rand_index",
        "cross_distances", "dba", "dtw_path", "euclidean", "euclidean_barycenter",
        "kmedoids_precomputed", "lb_keogh", "pairwise_distances", "sbd_with_shift",
        "shape_extraction", "silhouette_samples", "silhouette_score", "soft_dtw_barycenter",
        "soft_dtw_divergence",
    }
    # The fitted values are an attribute of `Fit` on the NumPy side.
    polars_only = {"box_cox_lambda", "yeo_johnson_lambda", "fitted", "inverse_transform"}
    results = {name for name in gt.__all__ if name.endswith("Result")} | {"PeriodCandidate"}
    assert set(gt.__all__) - set(gp.__all__) - results == numpy_only
    assert set(gp.__all__) - set(gt.__all__) == polars_only
