"""Forecasting models, splits and backtesting on the NumPy surface,
checked against statsforecast and statsmodels."""

import math
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

import gannet_ts as gt

sf = pytest.importorskip("statsforecast.models")


@pytest.fixture(scope="module")
def data() -> dict[str, np.ndarray]:
    """Twelve years of a trending monthly series, plus an ARMA(2, 1)
    series and its integral with drift."""
    rng = np.random.default_rng(7)
    t = np.arange(144)
    y = 50 + 0.3 * t + 6 * np.sin(2 * math.pi * t / 12) + rng.normal(size=144)
    rng.normal(size=1008)
    e = rng.normal(size=400)
    arma = np.zeros(400)
    for i in range(2, 400):
        arma[i] = 0.6 * arma[i - 1] - 0.2 * arma[i - 2] + e[i] + 0.4 * e[i - 1]
    return {"y": y, "arma": arma + 10, "arima": np.cumsum(arma) + 0.2 * np.arange(400)}


def reference(model, y, steps, level=95):
    return model.fit(y).predict(steps, level=[level])


# ---- baselines -------------------------------------------------------------


@pytest.mark.parametrize(
    "ours, theirs",
    [
        (lambda y: gt.naive_forecast(y, 15), sf.Naive()),
        (lambda y: gt.seasonal_naive_forecast(y, 15, period=12), sf.SeasonalNaive(12)),
        (lambda y: gt.drift_forecast(y, 15), sf.RandomWalkWithDrift()),
        (lambda y: gt.historic_average_forecast(y, 15), sf.HistoricAverage()),
    ],
)
def test_baselines_match_statsforecast(data, ours, theirs):
    got, want = ours(data["y"]), reference(theirs, data["y"], 15)
    assert_allclose(got.mean, want["mean"], atol=1e-10)
    assert_allclose(got.lower, want["lo-95"], atol=1e-6)
    assert_allclose(got.upper, want["hi-95"], atol=1e-6)


def test_level_sets_the_interval_width(data):
    wide = gt.naive_forecast(data["y"], 5, level=99)
    narrow = gt.naive_forecast(data["y"], 5, level=80)
    want = reference(sf.Naive(), data["y"], 5, level=80)
    assert_allclose(narrow.lower, want["lo-80"], atol=1e-6)
    assert np.all(wide.upper - wide.lower > narrow.upper - narrow.lower)
    with pytest.raises(ValueError):
        gt.naive_forecast(data["y"], 5, level=0.95 * 200)


# ---- Croston ---------------------------------------------------------------


def test_croston_matches_statsforecast(intermittent):
    got = gt.croston_forecast(intermittent, 4)
    assert got.shape == (4,) and np.all(got == got[0])
    want = sf.CrostonClassic().fit(intermittent).predict(1)["mean"][0]
    assert got[0] == pytest.approx(want, rel=1e-12)

    got = gt.croston_forecast(intermittent, 1, variant="sba")
    want = sf.CrostonSBA().fit(intermittent).predict(1)["mean"][0]
    assert got[0] == pytest.approx(want, rel=1e-12)

    got = gt.croston_forecast(intermittent, 1, variant="tsb", alpha=0.2, interval_alpha=0.1)
    want = sf.TSB(alpha_d=0.2, alpha_p=0.1).fit(intermittent).predict(1)["mean"][0]
    assert got[0] == pytest.approx(want, rel=1e-12)

    with pytest.raises(ValueError):
        gt.croston_forecast(intermittent, 1, variant="nope")


# ---- Theta -----------------------------------------------------------------


def test_theta_matches_statsforecast(data):
    y = data["y"]
    got = gt.theta_forecast(y, 6)
    want = reference(sf.Theta(season_length=1), y, 6)
    assert_allclose(got.mean, want["mean"], atol=1e-9)
    # statsforecast simulates Theta's intervals, so its bounds are noisy
    # (they aren't even monotone in the step) and only roughly comparable.
    assert_allclose(got.lower, want["lo-95"], atol=1.5)

    got = gt.theta_forecast(y, 6, period=12)
    want = reference(sf.Theta(season_length=12, decomposition_type="multiplicative"), y, 6)
    assert_allclose(got.mean, want["mean"], atol=2e-3)


def test_dynamic_theta_is_close_to_statsforecast(data):
    y = data["y"]
    # Past the end of the data the trend line keeps updating with each
    # forecast, as in statsforecast and R's forecTheta::dstm.
    got = gt.theta_forecast(y, 6, dynamic=True)
    want = reference(sf.DynamicTheta(season_length=1), y, 6)
    assert_allclose(got.mean, want["mean"], atol=1e-9)

    # With a season the optimisers stop at slightly different alphas.
    # R's forecTheta::dstm lands between the two.
    got = gt.theta_forecast(y, 6, period=12, dynamic=True)
    want = reference(sf.DynamicTheta(season_length=12), y, 6)
    assert_allclose(got.mean, want["mean"], atol=0.01)


# ---- ARIMA -----------------------------------------------------------------


def test_arima_matches_statsmodels(data):
    ARIMA = pytest.importorskip("statsmodels.tsa.arima.model").ARIMA
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = ARIMA(data["arma"], order=(2, 0, 1)).fit().get_forecast(6)
        got = gt.arima_forecast(data["arma"], 6, order=(2, 0, 1), method="mle")
        assert_allclose(got.mean, want.predicted_mean, atol=1e-3)
        assert_allclose(got.lower, want.conf_int(0.05)[:, 0], atol=0.01)
        assert_allclose(got.upper, want.conf_int(0.05)[:, 1], atol=0.01)

        want = ARIMA(data["arima"], order=(1, 1, 1), trend="t").fit().get_forecast(6)
        for method in ("css", "mle", "css-mle"):
            got = gt.arima_forecast(data["arima"], 6, order=(1, 1, 1), method=method)
            assert_allclose(got.mean, want.predicted_mean, atol=0.01)


def test_arima_settings(data):
    y = data["y"]
    seasonal = gt.arima_forecast(y, 12, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))
    assert seasonal.mean.shape == (12,)
    assert np.all(seasonal.lower < seasonal.mean) and np.all(seasonal.mean < seasonal.upper)
    flat = gt.arima_forecast(y, 3, order=(0, 1, 0), include_constant=False)
    assert_allclose(flat.mean, y[-1], atol=1e-9)
    with pytest.raises(ValueError):
        gt.arima_forecast(y, 3, order=(1, 0, 0), method="nope")


# ---- exponential smoothing -------------------------------------------------


def test_holt_winters_matches_statsmodels_with_fixed_parameters(data):
    hw = pytest.importorskip("statsmodels.tsa.holtwinters")
    y = data["y"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = hw.SimpleExpSmoothing(y, initialization_method="known", initial_level=y[0]).fit(
            smoothing_level=0.3, optimized=False
        )
        got = gt.holt_winters_forecast(y, 6, trend=False, alpha=0.3)
        assert_allclose(got.mean, want.forecast(6), atol=1e-9)

        want = hw.Holt(
            y, initialization_method="known", initial_level=y[0], initial_trend=y[1] - y[0]
        ).fit(smoothing_level=0.3, smoothing_trend=0.1, optimized=False)
        got = gt.holt_winters_forecast(y, 6, alpha=0.3, beta=0.1)
        assert_allclose(got.mean, want.forecast(6), atol=1e-9)


def test_holt_winters_fits_its_own_parameters(data):
    y = data["y"]
    got = gt.holt_winters_forecast(y, 12, period=12)
    # The series climbs 0.3 a step around a 12-step cycle.
    assert_allclose(got.mean, 50 + 0.3 * np.arange(144, 156) + 6 * np.sin(2 * math.pi * np.arange(144, 156) / 12), atol=3.0)
    damped = gt.holt_winters_forecast(y, 12, period=12, damped=True, seasonal="multiplicative")
    assert np.all(np.isfinite(damped.mean))


# ---- the general entry point -----------------------------------------------


def test_forecast_by_name_matches_the_named_functions(data):
    y = data["y"]
    pairs = [
        (gt.forecast(y, 6, "naive"), gt.naive_forecast(y, 6)),
        (gt.forecast(y, 6, "seasonal_naive", period=12), gt.seasonal_naive_forecast(y, 6, period=12)),
        (gt.forecast(y, 6, "drift"), gt.drift_forecast(y, 6)),
        (gt.forecast(y, 6, "historic_average"), gt.historic_average_forecast(y, 6)),
        (gt.forecast(y, 6, "theta", period=12), gt.theta_forecast(y, 6, period=12)),
        (gt.forecast(y, 6, "auto_arima", period=12), gt.auto_arima_forecast(y, 6, period=12)),
        (
            gt.forecast(y, 6, "arima", order=(1, 1, 0), level=80),
            gt.arima_forecast(y, 6, order=(1, 1, 0), level=80),
        ),
        (
            gt.forecast(y, 6, gt.Model("holt_winters", period=12)),
            gt.holt_winters_forecast(y, 6, period=12),
        ),
        (
            gt.forecast(y, 6, "lag_regression", lags=[1, 12], trend=True),
            gt.lag_regression_forecast(y, 6, lags=[1, 12], trend=True),
        ),
    ]
    for got, want in pairs:
        assert_allclose(got.mean, want.mean, atol=1e-10)
        assert_allclose(got.lower, want.lower, atol=1e-10)
        assert_allclose(got.upper, want.upper, atol=1e-10)


def test_forecast_rejects_bad_settings(data):
    y = data["y"]
    with pytest.raises(ValueError, match="unknown model"):
        gt.forecast(y, 3, "prophet")
    with pytest.raises(ValueError):
        gt.forecast(y, 3, "theta", seasons=12)
    with pytest.raises(ValueError):
        gt.forecast(y, 3, "seasonal_naive")
    with pytest.raises(ValueError):
        gt.forecast(y, 3, gt.Model("naive"), period=12)


def test_stl_forecast(data):
    y = data["y"]
    got = gt.stl_forecast(y, 12, period=12)
    truth = 50 + 0.3 * np.arange(144, 156) + 6 * np.sin(2 * math.pi * np.arange(144, 156) / 12)
    assert_allclose(got.mean, truth, atol=3.0)
    assert np.all(got.lower < got.mean) and np.all(got.mean < got.upper)

    # The inner model forecasts the seasonally adjusted series, and the
    # last fitted cycle is added back.
    parts = gt.stl(y, 12)
    inner = gt.drift_forecast(y - parts.seasonal, 12)
    got = gt.stl_forecast(y, 12, period=12, model="drift")
    assert_allclose(got.mean, inner.mean + parts.seasonal[-12:], atol=1e-8)

    by_name = gt.forecast(y, 12, "stl", period=12, model="arima", order=(1, 1, 0))
    direct = gt.stl_forecast(y, 12, period=12, model=gt.Model("arima", order=(1, 1, 0)))
    assert_allclose(by_name.mean, direct.mean, atol=1e-10)
    assert np.all(np.isfinite(gt.stl_forecast(y, 6, period=12, robust=True).mean))
    with pytest.raises(ValueError):
        gt.stl_forecast(y, 6, period=12, model="croston")


# ---- splits ----------------------------------------------------------------


def test_expanding_window_split_matches_sklearn():
    TimeSeriesSplit = pytest.importorskip("sklearn.model_selection").TimeSeriesSplit
    got = gt.expanding_window_split(100, 60, 10)
    want = list(TimeSeriesSplit(n_splits=4, test_size=10).split(np.arange(100)))
    assert len(got) == 4
    for (train, test), (sk_train, sk_test) in zip(got, want):
        assert (train.start, train.stop) == (0, sk_train[-1] + 1)
        assert (test.start, test.stop) == (sk_test[0], sk_test[-1] + 1)

    got = gt.expanding_window_split(100, 58, 10, gap=2)
    want = list(TimeSeriesSplit(n_splits=4, test_size=10, gap=2).split(np.arange(100)))
    for (train, test), (sk_train, sk_test) in zip(got, want):
        assert (train.start, train.stop) == (0, sk_train[-1] + 1)
        assert (test.start, test.stop) == (sk_test[0], sk_test[-1] + 1)


def test_split_options():
    y = np.arange(50.0)
    folds = gt.expanding_window_split(y, 20, 5, step=10)
    assert folds == [
        (slice(0, 20), slice(20, 25)),
        (slice(0, 30), slice(30, 35)),
        (slice(0, 40), slice(40, 45)),
    ]
    assert_allclose(y[folds[1][1]], [30, 31, 32, 33, 34])

    folds = gt.sliding_window_split(50, 20, 5, step=10, gap=1)
    assert folds == [
        (slice(0, 20), slice(21, 26)),
        (slice(10, 30), slice(31, 36)),
        (slice(20, 40), slice(41, 46)),
    ]
    assert gt.expanding_window_split(10, 20, 5) == []


# ---- backtesting -----------------------------------------------------------


def test_backtest_refits_on_every_fold(data):
    y = data["y"]
    bt = gt.backtest(y, "theta", horizon=12, initial_train=96, period=12, level=90)
    splits = gt.expanding_window_split(len(y), 96, 12)
    assert len(bt) == len(splits) == 4
    assert bt.forecast.shape == bt.actual.shape == bt.lower.shape == bt.upper.shape == (4, 12)

    for fold, (train, test) in zip(bt.folds, splits):
        assert (fold.train, fold.test) == (train, test)
        assert_allclose(fold.actual, y[test])
        want = gt.theta_forecast(y[train], 12, period=12, level=90)
        assert_allclose(fold.forecast, want.mean, atol=1e-10)
        assert_allclose(fold.lower, want.lower, atol=1e-10)
        assert_allclose(fold.upper, want.upper, atol=1e-10)


def test_backtest_scores(data):
    y = data["y"]
    bt = gt.backtest(y, "seasonal_naive", horizon=12, initial_train=96, period=12, level=90)
    errors = np.abs(bt.actual - bt.forecast)

    assert_allclose(bt.scores(), errors.mean(axis=1), atol=1e-12)
    assert bt.mean_score("mae") == pytest.approx(errors.mean())
    assert_allclose(bt.scores("rmse"), np.sqrt((errors**2).mean(axis=1)), atol=1e-12)
    assert_allclose(bt.scores_by_horizon("mae"), errors.mean(axis=0), atol=1e-12)
    assert_allclose(bt.scores(lambda a, f: np.max(np.abs(a - f))), errors.max(axis=1), atol=1e-12)
    assert_allclose(
        bt.scores("pinball_loss", q=0.9),
        [gt.pinball_loss(a, f, 0.9) for a, f in zip(bt.actual, bt.forecast)],
    )
    assert_allclose(
        bt.scores("mase", period=12),
        [gt.mase(f.actual, f.forecast, y[f.train], period=12) for f in bt.folds],
    )
    with pytest.raises(ValueError):
        bt.scores_by_horizon("mase")

    inside = (bt.actual >= bt.lower) & (bt.actual <= bt.upper)
    assert bt.coverage() == pytest.approx(inside.mean())
    assert bt.winkler_score() == pytest.approx(
        gt.winkler_score(bt.actual.ravel(), bt.lower.ravel(), bt.upper.ravel(), level=90)
    )


def test_backtest_options(data, intermittent):
    y = data["y"]
    bt = gt.backtest(y, gt.Model("naive"), horizon=6, initial_train=60, step=24, gap=2, window="sliding")
    assert [(f.train, f.test) for f in bt.folds] == gt.sliding_window_split(144, 60, 6, step=24, gap=2)
    assert bt.lower is None and bt.level is None
    with pytest.raises(ValueError):
        bt.coverage()
    with pytest.raises(ValueError):
        bt.winkler_score()

    inner = gt.Model("stl", period=12, model="drift")
    assert len(gt.backtest(y, inner, horizon=12, initial_train=96)) == 4

    demand = gt.backtest(intermittent, "croston", horizon=5, initial_train=150, variant="sba")
    assert demand.forecast.shape == (10, 5)
    with pytest.raises(ValueError):
        gt.backtest(intermittent, "croston", horizon=5, initial_train=150, level=90)
    with pytest.raises(ValueError):
        gt.backtest(y, "naive", horizon=12, initial_train=140)
    with pytest.raises(ValueError):
        gt.backtest(y, "naive", horizon=12, initial_train=96, window="nope")
