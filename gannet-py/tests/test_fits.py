"""Fit details, the added tests and spectra, and the regressor
builders, on both surfaces. References are SciPy and statsmodels."""

import math
import warnings

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose

import gannet_ts as gt
import gannet_ts.polars as gp

MODELS = [
    ("auto_arima", dict(period=12)),
    ("arima", dict(order=(1, 1, 1))),
    ("arima", dict(order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), method="mle")),
    ("holt_winters", dict(period=12)),
    ("theta", dict(period=12)),
    ("theta", dict(dynamic=True)),
    ("naive", {}),
    ("seasonal_naive", dict(period=12)),
    ("drift", {}),
    ("historic_average", {}),
    ("croston", dict(variant="sba")),
    ("lag_regression", dict(lags=[1, 12], trend=True)),
    ("stl", dict(period=12, model="theta")),
]


def _series(name: str, monthly: np.ndarray, intermittent: np.ndarray) -> np.ndarray:
    return intermittent if name == "croston" else monthly


@pytest.mark.parametrize("name, params", MODELS)
def test_a_fit_forecasts_what_the_forecast_function_does(name, params, monthly, intermittent):
    y = _series(name, monthly, intermittent)
    fit = gt.fit(y, name, **params)
    direct = gt.forecast(y, 6, name, **params)
    for level in (95.0, 80.0):
        again = fit.forecast(6, level=level)
        want = direct if level == 95.0 else gt.forecast(y, 6, name, level=level, **params)
        assert_allclose(again.mean, want.mean, equal_nan=True)
        assert_allclose(again.lower, want.lower, equal_nan=True)
        assert_allclose(again.upper, want.upper, equal_nan=True)
    assert fit.model == name
    assert fit.fitted.shape == fit.residuals.shape == y.shape
    assert_allclose(fit.residuals, y - fit.fitted, equal_nan=True)


@pytest.mark.parametrize("name, params", MODELS)
def test_the_polars_fit_matches_the_numpy_one(name, params, monthly, intermittent):
    y = _series(name, monthly, intermittent)
    fit = gt.fit(y, name, **params)
    frame = pl.DataFrame({"y": y})

    lazy = frame.lazy().select(gp.fit("y", name, **params).alias("fit"))
    assert lazy.collect_schema() == lazy.collect().schema
    row = lazy.collect().unnest("fit").row(0, named=True)
    assert list(row) == list(fit.params)
    for key, value in fit.params.items():
        assert_allclose(np.asarray(row[key], dtype=float), value, equal_nan=True)

    fitted = frame.select(gp.fitted("y", name, **params))["y"]
    assert fitted.null_count() == int(np.isnan(fit.fitted).sum())
    assert_allclose(fitted.to_numpy(), fit.fitted, equal_nan=True)


def test_fit_and_fitted_follow_by_and_groups(monthly):
    months = pl.date_range(pl.date(2000, 1, 1), pl.date(2019, 12, 1), "1mo", eager=True)
    frame = pl.DataFrame({"month": months, "y": monthly})
    want = gt.fit(monthly, "theta", period=12)

    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=3)
    out = shuffled.with_columns(f=gp.fitted("y", "theta", period=12, by="month")).sort("month")
    assert_allclose(out["f"].to_numpy(), want.fitted)

    two = pl.concat([frame.with_columns(g=pl.lit("a")), frame.with_columns(g=pl.lit("b"), y=pl.col("y") * 2)])
    params = (
        two.group_by("g")
        .agg(gp.fit("y", "theta", period=12, by="month").alias("fit"))
        .unnest("fit")
        .sort("g")
    )
    assert params["alpha"][0] == pytest.approx(want.params["alpha"])
    assert params["slope"][1] == pytest.approx(2 * want.params["slope"], rel=1e-6)
    over = two.with_columns(f=gp.fitted("y", "theta", period=12, by="month").over("g"))
    assert_allclose(over.filter(pl.col("g") == "a")["f"].to_numpy(), want.fitted)


def test_auto_arima_reports_the_model_it_chose(monthly):
    fit = gt.fit(monthly, "auto_arima", period=12)
    p, d, q = fit.params["order"]
    big_p, big_d, big_q = fit.params["seasonal_order"]
    assert fit.params["period"] == 12
    assert len(fit.params["ar"]) == p and len(fit.params["ma"]) == q
    assert len(fit.params["seasonal_ar"]) == big_p and len(fit.params["seasonal_ma"]) == big_q
    assert fit.params["aicc"] > fit.params["aic"]

    # Refitting that order by hand gives the same model.
    same = gt.fit(
        monthly, "arima", order=(p, d, q), seasonal_order=(big_p, big_d, big_q, 12),
        include_constant=fit.params["intercept"] != 0.0,
    )
    assert_allclose(same.forecast(12).mean, fit.forecast(12).mean, rtol=1e-6)


def test_arima_residuals_match_statsmodels(monthly):
    arima = pytest.importorskip("statsmodels.tsa.arima.model")
    fit = gt.fit(monthly, "arima", order=(1, 1, 1), method="mle")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = arima.ARIMA(monthly, order=(1, 1, 1), trend="t").fit()
    # Past the first few rows, where the two start their filters differently.
    assert_allclose(fit.residuals[10:], ref.resid[10:], atol=0.02)
    # One-step errors: no drift, and a spread of sigma.
    tail = fit.residuals[10:]
    assert abs(tail.mean()) < 0.2
    assert tail.std() == pytest.approx(math.sqrt(fit.params["sigma2"]), rel=0.05)


def test_holt_winters_reports_its_weights_and_states(monthly):
    fixed = gt.fit(monthly, "holt_winters", period=12, alpha=0.3, beta=0.1, gamma=0.2)
    assert fixed.params["alpha"] == 0.3 and fixed.params["beta"] == 0.1 and fixed.params["gamma"] == 0.2
    assert len(fixed.params["seasonal"]) == 12
    assert fixed.params["sse"] == pytest.approx(float(np.sum(fixed.residuals**2)))
    best = gt.fit(monthly, "holt_winters", period=12)
    assert best.params["sse"] <= fixed.params["sse"]


def test_fit_rejects_bad_input(monthly):
    with pytest.raises(ValueError, match="unknown model"):
        gt.fit(monthly, "prophet")
    with pytest.raises(ValueError, match="does not take"):
        gt.fit(monthly, "naive", period=12)
    with pytest.raises(ValueError):
        gt.fit(monthly, "theta").forecast(3, level=120)
    with pytest.raises(pl.exceptions.ComputeError):
        pl.DataFrame({"y": [1.0, None, 3.0]}).select(gp.fit("y", "naive"))


# ---- tests ------------------------------------------------------------------


@pytest.fixture(scope="module")
def skewed() -> dict[str, np.ndarray]:
    """Residuals whose spread grows with the first of two regressors."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 2))
    return {"x": x, "e": rng.normal(size=300) * (1 + 0.8 * np.abs(x[:, 0]))}


def test_kolmogorov_smirnov_matches_scipy(skewed):
    stats = pytest.importorskip("scipy.stats")
    got = gt.kolmogorov_smirnov(skewed["e"], mean=0.1, std=1.3)
    # A frozen distribution: scipy 1.18 no longer takes `args` with a named one.
    ref = stats.kstest(skewed["e"], stats.norm(0.1, 1.3).cdf)
    assert got.statistic == pytest.approx(ref.statistic, abs=1e-12)
    assert got.p_value == pytest.approx(ref.pvalue, abs=1e-8)
    with pytest.raises(ValueError, match="positive std"):
        gt.kolmogorov_smirnov(skewed["e"], std=0.0)


def test_breusch_pagan_and_white_match_statsmodels(skewed):
    diagnostic = pytest.importorskip("statsmodels.stats.diagnostic")
    e, x = skewed["e"], skewed["x"]
    design = np.column_stack([np.ones(len(e)), x])
    for got, ref, df in (
        (gt.breusch_pagan(e, x), diagnostic.het_breuschpagan(e, design), 2),
        (gt.white(e, x), diagnostic.het_white(e, design), 5),
    ):
        assert got.statistic == pytest.approx(ref[0], rel=1e-10)
        assert got.p_value == pytest.approx(ref[1], abs=1e-12)
        assert got.df == df
    original = gt.breusch_pagan(e, x, form="original")
    assert original.statistic != gt.breusch_pagan(e, x).statistic
    with pytest.raises(ValueError, match="form must be"):
        gt.breusch_pagan(e, x, form="lm")
    with pytest.raises(ValueError, match="rows"):
        gt.white(e, x[:-1])

    frame = pl.DataFrame({"e": e, "a": x[:, 0], "b": x[:, 1]})
    row = frame.select(bp=gp.breusch_pagan("e", "a", "b"), w=gp.white("e", "a", "b")).row(0, named=True)
    assert row["bp"]["statistic"] == pytest.approx(gt.breusch_pagan(e, x).statistic)
    assert row["w"]["p_value"] == pytest.approx(gt.white(e, x).p_value)


def test_johansen_matches_statsmodels():
    vecm = pytest.importorskip("statsmodels.tsa.vector_ar.vecm")
    rng = np.random.default_rng(1)
    a = rng.normal(size=300).cumsum()
    series = np.column_stack([a, a + rng.normal(size=300), rng.normal(size=300).cumsum()])
    for trend, det_order in (("c", 0), ("ct", 1), ("n", -1)):
        got = gt.johansen(series, trend=trend, lags=2)
        ref = vecm.coint_johansen(series, det_order, 2)
        assert_allclose(got.eigenvalues, ref.eig, rtol=1e-9, atol=1e-12)
        assert_allclose(got.trace_statistics, ref.lr1, rtol=1e-9, atol=1e-9)
        assert_allclose(got.max_eigen_statistics, ref.lr2, rtol=1e-9, atol=1e-9)
        assert_allclose(got.trace_critical_values, ref.cvt)
        assert_allclose(got.max_eigen_critical_values, ref.cvm)
        assert_allclose(np.abs(got.eigenvectors), np.abs(ref.evec.T), rtol=1e-7)
    # One shared trend among three series, found at lag 1.
    assert gt.johansen(series).rank == 1

    frame = pl.DataFrame({"a": series[:, 0], "b": series[:, 1], "c": series[:, 2]})
    row = frame.select(gp.johansen("a", "b", "c", lags=2).alias("j")).row(0, named=True)["j"]
    want = gt.johansen(series, lags=2)
    assert row["rank"] == want.rank
    assert_allclose(row["trace_statistics"], want.trace_statistics)
    assert_allclose(row["trace_critical_95pct"], want.trace_critical_values[:, 1])
    assert_allclose(row["eigenvectors"], want.eigenvectors.ravel())

    with pytest.raises(ValueError, match="2 to 12 series"):
        gt.johansen(series[:, :1])
    with pytest.raises(ValueError, match="more than"):
        gt.johansen(series[:8])
    with pytest.raises(ValueError, match="at least two"):
        gp.johansen("a")


def test_acovf_and_its_confidence_band_match_statsmodels(ar1):
    stattools = pytest.importorskip("statsmodels.tsa.stattools")
    assert_allclose(gt.acovf(ar1, 10), stattools.acovf(ar1, nlag=10, fft=False), atol=1e-12)
    for alpha in (0.05, 0.2):
        _, band = stattools.acf(ar1, nlags=10, alpha=alpha)
        assert_allclose(gt.acf_confint(ar1, 10, alpha=alpha), band, atol=1e-8)
    with pytest.raises(ValueError, match="alpha"):
        gt.acf_confint(ar1, 10, alpha=1.0)

    row = pl.DataFrame({"y": ar1}).select(
        cov=gp.acovf("y", 10), band=gp.acf_confint("y", 10)
    ).row(0, named=True)
    assert_allclose(row["cov"], gt.acovf(ar1, 10))
    assert_allclose(row["band"]["upper"], gt.acf_confint(ar1, 10)[:, 1])


def test_spectra_match_scipy(hourly):
    signal = pytest.importorskip("scipy.signal")
    freqs, power = gt.periodogram(hourly, fs=24.0)
    ref_freqs, ref_power = signal.periodogram(hourly, fs=24.0)
    assert_allclose(freqs, ref_freqs, atol=1e-12)
    assert_allclose(power, ref_power, rtol=1e-9, atol=1e-12)

    for options in (
        dict(),
        dict(nperseg=128, noverlap=32, window="hamming", detrend="linear"),
        dict(nperseg=100, window="blackman", detrend="none", fs=24.0),
        dict(nperseg=64, window="boxcar"),
    ):
        got = gt.welch(hourly, **options)
        scipy_options = dict(options, detrend=False) if options.get("detrend") == "none" else options
        ref_freqs, ref_power = signal.welch(hourly, **scipy_options)
        assert_allclose(got.freqs, ref_freqs, atol=1e-12)
        assert_allclose(got.power, ref_power, rtol=1e-9, atol=1e-12)

    # The daily cycle is the strongest one past the trend.
    spectrum = gt.welch(hourly, nperseg=336, detrend="linear")
    assert spectrum.freqs[np.argmax(spectrum.power[1:]) + 1] == pytest.approx(1 / 24, abs=1e-3)

    for bad in (dict(nperseg=0), dict(nperseg=64, noverlap=64), dict(window="kaiser"), dict(detrend="mean"), dict(fs=0.0)):
        with pytest.raises(ValueError):
            gt.welch(hourly, **bad)

    row = pl.DataFrame({"y": hourly}).select(
        w=gp.welch("y", nperseg=128), p=gp.periodogram("y", fs=24.0)
    ).row(0, named=True)
    assert_allclose(row["w"]["power"], gt.welch(hourly, nperseg=128).power)
    assert_allclose(row["p"]["freqs"], freqs)


# ---- features ----------------------------------------------------------------


def test_a_subset_of_catch22_matches_the_full_set(monthly, hourly):
    full = gt.catch24(monthly)
    short = gt.catch24(monthly, short_names=True)
    picked = gt.catch22(monthly, features=["DN_Mean", "dfa", "CO_trev_1_num"])
    assert list(picked) == ["DN_Mean", "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1", "CO_trev_1_num"]
    for name, value in picked.items():
        assert value == full[name]
    by_short = gt.catch22(monthly, features=["dfa", "trev"], short_names=True)
    assert by_short == {"dfa": short["dfa"], "trev": short["trev"]}

    rows = np.vstack([hourly[:500], hourly[500:1000]])
    batch = gt.catch22_batch(rows, features=["trev", "mode_5"])
    assert batch.shape == (2, 2)
    whole = gt.catch22_batch(rows)
    assert_allclose(batch[:, 0], whole[:, gt.CATCH22_NAMES.index("CO_trev_1_num")])
    assert_allclose(batch[:, 1], whole[:, gt.CATCH22_NAMES.index("DN_HistogramMode_5")])

    with pytest.raises(ValueError, match="unknown catch22 feature"):
        gt.catch22(monthly, features=["entropy"])
    with pytest.raises(ValueError, match="empty"):
        gt.catch22_batch(rows, features=[])

    lazy = pl.DataFrame({"y": monthly}).lazy().select(gp.catch22("y", features=["dfa", "DN_Mean"]).alias("f"))
    assert lazy.collect_schema() == lazy.collect().schema
    row = lazy.collect().unnest("f").row(0, named=True)
    assert row == {"SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1": full["SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1"], "DN_Mean": full["DN_Mean"]}


# ---- regressor columns -------------------------------------------------------


def test_regressor_columns():
    assert_allclose(gt.linear_trend(3), [1, 2, 3])
    assert_allclose(gt.linear_trend(2, start=3), [4, 5])

    dummies = gt.seasonal_dummies(5, 3)
    assert_allclose(dummies, [[0, 0], [1, 0], [0, 1], [0, 0], [1, 0]])
    assert_allclose(gt.seasonal_dummies(2, 3, start=5), [[0, 1], [0, 0]])

    terms = gt.fourier_terms(24, 12, 2)
    t = np.arange(24)
    assert terms.shape == (24, 4)
    assert_allclose(terms[:, 0], np.sin(2 * math.pi * t / 12), atol=1e-12)
    assert_allclose(terms[:, 3], np.cos(4 * math.pi * t / 12), atol=1e-12)
    # At k = period / 2 the last sine is zero everywhere and is dropped.
    assert gt.fourier_terms(8, 4, 2).shape == (8, 3)
    # Forecast rows continue the fitting rows.
    assert_allclose(gt.fourier_terms(6, 12, 2, start=24), gt.fourier_terms(30, 12, 2)[24:])

    lagged = gt.lag_matrix(np.arange(6.0), [1, 3])
    assert lagged.start == 3
    assert_allclose(lagged.target, [3, 4, 5])
    assert_allclose(lagged.lags, [[2, 0], [3, 1], [4, 2]])

    for bad in (lambda: gt.seasonal_dummies(5, 1), lambda: gt.fourier_terms(5, 4, 3), lambda: gt.fourier_terms(5, 0, 1), lambda: gt.lag_matrix([1.0, 2.0], [5])):
        with pytest.raises(ValueError):
            bad()


def test_polars_regressor_columns_match_the_arrays(monthly):
    n = len(monthly)
    frame = pl.DataFrame({"y": monthly}).with_columns(
        gp.linear_trend(), *gp.seasonal_dummies(4), *gp.fourier_terms(12, 6)
    )
    assert frame.columns[1:5] == ["trend", "season_1", "season_2", "season_3"]
    assert frame.columns[-3:] == ["sin_5", "cos_5", "cos_6"]
    assert_allclose(frame["trend"].to_numpy(), gt.linear_trend(n))
    assert_allclose(frame.select(pl.col("^season_.*$")).to_numpy(), gt.seasonal_dummies(n, 4))
    assert_allclose(frame.select(pl.col("^(sin|cos)_.*$")).to_numpy(), gt.fourier_terms(n, 12, 6), atol=1e-12)

    later = pl.DataFrame({"y": monthly[:5]}).with_columns(
        gp.linear_trend(start=n), *gp.fourier_terms(12, 1, start=n)
    )
    assert_allclose(later["trend"].to_numpy(), gt.linear_trend(5, start=n))
    assert_allclose(later.select("sin_1", "cos_1").to_numpy(), gt.fourier_terms(5, 12, 1, start=n), atol=1e-12)

    # As regressors: a trend and a yearly cycle explain the series.
    fit = frame.select(gp.linear_regression("y", "trend", "sin_1", "cos_1").alias("r")).unnest("r")
    assert fit["r_squared"][0] > 0.99
    with pytest.raises(ValueError):
        gp.seasonal_dummies(1)
    with pytest.raises(ValueError):
        gp.fourier_terms(4, 3)


def test_arima_standard_errors_match_statsmodels():
    arima = pytest.importorskip("statsmodels.tsa.arima.model")
    rng = np.random.default_rng(7)
    e = rng.normal(size=600)
    a = np.zeros(600)
    for i in range(2, 600):
        a[i] = 0.6 * a[i - 1] - 0.2 * a[i - 2] + e[i] + 0.4 * e[i - 1]
    y = np.cumsum(a) + 0.2 * np.arange(600)

    params = gt.fit(y, "arima", order=(2, 1, 1), method="mle").params
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = arima.ARIMA(y, order=(2, 1, 1), trend="t").fit(cov_type="oim")
    got = np.r_[params["intercept_se"], params["ar_se"], params["ma_se"]]
    assert_allclose(got, ref.bse[:4], rtol=0.03)

    # Without a constant there is nothing to report for it.
    fixed = gt.fit(y, "arima", order=(2, 1, 1), include_constant=False).params
    assert math.isnan(fixed["intercept_se"])
    assert np.all(np.isfinite(fixed["ar_se"]))
