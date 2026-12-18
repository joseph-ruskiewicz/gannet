"""Statistics and tests on the NumPy surface, checked against
statsmodels, SciPy, arch and pycatch22."""

import dataclasses
from importlib import metadata

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import stats
from statsmodels.stats import diagnostic as smd
from statsmodels.tsa import stattools as smt

import gannet_ts as gt

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def skewed() -> np.ndarray:
    return np.random.default_rng(12).gamma(2.0, size=150)


@pytest.fixture(scope="module")
def driven(ar1) -> np.ndarray:
    """A series that follows `ar1` with a one-step delay."""
    rng = np.random.default_rng(13)
    out = 0.5 * np.roll(ar1, 1) + rng.normal(size=len(ar1))
    out[0] = 0.0
    return out


# ---- correlation -----------------------------------------------------------


def test_acf_matches_statsmodels(ar1):
    got = gt.acf(ar1, 20)
    assert len(got) == 21 and got[0] == 1.0
    assert_allclose(got, smt.acf(ar1, nlags=20), atol=1e-12)


def test_pacf_matches_statsmodels(ar1):
    # Durbin-Levinson on the biased autocovariances: statsmodels' "ldb".
    assert_allclose(gt.pacf(ar1, 20), smt.pacf(ar1, nlags=20, method="ldb"), atol=1e-12)


def test_ccf_matches_statsmodels(ar1, driven):
    got = gt.ccf(ar1, driven, 10)
    assert len(got) == 11
    assert_allclose(got, smt.ccf(ar1, driven, adjusted=False, nlags=11), atol=1e-12)


# ---- stationarity ----------------------------------------------------------


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_kpss_matches_statsmodels_at_the_same_lag(ar1, walk, regression):
    for series in (ar1, walk):
        got = gt.kpss(series, regression=regression)
        # gannet truncates Schwert's 12 * (n / 100) ** 0.25 (14 here), as
        # R's tseries::kpss.test(lshort=FALSE) does. statsmodels' "legacy"
        # rounds it up (15) and its default picks the lag from the data,
        # so compare with the lag given.
        assert got.lags_used == 14
        want = smt.kpss(series, regression=regression, nlags=14)
        assert got.statistic == pytest.approx(want[0], rel=1e-9)
        assert got.p_value == pytest.approx(want[1], abs=1e-6)
        assert got.critical_5pct == pytest.approx(want[3]["5%"])
        assert got.reject_stationarity == (want[1] < 0.05)
    assert not gt.kpss(ar1).reject_stationarity
    assert gt.kpss(walk).reject_stationarity


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_phillips_perron_matches_arch(ar1, walk, regression):
    unitroot = pytest.importorskip("arch.unitroot")
    for series in (ar1, walk):
        got = gt.phillips_perron(series, regression=regression)
        want = unitroot.PhillipsPerron(series, trend=regression)
        assert got.statistic == pytest.approx(want.stat, rel=1e-9)
        assert got.lags_used == want.lags
        # Recorded disagreement: the statistics agree to rounding and the
        # p-values don't. On the random walk with regression="c" gannet
        # gives 0.4402706 and arch 0.4440276. Both use a MacKinnon
        # response surface, of different vintages.
        assert got.p_value == pytest.approx(want.pvalue, abs=5e-3)
        for name, value in want.critical_values.items():
            assert got.critical_values[name] == pytest.approx(value, abs=0.02)
    assert gt.phillips_perron(ar1).reject_unit_root
    assert not gt.phillips_perron(walk).reject_unit_root
    assert gt.phillips_perron(ar1, lags=4).lags_used == 4


def test_zivot_andrews_matches_statsmodels(ar1, walk):
    for series in (ar1, walk):
        got = gt.zivot_andrews(series)
        want = smt.zivot_andrews(series, regression="c", autolag="AIC")
        assert got.statistic == pytest.approx(want[0], rel=1e-8)
        assert got.p_value == pytest.approx(want[1], abs=1e-8)
        assert got.lags_used == want[3]
        assert got.break_index == want[4]
        for name, value in want[2].items():
            assert got.critical_values[name] == pytest.approx(value)


def test_ndiffs_and_nsdiffs(ar1, walk, monthly):
    assert gt.ndiffs(ar1) == 0
    assert gt.ndiffs(walk) == 1
    assert gt.ndiffs(np.cumsum(walk)) == 2
    assert gt.ndiffs(np.cumsum(walk), max_d=1) == 1
    assert gt.nsdiffs(monthly, 12) == 1
    assert gt.nsdiffs(ar1, 12) == 0
    assert gt.nsdiffs(monthly, 12, test="ocsb") in (0, 1)
    with pytest.raises(ValueError):
        gt.nsdiffs(monthly, 12, test="nope")


# ---- residual diagnostics --------------------------------------------------


def test_ljung_box_matches_statsmodels(noise):
    got = gt.ljung_box(noise, 10)
    want = smd.acorr_ljungbox(noise, lags=[10])
    assert got.statistic == pytest.approx(want.lb_stat.iloc[0], rel=1e-10)
    assert got.df == 10
    # Recorded disagreement: same statistic (9.42493833), p-value
    # 0.4928446 from gannet and 0.4923051 from statsmodels and R's
    # pchisq. gannet's Ljung-Box uses the Wilson-Hilferty normal
    # approximation to the chi-squared tail.
    assert got.p_value == pytest.approx(want.lb_pvalue.iloc[0], abs=2e-3)

    got = gt.ljung_box(noise, 10, fitted_params=2)
    want = smd.acorr_ljungbox(noise, lags=[10], model_df=2)
    assert got.df == 8
    assert got.p_value == pytest.approx(want.lb_pvalue.iloc[0], abs=2e-3)


def test_jarque_bera_matches_scipy(skewed, noise):
    for x in (skewed, noise):
        got, want = gt.jarque_bera(x), stats.jarque_bera(x)
        assert got.statistic == pytest.approx(want.statistic, rel=1e-10)
        assert got.p_value == pytest.approx(want.pvalue, rel=1e-8)
    assert gt.jarque_bera(skewed).reject_normality


def test_shapiro_wilk_matches_scipy(skewed, noise):
    for x in (skewed, noise):
        got, want = gt.shapiro_wilk(x), stats.shapiro(x)
        assert got.statistic == pytest.approx(want.statistic, rel=1e-8)
        assert got.p_value == pytest.approx(want.pvalue, rel=1e-6)
    assert gt.shapiro_wilk(skewed).reject_normality
    assert not gt.shapiro_wilk(noise).reject_normality


def test_lilliefors_statistic_matches_statsmodels(skewed, noise):
    for x in (skewed, noise):
        got, want = gt.lilliefors(x), smd.lilliefors(x)
        assert got.statistic == pytest.approx(want[0], rel=1e-10)
    # Recorded disagreement in the p-value only. On the normal sample
    # gannet gives 0.4917491 and statsmodels 0.5421289. On the skewed
    # one gannet gives 5.3e-06 and statsmodels stops at its table floor
    # of 0.001. statsmodels interpolates a simulated table. gannet uses
    # the Dallal-Wilkinson formula.
    assert gt.lilliefors(noise).p_value == pytest.approx(smd.lilliefors(noise)[1], abs=0.08)
    assert gt.lilliefors(skewed).reject_normality
    assert not gt.lilliefors(noise).reject_normality


def test_arch_lm_matches_statsmodels(noise):
    got, want = gt.arch_lm(noise, lags=5), smd.het_arch(noise, nlags=5)
    assert got.statistic == pytest.approx(want[0], rel=1e-9)
    assert got.p_value == pytest.approx(want[1], rel=1e-8)
    assert got.df == 5
    assert gt.arch_lm(noise).df == 10


# ---- seasonality -----------------------------------------------------------


def test_friedman_matches_scipy(monthly):
    blocks = monthly.reshape(-1, 12)
    got, want = gt.friedman_test(monthly, 12), stats.friedmanchisquare(*blocks.T)
    assert got.statistic == pytest.approx(want.statistic, rel=1e-10)
    assert got.p_value == pytest.approx(want.pvalue, rel=1e-8)
    assert (got.df, got.seasonal) == (11, True)


def test_kruskal_wallis_matches_scipy(monthly, noise):
    groups = [monthly[phase::12] for phase in range(12)]
    got, want = gt.kruskal_wallis_test(monthly, 12), stats.kruskal(*groups)
    assert got.statistic == pytest.approx(want.statistic, rel=1e-10)
    assert got.p_value == pytest.approx(want.pvalue, rel=1e-8)
    # The test reads the series as given, so a trend this steep hides
    # the cycle. Take the trend out first.
    assert not got.seasonal
    assert gt.kruskal_wallis_test(gt.detrend(monthly), 12).seasonal
    assert not gt.kruskal_wallis_test(noise, 12).seasonal


def test_seasonality_checks_agree_with_each_other(monthly, noise):
    assert gt.seasonal_strength(monthly, 12) > 0.9
    assert gt.seasonal_strength(noise, 12) < 0.4
    assert gt.qs_test(monthly, 12).seasonal
    assert not gt.qs_test(noise, 12).seasonal
    ch = gt.canova_hansen(monthly, 12)
    assert ch.reject_stable_seasonality == (ch.statistic > ch.critical_5pct)
    found = gt.find_periods(monthly)
    assert found and found[0].period == 12
    assert found[0].acf > 0.5


# ---- two series ------------------------------------------------------------


def test_granger_matches_statsmodels(ar1, driven):
    got = gt.granger_causality(driven, ar1, 2)
    want = smt.grangercausalitytests(np.column_stack([driven, ar1]), [2])[2][0]
    assert got.f_statistic == pytest.approx(want["ssr_ftest"][0], rel=1e-8)
    assert got.f_p_value == pytest.approx(want["ssr_ftest"][1], rel=1e-6)
    assert (got.df_num, got.df_denom) == (want["ssr_ftest"][3], want["ssr_ftest"][2])
    assert got.chi2_statistic == pytest.approx(want["ssr_chi2test"][0], rel=1e-8)
    assert got.chi2_p_value == pytest.approx(want["ssr_chi2test"][1], rel=1e-6)
    assert got.lr_statistic == pytest.approx(want["lrtest"][0], rel=1e-8)
    assert got.lr_p_value == pytest.approx(want["lrtest"][1], rel=1e-6)
    assert got.causes
    assert not gt.granger_causality(ar1, driven, 2).causes


def test_engle_granger_matches_statsmodels(walk):
    rng = np.random.default_rng(14)
    tied = walk + rng.normal(size=len(walk))
    loose = np.cumsum(rng.normal(size=len(walk)))

    got = gt.engle_granger(tied, walk)
    want = smt.coint(tied, walk, trend="c", autolag="aic")
    assert got.statistic == pytest.approx(want[0], rel=1e-8)
    assert got.p_value == pytest.approx(want[1], abs=1e-8)
    for name, value in zip(("1%", "5%", "10%"), want[2]):
        assert got.critical_values[name] == pytest.approx(value, rel=1e-8)
    assert got.cointegrated

    got = gt.engle_granger(loose, walk)
    want = smt.coint(loose, walk, trend="c", autolag="aic")
    assert got.statistic == pytest.approx(want[0], rel=1e-8)
    assert got.p_value == pytest.approx(want[1], abs=1e-6)
    assert not got.cointegrated


# ---- features --------------------------------------------------------------


def test_catch24_matches_pycatch22(monthly, noise):
    pycatch22 = pytest.importorskip("pycatch22")
    assert metadata.version("pycatch22").startswith("1.0.")
    for series in (monthly, noise):
        want = pycatch22.catch22_all(list(series), catch24=True, short_names=True)
        got = gt.catch24(series)
        assert list(got) == want["names"] == list(gt.CATCH24_NAMES)
        assert_allclose(list(got.values()), want["values"], rtol=1e-9, atol=1e-12)
        assert list(gt.catch22(series).items()) == list(got.items())[:22]
        short = gt.catch24(series, short_names=True)
        assert list(short) == want["short_names"]
        assert list(short.values()) == list(got.values())


def test_catch22_v1_edge_cases():
    pycatch22 = pytest.importorskip("pycatch22")
    rng = np.random.default_rng(22)
    for n in (1, 2, 3, 5, 11, 39, 40, 81, 100, 127, 201, 500):
        x = rng.standard_normal(n)
        for y in (x, x.cumsum(), x.round(), np.ones(n)):
            expected = pycatch22.catch22_all(y, catch24=True)
            assert_allclose(list(gt.catch24(y).values()), expected["values"], rtol=1e-6, atol=1e-9)

    for bad in (np.nan, np.inf, -np.inf):
        rows = np.array([[1, 2, 3], [1, bad, 3]])
        assert np.isnan(list(gt.catch24(rows[1]).values())).all()
        batch = gt.catch22_batch(rows)
        assert np.isfinite(batch[0]).all() and np.isnan(batch[1]).all()


def test_catch22_batch(monthly, noise):
    rows = np.vstack([monthly[:200], noise])
    batch = gt.catch22_batch(rows)
    assert batch.shape == (2, 22)
    assert_allclose(batch[0], list(gt.catch22(monthly[:200]).values()), rtol=1e-12)
    assert_allclose(batch[1], list(gt.catch22(noise).values()), rtol=1e-12)
    assert gt.catch22_batch(rows, catch24=True).shape == (2, 24)
    with pytest.raises(ValueError):
        gt.catch22_batch(monthly)


# ---- results ---------------------------------------------------------------


def test_results_are_frozen(ar1):
    result = gt.kpss(ar1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.statistic = 0.0  # type: ignore[misc]


def test_bad_input_raises(ar1):
    with pytest.raises(ValueError):
        gt.kpss(ar1, regression="nope")
    with pytest.raises(ValueError):
        gt.acf([1.0, float("nan"), 2.0])
    with pytest.raises(ValueError):
        gt.granger_causality(ar1, ar1[:-1], 2)
