"""Transforms on the NumPy surface, checked against scikit-learn, pandas,
SciPy and statsmodels."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy import signal, stats
from sklearn import preprocessing as skp
from statsmodels.tsa.seasonal import MSTL
from statsmodels.tsa.seasonal import seasonal_decompose as sm_seasonal_decompose

import gannet_ts as gt


def column(y: np.ndarray) -> np.ndarray:
    return y.reshape(-1, 1)


# ---- scalers ---------------------------------------------------------------


def test_center_and_standardize(monthly):
    assert_allclose(gt.center(monthly), monthly - monthly.mean(), atol=1e-12)
    # gannet divides by the sample standard deviation (ddof=1).
    # scikit-learn's StandardScaler divides by the population one.
    assert_allclose(gt.standardize(monthly), stats.zscore(monthly, ddof=1), atol=1e-12)


def test_min_max_scale_matches_sklearn(monthly):
    want = skp.MinMaxScaler().fit_transform(column(monthly))[:, 0]
    assert_allclose(gt.min_max_scale(monthly), want, atol=1e-12)


def test_robust_scale_matches_sklearn(monthly):
    want = skp.RobustScaler().fit_transform(column(monthly))[:, 0]
    assert_allclose(gt.robust_scale(monthly), want, atol=1e-12)


@pytest.mark.parametrize("output", ["uniform", "normal"])
def test_quantile_transform_matches_sklearn(monthly, output):
    sk = skp.QuantileTransformer(n_quantiles=len(monthly), output_distribution=output)
    want = sk.fit_transform(column(monthly))[:, 0]
    assert_allclose(gt.quantile_transform(monthly, output=output), want, atol=1e-8)


def test_fitted_scalers_match_sklearn_on_new_data(monthly):
    train, test = monthly[:200], monthly[200:]

    ours = gt.MinMaxScaler().fit(train)
    sk = skp.MinMaxScaler().fit(column(train))
    assert (ours.min, ours.max) == (train.min(), train.max())
    assert_allclose(ours.transform(test), sk.transform(column(test))[:, 0], atol=1e-12)
    assert_allclose(ours.inverse_transform(ours.transform(test)), test, atol=1e-10)

    ours = gt.RobustScaler().fit(train)
    sk = skp.RobustScaler().fit(column(train))
    assert ours.center == pytest.approx(sk.center_[0])
    assert ours.scale == pytest.approx(sk.scale_[0])
    assert_allclose(ours.transform(test), sk.transform(column(test))[:, 0], atol=1e-12)

    ours = gt.RobustScaler(quantile_range=(0.1, 0.9)).fit(train)
    sk = skp.RobustScaler(quantile_range=(10, 90)).fit(column(train))
    assert_allclose(ours.transform(test), sk.transform(column(test))[:, 0], atol=1e-12)

    ours = gt.StandardScaler().fit(train)
    assert ours.mean == pytest.approx(train.mean())
    assert ours.std_dev == pytest.approx(train.std(ddof=1))
    assert_allclose(ours.transform(test), (test - train.mean()) / train.std(ddof=1), atol=1e-12)
    assert_allclose(ours.inverse_transform(ours.transform(test)), test, atol=1e-10)


@pytest.mark.parametrize("output", ["uniform", "normal"])
def test_fitted_quantile_transformer_matches_sklearn(output):
    rng = np.random.default_rng(42)
    x = rng.normal(size=300)
    train, test = x[:200], x[200:]
    # One landmark per training point: both libraries keep the sorted
    # sample. With fewer landmarks scikit-learn 1.10 no longer returns
    # np.percentile's values, so the two differ. See
    # test_quantile_landmarks_are_percentiles.
    ours = gt.QuantileTransformer(output, n_quantiles=200).fit(train)
    sk = skp.QuantileTransformer(n_quantiles=200, output_distribution=output).fit(column(train))
    assert_allclose(ours.quantiles, sk.quantiles_[:, 0], atol=1e-12)
    assert_allclose(ours.transform(test), sk.transform(column(test))[:, 0], atol=1e-8)
    # Values outside the training range clip to the same bounds.
    outside = np.array([-100.0, 100.0])
    assert_allclose(ours.transform(outside), sk.transform(column(outside))[:, 0], atol=1e-8)
    inside = test[(test > train.min()) & (test < train.max())]
    assert_allclose(ours.inverse_transform(ours.transform(inside)), inside, atol=1e-4)


def test_quantile_landmarks_are_percentiles():
    train = np.random.default_rng(42).normal(size=200)
    ours = gt.QuantileTransformer(n_quantiles=50).fit(train)
    assert len(ours.quantiles) == 50
    assert_allclose(ours.quantiles, np.percentile(train, np.linspace(0, 100, 50)), atol=1e-12)


# ---- power transforms ------------------------------------------------------


def test_box_cox_matches_scipy(monthly):
    z, lmbda = gt.box_cox(monthly)
    want, want_lmbda = stats.boxcox(monthly)
    # Both maximise the same likelihood. The optimisers stop about 4e-7
    # apart in lambda, where the likelihood is flat to 1e-12.
    assert lmbda == pytest.approx(want_lmbda, abs=1e-5)
    assert stats.boxcox_llf(lmbda, monthly) == pytest.approx(
        stats.boxcox_llf(want_lmbda, monthly), abs=1e-9
    )
    assert_allclose(z, want, atol=1e-3)
    # At a given lambda the transform is the same to rounding.
    assert_allclose(gt.box_cox(monthly, 0.3)[0], stats.boxcox(monthly, 0.3), atol=1e-11)
    assert_allclose(gt.box_cox(monthly, 0.0)[0], np.log(monthly), atol=1e-12)
    assert_allclose(gt.inv_box_cox(stats.boxcox(monthly, 0.3), 0.3), monthly, atol=1e-10)


def test_box_cox_pearsonr_is_close_to_scipy(monthly):
    # Recorded disagreement: scipy.stats.boxcox_normmax(method="pearsonr")
    # gives 0.8281619978 here and gannet gives 0.8259912224. The
    # probability-plot correlation is flat near its maximum (the two
    # values score 0.98362490 and 0.98362488), so the gap is in the
    # optimisers' stopping rules.
    _, lmbda = gt.box_cox(monthly, "pearsonr")
    assert lmbda == pytest.approx(stats.boxcox_normmax(monthly, method="pearsonr"), abs=5e-3)


def test_box_cox_guerrero_needs_a_period(monthly):
    _, lmbda = gt.box_cox(monthly, "guerrero", period=12)
    assert -1.0 <= lmbda <= 2.0
    with pytest.raises(ValueError):
        gt.box_cox(monthly, "guerrero")
    with pytest.raises(ValueError):
        gt.box_cox(monthly - 100.0)


def test_yeo_johnson_matches_scipy(monthly):
    y = monthly - 70.0
    z, lmbda = gt.yeo_johnson(y)
    want, want_lmbda = stats.yeojohnson(y)
    assert lmbda == pytest.approx(want_lmbda, abs=1e-6)
    assert_allclose(z, want, atol=1e-5)
    assert_allclose(gt.yeo_johnson(y, 0.3)[0], stats.yeojohnson(y, 0.3), atol=1e-11)
    assert_allclose(gt.inv_yeo_johnson(stats.yeojohnson(y, 0.3), 0.3), y, atol=1e-10)


def test_power_transform_classes(monthly):
    train, test = monthly[:200], monthly[200:]
    bc = gt.BoxCox().fit(train)
    assert bc.lmbda == pytest.approx(gt.box_cox(train)[1])
    assert_allclose(bc.transform(test), stats.boxcox(test, bc.lmbda), atol=1e-10)
    assert_allclose(bc.inverse_transform(bc.transform(test)), test, atol=1e-9)
    assert gt.BoxCox(0.5).fit(train).lmbda == 0.5

    yj = gt.YeoJohnson().fit(train - 70.0)
    assert_allclose(yj.transform(test - 70.0), stats.yeojohnson(test - 70.0, yj.lmbda), atol=1e-10)
    assert_allclose(yj.inverse_transform(yj.transform(test - 70.0)), test - 70.0, atol=1e-9)


# ---- differencing ----------------------------------------------------------


def test_difference_matches_numpy(monthly):
    assert_allclose(gt.difference(monthly), np.diff(monthly), atol=1e-12)
    assert_allclose(gt.difference(monthly, 2), np.diff(monthly, 2), atol=1e-12)
    assert_allclose(gt.seasonal_difference(monthly, 12), monthly[12:] - monthly[:-12], atol=1e-12)
    twice = gt.seasonal_difference(monthly, 12, 2)
    once = monthly[12:] - monthly[:-12]
    assert_allclose(twice, once[12:] - once[:-12], atol=1e-12)


def test_differencers_restore_levels(monthly):
    train, future = monthly[:200], monthly[200:]

    d = gt.Differencer(2).fit(train)
    assert d.d == 2
    assert_allclose(d.transform(train), np.diff(train, 2), atol=1e-12)
    assert_allclose(d.inverse_transform(d.transform(train)), train, atol=1e-8)
    # Differences of the future, continued from the training tail.
    steps = np.diff(monthly, 2)[198:]
    assert_allclose(d.inverse_forecast(steps), future, atol=1e-8)

    s = gt.SeasonalDifferencer(12).fit(train)
    assert (s.period, s.d) == (12, 1)
    assert_allclose(s.inverse_transform(s.transform(train)), train, atol=1e-8)
    steps = (monthly[12:] - monthly[:-12])[188:]
    assert_allclose(s.inverse_forecast(steps), future, atol=1e-8)


# ---- gap filling -----------------------------------------------------------


def test_fills_match_pandas(monthly):
    gappy = monthly.copy()
    gappy[[0, 1, 5, 6, 7, 100, 238, 239]] = np.nan
    s = pd.Series(gappy)
    assert_allclose(gt.forward_fill(gappy), s.ffill(), equal_nan=True)
    assert_allclose(gt.backward_fill(gappy), s.bfill(), equal_nan=True)
    assert_allclose(gt.linear_interpolate(gappy), s.interpolate(limit_direction="both"), atol=1e-12)


# ---- smoothing -------------------------------------------------------------


def test_ewma_matches_pandas(monthly):
    s = pd.Series(monthly)
    assert_allclose(gt.ewma(monthly, 0.3), s.ewm(alpha=0.3, adjust=False).mean(), atol=1e-11)
    assert_allclose(gt.ewma(monthly, span=10), s.ewm(span=10, adjust=False).mean(), atol=1e-11)
    assert_allclose(
        gt.ewma(monthly, half_life=4), s.ewm(halflife=4, adjust=False).mean(), atol=1e-11
    )
    with pytest.raises(ValueError):
        gt.ewma(monthly)
    with pytest.raises(ValueError):
        gt.ewma(monthly, 0.3, span=10)


def test_sma_matches_pandas_and_statsmodels(monthly):
    want = pd.Series(monthly).rolling(5, center=True).mean()
    assert_allclose(gt.sma(monthly, 5), want, atol=1e-11, equal_nan=True)
    # An even window is the 2 x m centred average classical decomposition uses.
    want = sm_seasonal_decompose(monthly, period=12).trend
    assert_allclose(gt.sma(monthly, 12), want, atol=1e-11, equal_nan=True)


def test_loess_is_close_to_lowess(monthly):
    lowess = pytest.importorskip("statsmodels.nonparametric.smoothers_lowess").lowess
    want = lowess(monthly, np.arange(len(monthly)), frac=0.3, it=0, return_sorted=False)
    # Recorded disagreement: gannet's loess places and scales its window
    # differently from Cleveland's lowess (R and statsmodels agree with
    # each other to 1e-11), so the two smooths differ by up to 0.013
    # on this series, whose values run from 45 to 125.
    assert_allclose(gt.loess(monthly, 0.3), want, atol=0.05)


# ---- trend and season ------------------------------------------------------


def test_detrend_matches_scipy_and_polyfit(monthly):
    t = np.arange(len(monthly))
    assert_allclose(gt.detrend(monthly), signal.detrend(monthly), atol=1e-10)
    assert_allclose(gt.detrend(monthly, 0), signal.detrend(monthly, type="constant"), atol=1e-10)
    assert_allclose(gt.detrend(monthly, 2), monthly - np.polyval(np.polyfit(t, monthly, 2), t), atol=1e-9)


def test_detrender_extends_the_trend(monthly):
    train = monthly[:200]
    d = gt.Detrender().fit(train)
    slope, intercept = np.polyfit(np.arange(200), train, 1)
    assert d.degree == 1
    assert_allclose(d.trend(200, 40), intercept + slope * np.arange(200, 240), atol=1e-9)
    assert_allclose(d.inverse_transform(d.transform(train)), train, atol=1e-9)
    assert_allclose(d.inverse_forecast(np.zeros(40)), intercept + slope * np.arange(200, 240), atol=1e-9)


@pytest.mark.parametrize("mode", ["additive", "multiplicative"])
def test_seasonal_decompose_matches_statsmodels(monthly, mode):
    want = sm_seasonal_decompose(monthly, period=12, model=mode)
    got = gt.seasonal_decompose(monthly, 12, mode=mode)
    assert_allclose(got.trend, want.trend, atol=1e-10, equal_nan=True)
    assert_allclose(got.seasonal, want.seasonal, atol=1e-10)
    assert_allclose(got.residual, want.resid, atol=1e-10, equal_nan=True)

    if mode == "additive":
        assert_allclose(gt.deseasonalize(monthly, 12), monthly - want.seasonal, atol=1e-10)
    else:
        assert_allclose(
            gt.deseasonalize(monthly, 12, mode=mode), monthly / want.seasonal, atol=1e-10
        )


def test_deseasonalizer_round_trips(monthly):
    train = monthly[:200]
    want = sm_seasonal_decompose(train, period=12)
    d = gt.Deseasonalizer(12).fit(train)
    assert (d.period, d.mode) == (12, "additive")
    assert_allclose(d.seasonal_indices, want.seasonal[:12], atol=1e-10)
    assert_allclose(d.inverse_transform(d.transform(train)), train, atol=1e-10)
    # 200 = 16 * 12 + 8, so the forecast starts at phase 8.
    assert_allclose(d.inverse_forecast(np.zeros(12)), np.roll(want.seasonal[:12], -8), atol=1e-10)


def test_mstl_is_close_to_statsmodels(hourly):
    got = gt.mstl(hourly, [24, 168])
    assert got.periods == (24, 168)
    assert got.seasonal.shape == (2, len(hourly))
    assert_allclose(got.trend + got.seasonal.sum(axis=0) + got.residual, hourly, atol=1e-10)

    # Recorded disagreement. MSTL is built on STL, and gannet's STL
    # tracks statsmodels' only to a few percent of the seasonal
    # amplitude (see test_loess_is_close_to_lowess). Largest gaps here:
    # trend 0.011, seasonal 24 0.087, seasonal 168 0.161, against
    # amplitudes of 3 and 2.
    want = MSTL(hourly, periods=(24, 168)).fit()
    assert_allclose(got.trend, want.trend, atol=0.05)
    assert_allclose(got.seasonal[0], want.seasonal[:, 0], atol=0.2)
    assert_allclose(got.seasonal[1], want.seasonal[:, 1], atol=0.3)
    assert np.corrcoef(got.seasonal[0], want.seasonal[:, 0])[0, 1] > 0.999
    assert np.corrcoef(got.seasonal[1], want.seasonal[:, 1])[0, 1] > 0.995


def test_mstl_options(hourly):
    one = gt.mstl(hourly[:480], [24], windows=[13], iterations=1, robust=True)
    assert one.seasonal.shape == (1, 480)
    with pytest.raises(ValueError):
        gt.mstl(hourly, [24, 168], windows=[11])


# ---- class behaviour -------------------------------------------------------


def test_classes_need_fit_and_chain(monthly):
    scaler = gt.StandardScaler()
    with pytest.raises(ValueError):
        scaler.transform(monthly)
    with pytest.raises(ValueError):
        _ = scaler.mean
    assert scaler.fit(monthly) is scaler
    assert_allclose(gt.StandardScaler().fit_transform(monthly), gt.standardize(monthly), atol=1e-12)
    with pytest.raises(AttributeError):
        scaler.mean = 0.0  # type: ignore[misc]


def test_inputs_are_checked(monthly):
    with pytest.raises(ValueError):
        gt.standardize(monthly.reshape(20, 12))
    with pytest.raises(ValueError):
        gt.sma(monthly, 0)
    with pytest.raises(ValueError):
        gt.quantile_transform(monthly, output="cauchy")
    # Lists, ints and strided views are accepted.
    assert_allclose(gt.center([1, 2, 3]), [-1.0, 0.0, 1.0])
    assert_allclose(gt.center(monthly[::2]), monthly[::2] - monthly[::2].mean(), atol=1e-12)
