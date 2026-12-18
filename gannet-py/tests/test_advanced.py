import numpy as np
import pytest
from gannet_ts import advanced as ga
from gannet_ts import datasets as gd


def test_patterns():
    y = np.tile([1.0, 4.0, 2.0, 3.0], 4)
    profile = ga.matrix_profile(y, 4)
    assert profile.indices[0] == 4
    np.testing.assert_allclose(profile.distances, 0, atol=1e-6)
    x = gd.cbf(2, seed=1).x
    model = ga.MiniRocket(x, features=336, seed=12)
    assert model.transform(x).shape == (6, 336)
    np.testing.assert_array_equal(model.transform(x[:1]), model.transform(x)[:1])
    with pytest.raises(ValueError):
        model.transform(x[:, :10])


def test_reconcile():
    s = np.array([[1, 1], [1, 0], [0, 1]])
    f = np.array([[9.0, 12.0], [2.0, 6.0], [4.0, 6.0]])
    r = ga.reconcile(f, s)
    np.testing.assert_allclose(r, [[8, 12], [3, 6], [5, 6]])
    np.testing.assert_allclose(
        ga.reconcile(f[1:], s, method="bottom_up"), [[6, 12], [2, 6], [4, 6]]
    )
    cov = np.diag([2.0, 1.0, 1.0])
    np.testing.assert_allclose(
        ga.reconcile(f[:, 0], s, covariance=cov), [7.5, 2.75, 4.75]
    )
    with pytest.raises(ValueError):
        ga.reconcile(f, s, covariance=-cov)
    with pytest.raises(ValueError):
        ga.reconcile(f, s * 0)


def test_var_vecm():
    rng = np.random.default_rng(2)
    walk = rng.normal(size=240).cumsum()
    y = np.column_stack((walk, walk + rng.normal(size=240) * 0.15))
    v = ga.var(y, lags=2)
    assert v.forecast(5).shape == (5, 2)
    np.testing.assert_allclose(
        ga.vecm(y, lags=2, rank=2).forecast(5), v.forecast(5), atol=1e-9
    )
    fit = ga.vecm(y, lags=2, rank=1)
    assert np.linalg.matrix_rank(fit.impact) == 1
    assert abs(np.diff(fit.forecast(10)[-1])[0]) < 0.12
    with pytest.raises(ValueError):
        ga.var(y[:4], lags=2)
    with pytest.raises(ValueError):
        ga.vecm(y, rank=3)
    with pytest.raises(ValueError):
        ga.var(np.ones((100, 2)))


def test_garch_recursion():
    g = ga.Garch(omega=0.1, alpha=0.2, beta=0.7, variance=1.0)
    assert g.forecast(1)[0] == 1
    g.update(2.0)
    np.testing.assert_allclose(g.forecast(3), [1.6, 1.54, 1.486])
    with pytest.raises(ValueError):
        ga.Garch(0.1, 0.2, 0.9, 1.0)
    with pytest.raises(ValueError):
        g.update(np.nan)


def test_garch_fit():
    pytest.importorskip("scipy")
    f = ga.garch(np.random.default_rng(3).normal(size=400))
    assert f.alpha + f.beta < 1
    assert np.all(f.forecast(5) > 0)


def test_online():
    y = np.arange(30.0)
    m = ga.OnlineSES(0.35)
    for v in y:
        m.update(v)
    expected = 0.0
    for v in y:
        expected = 0.65 * expected + 0.35 * v
    np.testing.assert_allclose(m.forecast(4), expected)
    with pytest.raises(ValueError):
        m.update(np.inf)
    assert m.count == 30
    with pytest.raises(ValueError):
        ga.OnlineSES(0.1).forecast(1)


def test_chronos(monkeypatch):
    import sys
    import types

    monkeypatch.setitem(
        sys.modules, "torch", types.SimpleNamespace(tensor=np.array, float32=np.float32)
    )

    class Pipeline:
        def predict_quantiles(self, inputs, prediction_length, quantile_levels):
            assert inputs.shape == (1, 10)
            assert prediction_length == 3
            np.testing.assert_allclose(quantile_levels, [0.1, 0.5, 0.9])
            return np.tile([1.0, 2.0, 4.0], (1, 3, 1)), np.full((1, 3), 2.2)

    result = ga.chronos_forecast(np.arange(10), 3, pipeline=Pipeline(), level=80)
    np.testing.assert_allclose(result.mean, [2.2] * 3)
    np.testing.assert_allclose(result.lower, [1.0] * 3)
    np.testing.assert_allclose(result.upper, [4.0] * 3)


def test_tbats():
    pytest.importorskip("tbats")
    y = np.tile([1.0, 3.0, 2.0, 5.0], 12) + np.arange(48) * 0.01
    result = ga.tbats_forecast(y, 4, periods=[4], use_arma_errors=False)
    assert result.mean.shape == (4,)
    assert (result.lower <= result.upper).all()


@pytest.mark.parametrize(
    "method", ["naive", "seasonal_naive", "historic_average", "drift"]
)
def test_streaming_matches_batch(method):
    import gannet_ts as gt

    opts = {"period": 4} if method == "seasonal_naive" else {}
    model = ga.OnlineBaseline(method, **opts)
    y = gd.ausbeer().values
    with pytest.raises(ValueError):
        model.forecast(4)
    for i, v in enumerate(y, 1):
        model.update(v)
        if i >= 5 and i % 11 == 0:
            batch = gt.forecast(y[:i], 9, method, level=90, **opts)
            stream = model.forecast(9, level=90)
            for attr in ("mean", "lower", "upper"):
                np.testing.assert_allclose(
                    getattr(stream, attr), getattr(batch, attr), rtol=1e-11
                )
    with pytest.raises(ValueError):
        model.update(np.nan)
    assert model.count == len(y)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_vector_forecasts_match_statsmodels(p):
    tsa = pytest.importorskip("statsmodels.tsa.api")
    from statsmodels.tsa.vector_ar.vecm import VECM

    d = gd.uschange()
    x = np.column_stack((d.values, d.predictors))
    np.testing.assert_allclose(
        ga.var(x, lags=p).forecast(8), tsa.VAR(x).fit(p).forecast(x[-p:], 8), atol=1e-10
    )
    y = np.cumsum(x[:, :2], axis=0)
    expected = (
        VECM(y, k_ar_diff=p - 1, coint_rank=1, deterministic="co")
        .fit()
        .predict(steps=8)
    )
    np.testing.assert_allclose(
        ga.vecm(y, lags=p, rank=1).forecast(8), expected, atol=1e-8
    )


def test_garch_variances_match_arch():
    arch = pytest.importorskip("arch")
    residuals = 100 * np.diff(np.log(gd.gasoline().values))
    fit = arch.arch_model(residuals, mean="Zero", p=1, q=1, rescale=False).fit(
        disp="off", tol=1e-10
    )
    expected = fit.forecast(horizon=8).variance.to_numpy()[-1]
    np.testing.assert_allclose(
        ga.garch(residuals).forecast(8), expected, rtol=2e-5, atol=1e-5
    )


def test_reconcile_actual_tourism_hierarchy():
    t = gd.tourism()
    state = np.array(t.state)
    bottom = t.values[:, -4:]
    s = np.vstack(
        [np.ones(len(state)), np.unique(state)[:, None] == state, np.eye(len(state))]
    )
    all_series = ga.reconcile(bottom, s, method="bottom_up")
    np.testing.assert_allclose(all_series[0], all_series[1:9].sum(axis=0))
    np.testing.assert_allclose(all_series[9:], bottom)
