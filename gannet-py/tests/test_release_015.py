import numpy as np
import pytest
import gannet_ts as gt
import gannet_ts.datasets as gd


def linear():
    return pytest.importorskip("sklearn.linear_model").LinearRegression()


def test_dtw_regression():
    x = [[1, 1], [1, 1, 1], [3], [5, 5]]
    m = gt.dtw_knn_regression(x, [2.0, 4.0, 10.0, 20.0], k=3, weights="distance")
    np.testing.assert_allclose(m.predict([[1], [1, 1]]), [3, 3])
    assert gt.dtw_knn_regression(x, [2.0, 4.0, 10.0, 20.0], k=2).predict([[5]])[0] == 15
    with pytest.raises(ValueError):
        gt.dtw_knn_regression(x, [1, 2, 3, 4], weights="bad")


@pytest.mark.parametrize("strategy", ["recursive", "direct", "multi_output"])
def test_reduction_clone_and_equivalence(strategy):
    y = gd.ausbeer().values
    est = linear()
    m = gt.make_reduction(est, lags=4, strategy=strategy, horizon=5)
    f = gt.fit(y, m)
    assert not hasattr(est, "coef_")
    assert len(f.residuals) == len(y)
    if strategy == "recursive":
        model = linear().fit(np.lib.stride_tricks.sliding_window_view(y, 4)[:-1], y[4:])
        history = list(y)
        for _ in range(5):
            history.append(model.predict([history[-4:]])[0])
        expected = history[-5:]
    else:
        expected = gt.forecast(y, 5, strategy, lags=[1, 2, 3, 4]).mean
        with pytest.raises(ValueError):
            f.forecast(6)
    np.testing.assert_allclose(f.forecast(5).mean, expected)
    np.testing.assert_allclose(gt.forecast(y, 5, m).mean, expected)


def test_pipeline_comparison_backtest():
    y = gd.a10().values[:100]
    m = gt.make_reduction(linear(), lags=[1, 3, 12])
    pipeline = gt.Pipeline([gt.StandardScaler(), m])
    opts = dict(initial_train=60, horizon=3, gap=1, step=8, window="sliding")
    bt = gt.backtest(y, pipeline, **opts)
    for fold in bt.folds:
        np.testing.assert_allclose(
            fold.forecast, gt.forecast(y[fold.train], 4, m).mean[1:]
        )
    result = gt.compare_models(y, [pipeline, "naive"], **opts)
    assert len(result.leaderboard) == 2
    assert result.leaderboard[0]["mae"] == pytest.approx(
        min(bt.mean_score(), gt.backtest(y, "naive", **opts).mean_score())
    )
    np.testing.assert_allclose(
        result.forecast(2).mean, gt.forecast(y, 2, result.best_model).mean
    )


def test_global_does_not_cross_series():
    x = np.array([[0.0, 2.0, 4.0, 6.0], [100.0, 102.0, 104.0, 106.0]])
    m = gt.fit_global(x, gt.make_reduction(linear(), lags=1))
    np.testing.assert_allclose(m.forecast(2).mean, [[8.0, 10.0], [108.0, 110.0]])
    y = [np.arange(8.0), np.arange(100.0, 105.0)]
    m = gt.fit_global(
        y, gt.make_reduction(linear(), lags=2, strategy="multi_output", horizon=2)
    )
    np.testing.assert_allclose(m.forecast(2).mean, [[8, 9], [105, 106]])
    with pytest.raises(ValueError):
        gt.fit_global([[], [1, 2, 3]], gt.make_reduction(linear(), lags=1))


def test_bootstrap_paths():
    y = gd.ausbeer().values[:64]
    m = gt.Bootstrap(
        "naive", initial_train=24, horizon=4, step=4, n_samples=999, seed=19
    )
    f = gt.fit(y, m)
    expected = y[-1] + (y[24:].reshape(-1, 4) - y[23:-1:4, None])
    paths = f.sample(4)
    assert paths.shape == (999, 4)
    assert set(map(tuple, paths)) == set(map(tuple, expected))
    fc = f.forecast(4, level=80)
    np.testing.assert_allclose(fc.mean, y[-1])
    np.testing.assert_allclose(
        [fc.lower, fc.upper], np.quantile(paths, [0.1, 0.9], axis=0)
    )
    np.testing.assert_array_equal(gt.forecast(y, 4, m, level=80).lower, fc.lower)
    with pytest.raises(ValueError):
        f.forecast(5)
    with pytest.raises(ValueError):
        gt.fit(y, gt.Bootstrap("naive", initial_train=60, horizon=4))


@pytest.mark.parametrize(
    "model",
    [
        "naive",
        gt.Model("theta", period=4),
        gt.Model("arima", order=(1, 1, 0)),
        gt.Pipeline([gt.StandardScaler(), "drift"]),
    ],
)
def test_persist_native_without_refitting(tmp_path, model, monkeypatch):
    m = gt.fit(gd.ausbeer().values, model)
    path = tmp_path / "fit.gnt"
    gt.save_model(m, path)
    monkeypatch.setattr(gt._internal, "fit_model", None)
    with pytest.raises(ValueError, match="trusted"):
        gt.load_model(path)
    f = gt.load_model(path, trusted=True)
    np.testing.assert_equal(f.fitted, m.fitted)
    np.testing.assert_allclose(f.forecast(12).upper, m.forecast(12).upper)
    path.write_bytes(path.read_bytes()[:-7])
    with pytest.raises(ValueError):
        gt.load_model(path, trusted=True)


def test_persist_other_models(tmp_path):
    x = gd.cbf(4).x
    model = gt.make_reduction(linear(), lags=4)
    y = gd.ausbeer().values
    for f in (
        gt.fit_global(x, model),
        gt.fit(y, model),
        gt.fit(y, gt.Bootstrap(model, horizon=4, initial_train=150)),
        gt.fit(y, gt.Pipeline([gt.Differencer(), model])),
    ):
        f.save(tmp_path / "model")
        restored = gt.load_model(tmp_path / "model", trusted=True)
        np.testing.assert_equal(f.forecast(4).mean, restored.forecast(4).mean)
    knn = gt.dtw_knn_regression(x, np.arange(len(x)))
    gt.save_model(knn, tmp_path / "knn")
    np.testing.assert_equal(
        gt.load_model(tmp_path / "knn", trusted=True).predict(x), np.arange(len(x))
    )


def test_polars_dtw_regression():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    x = [[1.0, 2.0], [2.0, 3.0, 4.0], [4.0, 5.0]]
    model = gt.dtw_knn_regression(x, [2, 3, 4], k=2, weights="distance")
    df = pl.DataFrame({"x": x})
    result = df.lazy().select(gp.dtw_knn_regression("x", model)).collect()
    np.testing.assert_allclose(result["x"], model.predict(x))


def test_global_shared_coefficients_and_static_data():
    x = np.array([[1, 2, 4, 5, 8], [4, 0, 3, 4, 1]], dtype=float)
    model = gt.make_reduction(linear(), lags=1)
    m = gt.fit_global(x, model)
    pooled = linear().fit(x[:, :-1].reshape(-1, 1), x[:, 1:].ravel())
    np.testing.assert_allclose(m.forecast(1).mean[:, 0], pooled.predict(x[:, [-1]]))
    z = gt.fit_global(x, model, static_features=[[0], [1]])
    assert z.estimators[0].n_features_in_ == 2
    with pytest.raises(ValueError):
        gt.fit_global(x, model, static_features=[[1]])


def test_mixed_workflows():
    y = gd.ausbeer().values
    model = gt.make_reduction(linear(), lags=4)
    ens = gt.Ensemble([model, "naive"], weights=[1, 3])
    expected = (gt.forecast(y, 4, model).mean + 3 * y[-1]) / 4
    np.testing.assert_allclose(gt.forecast(y, 4, ens).mean, expected)
    conf = gt.Conformal(ens, horizon=4, initial_train=60)
    f = gt.forecast(y, 4, conf)
    np.testing.assert_allclose(f.mean, expected)
    assert (f.upper > f.lower).all()
    with pytest.raises(ValueError):
        gt.backtest(y, model, horizon=4, initial_train=100, level=90)


def test_same_bootstrap_draws_as_sklearn():
    resample = pytest.importorskip("sklearn.utils").resample
    y = gd.ausbeer().values[:100]
    model = gt.Bootstrap("naive", initial_train=40, horizon=4, n_samples=101, seed=17)
    errors = y[40:].reshape(-1, 4) - y[39:-1:4, None]
    expected = y[-1] + resample(errors, n_samples=101, random_state=17)
    np.testing.assert_array_equal(gt.fit(y, model).sample(4), expected)


def test_real_estimator_persistence(tmp_path):
    forest = pytest.importorskip("sklearn.ensemble").RandomForestRegressor(
        n_estimators=5, random_state=19
    )
    y = gd.elecequip().values
    m = gt.make_reduction(forest, lags=12)
    fit = gt.fit(y, m)
    before = fit.forecast(4).mean
    fit.save(tmp_path / "fit")
    np.testing.assert_equal(
        gt.load_model(tmp_path / "fit", trusted=True).forecast(4).mean, before
    )
    assert not hasattr(forest, "estimators_")


@pytest.mark.parametrize(
    "args",
    [{"lags": []}, {"lags": [1, 1]}, {"lags": -1}, {"lags": 2, "strategy": "bogus"}],
)
def test_bad_reduction(args):
    with pytest.raises(ValueError):
        gt.make_reduction(linear(), **args)


def test_reduction_fit_preserves_calendar():
    train, test = gd.ausbeer().train_test_split(4)
    model = gt.make_reduction(linear(), lags=4)
    forecast = model.fit(train).forecast(4)
    np.testing.assert_array_equal(forecast.dates, test.dates)
    np.testing.assert_allclose(forecast.mean, gt.fit(train, model).forecast(4).mean)
