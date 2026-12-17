import numpy as np
import pytest
import gannet_ts as gt


def test_spikes_flat_windows_and_nonfinite():
    y = [1.0, 1.0, 1.0, 30.0, 1.0, 1.0, 1.0]
    for method in ("hampel", "mad", "zscore"):
        flags = gt.detect_anomalies(y, method=method, window=5, threshold=1.8)
        assert flags.dtype == bool
        assert np.flatnonzero(flags).tolist() == [3]
    assert not gt.detect_anomalies([5.0] * 12).any()
    with pytest.raises(ValueError):
        gt.anomaly_scores([1.0, np.nan, 2.0])


@pytest.mark.parametrize("method", ["pelt", "binary"])
def test_change_points_are_first_new_rows(method):
    y = np.repeat([1.0, 11.0, 1.0], 8)
    assert gt.change_points(y, penalty=10, method=method, min_size=4).tolist() == [
        8,
        16,
    ]
    assert len(gt.change_points(y, penalty=10000, method=method)) == 0
    with pytest.raises(ValueError):
        gt.change_points(y, penalty=-1, method=method)


def test_auto_ets_selects_and_backtests():
    y = np.tile([1.0, 5.0, 2.0, 10.0], 12)
    m = gt.fit(y, "auto_ets", period=4)
    assert m.params["period"] == 4
    assert np.isfinite(m.params["aicc"])
    np.testing.assert_allclose(m.forecast(4).mean, y[:4], atol=1e-5)
    assert gt.fit(np.ones(24), "auto_ets", period=4).params["period"] == 0
    bt = gt.backtest(y, "auto_ets", initial_train=32, horizon=4, period=4, level=90)
    assert bt.mean_score() < 1e-5


@pytest.mark.parametrize("method", ["direct", "multi_output"])
def test_nonrecursive_regression_matches_numpy(method):
    y = np.random.default_rng(42).normal(size=40)
    m = gt.Model(method, lags=[1, 3], horizon=4)
    expected = []
    for lead in range(4):
        stop = len(y) - (lead if method == "direct" else 3)
        x = np.column_stack([np.ones(stop - 3), y[2 : stop - 1], y[: stop - 3]])
        b = np.linalg.lstsq(x, y[3 + lead : stop + lead], rcond=None)[0]
        expected.append([1.0, y[-1], y[-3]] @ b)
    f = gt.forecast(y, 4, m)
    np.testing.assert_allclose(f.mean, expected, atol=1e-10)
    with pytest.raises(ValueError, match="horizon"):
        gt.forecast(y, 5, m)
    bt = gt.backtest(y, m, initial_train=24, horizon=3, gap=1)
    np.testing.assert_allclose(bt.forecast[0], gt.forecast(y[:24], 4, m).mean[1:])


def test_dtw_knn_ragged_and_probabilities():
    x = [[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 2.0]]
    m = gt.dtw_knn(x, ["up", "down", "up"], k=3, weights="distance")
    assert m.predict(x).tolist() == ["up", "down", "up"]
    np.testing.assert_allclose(m.predict_proba(x), [[0, 1], [1, 0], [0, 1]])
    with pytest.raises(ValueError):
        gt.dtw_knn(x, [0, 1, 1], k=4)


def test_polars_advanced():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    y = np.repeat([1.0, 11.0, 1.0], 8)
    df = pl.DataFrame({"y": y})
    assert df.select(gp.change_points("y", penalty=10)).to_series().to_list() == [8, 16]
    assert df.select(gp.detect_anomalies("y")).to_series().dtype == pl.Boolean
    for m in [
        gt.Model("auto_ets"),
        gt.Model("multi_output", lags=[1], horizon=3, ridge=1.0),
    ]:
        out = (
            df.lazy()
            .select(gp.forecast("y", m, steps=3).alias("f"))
            .collect()
            .unnest("f")
        )
        np.testing.assert_allclose(out["mean"], gt.forecast(y, 3, m).mean)
    model = gt.dtw_knn([[1.0, 2.0], [2.0, 1.0]], ["up", "down"], k=1)
    q = pl.DataFrame({"x": [[1.0, 1.0, 2.0], [2.0, 1.0]]})
    assert q.select(gp.dtw_knn("x", model)).to_series().to_list() == ["up", "down"]


def test_zscore_constant_fraction_is_zero():
    np.testing.assert_array_equal(
        gt.anomaly_scores([0.1] * 20, method="zscore"), np.zeros(20)
    )


def test_horizon_inference_in_numpy_and_polars():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    y = np.arange(30.0)
    for method in ["direct", "multi_output"]:
        np.testing.assert_allclose(
            gt.forecast(y, 3, method, lags=[1]).mean, [30.0, 31.0, 32.0]
        )
        bt = gt.backtest(y, method, initial_train=15, horizon=3, gap=2, lags=[1])
        np.testing.assert_allclose(bt.forecast, bt.actual)
        df = pl.DataFrame({"y": y})
        f = df.select(
            gp.backtest(
                "y", method, initial_train=15, horizon=3, gap=2, lags=[1]
            ).alias("bt")
        ).unnest("bt")
        np.testing.assert_allclose(f["forecast"], f["actual"])


def test_pelt_optimal_cost_against_all_valid_partitions():
    from itertools import combinations

    rng = np.random.default_rng(63)
    for n in (7, 11, 13):
        y = rng.normal(size=n)
        for size in (1, 2, 3):

            def cost(cuts):
                parts = np.split(y, cuts)
                if min(map(len, parts)) < size:
                    return np.inf
                return (
                    sum(np.square(x - x.mean()).sum() for x in parts) + len(cuts) * 0.6
                )

            best = min(
                cost(cuts)
                for r in range(n // size)
                for cuts in combinations(range(1, n), r)
            )
            assert cost(
                gt.change_points(y, penalty=0.6, min_size=size)
            ) == pytest.approx(best)


def test_noisy_ets_likelihood_intervals_and_scaling():
    t = np.arange(60)
    y = (
        10
        + 0.4 * t
        + 3 * np.sin(t * np.pi / 3)
        + np.random.default_rng(23).normal(size=60) * 0.3
    )
    model = gt.fit(y, "auto_ets", period=6)
    p = model.params
    assert p["trend"] and p["period"] == 6 and not p["multiplicative_error"]
    rss = np.sum((y - model.fitted) ** 2)
    k = 3 + 2 + 1 + 5
    assert p["aicc"] == pytest.approx(
        60 * (np.log(2 * np.pi * rss / 60) + 1) + 2 * k * 60 / (60 - k - 1)
    )
    fc = model.forecast(6)
    np.testing.assert_allclose(
        fc.mean, gt.auto_ets_forecast(y * 1000, 6, period=6).mean / 1000, rtol=1e-6
    )
    assert np.all(fc.lower < fc.mean) and np.all(fc.mean < fc.upper)
    assert not gt.fit(y - 30, "auto_ets", period=6).params["multiplicative_error"]


def test_score_stl_and_dtw_ties():
    t = np.arange(120)
    y = 5 * np.sin(2 * np.pi * t / 12)
    y[65] += 50
    assert gt.anomaly_scores(y, method="stl", period=12).argmax() == 65
    m = gt.dtw_knn([[1.0, 1.0], [3.0, 3.0]], [8, 4], k=2)
    assert m.predict([[2.0, 2.0]]).item() == 4
    np.testing.assert_allclose(m.predict_proba([[2.0, 2.0]]), [[0.5, 0.5]])


def test_ets_interval_prefix_is_independent_of_requested_horizon():
    from gannet_ts import datasets

    model = gt.fit(datasets.air_passengers().values, "auto_ets", period=12)
    assert model.params["multiplicative_error"]
    np.testing.assert_array_equal(model.forecast(2).lower, model.forecast(6).lower[:2])


def test_multi_output_search_uses_validation_horizon_plus_gap():
    y = np.random.default_rng(1).normal(size=48)
    result = gt.grid_search(
        y,
        "multi_output",
        {"lags": [[1], [1, 3]], "ridge": [0.25]},
        horizon=3,
        initial_train=24,
        gap=2,
    )
    assert result.best_model.spec["horizon"] == 5
    assert result.forecast(5).mean.shape == (5,)
