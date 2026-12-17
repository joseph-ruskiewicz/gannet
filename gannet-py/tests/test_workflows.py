import numpy as np
import pytest

import gannet_ts as gt


def test_compare_ranks_and_refits():
    result = gt.compare_models(
        np.arange(12.0),
        ["naive", "drift"],
        initial_train=6,
        horizon=2,
        metrics=["mae", "rmse"],
    )
    assert result.best_model == gt.Model("drift")
    assert result.leaderboard[1]["mae"] == 1.5
    assert result.leaderboard[1]["rmse"] == pytest.approx(np.sqrt(2.5))
    np.testing.assert_allclose(result.forecast(2).mean, [12, 13])


def test_search_period_and_seed():
    y = np.tile([1.0, 3.0, 7.0], 10)
    opts = dict(initial_train=12, horizon=3)
    grid = {"period": [2, 3, 4, 5]}
    r = gt.grid_search(y, "seasonal_naive", grid, **opts)
    assert r.best_params == {"period": 3}
    assert r.leaderboard[0]["mae"] == 0
    a, b = [
        gt.grid_search(y, "seasonal_naive", grid, n_iter=2, seed=42, **opts)
        for _ in range(2)
    ]
    assert len(a.leaderboard) == 2
    assert a.leaderboard == b.leaderboard


def test_ensemble_weights_median_and_learned():
    y = np.arange(12.0)
    models = ["naive", "drift"]
    e = gt.Ensemble(models, weights=[1, 3])
    np.testing.assert_allclose(gt.forecast(y, 2, e).mean, [11.75, 12.5])
    median = gt.Ensemble([*models, "historic_average"], method="median")
    np.testing.assert_allclose(gt.forecast(y, 2, median).mean, [11, 11])
    learned = gt.Ensemble(models, method="inverse_error", horizon=2, initial_train=6)
    np.testing.assert_allclose(gt.fit(y, learned).params["weights"], [0, 1])
    with pytest.raises(ValueError):
        gt.forecast(y, 1, gt.Ensemble(models, weights=[0, 0]))


def test_pipeline_fits_each_fold_and_reverses_steps():
    p = gt.Pipeline([gt.StandardScaler(), gt.Differencer(), "naive"])
    y = [1.0, 3.0, 6.0, 10.0, 100.0, 102.0]
    np.testing.assert_allclose(
        gt.backtest(y, p, initial_train=4, horizon=2).forecast, [[14, 18]]
    )
    np.testing.assert_allclose(p.fit(y).forecast(2).mean, [104, 106])
    np.testing.assert_allclose(gt.fit(y, p).fitted[2:], [5, 9, 14, 190])


def test_conformal_uses_separate_lead_errors_and_corrected_rank():
    y = [1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 14.0, 20.0]
    m = gt.Conformal("naive", initial_train=2, horizon=2, step=2)
    f = gt.forecast(y, 2, m, level=75)
    np.testing.assert_allclose(f.lower, [17, 11])
    np.testing.assert_allclose(f.upper, [23, 29])
    with pytest.raises(ValueError, match="calibration"):
        gt.forecast(y, 2, m, level=95)
    with pytest.raises(ValueError, match="horizon"):
        gt.forecast(y, 3, m, level=50)


def test_polars_selects_per_group():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    df = pl.DataFrame({"g": [0] * 12 + [1] * 12, "y": list(range(12)) + [1, 5] * 6})
    m = gt.ModelSearch(
        ["drift", gt.Model("seasonal_naive", period=2)], horizon=2, initial_train=6
    )
    out = (
        df.lazy()
        .group_by("g")
        .agg(gp.forecast("y", m, steps=2).alias("f"))
        .sort("g")
        .collect()
    )
    assert out.explode("f").unnest("f")["mean"].to_list() == [12, 13, 1, 5]


def test_polars_leaderboards_and_nested_intervals():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    df = pl.DataFrame({"y": list(range(24))})
    opts = dict(horizon=2, initial_train=8, metrics=["mae", "rmse"])
    scores = df.lazy().select(
        gp.compare_models("y", ["naive", "drift"], **opts).alias("r")
    )
    assert scores.collect_schema() == scores.collect().schema
    rows = scores.collect().unnest("r")
    assert rows["candidate"].to_list() == [1, 0]
    assert rows["mae"].to_list() == [0.0, 1.5]
    grid = df.select(
        gp.grid_search("y", "seasonal_naive", {"period": [4, 2]}, **opts).alias("r")
    ).unnest("r")
    assert grid["candidate"].to_list() == [1, 0]
    assert grid["mae"].to_list() == [2.0, 4.0]
    model = gp.Conformal(
        gp.Ensemble([gp.Pipeline([gt.Differencer(), "naive"]), "naive"]),
        initial_train=4,
        horizon=2,
        step=1,
    )
    result = df.select(gp.forecast("y", model, steps=2).alias("f")).unnest("f")
    assert result["lower"].to_list() == [23.0, 23.0]
    assert result["upper"].to_list() == [24.0, 25.0]


def test_ties_maximization_and_invalid_candidates():
    opts = dict(initial_train=6, horizon=2)
    r = gt.compare_models(
        np.arange(12.0),
        ["naive", "drift", gt.Pipeline([gt.Differencer(), "naive"])],
        metrics=["r2_score", "mase"],
        **opts,
    )
    assert r.best_model == gt.Model("drift")
    assert r.leaderboard[-1]["mase"] == 1.5
    with pytest.raises(ValueError, match="candidate 1"):
        gt.compare_models(
            np.arange(12.0), ["naive", gt.Model("seasonal_naive", period=15)], **opts
        )


def test_nested_calibration_does_not_see_held_out_rows():
    model = gt.Conformal(
        gt.GridSearch("seasonal_naive", {"period": [2, 3]}, initial_train=6, horizon=2),
        initial_train=10,
        horizon=2,
    )
    y = np.tile([1.0, 4.0], 9)
    y[-2:] = 1000
    bt = gt.backtest(y, model, horizon=2, initial_train=16, level=75)
    np.testing.assert_allclose(bt.lower, [[1.0, 4.0]])
    np.testing.assert_allclose(bt.upper, [[1.0, 4.0]])


def test_grid_two_axes_and_sliding_gap():
    y = np.arange(32.0) + 0.5 * np.sin(np.arange(32.0))
    opts = dict(initial_train=12, horizon=3, gap=2, step=3, window="sliding")
    result = gt.grid_search(
        y, "lag_regression", {"lags": [[1], [1, 2]], "ridge": [0.1, 1.0]}, **opts
    )
    assert len(result.leaderboard) == 4
    for row in result.leaderboard:
        bt = gt.backtest(y, row["model"], **opts)
        assert row["mae"] == pytest.approx(bt.mean_score("mae"))


def test_pipeline_inverse_interval_on_log_scale():
    model = gt.Pipeline([gt.BoxCox(0.0), gt.StandardScaler(), "naive"])
    y = np.exp([0.0, 1.0, 0.0, 1.0, 0.0])
    f = gt.forecast(y, 1, model)
    np.testing.assert_allclose(f.mean, [1.0])
    assert f.lower[0] < 1 < f.upper[0]
    assert f.lower[0] * f.upper[0] == pytest.approx(1.0)


def test_invalid_search_settings_rejected_before_fitting():
    opts = dict(initial_train=10, horizon=2)
    with pytest.raises(ValueError, match="metric"):
        gt.ModelSearch(["naive"], metrics=["coverage"], **opts)
    with pytest.raises(ValueError, match="n_iter"):
        gt.GridSearch("theta", {"alpha": [0.1]}, n_iter=2, **opts)
    with pytest.raises(ValueError, match="weight"):
        gt.Ensemble(["naive"], weights=[float("nan")])
