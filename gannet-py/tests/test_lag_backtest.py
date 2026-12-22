"""Cross-check forecasts against independently fitted recursive regressions."""

import numpy as np
import pytest
import gannet_ts as gt


def history():
    t = np.arange(60)
    x = np.column_stack((17 * t % 13, t % 5))
    return x @ [1.5, -0.3] + np.sin(t * 0.3), x


@pytest.mark.parametrize("level", [None, 90])
@pytest.mark.parametrize("window", ["sliding", "expanding"])
def test_lag_predictors_through_gap(level, window):
    y, x = history()
    opts = dict(lags=[1, 2], rolling_means=[4], ridge=0.2)
    bt = gt.backtest(y, "lag_regression", predictors=x, **opts, level=level,
                     initial_train=24, horizon=4, gap=3, window=window)
    for i, fold in enumerate(bt.folds):
        train, test = fold.train, fold.test
        fit = gt.lag_regression(y[train], predictors=x[train], **opts)
        fc = fit.forecast(future_predictors=x[train.stop:test.stop], level=90)
        np.testing.assert_allclose(bt.forecast[i], fc.mean[3:])
        if level is not None:
            np.testing.assert_allclose(bt.lower[i], fc.lower[3:])
            np.testing.assert_allclose(bt.upper[i], fc.upper[3:])
        else:
            assert bt.lower is bt.upper is None


def test_invalid_lag_backtest_predictors():
    y, x = history()
    args = dict(initial_train=24, horizon=4, gap=3)
    with pytest.raises(ValueError, match="rows"):
        gt.backtest(y, "lag_regression", predictors=x[:-1], lags=[1], **args)
    with pytest.raises(ValueError, match="predictors"):
        gt.backtest(y, "naive", predictors=x, **args)
    bad = x.astype(float)
    bad[24, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        gt.backtest(y, "lag_regression", predictors=bad, lags=[1], **args)


def test_polars_sorted_predictors_and_fold_scores():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    y, x = history()
    args = dict(initial_train=24, horizon=4, gap=3, lags=[1, 2], ridge=0.2)
    expected = gt.backtest(y, "lag_regression", predictors=x, level=90, **args)
    df = pl.DataFrame(dict(t=np.arange(len(y)), y=y, a=x[:, 0], b=x[:, 1]))
    for by in [None, "t"]:
        frame = df if by is None else df.reverse()
        expr = gp.backtest("y", "lag_regression", predictors=["a", "b"], by=by, level=90, **args)
        plan = frame.lazy().select(expr.alias("bt")).unnest("bt")
        result = plan.collect()
        assert result.schema == plan.collect_schema()
        assert ("t" in result.columns) == (by is not None)
        for key in ["actual", "forecast", "lower", "upper"]:
            np.testing.assert_allclose(result[key], getattr(expected, key).ravel())
    panel = pl.concat([df.with_columns(pl.lit(group).alias("id")) for group in (1, 2)])
    expr = gp.backtest("y", "lag_regression", predictors=["a", "b"], by="t", level=90, **args)
    grouped = (panel.reverse().lazy().group_by("id").agg(expr.alias("bt"))
               .explode("bt").unnest("bt").collect())
    for group in (1, 2):
        rows = grouped.filter(pl.col("id") == group)
        np.testing.assert_allclose(rows["forecast"], expected.forecast.ravel())
    scores = df.select(gp.lag_backtest_mae("y", "a", "b", **args)).to_series()
    np.testing.assert_allclose(scores, np.abs(expected.actual - expected.forecast).mean(axis=1))


@pytest.mark.parametrize("model, opts", [
    ("arima", dict(order=(0, 0, 0))),
    ("lag_regression", dict(lags=[1, 2])),
])
def test_named_predictors_match_first_fold_fit(model, opts):
    from gannet_ts import datasets as gd

    y = gd.uschange()[:60]
    names = ["Savings", "Income"]
    bt = gt.backtest(y, model, predictors=names, initial_train=36,
                     horizon=4, gap=2, **opts)
    fit = gt.fit(y[:36], model, predictors=names, **opts)
    fc = fit.forecast(6, future_predictors=y[36:42])
    np.testing.assert_allclose(bt.forecast[0], fc.mean[2:])
