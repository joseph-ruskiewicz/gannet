"""Regression tests for the four-way guide examples on independent inputs."""

import numpy as np
import polars as pl
import pytest
import gannet_ts as gt
import gannet_ts.polars as gp
from numpy.testing import assert_allclose


@pytest.mark.parametrize("n", [15, 16])
def test_real_spectra(n):
    y = np.random.default_rng(4).normal(size=n)
    df = pl.DataFrame({"y": y})
    assert_allclose(gt.rfft(y), np.fft.rfft(y), atol=1e-12)
    assert_allclose(gt.irfft(gt.rfft(y), n), y, atol=1e-12)
    assert_allclose(df.select(gp.irfft(gp.rfft("y"), n)).to_series(), y, atol=1e-12)
    assert_allclose(gt.rfftfreq(n, 2), np.fft.rfftfreq(n, 0.5))
    with pytest.raises(ValueError, match="complex bins"):
        gt.irfft([1j], n)


def test_grouped_lags_and_rolling_means():
    df = pl.DataFrame(
        {"id": [0, 0, 0, 1, 1, 1], "y": [1.0, 3.0, 5.0, 10.0, 20.0, 60.0]}
    )
    out = (
        df.lazy()
        .group_by("id", maintain_order=True)
        .agg(
            avg=gp.mean("y"),
            rolling=gp.rolling_mean("y", 2),
            matrix=gp.lag_matrix("y", [2, 1]),
        )
        .collect()
    )
    assert_allclose(out["avg"], [3.0, 30.0])
    assert_allclose(
        out["rolling"].to_list(), [[np.nan, 2.0, 4.0], [np.nan, 15.0, 40.0]]
    )
    assert out["matrix"].to_list() == [[[5.0, 1.0, 3.0]], [[60.0, 10.0, 20.0]]]


def test_options_and_residuals():
    y = np.random.default_rng(7).normal(size=96).cumsum()
    df = pl.DataFrame({"y": y})
    opts = dict(regression="ct", max_lag=3, lag_selection="bic")
    assert_allclose(
        df.select(gp.adf("y", **opts)).item()["statistic"], gt.adf(y, **opts).statistic
    )
    order = (2, 1, 0)
    fit = gt.fit(y, "arima", order=order)
    lb = fit.ljung_box(8)
    assert_allclose(
        df.select(gp.arima_ljung_box("y", 8, order=order)).to_series(),
        [lb.statistic, lb.p_value, lb.df],
    )
    assert_allclose(
        df.select(gp.residuals("y", "arima", order=order)).to_series(), fit.residuals
    )
    assert_allclose(
        df.select(gp.loess_at("y", 10.25, 0.3)).item(), gt.loess_at(y, 10.25, 0.3)
    )
    y[7] = np.nan
    opts = dict(
        period=12, seasonal_window="periodic", missing="interpolate", outer_iters=1
    )
    trend = (
        pl.DataFrame({"y": y})
        .select(gp.stl("y", **opts).struct.field("trend"))
        .to_series()
    )
    assert_allclose(trend, gt.stl(y, **opts).trend)


def test_workspace_and_batched_features():
    rows = np.random.default_rng(12).normal(size=(4, 40))
    ws = gt.CatchWorkspace()
    values = (
        pl.DataFrame({"rows": rows.tolist()})
        .select(gp.catch22_batch("rows"))
        .to_series()
    )
    assert_allclose(values.to_list(), [ws.compute(row) for row in rows])
    assert_allclose(
        ws.compute(rows[0], extended=True, parallel=True),
        list(gt.catch24(rows[0]).values()),
    )


def test_arrow_column_order_and_validation():
    pa = pytest.importorskip("pyarrow")
    import gannet_ts.arrow as ga

    batch = pa.record_batch({"b": np.arange(20.0), "a": np.arange(20.0) ** 2})
    out = ga.loess_batch(batch, 0.4)
    assert out.schema.names == ["b", "a"]
    for col, source in zip(out.columns, batch.columns):
        assert_allclose(col, gt.loess(source, 0.4))
    with pytest.raises(ValueError, match="null"):
        ga.standardize(pa.array([1.0, None, 3.0]))
