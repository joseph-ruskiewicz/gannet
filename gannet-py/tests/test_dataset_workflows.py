"""Calendars, predictor selection and conversions for user and bundled datasets."""

import numpy as np
import pytest

import gannet_ts as gt
from gannet_ts import datasets as gd


def test_inference_and_explicit_override():
    air = gd.air_passengers()
    np.testing.assert_allclose(gt.stl(air).trend, gt.stl(air.values, 12).trend)
    np.testing.assert_allclose(gt.stl(air, 6).trend, gt.stl(air.values, 6).trend)
    np.testing.assert_allclose(
        gt.seasonal_difference(air), air.values[12:] - air.values[:-12]
    )
    np.testing.assert_allclose(
        gt.theta_forecast(air, 3, period=0).mean, gt.theta_forecast(air.values, 3).mean
    )
    with pytest.raises(ValueError, match="no fixed seasonal period"):
        gt.stl(gd.gasoline())
    with pytest.raises(ValueError, match="too short"):
        gt.stl(air[:18])
    assert gt.forecast(air, 4, "seasonal_naive").dates[0] == np.datetime64("1961-01-01")


@pytest.mark.parametrize("d", gd.list_datasets(), ids=lambda d: d.name)
def test_dated_holdout(d):
    train, test = d.train_test_split(6)
    assert test.frequency == d.frequency and train.period == d.period
    np.testing.assert_array_equal(test.dates, d.dates[-6:])
    np.testing.assert_array_equal(train[1:].dates, d.dates[1:-6])
    np.testing.assert_array_equal(d[::2], d.values[::2])
    for forecast in (gt.fit(train, "naive").forecast(6), gt.naive_forecast(train, 6)):
        np.testing.assert_array_equal(forecast.dates, test.dates)
    if d.predictors is not None:
        np.testing.assert_array_equal(test.predictors, d.predictors[-6:])
    with pytest.raises(ValueError, match="test_size"):
        d.train_test_split(len(d))


@pytest.mark.parametrize("backend", ["polars", "pandas", "arrow"])
def test_roundtrip_and_dates(backend):
    pytest.importorskip("pyarrow" if backend == "arrow" else backend)
    for d in gd.list_datasets():
        frame = getattr(d, "to_" + backend)()
        restored = getattr(gd.Dataset, "from_" + backend)(
            frame, frequency=d.frequency, period=d.period
        )
        assert restored.predictor_names == d.predictor_names
        np.testing.assert_array_equal(restored.dates, d.dates)
        np.testing.assert_array_equal(restored.values, d.values)
    pred = gt.drift_forecast(gd.ausbeer(), 4)
    table = getattr(pred, "to_" + backend)()
    np.testing.assert_array_equal(table["date"].to_numpy(), pred.dates)
    for d in (
        gd.old_faithful(),
        gd.irregular_sampling(25),
        gd.tourism(),
        gd.hierarchical_sales(8),
        gd.cbf(2),
        gd.human_activity(),
        gd.change_points(),
        gd.anomalies(),
        gd.intermittent_demand(),
    ):
        table = getattr(d, "to_" + backend)()
        np.testing.assert_array_equal(table["y"].to_numpy(), d.to_numpy().ravel())


def test_validate_frame_and_frequency():
    pl = pytest.importorskip("polars")
    frame = pl.DataFrame({"day": ["2024-02-28", "2024-03-01"], "sales": [1, 2]})
    with pytest.raises(ValueError, match="gaps"):
        gd.Dataset.from_frame(frame, date="day", target="sales", frequency="daily")
    with pytest.raises(ValueError, match="start"):
        gd.Dataset.from_numpy([1], frequency="quarterly", start="2024-Q5")
    with pytest.raises(ValueError, match="Predictor"):
        gd.Dataset.from_numpy(
            [1, 2], frequency="monthly", start="2020-01", predictors={"y": [1, 2]}
        )


def test_named_columns_and_forecast_calendar(tmp_path):
    train, test = gd.uschange().train_test_split(4)
    names = ["Savings", "Income"]
    fit = gt.fit(train, "arima", order=(1, 0, 0), predictors=names)
    pred = fit.forecast(4, future_predictors=test)
    expected = gt.arima_forecast(
        train.values,
        4,
        order=(1, 0, 0),
        predictors=train.predictors[:, [2, 0]],
        future_predictors=test.predictors[:, [2, 0]],
    )
    np.testing.assert_allclose(pred.mean, expected.mean)
    path = tmp_path / "dated.gnt"
    fit.save(path)
    result = gt.load_model(path, trusted=True).forecast(4, future_predictors=test)
    np.testing.assert_array_equal(result.dates, test.dates)
    np.testing.assert_allclose(result.mean, pred.mean)
    with pytest.raises(ValueError, match="must start"):
        fit.forecast(4, future_predictors=train[:4])
    with pytest.raises(ValueError, match="distinct predictor"):
        gt.fit(train, "arima", order=(1, 0, 0), predictors=["missing"])
    with pytest.raises(ValueError, match="future_predictors"):
        fit.forecast(4)
    auto = gt.lag_regression(train, lags=[1], predictors="auto")
    np.testing.assert_array_equal(
        auto.forecast(future_predictors=test).dates, test.dates
    )


def test_dataset_plots():
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    air = gd.air_passengers()
    ax = Figure().subplots()
    assert air.plot(ax=ax) is ax
    ax.clear()
    air.plot(kind="seasonal", ax=ax)
    assert len(ax.lines) == 12
    ax.clear()
    d = gd.Dataset.from_numpy([1, np.nan, 3], start="2000", frequency="yearly")
    d.plot(kind="missing", ax=ax)
    np.testing.assert_array_equal(ax.lines[0].get_ydata(), [0, 1, 0])
