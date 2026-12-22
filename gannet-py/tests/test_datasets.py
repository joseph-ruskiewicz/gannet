"""The bundled datasets in gannet_ts.datasets."""

import numpy as np
import pytest

import gannet_ts as gt
import gannet_ts.datasets as gd


# Length, first value, last value and sum of each published series.
PUBLISHED = {
    "air_passengers": (144, 112.0, 432.0, 40363.0),
    "co2": (468, 315.42, 364.34, 157741.05),
    "sunspots": (309, 5.0, 2.9, 15373.4),
    "lynx": (114, 269.0, 3396.0, 175334.0),
    "nile": (100, 1120.0, 740.0, 91935.0),
    "bike_sharing": (731, 985.0, 2729.0, 3292679.0),
    "ausbeer": (218, 284.0, 374.0, 90551.0),
    "a10": (204, 3.526591, 19.43174, 2181.66363476),
    "elecequip": (195, 79.35, 97.8, 18658.67),
    "uschange": (187, 0.615986218, 0.729597795, 139.590038266),
    "elecdemand": (17520, 3.9146471299999996, 4.21704656, 80766.27336145843),
    "gasoline": (1355, 6.621, 8.039, 11589.727),
}


@pytest.mark.parametrize("name", PUBLISHED)
def test_loader_returns_the_published_series(name):
    length, first, last, total = PUBLISHED[name]
    d = getattr(gd, name)()
    assert d.name == name
    assert isinstance(d.values, np.ndarray) and d.values.dtype == np.float64
    assert d.values.shape == (length,)
    assert (d.values[0], d.values[-1]) == (first, last)
    assert d.values.sum() == pytest.approx(total, abs=1e-6)
    assert d.description and d.source


def test_monthly_series_carry_their_period_and_start():
    air = gd.air_passengers()
    assert (air.period, air.frequency, air.start) == (12, "monthly", "1949-01")
    co2 = gd.co2()
    assert (co2.period, co2.frequency, co2.start) == (12, "monthly", "1959-01")


def test_ausbeer_quarterly_metadata():
    d = gd.load("ausbeer")
    assert (d.period, d.frequency, d.start) == (4, "quarterly", "1956-Q1")


def test_yearly_series_have_no_period():
    for name, start in (("sunspots", "1700"), ("lynx", "1821"), ("nile", "1871")):
        d = gd.load(name)
        assert (d.period, d.frequency, d.start) == (None, "yearly", start)


def test_list_datasets_returns_every_series_in_order():
    assert [d.name for d in gd.list_datasets()] == list(PUBLISHED)


def test_load_finds_a_series_by_name():
    np.testing.assert_array_equal(gd.load("nile").values, gd.nile().values)
    with pytest.raises(ValueError, match="no_such_series.*air_passengers"):
        gd.load("no_such_series")


def test_each_call_returns_its_own_array():
    first = gd.nile()
    first.values[0] = -1.0
    assert gd.nile().values[0] == 1120.0


def test_cbf_makes_equal_classes_of_length_128():
    d = gd.cbf(10, seed=7)
    assert d.x.shape == (30, 128) and d.x.dtype == np.float64
    assert np.isfinite(d.x).all()
    np.testing.assert_array_equal(d.y, np.repeat([0, 1, 2], 10))
    assert d.class_names == ("cylinder", "bell", "funnel")


def test_cbf_repeats_from_a_seed():
    np.testing.assert_array_equal(gd.cbf(5, seed=42).x, gd.cbf(5, seed=42).x)
    assert not np.array_equal(gd.cbf(5, seed=42).x, gd.cbf(5, seed=43).x)


def test_cbf_classes_separate_under_kmeans():
    d = gd.cbf(30, seed=0)
    fit = gt.kmeans(d.x, 3, metric="dtw", seed=0)
    assert gt.adjusted_rand_index(d.y, fit.labels) > 0.5


def test_air_passengers_feeds_a_forecast():
    air = gd.air_passengers()
    out = gt.seasonal_naive_forecast(air.values, 12, period=air.period)
    np.testing.assert_array_equal(out.mean, air.values[-12:])


def test_bike_calendar_and_predictors_are_aligned():
    d = gd.bike_sharing()
    assert (d.start, d.period, d.frequency) == ("2011-01-01", 7, "daily")
    assert d.predictors.shape == (731, 11)
    assert not {"cnt", "registered", "casual"}.intersection(d.predictor_names)
    assert d.predictors[0, d.predictor_names.index("temp")] == 0.344167
    np.testing.assert_array_equal(d.predictors, gd.load("bike_sharing").predictors)


def test_har_subject_split_and_classes():
    train = gd.human_activity()
    test = gd.human_activity("test")
    assert train.x.shape == (126, 128) and test.x.shape == (54, 128)
    assert not set(train.subjects) & set(test.subjects)
    assert len(set(train.subjects) | set(test.subjects)) == 30
    np.testing.assert_array_equal(np.bincount(test.y), [9] * 6)
    assert test.x[0, 0] == -0.30040750
    assert test.class_names[0] == "walking"
    with pytest.raises(ValueError):
        gd.human_activity("validation")


def test_generated_labels_and_boundaries():
    a = gd.anomalies(seed=12)
    np.testing.assert_array_equal(a.values != a.clean, a.labels != 0)
    assert set(a.labels) == {0, 1, 2, 3}
    c = gd.change_points(120, n_changes=4, seed=1)
    np.testing.assert_array_equal(c.points, np.flatnonzero(np.diff(c.levels)) + 1)
    assert len(c.points) == 4
    assert (
        gt.change_points(c.values, penalty=10, min_size=3).tolist() == c.points.tolist()
    )


def test_demand_and_reconciled_sales():
    d = gd.intermittent_demand(250, probability=0.1, seed=7)
    assert 0 < np.count_nonzero(d.values) < 60
    assert np.all(d.values == np.floor(d.values)) and d.values.min() == 0
    assert np.isfinite(gt.croston_forecast(d.values, 5)).all()
    h = gd.hierarchical_sales(90, regions=3, stores_per_region=2)
    assert h.values.shape == (10, 90) and len(set(h.names)) == 10 and h.parents[0] == -1
    for i in range(4):
        np.testing.assert_array_equal(h.values[i], h.values[h.parents == i].sum(axis=0))


@pytest.mark.parametrize(
    "name", ["anomalies", "change_points", "intermittent_demand", "hierarchical_sales"]
)
def test_generators_repeat(name):
    generate = getattr(gd, name)
    np.testing.assert_array_equal(generate(seed=7).values, generate(seed=7).values)
    assert not np.array_equal(generate(seed=7).values, generate(seed=8).values)


def test_invalid_dataset_options():
    for name, kwargs in [
        ("anomalies", {"period": 0}),
        ("change_points", {"n_changes": 2000}),
        ("intermittent_demand", {"probability": 1.5}),
        ("hierarchical_sales", {"regions": 0}),
    ]:
        with pytest.raises(ValueError):
            getattr(gd, name)(**kwargs)


def test_fpp_predictors():
    d = gd.uschange()
    assert d.predictor_names == ("Income", "Production", "Savings", "Unemployment")
    assert d.predictors.shape == (187, 4)
    assert d.start == "1970-Q1" and d.period == 4
    e = gd.elecdemand()
    assert e.predictor_names == ("WorkDay", "Temperature")
    assert e.frequency == "half_hourly" and e.period == 48
    np.testing.assert_allclose(e.predictors.sum(axis=0), [12048, 289174.9])
    assert gd.gasoline().frequency == "weekly" and gd.gasoline().period is None


def test_tourism_panel():
    t = gd.tourism()
    assert t.values.shape == (304, 80)
    assert (t.start, t.period) == ("1998-Q1", 4)
    assert (
        len(set(t.state)) == 8 and len(set(t.region)) == 76 and len(set(t.purpose)) == 4
    )
    assert len(set(zip(t.state, t.region, t.purpose))) == 304
    assert t.values.sum() == pytest.approx(1724201.6179701, abs=1e-8)
    assert t.values[0, 0] == pytest.approx(135.0777, abs=1e-4)


@pytest.mark.parametrize("name", PUBLISHED)
def test_dataset_as_series(name):
    d = gd.load(name)
    assert len(d) == len(d.values)
    np.testing.assert_array_equal(d[:3], d.values[:3])
    assert np.shares_memory(d.to_numpy(), d.values)
    assert not np.shares_memory(d.to_numpy(copy=True), d.values)
    np.testing.assert_array_equal(np.asarray(d, dtype=np.float32), d.values.astype(np.float32))
    np.testing.assert_allclose(gt.sma(d, 12), gt.sma(d.values, 12))
    np.testing.assert_allclose(gt.standardize(d), gt.standardize(d.values))
    np.testing.assert_allclose(gt.rmse(d, d.values), 0)


def test_dataset_as_model_input():
    d = gd.air_passengers()
    np.testing.assert_allclose(gt.stl(d, 12).trend, gt.stl(d.values, 12).trend)
    np.testing.assert_allclose(gt.seasonal_naive_forecast(d, 6, period=12).mean, d[-12:-6])
    workspace = gt.CatchWorkspace()
    np.testing.assert_allclose(workspace.compute(d), workspace.compute(d.values))


@pytest.mark.parametrize("backend", ["polars", "pandas", "arrow"])
@pytest.mark.parametrize("name", PUBLISHED)
def test_dated_table(name, backend):
    pytest.importorskip("pyarrow" if backend == "arrow" else backend)
    d = gd.load(name)
    table = getattr(d, f"to_{backend}")()
    names = table.column_names if backend == "arrow" else list(table.columns)
    assert names == ["date", "y", *d.predictor_names]
    np.testing.assert_array_equal(table["y"].to_numpy(), d.values)
    for i, col in enumerate(d.predictor_names):
        np.testing.assert_array_equal(table[col].to_numpy(), d.predictors[:, i])
    dates = table["date"].to_numpy().astype("datetime64[m]")
    assert np.all(dates[1:] > dates[:-1])
    expected = {
        "air_passengers": (1, "1949-02-01"),
        "ausbeer": (1, "1956-04-01"),
        "sunspots": (0, "1700-01-01"),
        "gasoline": (1, "1991-02-09"),
        "bike_sharing": (424, "2012-02-29"),
        "elecdemand": (-1, "2014-12-31T23:30"),
    }
    if name in expected:
        index, value = expected[name]
        assert dates[index] == np.datetime64(value)
