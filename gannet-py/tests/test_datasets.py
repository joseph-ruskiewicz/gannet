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
