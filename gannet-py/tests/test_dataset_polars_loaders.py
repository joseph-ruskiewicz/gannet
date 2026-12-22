"""Direct Polars loaders preserve the standard dataset conversions."""

import numpy as np
import pytest

import gannet_ts as gt
import gannet_ts.datasets as datasets

pl = pytest.importorskip("polars")
assert_frame_equal = pytest.importorskip("polars.testing").assert_frame_equal
import gannet_ts.datasets.polars as gd  # noqa: E402
import gannet_ts.polars as gp  # noqa: E402


def test_dataset_namespaces():
    import gannet_ts.polars.datasets as direct

    assert direct is gp.datasets is gd
    assert gt.datasets is datasets
    assert isinstance(gt.datasets.air_passengers(), datasets.Dataset)
    assert isinstance(gp.datasets.air_passengers(), pl.DataFrame)


def test_regular_frames():
    series = datasets.list_datasets()
    for item, frame in zip(series, gd.list_datasets(), strict=True):
        expected = item.to_polars()
        assert_frame_equal(frame, expected)
        assert_frame_equal(gd.load(item.name), expected)
        assert_frame_equal(getattr(gd, item.name)(), expected)


@pytest.mark.parametrize(
    "name",
    [
        "tourism",
        "human_activity",
        "anomalies",
        "change_points",
        "intermittent_demand",
        "hierarchical_sales",
        "old_faithful",
        "online_retail",
        "bike_sharing_hourly",
        "co2_observed",
        "irregular_sampling",
        "cbf",
    ],
)
def test_other_frames(name):
    args = {
        "irregular_sampling": {"n": 72, "seed": 14},
        "cbf": {"n_per_class": 2, "seed": 5},
    }
    kwargs = args.get(name, {})
    assert_frame_equal(
        getattr(gd, name)(**kwargs), getattr(datasets, name)(**kwargs).to_polars()
    )


def test_direct_lazy_query():
    frame = gp.datasets.air_passengers()
    assert isinstance(frame, pl.DataFrame)
    expr = gp.sma("y", 12).alias("moving_average")
    result = frame.lazy().select(expr).collect()
    assert_frame_equal(result, frame.select(expr))
    np.testing.assert_allclose(
        result["moving_average"].to_numpy(), gt.sma(datasets.air_passengers(), 12)
    )
