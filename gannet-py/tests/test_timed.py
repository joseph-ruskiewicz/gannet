import numpy as np
import polars as pl
import pytest

import gannet_ts as gt
import gannet_ts.datasets as gd
import gannet_ts.polars as gp


def test_elapsed_datasets():
    for load, n in [(gd.old_faithful, 272), (gd.online_retail, 19052),
                    (gd.co2_observed, 465), (gd.bike_sharing_hourly, 17379)]:
        d = load()
        assert d.timestamps.shape == d.values.shape == (n,)
        assert np.all(np.diff(d.timestamps) > 0)
        assert d.truth is None
    d = gd.irregular_sampling(100, seed=8)
    np.testing.assert_allclose(d.truth, np.sin(d.timestamps * (2 * np.pi) / 24))
    np.testing.assert_array_equal(d.timestamps, gd.irregular_sampling(100, 8).timestamps)
    with pytest.raises(ValueError):
        gd.irregular_sampling(0)


def test_elapsed_loess():
    t = np.array([0., 1., 3., 8., 10.])
    y = 2 * t + 1
    np.testing.assert_allclose(gt.loess(y, 0.8, timestamps=t), y)
    assert gt.loess_at(y, 4., 0.8, timestamps=t) == pytest.approx(9)
    frame = pl.DataFrame({"t": t, "y": y})
    both = pl.concat([frame.with_columns(group=pl.lit(i)) for i in range(2)])
    out = both.select(gp.loess("y", 0.8, timestamps="t").over("group"))
    np.testing.assert_allclose(out["y"], np.tile(y, 2))
    assert frame.select(gp.loess_at("y", 4., 0.8, timestamps="t")).item() == pytest.approx(9)
    for bad in [t[:-1], t[::-1], [0, 1, 1, 2, 3], [0, 1, 2, np.nan, 4]]:
        with pytest.raises(ValueError):
            gt.loess(y, 0.8, timestamps=bad)
    with pytest.raises(ValueError):
        gp.loess("y", 0.8, timestamps="t", by="t")
