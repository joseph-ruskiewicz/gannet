import numpy as np
import pytest
import gannet_ts as gt
import gannet_ts.datasets as gd


def test_dtw_regression():
    x = [[1, 1], [1, 1, 1], [3], [5, 5]]
    m = gt.dtw_knn_regression(x, [2.0, 4.0, 10.0, 20.0], k=3, weights="distance")
    np.testing.assert_allclose(m.predict([[1], [1, 1]]), [3, 3])
    assert gt.dtw_knn_regression(x, [2.0, 4.0, 10.0, 20.0], k=2).predict([[5]])[0] == 15
    with pytest.raises(ValueError):
        gt.dtw_knn_regression(x, [1, 2, 3, 4], weights="bad")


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


def test_polars_dtw_regression():
    pl = pytest.importorskip("polars")
    import gannet_ts.polars as gp

    x = [[1.0, 2.0], [2.0, 3.0, 4.0], [4.0, 5.0]]
    model = gt.dtw_knn_regression(x, [2, 3, 4], k=2, weights="distance")
    df = pl.DataFrame({"x": x})
    result = df.lazy().select(gp.dtw_knn_regression("x", model)).collect()
    np.testing.assert_allclose(result["x"], model.predict(x))
