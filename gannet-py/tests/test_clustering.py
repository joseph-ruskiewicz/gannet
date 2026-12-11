import math

import numpy as np
import polars as pl
import pytest

import gannet_ts as gt
import gannet_ts.polars as gp


def shapes(per=8, length=48, seed=0):
    """Three motifs (one bump, one sine cycle, two bumps) at random
    positions and widths, with noise. Returns the series and classes."""
    rng = np.random.default_rng(seed)
    t = np.arange(length)
    series, classes = [], []
    for c in range(3):
        for _ in range(per):
            start = length / 3 + (rng.uniform() - 0.5) * length / 4
            width = length / 3 * (1 + 0.2 * (rng.uniform() - 0.5))
            u = (t - start) / width
            inside = (u >= 0) & (u < 1)
            motif = [np.sin(np.pi * u), np.sin(2 * np.pi * u), np.abs(np.sin(2 * np.pi * u))][c]
            series.append(np.where(inside, motif, 0.0) + 0.1 * (rng.uniform(size=length) - 0.5))
            classes.append(c)
    return np.array(series), np.array(classes)


def rise(n):
    return np.arange(n) / n


def peak(n):
    return 1 - np.abs(2 * np.arange(n) / n - 1)


def ragged():
    """Two shapes, each at three speeds."""
    return [rise(20), peak(20), rise(25), peak(25), rise(30), peak(30)]


# ---- Distances ---------------------------------------------------------------


def test_dtw_known_values():
    x = [0, 0, 1, 2, 1, 0, 1, 0, 0]
    y = [0, 1, 2, 0, 0, 0, 0, 0, 0]
    assert gt.dtw(x, y) == pytest.approx(math.sqrt(2))
    # The same shape one step late.
    assert gt.dtw([0, 0, 1, 2, 1, 0], [0, 1, 2, 1, 0, 0]) == 0.0
    # Different lengths.
    assert gt.dtw([0, 1, 2], [0, 0, 1, 2]) == 0.0


def test_dtw_window():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=30), rng.normal(size=30)
    assert gt.dtw(x, y, window=0) == pytest.approx(gt.euclidean(x, y))
    assert gt.dtw(x, y) <= gt.dtw(x, y, window=3) <= gt.dtw(x, y, window=0)
    assert gt.lb_keogh(x, y, 3) <= gt.dtw(x, y, window=3)


def test_dtw_path():
    d, path = gt.dtw_path([1, 2, 3], [1, 2, 2, 3])
    assert d == 0.0
    np.testing.assert_array_equal(path, [[0, 0], [1, 1], [1, 2], [2, 3]])
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=12), rng.normal(size=9)
    d, path = gt.dtw_path(x, y, window=4)
    assert d == pytest.approx(gt.dtw(x, y, window=4))
    assert math.sqrt(sum((x[i] - y[j]) ** 2 for i, j in path)) == pytest.approx(d)


def test_soft_dtw():
    x, y = [1.0, 2.0, 4.0, 3.0], [1.0, 3.0, 4.0, 2.0]
    assert gt.soft_dtw(x, y, gamma=1e-3) == pytest.approx(gt.dtw(x, y) ** 2, abs=1e-2)
    assert gt.soft_dtw_divergence(x, x) == pytest.approx(0.0, abs=1e-12)
    assert gt.soft_dtw_divergence(x, [0.0, 5.0, 1.0]) > 0
    with pytest.raises(ValueError, match="gamma"):
        gt.soft_dtw(x, y, gamma=0.0)


def test_sbd():
    x = [0, 0, 1, 2, 1, 0, 0, 0]
    shifted_and_scaled = [0, 0, 0, 0, 3, 6, 3, 0]
    assert gt.sbd(x, shifted_and_scaled) < 1e-12
    d, shift = gt.sbd_with_shift([0, 0, 0, 1, 2, 1], [1, 2, 1, 0, 0, 0])
    assert d < 1e-12 and shift == 3
    assert 0 < gt.sbd([1, 2, 3, 4], [4, 3, 2, 1]) <= 2


def test_pair_distance_errors():
    with pytest.raises(ValueError, match="length mismatch"):
        gt.euclidean([1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="length mismatch"):
        gt.lb_keogh([1, 2, 3], [1, 2], 1)
    with pytest.raises(ValueError, match="non-finite"):
        gt.dtw([1, np.nan], [1, 2])
    with pytest.raises(ValueError, match="empty"):
        gt.dtw([], [1, 2])


def test_pairwise_distances():
    X, _ = shapes(per=3)
    for metric in ("euclidean", "dtw", "sbd"):
        d = gt.pairwise_distances(X, metric)
        assert d.shape == (9, 9)
        np.testing.assert_allclose(d, d.T)
        np.testing.assert_allclose(np.diag(d), 0.0, atol=1e-12)
    d = gt.pairwise_distances(X, "dtw", window=5)
    assert d[0, 4] == pytest.approx(gt.dtw(X[0], X[4], window=5))
    d = gt.pairwise_distances(X, "sbd")
    assert d[1, 7] == pytest.approx(gt.sbd(X[1], X[7]))
    d = gt.pairwise_distances(X, "soft_dtw", gamma=0.5)
    assert d[2, 2] == pytest.approx(gt.soft_dtw(X[2], X[2], gamma=0.5))


def test_matrix_and_list_inputs_agree():
    X, _ = shapes(per=3)
    np.testing.assert_array_equal(gt.pairwise_distances(X), gt.pairwise_distances(list(X)))
    np.testing.assert_array_equal(gt.pairwise_distances(X), gt.pairwise_distances(X.tolist()))
    # A Fortran-ordered or integer array is converted, not misread.
    np.testing.assert_array_equal(
        gt.pairwise_distances(np.asfortranarray(X), "euclidean"), gt.pairwise_distances(X, "euclidean")
    )


def test_unequal_lengths():
    series = ragged()
    d = gt.pairwise_distances(series, "dtw")
    assert d.shape == (6, 6)
    assert d[0, 2] == pytest.approx(gt.dtw(series[0], series[2]))
    c = gt.cross_distances(series[:2], series, "dtw")
    np.testing.assert_allclose(c, d[:2])
    with pytest.raises(ValueError, match="length mismatch"):
        gt.pairwise_distances(series, "euclidean")


def test_cross_distances():
    X, _ = shapes(per=3)
    c = gt.cross_distances(X[:2], X[2:], "euclidean")
    assert c.shape == (2, 7)
    assert c[1, 3] == pytest.approx(np.linalg.norm(X[1] - X[5]))


def test_metric_arguments():
    X, _ = shapes(per=2)
    with pytest.raises(ValueError, match="unknown metric"):
        gt.pairwise_distances(X, "cosine")
    with pytest.raises(ValueError, match="window"):
        gt.pairwise_distances(X, "euclidean", window=3)
    with pytest.raises(ValueError, match="2-D"):
        gt.pairwise_distances(X[0])


# ---- Barycenters -------------------------------------------------------------


def bump(at, n=12):
    return (np.arange(n) == at).astype(float)


def test_dba_keeps_the_shape():
    series = [bump(3), bump(5), bump(7)]
    center = gt.dba(series)
    assert center.max() == pytest.approx(1.0)
    # The plain mean smears it into three small bumps.
    assert gt.euclidean_barycenter(series).max() == pytest.approx(1 / 3)


def test_dba_with_init_and_weights():
    series = ragged()[::2]
    center = gt.dba(series, init=rise(22))
    assert len(center) == 22
    weighted = gt.dba(series, init=rise(22), weights=[1.0, 0.0, 0.0])
    assert gt.dtw(weighted, series[0]) <= gt.dtw(center, series[0]) + 1e-12
    with pytest.raises(ValueError, match="init"):
        gt.dba(series, weights=[1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="weights"):
        gt.dba(series, init=rise(22), weights=[1.0, 1.0])


def test_soft_dtw_barycenter():
    series = [[0, 0, 1, 2, 1, 0], [0, 1, 2, 1, 0, 0]]
    center = gt.soft_dtw_barycenter(series, gamma=0.1)
    assert center.shape == (6,)
    assert len(gt.soft_dtw_barycenter(series, gamma=0.1, init=np.zeros(4))) == 4


def test_euclidean_barycenter():
    np.testing.assert_array_equal(gt.euclidean_barycenter([[0, 2], [2, 4]]), [1, 3])
    with pytest.raises(ValueError, match="length mismatch"):
        gt.euclidean_barycenter([[0, 2], [2, 4, 6]])


def test_shape_extraction():
    def box(at):
        return ((np.arange(16) >= at) & (np.arange(16) < at + 3)).astype(float)

    shape = gt.shape_extraction([box(4), box(6), box(9)], reference=box(6))
    assert shape.shape == (16,)
    assert np.allclose(shape[6:9], shape.max(), atol=1e-6)
    assert abs(shape.mean()) < 1e-9 and shape.std() == pytest.approx(1.0)


# ---- Models -------------------------------------------------------------------


def test_kmeans_euclidean():
    X = np.array([[0, 0.1, 0, 0.1], [0.1, 0, 0.1, 0], [5, 5.1, 5, 5.1], [5.1, 5, 5.1, 5]])
    fit = gt.kmeans(X, 2)
    assert isinstance(fit, gt.KMeans)
    assert fit.labels[0] == fit.labels[1] != fit.labels[2] == fit.labels[3]
    assert fit.labels.dtype == np.int64
    assert fit.converged and fit.n_iter >= 1 and fit.k == 2
    centroid = fit.centroids[fit.labels[0]]
    np.testing.assert_allclose(centroid, X[:2].mean(axis=0))
    assert fit.inertia == pytest.approx(sum(np.sum((x - fit.centroids[l]) ** 2) for x, l in zip(X, fit.labels)))


def test_kmeans_dtw_on_unequal_lengths():
    series = ragged()
    fit = gt.kmeans(series, 2, metric="dtw")
    assert fit.labels[0] == fit.labels[2] == fit.labels[4]
    assert fit.labels[1] == fit.labels[3] == fit.labels[5]
    assert fit.labels[0] != fit.labels[1]
    assert fit.predict([rise(22)])[0] == fit.labels[0]
    windowed = gt.kmeans(series, 2, metric="dtw", window=10)
    np.testing.assert_array_equal(windowed.labels, fit.labels)


def test_kmeans_soft_dtw():
    X, classes = shapes(per=6)
    fit = gt.kmeans(X, 3, metric="soft_dtw", gamma=0.1, n_init=2)
    assert gt.adjusted_rand_index(fit.labels, classes) > 0.5
    with pytest.raises(ValueError, match="kshape"):
        gt.kmeans(X, 3, metric="sbd")


@pytest.mark.parametrize(
    "fit",
    [
        lambda s, seed: gt.kmeans(s, 3, metric="dtw", n_init=2, seed=seed),
        lambda s, seed: gt.kshape(s, 3, n_init=2, seed=seed),
        lambda s, seed: gt.kmedoids(s, 3, metric="dtw", n_init=3, seed=seed),
    ],
    ids=["kmeans", "kshape", "kmedoids"],
)
def test_models_recover_classes_reproducibly(fit):
    X, classes = shapes()
    a = fit(X, 7)
    b = fit(X, 7)
    np.testing.assert_array_equal(a.labels, b.labels)
    assert a.inertia == b.inertia
    assert gt.adjusted_rand_index(a.labels, classes) > 0.8
    # Each series' nearest centre is its own cluster's.
    np.testing.assert_array_equal(a.predict(X), a.labels)
    d = a.distances(X)
    assert d.shape == (len(X), 3)
    np.testing.assert_array_equal(d.argmin(axis=1), a.labels)
    # A list of rows gives the same fit as the 2-D array.
    c = fit(list(X), 7)
    np.testing.assert_array_equal(c.labels, a.labels)
    assert c.inertia == a.inertia


def test_kshape():
    def box(at):
        return ((np.arange(32) >= at) & (np.arange(32) < at + 4)).astype(float)

    def step(at):
        return (np.arange(32) >= at).astype(float)

    series = [box(4), step(10), box(12), step(14), box(20), step(18)]
    fit = gt.kshape(series, 2)
    assert isinstance(fit, gt.KShape)
    assert fit.labels[0] == fit.labels[2] == fit.labels[4]
    assert fit.labels[1] == fit.labels[3] == fit.labels[5]
    assert fit.labels[0] != fit.labels[1]
    for c in fit.centroids:
        assert abs(c.mean()) < 1e-9 and c.std() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="length mismatch"):
        gt.kshape(ragged(), 2)
    with pytest.raises(ValueError, match="length mismatch"):
        fit.predict([np.zeros(31)])


def test_kmedoids():
    series = ragged()
    fit = gt.kmedoids(series, 2)
    assert isinstance(fit, gt.KMedoids)
    assert fit.labels[0] == fit.labels[2] != fit.labels[1]
    for i, m in zip(fit.medoid_indices, fit.medoids):
        np.testing.assert_array_equal(m, series[i])
    np.testing.assert_array_equal(fit.predict(series), fit.labels)
    for metric in ("euclidean", "sbd", "soft_dtw"):
        X, classes = shapes(per=4)
        m = gt.kmedoids(X, 3, metric=metric)
        assert len(m.labels) == 12


def test_kmedoids_precomputed():
    points = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 12.0])
    dist = np.abs(points[:, None] - points[None, :])
    fit = gt.kmedoids_precomputed(dist, 2)
    assert isinstance(fit, gt.KMedoidsAssignment)
    assert sorted(fit.medoids.tolist()) == [1, 4]
    assert fit.inertia == 4.0
    assert fit.labels[0] == fit.labels[2] != fit.labels[3]
    with pytest.raises(ValueError, match="square"):
        gt.kmedoids_precomputed(dist[:3], 2)
    with pytest.raises(ValueError, match="non-negative"):
        gt.kmedoids_precomputed(-dist, 2)


def test_model_errors():
    X, _ = shapes(per=1)
    for fit in (gt.kmeans, gt.kshape, gt.kmedoids):
        with pytest.raises(ValueError, match="too few series"):
            fit(X, 4)
        with pytest.raises(ValueError, match="k must be"):
            fit(X, 0)
        bad = X.copy()
        bad[1, 5] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            fit(bad, 2)
    with pytest.raises(ValueError, match="length mismatch"):
        gt.kmeans(ragged(), 2)
    with pytest.raises(ValueError, match="too few series"):
        gt.kmedoids_precomputed(np.zeros((2, 2)), 3)


# ---- Scores -------------------------------------------------------------------


def test_silhouette():
    X = np.array([[0, 0.1, 0], [0.1, 0, 0.1], [5, 5.1, 5], [5.1, 5, 5.1]])
    dist = gt.pairwise_distances(X, "euclidean")
    assert gt.silhouette_score(dist, [0, 0, 1, 1]) > 0.9
    assert gt.silhouette_score(dist, [0, 1, 0, 1]) < 0
    s = gt.silhouette_samples(dist, ["a", "a", "b", "b"])
    assert s.shape == (4,)
    assert gt.silhouette_score(dist, [0, 0, 1, 1]) == pytest.approx(s.mean())
    # Labels need not start at 0 or be consecutive.
    assert gt.silhouette_score(dist, [-1, -1, 7, 7]) == pytest.approx(s.mean())
    with pytest.raises(ValueError, match="two clusters"):
        gt.silhouette_score(dist, [0, 0, 0, 0])
    with pytest.raises(ValueError, match="differ in length"):
        gt.silhouette_score(dist, [0, 1])


def test_adjusted_rand_index():
    assert gt.adjusted_rand_index([0, 0, 1, 1, 2], [2, 2, 0, 0, 1]) == pytest.approx(1.0)
    assert gt.adjusted_rand_index(["x", "x", "y"], [5, 5, 9]) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    assert abs(gt.adjusted_rand_index(rng.integers(0, 3, 2000), rng.integers(0, 3, 2000))) < 0.05
    with pytest.raises(ValueError, match="differ in length"):
        gt.adjusted_rand_index([0, 1], [0, 1, 1])


# ---- Polars --------------------------------------------------------------------


def series_frame(per=8, seed=0):
    X, classes = shapes(per=per, seed=seed)
    return pl.DataFrame({"series": X.tolist(), "class": classes})


def test_polars_clustering_matches_numpy():
    df = series_frame()
    X = np.array(df["series"].to_list())
    out = df.with_columns(
        km=gp.kmeans("series", 3, metric="dtw", window=5, seed=3),
        ks=gp.kshape("series", k=3, n_init=2),
        kd=gp.kmedoids(pl.col("series"), 3, metric="sbd"),
    )
    assert out.schema["km"] == out.schema["ks"] == out.schema["kd"] == pl.UInt32
    np.testing.assert_array_equal(out["km"].to_numpy(), gt.kmeans(X, 3, metric="dtw", window=5, seed=3).labels)
    np.testing.assert_array_equal(out["ks"].to_numpy(), gt.kshape(X, 3, n_init=2).labels)
    np.testing.assert_array_equal(out["kd"].to_numpy(), gt.kmedoids(X, 3, metric="sbd").labels)
    assert gt.adjusted_rand_index(out["ks"].to_numpy(), out["class"].to_numpy()) > 0.8


def test_polars_array_column_and_ragged_lists():
    df = series_frame(per=4)
    arr = df.with_columns(pl.col("series").cast(pl.Array(pl.Float64, 48)))
    a = arr.with_columns(c=gp.kshape("series", 3))["c"]
    b = df.with_columns(c=gp.kshape("series", 3))["c"]
    assert a.equals(b)
    rag = pl.DataFrame({"s": [s.tolist() for s in ragged()]})
    labels = rag.with_columns(c=gp.kmeans("s", 2, metric="dtw"))["c"].to_list()
    np.testing.assert_array_equal(labels, gt.kmeans(ragged(), 2, metric="dtw").labels)
    ints = pl.DataFrame({"s": [[0, 1, 2], [0, 1, 3], [9, 9, 8], [9, 8, 8]]})
    assert ints.with_columns(c=gp.kmeans("s", 2))["c"].n_unique() == 2


def test_polars_over_and_lazy():
    a, b = series_frame(per=4, seed=1), series_frame(per=4, seed=2)
    df = pl.concat([a.with_columns(g=pl.lit("a")), b.with_columns(g=pl.lit("b"))])
    out = (
        df.lazy()
        .with_columns(cluster=gp.kshape("series", k=3).over("g"))
        .collect()
    )
    assert out.height == df.height
    for g, part in zip("ab", (a, b)):
        expected = gt.kshape(np.array(part["series"].to_list()), 3).labels
        got = out.filter(pl.col("g") == g)["cluster"].to_numpy()
        np.testing.assert_array_equal(got, expected)
    agg = df.group_by("g", maintain_order=True).agg(gp.kmeans("series", 2).alias("labels"))
    assert agg["labels"].list.len().to_list() == [12, 12]


def test_polars_clustering_errors():
    with pytest.raises(pl.exceptions.ComputeError, match="has nulls"):
        pl.DataFrame({"s": [[1.0, None, 2.0], [1.0, 2.0, 3.0]]}).select(gp.kmeans("s", 1))
    with pytest.raises(pl.exceptions.ComputeError, match="null row"):
        pl.DataFrame({"s": [[1.0, 2.0], None]}).select(gp.kmeans("s", 1))
    with pytest.raises(pl.exceptions.ComputeError, match="too few series"):
        pl.DataFrame({"s": [[1.0, 2.0], [2.0, 3.0]]}).select(gp.kmeans("s", 3))
    with pytest.raises(pl.exceptions.ComputeError, match="length mismatch"):
        pl.DataFrame({"s": [[1.0, 2.0, 3.0], [2.0, 3.0]]}).select(gp.kshape("s", 1))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="casting"):
        pl.DataFrame({"s": ["a", "b"]}).select(gp.kmeans("s", 1))
    empty = pl.DataFrame({"s": []}, schema={"s": pl.List(pl.Float64)})
    assert empty.select(gp.kmeans("s", 2)).height == 0


def test_polars_pair_distances():
    df = pl.DataFrame(
        {
            "a": [[0, 0, 1, 2, 1, 0, 1, 0, 0], [1.0, 2.0, 3.0], None],
            "b": [[0, 1, 2, 0, 0, 0, 0, 0, 0], [1.0, 2.0, 2.0, 3.0], [1.0]],
        }
    )
    out = df.lazy().select(
        dtw=gp.dtw("a", "b"),
        banded=gp.dtw("a", "b", window=1),
        soft=gp.soft_dtw("a", "b", gamma=0.5),
        sbd=gp.sbd("a", "b"),
    ).collect()
    assert out.schema["dtw"] == pl.Float64
    assert out["dtw"][0] == pytest.approx(math.sqrt(2))
    assert out["dtw"][1] == 0.0
    assert out["dtw"][2] is None
    assert out["banded"][0] == pytest.approx(gt.dtw(df["a"][0], df["b"][0], window=1))
    assert out["soft"][1] == pytest.approx(gt.soft_dtw([1, 2, 3], [1, 2, 2, 3], gamma=0.5))
    assert out["sbd"][0] == pytest.approx(gt.sbd(df["a"][0], df["b"][0]))


def test_polars_pair_distance_against_one_series():
    df = pl.DataFrame({"s": [s.tolist() for s in ragged()]})
    ref = pl.lit(pl.Series([rise(22).tolist()]))
    d = df.select(d=gp.dtw("s", ref))["d"].to_numpy()
    np.testing.assert_allclose(d, [gt.dtw(s, rise(22)) for s in ragged()])
    with pytest.raises(pl.exceptions.ComputeError, match="has nulls"):
        pl.DataFrame({"a": [[1.0, None]], "b": [[1.0, 2.0]]}).select(gp.dtw("a", "b"))


def test_kmedoids_random_init():
    rng = np.random.default_rng(4)
    series = np.concatenate([rng.normal(c, 0.2, size=(10, 16)) for c in (0.0, 4.0, 8.0)])
    built = gt.kmedoids(series, 3, metric="euclidean")
    a = gt.kmedoids(series, 3, metric="euclidean", init="random", seed=2, n_init=5)
    b = gt.kmedoids(series, 3, metric="euclidean", init="random", seed=2, n_init=5)
    assert np.array_equal(a.labels, b.labels)
    assert a.inertia == pytest.approx(built.inertia)
    dist = gt.pairwise_distances(series, metric="euclidean")
    fit = gt.kmedoids_precomputed(dist, 3, init="random", n_init=5)
    assert fit.inertia == pytest.approx(built.inertia)
    with pytest.raises(ValueError):
        gt.kmedoids(series, 3, init="nope")
    frame = pl.DataFrame({"s": series.tolist()})
    labels = frame.select(gp.kmedoids("s", 3, metric="euclidean", init="random", n_init=5))
    assert labels.to_series().n_unique() == 3
