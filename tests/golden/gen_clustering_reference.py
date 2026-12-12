"""Generate the reference fixtures for gannet's time-series distances and
clustering routines.

Writes four JSON files next to this script:

- clustering_distances_reference.json: DTW (tslearn, dtaidistance, aeon),
  DTW paths (tslearn), soft-DTW (tslearn, aeon), soft-DTW normalized
  (tslearn), SBD (tslearn, kshape, aeon) and LB_Keogh (tslearn).
- clustering_barycenters_reference.json: DBA (tslearn, aeon), soft-DTW
  barycenter (tslearn) and shape extraction (kshape, tslearn).
- clustering_scores_reference.json: silhouette and adjusted Rand index
  (scikit-learn).
- clustering_kmedoids_reference.json: k-medoids on precomputed matrices
  (kmedoids package PAM and FasterPAM, scikit-learn-extra PAM).

The Rust tests that read them are tests/distances_reference.rs and
tests/clustering_reference.rs. Run with the reference libraries
installed:

    pip install numpy scipy scikit-learn tslearn dtaidistance aeon \
        scikit-learn-extra kmedoids kshape
    python3 tests/golden/gen_clustering_reference.py

On macOS dtaidistance's C library needs libomp. If it is built against
/usr/local/lib/libomp.dylib and Homebrew put it elsewhere, run with
DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib.

Every input is stored in the fixture, so the Rust tests do not need to
reproduce numpy's random generator.
"""

import importlib.metadata
import json
import math
import os
import warnings

import numpy as np

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))


def versions(names):
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def clean(v):
    """Make a value JSON-safe: numpy to Python, NaN and inf to None."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if math.isfinite(f) else None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def dump(name, payload):
    path = os.path.join(HERE, name)
    with open(path, "w") as f:
        json.dump(clean(payload), f, allow_nan=False, separators=(",", ":"))
    print(f"wrote {path} ({os.path.getsize(path)} bytes)")


def series(rng, n, kind):
    """A random test series of length n."""
    t = np.arange(n)
    if kind == "noise":
        return rng.normal(size=n)
    if kind == "walk":
        return np.cumsum(rng.normal(size=n))
    if kind == "wave":
        f = rng.uniform(0.05, 0.3)
        return np.sin(f * t + rng.uniform(0, 6.3)) + 0.1 * rng.normal(size=n)
    raise ValueError(kind)


def znorm(x):
    x = np.asarray(x, dtype=float)
    sd = x.std()
    if sd == 0:
        return np.zeros_like(x)
    return (x - x.mean()) / sd


# ---------------------------------------------------------------------------
# Distances
# ---------------------------------------------------------------------------


def distances():
    from aeon.distances import dtw_distance as aeon_dtw
    from aeon.distances import sbd_distance as aeon_sbd
    from aeon.distances import soft_dtw_distance as aeon_soft
    from aeon.distances.elastic._bounding_matrix import create_bounding_matrix
    from dtaidistance import dtw as ddtw
    from kshape.core import _ncc_c_3dim
    from tslearn.metrics import (
        cdist_normalized_cc,
        dtw as t_dtw,
        dtw_path as t_dtw_path,
        lb_keogh as t_lb_keogh,
        soft_dtw as t_soft,
        soft_dtw_normalized as t_soft_norm,
    )

    assert ddtw.try_import_c(), "dtaidistance C library not available"

    # (len_x, len_y) pairs. Tiny, equal, and unequal lengths.
    shapes = [
        (1, 1), (1, 4), (3, 1), (2, 2), (2, 5), (5, 5), (7, 7), (16, 16),
        (17, 23), (40, 40), (33, 50), (64, 64), (100, 80), (128, 128), (200, 150),
    ]
    kinds = ["noise", "walk", "wave"]
    gammas = [0.01, 0.1, 1.0, 10.0]
    cases = []
    seed = 0
    for (n, m) in shapes:
        for kind in kinds:
            for rep in range(2):
                seed += 1
                rng = np.random.default_rng(1000 + seed)
                x = series(rng, n, kind)
                y = series(rng, m, kind)
                c = {"seed": 1000 + seed, "kind": kind, "x": x, "y": y}

                # Unconstrained DTW.
                c["dtw_tslearn"] = t_dtw(x, y)
                # distance_fast prunes by default and then returns inf
                # when the DTW value equals its Euclidean upper bound.
                # The parity values are taken without pruning, and the
                # pruned value is kept to record that behaviour.
                c["dtw_dtaidistance"] = ddtw.distance_fast(x, y, use_pruning=False)
                c["dtw_dtaidistance_pruned"] = ddtw.distance_fast(x, y)
                c["dtw_dtaidistance_py"] = ddtw.distance(x, y)
                c["dtw_aeon_squared"] = aeon_dtw(x[None, :], y[None, :])

                # Windowed DTW. tslearn's sakoe_chiba_radius r, and
                # dtaidistance's window w = r + 1 (it keeps |i - j| < w).
                windows = []
                for r in sorted({0, 1, 2, 3, 5, 10, max(n, m)}):
                    w = {"radius": r}
                    w["dtw_tslearn"] = t_dtw(
                        x, y, global_constraint="sakoe_chiba", sakoe_chiba_radius=r
                    )
                    w["dtw_dtaidistance"] = ddtw.distance_fast(
                        x, y, window=r + 1, use_pruning=False
                    )
                    w["dtw_dtaidistance_pruned"] = ddtw.distance_fast(x, y, window=r + 1)
                    # aeon's window is a fraction of the shorter length.
                    # Only keep it when the band it builds is exactly
                    # |i - j| <= r.
                    if n == m and n > 1:
                        frac = r / n if r < n else 1.0
                        band = create_bounding_matrix(n, m, frac)
                        ii, jj = np.indices((n, m))
                        if np.array_equal(band, np.abs(ii - jj) <= r):
                            w["aeon_window"] = frac
                            w["dtw_aeon_squared"] = aeon_dtw(
                                x[None, :], y[None, :], window=frac
                            )
                    windows.append(w)
                c["windows"] = windows

                # DTW path, unconstrained and radius 2.
                p, d = t_dtw_path(x, y)
                c["path_tslearn"] = [list(map(int, q)) for q in p]
                c["path_cost_tslearn"] = d
                p2, d2 = t_dtw_path(
                    x, y, global_constraint="sakoe_chiba", sakoe_chiba_radius=2
                )
                c["path_r2_tslearn"] = [list(map(int, q)) for q in p2]
                c["path_r2_cost_tslearn"] = d2

                # Soft-DTW.
                soft = []
                for g in gammas:
                    e = {"gamma": g, "tslearn": t_soft(x, y, gamma=g)}
                    e["tslearn_normalized"] = t_soft_norm(x, y, gamma=g)
                    e["aeon"] = aeon_soft(x[None, :], y[None, :], gamma=g)
                    soft.append(e)
                c["soft_dtw"] = soft

                # SBD, without standardisation (gannet's sbd does not
                # standardise).
                c["sbd_aeon"] = aeon_sbd(x[None, :], y[None, :], standardize=False)
                if n == m:
                    cc = cdist_normalized_cc(
                        x[None, :, None], y[None, :, None],
                        norms1=-np.ones(1), norms2=-np.ones(1), self_similarity=False,
                    )
                    c["sbd_tslearn"] = 1.0 - cc[0, 0]
                    c["sbd_kshape"] = 1.0 - _ncc_c_3dim([x[:, None], y[:, None]]).max()
                    # LB_Keogh needs equal lengths.
                    c["lb_keogh_tslearn"] = [
                        {"radius": r, "value": t_lb_keogh(x, y, radius=r)}
                        for r in [0, 1, 3, 10]
                    ]
                cases.append(c)

    # SBD edge cases: zero series, shifted and scaled copies.
    sbd_special = []
    z = np.zeros(16)
    base = np.sin(np.arange(16) * 0.7)
    for name, x, y in [
        ("zero_vs_wave", z, base),
        ("wave_vs_shifted_scaled", base, 3.0 * np.roll(base, 4)),
        ("wave_vs_negated", base, -base),
    ]:
        e = {"name": name, "x": x, "y": y}
        e["sbd_kshape"] = 1.0 - _ncc_c_3dim([x[:, None], y[:, None]]).max()
        with np.errstate(all="ignore"):
            e["sbd_aeon"] = aeon_sbd(x[None, :], y[None, :], standardize=False)
        sbd_special.append(e)

    dump(
        "clustering_distances_reference.json",
        {
            "versions": versions(["numpy", "tslearn", "dtaidistance", "aeon", "kshape"]),
            "cases": cases,
            "sbd_special": sbd_special,
        },
    )


# ---------------------------------------------------------------------------
# Barycenters
# ---------------------------------------------------------------------------


def bump_set(rng, count, length, unequal=False):
    out = []
    for _ in range(count):
        n = length + (int(rng.integers(-length // 5, length // 5 + 1)) if unequal else 0)
        t = np.arange(n)
        c = rng.uniform(0.3, 0.7) * n
        w = rng.uniform(0.05, 0.12) * n
        s = np.exp(-((t - c) / w) ** 2) + 0.5 * np.exp(-((t - c - 2.5 * w) / w) ** 2)
        out.append(s + 0.05 * rng.normal(size=n))
    return out


def barycenters():
    from aeon.clustering.averaging import petitjean_barycenter_average
    from kshape.core import _extract_shape
    from tslearn.barycenters import dtw_barycenter_averaging, softdtw_barycenter
    from tslearn.clustering import KShape
    from tslearn.metrics import dtw as t_dtw, soft_dtw as t_soft
    from tslearn.utils import to_time_series_dataset

    dba_cases = []
    for seed in range(8):
        rng = np.random.default_rng(2000 + seed)
        unequal = seed >= 5
        count = [3, 5, 8, 12, 20, 6, 10, 15][seed]
        length = [12, 24, 40, 64, 50, 30, 40, 48][seed]
        xs = bump_set(rng, count, length, unequal)
        init_kind = "member" if seed % 2 else "mean"
        if init_kind == "mean" and not unequal:
            init = np.mean(xs, axis=0)
        else:
            init = xs[int(rng.integers(len(xs)))].copy()
        for max_iter in [1, 5, 30]:
            ds = to_time_series_dataset(xs)
            b = dtw_barycenter_averaging(
                ds, init_barycenter=init[:, None], max_iter=max_iter, tol=0.0
            )[:, 0]
            cost = sum(t_dtw(b, x) ** 2 for x in xs)
            e = {
                "seed": 2000 + seed,
                "series": xs,
                "init": init,
                "max_iter": max_iter,
                "tslearn": b,
                "tslearn_cost": cost,
            }
            if not unequal:
                a = petitjean_barycenter_average(
                    np.array(xs)[:, None, :],
                    distance="dtw",
                    max_iters=max_iter,
                    tol=0.0,
                    init_barycenter=init[None, :],
                )
                a = np.asarray(a).reshape(-1)
                e["aeon"] = a
                e["aeon_cost"] = sum(t_dtw(a, x) ** 2 for x in xs)
            dba_cases.append(e)

    soft_cases = []
    for seed in range(6):
        rng = np.random.default_rng(3000 + seed)
        count = [3, 5, 8, 10, 6, 12][seed]
        length = [10, 20, 30, 40, 25, 32][seed]
        xs = bump_set(rng, count, length, unequal=seed >= 4)
        init = xs[0].copy()
        for gamma in [0.1, 1.0]:
            for max_iter in [10, 50]:
                b = softdtw_barycenter(
                    to_time_series_dataset(xs), gamma=gamma, init=init[:, None],
                    max_iter=max_iter, tol=1e-3,
                )[:, 0]
                obj = float(np.mean([t_soft(b, x, gamma=gamma) for x in xs]))
                soft_cases.append({
                    "seed": 3000 + seed, "series": xs, "init": init, "gamma": gamma,
                    "max_iter": max_iter, "tslearn": b, "tslearn_objective": obj,
                    "init_objective": float(np.mean([t_soft(init, x, gamma=gamma) for x in xs])),
                })

    shape_cases = []
    for seed in range(8):
        rng = np.random.default_rng(4000 + seed)
        count = [2, 4, 6, 10, 15, 8, 5, 12][seed]
        length = [8, 16, 32, 50, 64, 40, 24, 80][seed]
        xs = [znorm(s) for s in bump_set(rng, count, length)]
        ref = znorm(bump_set(rng, 1, length)[0])
        X = np.array(xs)
        # kshape package: cur_center of zeros means no alignment.
        idx = np.zeros(len(xs), dtype=int)
        ks_none = _extract_shape(idx, X[:, :, None], 0, np.zeros((length, 1)))
        ks_ref = _extract_shape(idx, X[:, :, None], 0, ref[:, None])
        # tslearn KShape._shape_extraction, set up by hand.
        km = KShape(n_clusters=1)
        km.labels_ = idx
        km.norms_ = np.linalg.norm(X, axis=1)
        km.cluster_centers_ = ref[None, :, None].copy()
        ts_ref = km._shape_extraction(X[:, :, None], 0)[:, 0]
        shape_cases.append({
            "seed": 4000 + seed, "series": xs, "reference": ref,
            "kshape_no_reference": np.ravel(ks_none), "kshape_reference": np.ravel(ks_ref),
            "tslearn_reference": ts_ref,
        })

    dump(
        "clustering_barycenters_reference.json",
        {
            "versions": versions(["numpy", "tslearn", "aeon", "kshape", "scipy"]),
            "dba": dba_cases,
            "soft_dtw": soft_cases,
            "shape_extraction": shape_cases,
        },
    )


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------


def scores():
    from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score

    sil = []
    for seed in range(12):
        rng = np.random.default_rng(5000 + seed)
        n = [5, 8, 12, 20, 30, 40, 50, 60, 25, 10, 15, 35][seed]
        k = [2, 2, 3, 3, 4, 5, 2, 6, 3, 4, 2, 7][seed]
        pts = rng.normal(size=(n, 3)) + rng.integers(0, k, size=n)[:, None] * 2.0
        D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        labels = rng.integers(0, k, size=n)
        if len(np.unique(labels)) < 2:
            labels[0] = 0
            labels[1] = 1
        if seed == 9:
            # A singleton cluster.
            labels[:] = rng.integers(0, 2, size=n)
            labels[3] = 3
            labels[[0, 1]] = [0, 1]
        sil.append({
            "dist": D, "labels": labels,
            "score": silhouette_score(D, labels, metric="precomputed"),
            "samples": silhouette_samples(D, labels, metric="precomputed"),
        })

    ari = []
    for seed in range(20):
        rng = np.random.default_rng(6000 + seed)
        n = int(rng.integers(2, 200))
        ka = int(rng.integers(1, 8))
        kb = int(rng.integers(1, 8))
        a = rng.integers(0, ka, size=n)
        b = a.copy() if seed % 4 == 0 else rng.integers(0, kb, size=n)
        if seed % 4 == 1:
            # Mostly agree.
            flip = rng.random(n) < 0.2
            b = np.where(flip, rng.integers(0, kb, size=n), a)
        ari.append({"a": a, "b": b, "ari": adjusted_rand_score(a, b)})
    for a, b in [
        ([0, 0, 0], [1, 1, 1]),
        ([0, 1, 2, 3], [3, 2, 1, 0]),
        ([0, 1, 2, 3], [0, 0, 0, 0]),
        ([0, 0, 1, 2], [0, 0, 1, 1]),
        ([0, 0, 1, 1], [0, 1, 0, 1]),
        ([5, 5, 9, 9, 9], [0, 0, 1, 1, 1]),
        ([0, 1], [0, 1]),
        ([0, 1], [0, 0]),
    ]:
        ari.append({"a": a, "b": b, "ari": adjusted_rand_score(a, b)})

    dump(
        "clustering_scores_reference.json",
        {"versions": versions(["numpy", "scikit-learn"]), "silhouette": sil, "ari": ari},
    )


# ---------------------------------------------------------------------------
# k-medoids
# ---------------------------------------------------------------------------


def kmedoids_cases():
    import kmedoids

    try:
        from sklearn_extra.cluster import KMedoids
    except Exception:  # pragma: no cover
        KMedoids = None
    from tslearn.metrics import cdist_dtw

    cases = []
    for seed in range(16):
        rng = np.random.default_rng(7000 + seed)
        n = [20, 30, 40, 50, 60, 45][seed % 6]
        k = [2, 3, 4, 5, 7, 10][(seed // 4) % 4 + (seed % 3)]
        if seed < 8:
            # Gaussian blobs, Euclidean.
            centers = rng.normal(scale=4.0, size=(k, 2))
            pts = centers[rng.integers(0, k, size=n)] + rng.normal(size=(n, 2))
            D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
            kind = "blobs_euclidean"
        else:
            # DTW between short random walks.
            X = np.cumsum(rng.normal(size=(n, 24)), axis=1)
            D = cdist_dtw(X[:, :, None])
            kind = "walks_dtw"
        D = 0.5 * (D + D.T)
        np.fill_diagonal(D, 0.0)
        e = {"seed": 7000 + seed, "kind": kind, "k": k, "dist": D}
        r = kmedoids.pam(D, k, max_iter=1000, init="build")
        e["kmedoids_pam_loss"] = r.loss
        e["kmedoids_pam_medoids"] = r.medoids
        best = math.inf
        losses = []
        for rs in range(10):
            r = kmedoids.fasterpam(D, k, max_iter=1000, init="random", random_state=rs, n_cpu=1)
            losses.append(float(r.loss))
            best = min(best, r.loss)
        e["kmedoids_fasterpam_losses"] = losses
        if KMedoids is not None:
            km = KMedoids(n_clusters=k, metric="precomputed", method="pam", init="build",
                          max_iter=1000).fit(D)
            e["sklearn_extra_pam_inertia"] = km.inertia_
            km2 = KMedoids(n_clusters=k, metric="precomputed", method="alternate",
                           init="k-medoids++", max_iter=1000, random_state=0).fit(D)
            e["sklearn_extra_alternate_inertia"] = km2.inertia_
        cases.append(e)

    dump(
        "clustering_kmedoids_reference.json",
        {
            "versions": versions(["numpy", "kmedoids", "scikit-learn-extra", "tslearn"]),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    distances()
    barycenters()
    scores()
    kmedoids_cases()
