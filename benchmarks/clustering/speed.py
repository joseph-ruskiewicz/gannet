"""Wall-time comparison of gannet with tslearn, dtaidistance (C), aeon
(numba) and the kshape package on clustering workloads.

Each measurement is the median of `--repeats` runs. gannet is timed
inside the example binary (examples/bench_clustering.rs), so process
start-up and reading the input are excluded; it runs once with rayon's
default thread count and once with RAYON_NUM_THREADS=1. Python
libraries are timed around the call, after one untimed warm-up call so
numba JIT compilation is excluded. Each row says whether it ran on one
thread or many.

    DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib \
        python3 benchmarks/clustering/speed.py --out benchmarks/clustering/speed.json
"""

import argparse
import json
import os
import sys
import time
from statistics import median

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_dataset, run_gannet, versions, znorm_rows  # noqa: E402

ROWS = []
NCPU = os.cpu_count()


def record(task, impl, threads, ms, note=""):
    load = os.getloadavg()[0]
    ROWS.append({"task": task, "impl": impl, "threads": threads, "median_ms": ms, "note": note,
                 "load1": load})
    t = "n/a" if ms is None else f"{ms:.3f}"
    print(f"| {task} | {impl} | {threads} | {t} | {load:.1f} | {note} |", flush=True)


def timed(fn, repeats, warmup=True):
    if warmup:
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return median(times)


def gannet_timed(task, job, repeats, matrix=None):
    job = dict(job, repeats=repeats)
    for threads, label in [(None, f"{NCPU} (rayon default)"), (1, "1")]:
        out = run_gannet(job, threads=threads, matrix=matrix)
        record(task, "gannet", label if threads is None else "1", out["median_ms"],
               f"rayon threads={out['threads']}")


def try_run(task, impl, threads, fn, repeats, note="", warmup=True):
    try:
        record(task, impl, threads, timed(fn, repeats, warmup), note)
    except Exception as e:
        record(task, impl, threads, None, f"not run: {e!r}"[:160])


def walk(rng, n, m):
    return znorm_rows(np.cumsum(rng.normal(size=(n, m)), axis=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    R = args.repeats
    want = lambda t: args.only is None or t in args.only  # noqa: E731

    from aeon.distances import dtw_distance, dtw_pairwise_distance, sbd_pairwise_distance
    from dtaidistance import dtw as ddtw
    from tslearn.metrics import cdist_dtw, cdist_normalized_cc, dtw as t_dtw

    assert ddtw.try_import_c(), "dtaidistance C library not available"
    rng = np.random.default_rng(0)
    print("| task | implementation | threads | median ms | load avg (1 min) | note |")
    print("| --- | --- | --- | --- | --- | --- |")

    # 1. Single-pair DTW.
    if want("pair"):
        for n in [100, 1000, 5000]:
            x, y = walk(rng, 2, n)
            for frac in [None, 0.1]:
                r = None if frac is None else int(round(frac * n))
                task = f"DTW pair n={n}" + ("" if r is None else f" window r={r}")
                reps = R if n < 5000 else max(3, R // 2)
                gannet_timed(task, {"op": "dtw_pair", "series": [x, y], "window": r}, reps)
                kw = {} if r is None else {"global_constraint": "sakoe_chiba",
                                           "sakoe_chiba_radius": r}
                try_run(task, "tslearn dtw", "1", lambda: t_dtw(x, y, **kw), reps)
                dkw = {} if r is None else {"window": r + 1}
                try_run(task, "dtaidistance distance_fast (C, no pruning)", "1",
                        lambda: ddtw.distance_fast(x, y, use_pruning=False, **dkw), reps)
                try_run(task, "dtaidistance distance_fast (C, default pruning)", "1",
                        lambda: ddtw.distance_fast(x, y, **dkw), reps)
                try_run(task, "aeon dtw_distance", "1",
                        lambda: dtw_distance(x, y, window=frac), reps)

    # 2. Pairwise DTW matrix, 200 x 256.
    if want("pairwise_dtw"):
        X = walk(rng, 200, 256)
        task = "pairwise DTW 200x256"
        gannet_timed(task, {"op": "pairwise_dtw", "series": X}, R)
        try_run(task, "tslearn cdist_dtw n_jobs=1", "1",
                lambda: cdist_dtw(X[:, :, None], n_jobs=1), max(1, R // 2))
        try_run(task, "tslearn cdist_dtw n_jobs=-1", str(NCPU),
                lambda: cdist_dtw(X[:, :, None], n_jobs=-1), max(1, R // 2))
        try_run(task, "dtaidistance distance_matrix_fast parallel=False", "1",
                lambda: ddtw.distance_matrix_fast(X, parallel=False, use_pruning=False), R)
        try_run(task, "dtaidistance distance_matrix_fast parallel=True (OpenMP)", str(NCPU),
                lambda: ddtw.distance_matrix_fast(X, parallel=True, use_pruning=False), R)
        try_run(task, "aeon dtw_pairwise_distance n_jobs=1", "1",
                lambda: dtw_pairwise_distance(X, n_jobs=1), R)
        try_run(task, "aeon dtw_pairwise_distance n_jobs=-1", str(NCPU),
                lambda: dtw_pairwise_distance(X, n_jobs=-1), R)
        r = 26
        task = "pairwise DTW 200x256 window r=26 (10%)"
        gannet_timed(task, {"op": "pairwise_dtw", "series": X, "window": r}, R)
        try_run(task, "dtaidistance distance_matrix_fast parallel=False", "1",
                lambda: ddtw.distance_matrix_fast(X, window=r + 1, parallel=False,
                                                  use_pruning=False), R)
        try_run(task, "dtaidistance distance_matrix_fast parallel=True (OpenMP)", str(NCPU),
                lambda: ddtw.distance_matrix_fast(X, window=r + 1, parallel=True,
                                                  use_pruning=False), R)
        try_run(task, "aeon dtw_pairwise_distance n_jobs=1", "1",
                lambda: dtw_pairwise_distance(X, window=0.1, n_jobs=1), R)
        try_run(task, "tslearn cdist_dtw n_jobs=1", "1",
                lambda: cdist_dtw(X[:, :, None], global_constraint="sakoe_chiba",
                                  sakoe_chiba_radius=r, n_jobs=1), max(1, R // 2))

    # 3. Pairwise SBD matrix.
    if want("pairwise_sbd"):
        for n_series in [200, 1000]:
            X = walk(rng, n_series, 256)
            task = f"pairwise SBD {n_series}x256"
            gannet_timed(task, {"op": "pairwise_sbd", "series": X}, R)
            norms = np.linalg.norm(X, axis=1)
            try_run(task, "tslearn 1 - cdist_normalized_cc", "1",
                    lambda: 1 - cdist_normalized_cc(X[:, :, None], X[:, :, None],
                                                    norms.copy(), norms.copy(), True), R)
            try_run(task, "aeon sbd_pairwise_distance n_jobs=1", "1",
                    lambda: sbd_pairwise_distance(X, standardize=False, n_jobs=1), R)
            try_run(task, "aeon sbd_pairwise_distance n_jobs=-1", str(NCPU),
                    lambda: sbd_pairwise_distance(X, standardize=False, n_jobs=-1), R)
            if n_series <= 200:
                from kshape.core import _ncc_c_3dim

                def ks_matrix():
                    Xs = X[:, :, None]
                    D = np.zeros((n_series, n_series))
                    for i in range(n_series):
                        for j in range(i + 1, n_series):
                            D[i, j] = D[j, i] = 1 - _ncc_c_3dim([Xs[i], Xs[j]]).max()
                    return D
                try_run(task, "kshape _ncc_c_3dim, Python loop over pairs", "1",
                        ks_matrix, max(1, R // 2))

    # 4. DBA of 100 series x 256, 10 passes from the mean.
    if want("dba"):
        from aeon.clustering.averaging import petitjean_barycenter_average
        from tslearn.barycenters import dtw_barycenter_averaging

        X = walk(rng, 100, 256)
        init = X.mean(axis=0)
        task = "DBA 100x256, 10 passes"
        gannet_timed(task, {"op": "dba", "series": X, "init": init, "max_iter": 10,
                            "tol": 0.0}, R)
        try_run(task, "tslearn dtw_barycenter_averaging", "1",
                lambda: dtw_barycenter_averaging(X[:, :, None], init_barycenter=init[:, None],
                                                 max_iter=10, tol=0.0), R)
        try_run(task, "aeon petitjean_barycenter_average", "1",
                lambda: petitjean_barycenter_average(X[:, None, :], distance="dtw",
                                                     max_iters=10, tol=0.0,
                                                     init_barycenter=init[None, :]), R)

    # 5. k-means DTW, 300 x 128, k=4, one start, at most 10 iterations.
    if want("kmeans"):
        from aeon.clustering import TimeSeriesKMeans as AK
        from tslearn.clustering import TimeSeriesKMeans

        data = load_dataset("TwoPatterns")
        X = data[0][:300] if data is not None else walk(rng, 300, 128)
        src = "TwoPatterns first 300" if data is not None else "random walks"
        task = f"k-means DTW 300x128 k=4 ({src}), 1 start, max_iter 10, 10 barycenter passes"
        out = run_gannet({"op": "kmeans", "series": X, "metric": "dtw", "k": 4,
                          "max_iter": 10, "barycenter_iter": 10, "seed": 0})
        gannet_timed(task, {"op": "kmeans", "series": X, "metric": "dtw", "k": 4,
                            "max_iter": 10, "barycenter_iter": 10, "seed": 0}, 3)
        ROWS[-1]["note"] += f"; n_iter={out['n_iter']}"
        holder = {}

        def ts():
            holder["ts"] = TimeSeriesKMeans(n_clusters=4, metric="dtw", max_iter=10,
                                            max_iter_barycenter=10, n_init=1, random_state=0,
                                            n_jobs=1).fit(X[:, :, None])
        try_run(task, "tslearn TimeSeriesKMeans n_jobs=1", "1", ts, 3)
        if "ts" in holder:
            ROWS[-1]["note"] = f"n_iter={holder['ts'].n_iter_}"

        def ts_par():
            TimeSeriesKMeans(n_clusters=4, metric="dtw", max_iter=10, max_iter_barycenter=10,
                             n_init=1, random_state=0, n_jobs=-1).fit(X[:, :, None])
        try_run(task, "tslearn TimeSeriesKMeans n_jobs=-1", str(NCPU), ts_par, 3)

        def ae():
            holder["ae"] = AK(n_clusters=4, init="kmeans++", distance="dtw", n_init=1,
                              max_iter=10, averaging_method="ba",
                              average_params={"max_iters": 10},
                              random_state=0).fit(X[:, None, :])
        try_run(task, "aeon TimeSeriesKMeans dtw+ba", "1", ae, 3)
        if "ae" in holder:
            ROWS[-1]["note"] = f"n_iter={holder['ae'].n_iter_}"

    # 6. k-Shape, 1000 x 256, k=5.
    if want("kshape"):
        from aeon.clustering import KShape as AKS
        from kshape.core import KShapeClusteringCPU
        from tslearn.clustering import KShape

        X = walk(rng, 1000, 256)
        task = "k-Shape 1000x256 k=5, 1 start, max_iter 100"
        out = run_gannet({"op": "kshape", "series": X, "k": 5, "seed": 0})
        gannet_timed(task, {"op": "kshape", "series": X, "k": 5, "seed": 0}, 3)
        ROWS[-1]["note"] += f"; n_iter={out['n_iter']}"
        holder = {}

        def ts():
            holder["m"] = KShape(n_clusters=5, n_init=1, max_iter=100,
                                 random_state=0).fit(X[:, :, None])
        try_run(task, "tslearn KShape", "1", ts, 3, warmup=False)
        if "m" in holder:
            ROWS[-1]["note"] = f"n_iter={holder['m'].n_iter_}"

        def ae():
            holder["a"] = AKS(n_clusters=5, n_init=1, max_iter=100,
                              random_state=0).fit(X[:, None, :])
        try_run(task, "aeon KShape", "1", ae, 3)
        if "a" in holder:
            ROWS[-1]["note"] = f"n_iter={getattr(holder['a'], 'n_iter_', '?')}"

        def ks():
            np.random.seed(0)
            KShapeClusteringCPU(n_clusters=5, centroid_init="zero", max_iter=100,
                                n_jobs=1).fit(X[:, :, None])
        try_run(task, "kshape package KShapeClusteringCPU n_jobs=1", "1", ks, 1,
                warmup=False, note="one run")

    # 7. k-medoids on a precomputed 2000 x 2000 matrix.
    if want("kmedoids"):
        import kmedoids

        pts = rng.normal(size=(2000, 8)) + rng.integers(0, 10, size=2000)[:, None] * 1.5
        D = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
        task = "k-medoids precomputed 2000x2000 k=10"
        out = run_gannet({"op": "kmedoids_precomputed", "k": 10}, matrix=D)
        gannet_timed(task, {"op": "kmedoids_precomputed", "k": 10}, R, matrix=D)
        ROWS[-1]["note"] += f"; BUILD+SWAP, loss={out['inertia']:.6f}"
        ROWS[-2]["note"] += f"; BUILD+SWAP, loss={out['inertia']:.6f}"
        rjob = {"op": "kmedoids_precomputed", "k": 10, "medoid_init": "random", "seed": 0}
        rout = run_gannet(rjob, matrix=D)
        for threads, label in [(None, f"{NCPU} (rayon default)"), (1, "1")]:
            t = run_gannet(dict(rjob, repeats=R), threads=threads, matrix=D)
            record(task, "gannet init=random", label, t["median_ms"],
                   f"rayon threads={t['threads']}; random+SWAP, loss={rout['inertia']:.6f}")
        res = {}
        try_run(task, "kmedoids.fasterpam init=build n_cpu=1", "1",
                lambda: res.__setitem__("fb", kmedoids.fasterpam(D, 10, init="build", n_cpu=1)), R)
        ROWS[-1]["note"] = f"loss={res['fb'].loss:.6f}" if "fb" in res else ""
        try_run(task, "kmedoids.fasterpam init=random n_cpu=1", "1",
                lambda: res.__setitem__("fr", kmedoids.fasterpam(D, 10, init="random",
                                                                 random_state=0, n_cpu=1)), R)
        ROWS[-1]["note"] = f"loss={res['fr'].loss:.6f}" if "fr" in res else ""
        try_run(task, "kmedoids.fasterpam init=random n_cpu=-1", str(NCPU),
                lambda: kmedoids.fasterpam(D, 10, init="random", random_state=0, n_cpu=-1), R)
        try_run(task, "kmedoids.pam (BUILD + classic SWAP)", "1",
                lambda: res.__setitem__("p", kmedoids.pam(D, 10)), 3)
        ROWS[-1]["note"] = f"loss={res['p'].loss:.6f}" if "p" in res else ""
        try:
            from sklearn_extra.cluster import KMedoids

            try_run(task, "sklearn-extra KMedoids method=pam init=build", "1",
                    lambda: res.__setitem__("s", KMedoids(10, metric="precomputed",
                                                          method="pam", init="build").fit(D)),
                    1, warmup=False)
            ROWS[-1]["note"] = (f"one run; loss={res['s'].inertia_:.6f}" if "s" in res
                                else ROWS[-1]["note"])
        except ImportError:
            record(task, "sklearn-extra KMedoids", "1", None, "not run: not installed")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"versions": versions(["numpy", "tslearn", "dtaidistance", "aeon",
                                             "kshape", "kmedoids", "scikit-learn-extra",
                                             "numba"]),
                       "cpu_count": NCPU, "rows": ROWS}, f, indent=1)


if __name__ == "__main__":
    main()
