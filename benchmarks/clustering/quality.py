"""End-to-end clustering quality: gannet against tslearn, aeon and the
kshape package on labelled UCR datasets.

For each dataset and implementation, runs one start per seed for
`--seeds` seeds. Reports the mean adjusted Rand index (against the true
classes) and the mean inertia over all seeds, and the ARI and inertia
of the best of the first five seeds (lowest inertia), which is what
`n_init=5` restarts would return. RNGs differ between libraries, so
labels are never compared directly.

Inertia is recomputed here the same way for every implementation, from
its labels and centroids: summed squared DTW for DTW k-means, summed
soft-DTW for soft-DTW k-means, summed SBD for k-Shape, summed DTW for
k-medoids. Every series is z-normalised first.

    python3 benchmarks/clustering/quality.py --out benchmarks/clustering/quality.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (  # noqa: E402
    common_inertia, load_dataset, medoid_inertia, run_gannet, versions,
)

DATASETS = ["Trace", "CBF", "ECG200", "GunPoint", "TwoPatterns"]
MAX_ITER = 50
BARY_ITER = 10
GAMMA = 0.1


def tslearn_kmeans(X, k, seed, metric):
    from tslearn.clustering import TimeSeriesKMeans

    params = {"gamma": GAMMA} if metric == "softdtw" else None
    m = TimeSeriesKMeans(n_clusters=k, metric=metric, max_iter=MAX_ITER,
                         max_iter_barycenter=BARY_ITER, metric_params=params,
                         n_init=1, random_state=seed, init="k-means++").fit(X[:, :, None])
    return m.labels_, m.cluster_centers_[:, :, 0]


def tslearn_kshape(X, k, seed):
    from tslearn.clustering import KShape

    m = KShape(n_clusters=k, max_iter=100, n_init=1, random_state=seed).fit(X[:, :, None])
    return m.labels_, m.cluster_centers_[:, :, 0]


def aeon_kmeans(X, k, seed):
    from aeon.clustering import TimeSeriesKMeans

    m = TimeSeriesKMeans(n_clusters=k, init="kmeans++", distance="dtw", n_init=1,
                         max_iter=MAX_ITER, averaging_method="ba",
                         average_params={"max_iters": BARY_ITER},
                         random_state=seed).fit(X[:, None, :])
    return m.labels_, m.cluster_centers_[:, 0, :]


def aeon_kshape(X, k, seed):
    from aeon.clustering import KShape

    m = KShape(n_clusters=k, n_init=1, max_iter=100, random_state=seed).fit(X[:, None, :])
    # aeon 1.6.0 names the attribute `cluster_centres_`; older releases
    # used `cluster_centers_`.
    centres = getattr(m, "cluster_centres_", None)
    if centres is None:
        centres = m.cluster_centers_
    return m.labels_, np.asarray(centres).reshape(k, -1)


def aeon_kmedoids(X, k, seed, D):
    from aeon.clustering import TimeSeriesKMedoids

    m = TimeSeriesKMedoids(n_clusters=k, distance="dtw", method="pam", init="build",
                           n_init=1, max_iter=300, random_state=seed).fit(X[:, None, :])
    centers = m.cluster_centers_[:, 0, :]
    medoids = [int(np.where((X == c).all(axis=1))[0][0]) for c in centers]
    return m.labels_, medoids


def kshape_package(X, k, seed):
    from kshape.core import KShapeClusteringCPU

    np.random.seed(seed)
    m = KShapeClusteringCPU(n_clusters=k, centroid_init="zero", max_iter=100, n_jobs=1)
    m.fit(X[:, :, None])
    # kshape 1.0.6 stores labels as float64.
    return np.asarray(m.labels_).astype(int), np.asarray(m.centroids_)[:, :, 0]


def gannet(X, k, seed, op, metric=None):
    job = {"op": op, "series": X, "k": k, "seed": seed, "n_init": 1}
    if op == "kmeans":
        job.update(metric=metric, max_iter=MAX_ITER, barycenter_iter=BARY_ITER, gamma=GAMMA)
    if op == "kmedoids":
        job.update(metric="dtw")
    out = run_gannet(job)
    if op == "kmedoids":
        return np.array(out["labels"]), out["medoids"], out["inertia"]
    return np.array(out["labels"]), out["centroids"], out["inertia"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--max-n", type=int, default=1000,
                    help="use at most this many series (the first ones)")
    ap.add_argument("--slow-seeds", type=int, default=3,
                    help="seeds for tslearn soft-DTW k-means, which takes minutes per run")
    ap.add_argument("--slow-max-cells", type=int, default=30000,
                    help="skip tslearn soft-DTW k-means when n * length is larger than this")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="implementation names to skip")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these implementation names")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from sklearn.metrics import adjusted_rand_score
    from tslearn.metrics import cdist_dtw

    rows = []
    for name in args.datasets:
        data = load_dataset(name)
        if data is None:
            rows.append({"dataset": name, "error": "could not load"})
            continue
        X, y = data
        if len(X) > args.max_n:
            X, y = X[: args.max_n], y[: args.max_n]
        k = int(len(np.unique(y)))
        print(f"# {name}: n={len(X)} length={X.shape[1]} k={k}", flush=True)
        D = None

        impls = {
            "gannet kmeans dtw": ("dtw", lambda s: gannet(X, k, s, "kmeans", "dtw")),
            "tslearn TimeSeriesKMeans dtw": ("dtw", lambda s: tslearn_kmeans(X, k, s, "dtw")),
            "aeon TimeSeriesKMeans dtw+ba": ("dtw", lambda s: aeon_kmeans(X, k, s)),
            "gannet kmeans softdtw": ("softdtw", lambda s: gannet(X, k, s, "kmeans", "softdtw")),
            "tslearn TimeSeriesKMeans softdtw": ("softdtw", lambda s: tslearn_kmeans(X, k, s, "softdtw")),
            "gannet kshape": ("sbd", lambda s: gannet(X, k, s, "kshape")),
            "tslearn KShape": ("sbd", lambda s: tslearn_kshape(X, k, s)),
            "aeon KShape": ("sbd", lambda s: aeon_kshape(X, k, s)),
            "kshape package": ("sbd", lambda s: kshape_package(X, k, s)),
            "gannet kmedoids dtw": ("medoid", lambda s: gannet(X, k, s, "kmedoids")),
            "aeon TimeSeriesKMedoids dtw pam": ("medoid", lambda s: aeon_kmedoids(X, k, s, D)),
        }
        for impl, (kind, fn) in impls.items():
            if impl in args.skip or (args.only is not None and impl not in args.only):
                rows.append({"dataset": name, "impl": impl, "error": "skipped"})
                continue
            if kind == "medoid" and D is None:
                D = cdist_dtw(X[:, :, None], n_jobs=-1)
            seeds = args.seeds
            if impl == "tslearn TimeSeriesKMeans softdtw":
                if X.size > args.slow_max_cells:
                    msg = f"not run: n*length={X.size} > --slow-max-cells={args.slow_max_cells}"
                    rows.append({"dataset": name, "impl": impl, "error": msg})
                    print(f"  {impl}: {msg}", flush=True)
                    continue
                seeds = min(seeds, args.slow_seeds)
            runs = []
            err = None
            for s in range(seeds):
                # Any failure, in the fit or in scoring its output, ends
                # this implementation with an error row; the run goes on.
                try:
                    t0 = time.perf_counter()
                    res = fn(s)
                    wall = time.perf_counter() - t0
                    labels = np.asarray(res[0])
                    if kind == "medoid":
                        inertia = medoid_inertia(D, labels, res[1])
                    else:
                        inertia = common_inertia(X, labels, res[1],
                                                 kind, gamma=GAMMA)
                    ari = adjusted_rand_score(y, labels)
                except Exception as e:
                    print(f"  {impl} seed {s}: FAILED {e!r}", flush=True)
                    err = f"failed on seed {s}: {e!r}"[:200]
                    break
                runs.append({"seed": s, "ari": ari, "inertia": inertia, "wall_s": wall})
            if err is not None:
                rows.append({"dataset": name, "impl": impl, "error": err})
                continue
            first5 = runs[:5]
            best = min(first5, key=lambda r: r["inertia"])
            row = {
                "dataset": name, "n": len(X), "length": int(X.shape[1]), "k": k,
                "impl": impl, "kind": kind, "seeds": len(runs),
                "ari_mean": float(np.mean([r["ari"] for r in runs])),
                "ari_sd": float(np.std([r["ari"] for r in runs])),
                "inertia_mean": float(np.mean([r["inertia"] for r in runs])),
                "best5_ari": best["ari"], "best5_inertia": best["inertia"],
                "wall_s_mean": float(np.mean([r["wall_s"] for r in runs])),
                "runs": runs,
            }
            rows.append(row)
            print(f"  {impl:36s} ARI {row['ari_mean']:.3f}±{row['ari_sd']:.3f} "
                  f"inertia {row['inertia_mean']:.4f}  best5 ARI {row['best5_ari']:.3f} "
                  f"inertia {row['best5_inertia']:.4f}  {row['wall_s_mean']:.2f}s/run",
                  flush=True)

    result = {
        "versions": versions(["numpy", "tslearn", "aeon", "kshape", "scikit-learn"]),
        "settings": {"seeds": args.seeds, "max_iter": MAX_ITER, "barycenter_iter": BARY_ITER,
                     "gamma": GAMMA, "max_n": args.max_n,
                     "slow_seeds": args.slow_seeds, "slow_max_cells": args.slow_max_cells},
        "rows": rows,
    }
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
