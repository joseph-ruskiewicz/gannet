"""Single-threaded UCR benchmarks. Run with a release wheel installed."""
import os

for key in ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
            "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from aeon.classification.convolution_based import MiniRocketClassifier
from aeon.classification.distance_based import KNeighborsTimeSeriesClassifier
from aeon.classification.feature_based import Catch22Classifier
from aeon.datasets import load_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import RidgeClassifier

DATASETS = ["GunPoint", "Coffee", "ECG200", "ArrowHead", "ItalyPowerDemand", "SyntheticControl"]
METHODS = ["DTW-1NN", "Catch22", "MiniROCKET"]
SEEDS = [42, 43, 44]


def load(name, split):
    x, y = load_classification(name, split=split)
    if not isinstance(x, np.ndarray) or x.ndim != 3 or x.shape[1] != 1 or not np.isfinite(x).all():
        raise ValueError(f"{name} {split} requires finite, equal-length univariate series")
    return np.ascontiguousarray(x[:, 0], dtype=np.float64), y


def fit(lib, method, x, y, seed):
    if lib == "gannet":
        if method == "DTW-1NN":
            return gt.dtw_knn(x, y, k=1)
        if method == "Catch22":
            return gt.catch22_classifier(x, y, trees=100, seed=seed)
        return gt.minirocket_classifier(x, y, features=10000, alpha=1., seed=seed)
    if method == "DTW-1NN":
        model = KNeighborsTimeSeriesClassifier(distance="dtw", n_neighbors=1)
    elif method == "Catch22":
        model = Catch22Classifier(catch24=False, random_state=seed,
                                  estimator=RandomForestClassifier(n_estimators=100, n_jobs=1))
    else:
        model = MiniRocketClassifier(n_kernels=10000, estimator=RidgeClassifier(alpha=1.),
                                     random_state=seed)
    return model.fit(x, y)


def warm(lib):
    x, y = load("GunPoint", "train")
    for method in METHODS:
        print("Warm-up", lib, method, flush=True)
        fit(lib, method, x, y, 41).predict(x[:5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).parent
    output = root / ("expanded.json" if args.expanded else "results.json")
    datasets = (root / "expanded.txt").read_text().split() if args.expanded else DATASETS
    assert len(set(datasets)) == len(datasets)
    warm("aeon")
    import gannet_ts as gt
    warm("gannet")
    results = dict(platform=platform.platform(), python=platform.python_version(),
                   versions={k: version(k) for k in ("aeon", "gannet-ts", "numpy", "numba",
                                                      "scikit-learn", "scipy")}, runs=[])
    if args.resume and output.exists():
        saved = json.loads(output.read_text())
        if dict(saved, runs=[]) != results:
            raise ValueError("Benchmark environment changed")
        results = saved
    done = {(r["dataset"], r["method"]) for r in results["runs"]}
    for index, name in enumerate(datasets):
        train, y = load(name, "train")
        test, truth = load(name, "test")
        classes, y = np.unique(y, return_inverse=True)
        target = np.searchsorted(classes, truth)
        assert np.array_equal(classes[target], truth)
        for method in METHODS:
            if (name, method) in done:
                continue
            for seed in SEEDS:
                order = ["aeon", "gannet"]
                if (index + seed) % 2:
                    order.reverse()
                for lib in order:
                    start = perf_counter_ns()
                    model = fit(lib, method, train, y, seed)
                    fitted = perf_counter_ns()
                    pred = model.predict(test)
                    end = perf_counter_ns()
                    assert pred.shape == target.shape
                    results["runs"].append(dict(
                        dataset=name, train=len(y), test=len(target), length=train.shape[1],
                        classes=len(classes), method=method, seed=seed, library=lib,
                        correct=int(np.sum(pred == target)), fit_ms=(fitted-start)/1e6,
                        predict_ms=(end-fitted)/1e6))
                    del model
            print(name, method, flush=True)
            checkpoint = output.with_suffix(".tmp")
            checkpoint.write_text(json.dumps(results, indent=2)+"\n")
            checkpoint.replace(output)
