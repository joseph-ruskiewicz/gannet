"""Run from the repository root with the release extension installed."""

# ruff: noqa: E402 -- configure numerical thread pools before importing numpy.
import csv
import os
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.utils import resample
from sktime.forecasting.compose import make_reduction
from sktime.forecasting.naive import NaiveForecaster
from sktime.regression.distance_based import KNeighborsTimeSeriesRegressor
import gannet_ts as gt
import gannet_ts.datasets as gd

OUT = Path(__file__).resolve().parent
results = []
samples = []


def measure(name, reference, gannet, other, truth, *, repeat=7, metric="MAE"):
    a, b = (np.asarray(f(), dtype=float) for f in (gannet, other))
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), name
    np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-8, err_msg=name)

    def score(pred):
        if metric == "coverage":
            return np.mean((truth >= pred[:, 0]) & (truth <= pred[:, 1]))
        assert truth.shape == pred.shape
        return np.mean(abs(truth - pred))

    times = [[], []]
    for i in range(repeat):
        for j in (i % 2, 1 - i % 2):
            call = (gannet, other)[j]
            start = perf_counter_ns()
            call()
            times[j].append((perf_counter_ns() - start) / 1e6)
    samples.extend(
        (name, reference, i + 1, a_ms, b_ms)
        for i, (a_ms, b_ms) in enumerate(zip(*times))
    )
    record = [
        name,
        reference,
        repeat,
        *[round(median(t), 6) for t in times],
        metric,
        float(score(a)),
        float(score(b)),
        float(abs(a - b).max()),
    ]
    results.append(record)
    print(*record, flush=True)


def reductions():
    y = gd.a10().values
    train = y[:-12]
    fh = np.arange(1, 13)
    series = pd.Series(train)
    for method in ("recursive", "direct", "multi_output"):

        def ours():
            m = gt.make_reduction(Ridge(), lags=12, strategy=method, horizon=12)
            return gt.forecast(train, 12, m).mean

        def theirs():
            m = make_reduction(
                Ridge(),
                window_length=12,
                strategy=method.replace("_", ""),
                windows_identical=method != "direct",
            )
            return m.fit(series, fh=fh).predict()

        measure(method, "sktime Ridge", ours, theirs, y[-12:])


def global_fit():
    panel = gd.tourism().values
    y = panel[:, :-4]
    idx = pd.MultiIndex.from_product(
        [range(len(y)), range(y.shape[1])], names=["series", "quarter"]
    )
    frame = pd.DataFrame({"trips": y.ravel()}, index=idx)

    def ours():
        m = gt.make_reduction(Ridge(), lags=8)
        return gt.fit_global(y, m).forecast(4).mean

    def theirs():
        m = make_reduction(
            Ridge(), window_length=8, strategy="recursive", pooling="global"
        )
        p = m.fit(frame).predict(fh=[1, 2, 3, 4]).sort_index()
        return p.to_numpy().reshape(len(y), 4)

    def vectorized():
        # Balanced-panel lower-overhead baseline without pandas indexing.
        blocks = np.lib.stride_tricks.sliding_window_view(y, 9, axis=1).reshape(-1, 9)
        fitted = Ridge().fit(blocks[:, :8], blocks[:, 8])
        history = y[:, -8:]
        for _ in range(4):
            history = np.column_stack((history, fitted.predict(history[:, -8:])))
        return history[:, -4:]

    measure("global", "sktime pooled Ridge", ours, theirs, panel[:, -4:], repeat=5)
    measure("global", "NumPy + sklearn Ridge", ours, vectorized, panel[:, -4:])


def dtw():
    days = gd.elecdemand().values.reshape(-1, 48)
    x = days[:120, :36]
    z = days[120:150, :36]
    y = days[:120, 36:].mean(axis=1)
    truth = days[120:150, 36:].mean(axis=1)

    def ours():
        return gt.dtw_knn_regression(x, y, k=3).predict(z)

    def theirs():
        return (
            KNeighborsTimeSeriesRegressor(n_neighbors=3, distance="dtw", n_jobs=1)
            .fit(x[:, None, :], y)
            .predict(z[:, None, :])
        )

    measure("DTW regression", "sktime DTW", ours, theirs, truth)


def bootstrap():
    y = gd.ausbeer().values
    origins = range(140, 215, 4)
    truth = np.stack([y[i : i + 4] for i in origins])

    def ours():
        m = gt.Bootstrap(
            "naive", horizon=4, initial_train=40, step=4, n_samples=2000, seed=7
        )
        bt = gt.backtest(y, m, horizon=4, initial_train=140, step=4, level=90)
        return np.stack([bt.lower, bt.upper], axis=1)

    def theirs():
        out = []
        for i in origins:
            errors = y[40:i].reshape(-1, 4) - y[39 : i - 1 : 4, None]
            draw = resample(errors, n_samples=2000, replace=True, random_state=7)
            out.append(np.quantile(y[i - 1] + draw, [0.05, 0.95], axis=0))
        return np.stack(out)

    measure(
        "bootstrap",
        "sklearn resample + NumPy",
        ours,
        theirs,
        truth,
        metric="coverage",
    )


def persistence():
    y = gd.ausbeer().values
    a = gt.fit(y[:-4], "seasonal_naive", period=4)
    b = NaiveForecaster(strategy="last", sp=4).fit(pd.Series(y[:-4]))
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "seasonal"
        ours = Path(folder) / "seasonal.gnt"

        def save_a():
            gt.save_model(a, ours)
            return gt.load_model(ours, trusted=True).forecast(4).mean

        def save_b():
            b.save(path).close()
            return NaiveForecaster.load_from_path(path.with_suffix(".zip")).predict(
                fh=[1, 2, 3, 4]
            )

        measure(
            "save + load + forecast",
            "sktime seasonal naive",
            save_a,
            save_b,
            y[-4:],
            repeat=15,
        )
        print(
            "File sizes (Gannet, sktime)",
            ours.stat().st_size,
            path.with_suffix(".zip").stat().st_size,
        )


if __name__ == "__main__":
    print(platform.platform(), sys.version.split()[0], gt.__version__)
    for package in ["numpy", "pandas", "scikit-learn", "scipy", "sktime", "numba"]:
        print(package, version(package))
    reductions()
    global_fit()
    dtw()
    bootstrap()
    persistence()
    with (OUT / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "feature",
                "reference",
                "runs",
                "gannet_ms",
                "reference_ms",
                "metric",
                "gannet_score",
                "reference_score",
                "max_abs_diff",
            ]
        )
        writer.writerows(results)
    with (OUT / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["feature", "reference", "run", "gannet_ms", "reference_ms"])
        writer.writerows(samples)
