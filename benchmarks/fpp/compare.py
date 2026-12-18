"""Warm, one-thread benchmarks. See README for data and reproduction."""
# ruff: noqa: E402 -- configure native thread pools before importing numerical libraries.

import csv
import os
import platform
import statistics
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
import pandas as pd
import scipy.linalg
import ruptures as rpt
from arch import arch_model
from sklearn.linear_model import LinearRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier
from sktime.transformations.rocket import MiniRocket
from sktime.forecasting.ets import AutoETS
from statsmodels.tsa.api import VAR, SimpleExpSmoothing
from statsmodels.tsa.vector_ar.vecm import VECM
import stumpy
from tbats import TBATS
import gannet_ts as gt
from gannet_ts import datasets as gd, advanced as ga

folder = Path(__file__).resolve().parent
rows = []


def run(name, ref, ours, theirs, *, truth=None, metric="max_abs_diff", repeat=7):
    a, b = ours(), theirs()
    t = [[], []]
    for i in range(repeat):
        for j in (i % 2, 1 - i % 2):
            call = (ours, theirs)[j]
            start = perf_counter_ns()
            call()
            t[j].append((perf_counter_ns() - start) / 1e6)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), (
        name,
        a.shape,
        b.shape,
    )
    if truth is None:
        value, other = np.max(np.abs(a - b)), None
    else:
        score = (
            (lambda x: np.mean(x == truth))
            if metric == "accuracy"
            else (lambda x: np.mean(abs(x - truth)))
        )
        value, other = score(a), score(b)
    row = [
        name,
        ref,
        repeat,
        *[round(statistics.median(v), 6) for v in t],
        metric,
        f"{value:.9g}",
        f"{other:.9g}" if other is not None else "",
    ]
    print(*row, flush=True)
    rows.append(row)


def workflows():
    y = gd.ausbeer().values[:216]
    opts = dict(initial_train=120, horizon=4, step=4)

    def cv(periods):
        return sorted(
            np.mean(
                [
                    abs(y[i : i + 4] - np.resize(y[i - p : i], 4))
                    for i in range(120, len(y), 4)
                ]
            )
            for p in periods
        )

    run(
        "leaderboard",
        "NumPy rolling origins",
        lambda: [
            r["mae"]
            for r in gt.compare_models(
                y, ["naive", gt.Model("seasonal_naive", period=4)], **opts
            ).leaderboard
        ],
        lambda: cv([1, 4]),
    )
    model = gt.Ensemble(["naive", gt.Model("seasonal_naive", period=4)])
    run(
        "ensemble",
        "NumPy mean",
        lambda: gt.forecast(y, 4, model).mean,
        lambda: np.mean([np.full(4, y[-1]), y[-4:]], axis=0),
    )
    model = gt.Conformal("naive", **opts)

    def bounds():
        errors = np.abs(y[120:].reshape(-1, 4) - y[119:-1:4, None])
        radius = np.sort(errors, axis=0)[int(np.ceil(0.8 * (len(errors) + 1))) - 1]
        return [y[-1] - radius, y[-1] + radius]

    def interval():
        f = gt.forecast(y, 4, model, level=80)
        return [f.lower, f.upper]

    run("conformal", "NumPy order statistic", interval, bounds)
    periods = [2, 3, 4, 8, 12]
    run(
        "grid search",
        "NumPy rolling origins",
        lambda: [
            r["mae"]
            for r in gt.grid_search(
                y, "seasonal_naive", {"period": periods}, **opts
            ).leaderboard
        ],
        lambda: cv(periods),
    )
    model = gt.Pipeline([gt.StandardScaler(), gt.Differencer(), "naive"])

    def pipeline():
        scale = StandardScaler()
        z = scale.fit_transform(y[:, None])
        return scale.inverse_transform(
            z[-1] + np.cumsum(np.full((4, 1), np.diff(z[:, 0])[-1]), axis=0)
        )[:, 0]

    run("pipeline", "sklearn + NumPy", lambda: gt.forecast(y, 4, model).mean, pipeline)
    gas = gd.gasoline().values

    def zscore():
        a = pd.Series(gas)
        rolling = a.rolling(21, center=True, min_periods=1)
        return abs(a - rolling.mean()) / rolling.std(ddof=0)

    run(
        "anomaly score",
        "pandas rolling z",
        lambda: gt.anomaly_scores(gas, method="zscore", window=21),
        zscore,
    )
    nile = gd.nile().values
    run(
        "change points",
        "ruptures PELT",
        lambda: gt.change_points(nile, penalty=200000, min_size=8),
        lambda: rpt.Pelt(model="l2", min_size=8, jump=1)
        .fit(nile)
        .predict(pen=200000)[:-1],
    )
    train = y[:-8]
    run(
        "AutoETS",
        "sktime AutoETS",
        lambda: gt.auto_ets_forecast(train, 8, period=4).mean,
        lambda: AutoETS(auto=True, sp=4, information_criterion="aicc", n_jobs=1)
        .fit(pd.Series(train))
        .predict(fh=list(range(1, 9))),
        truth=y[-8:],
        metric="MAE",
        repeat=3,
    )

    def lm(direct):
        matrix = np.lib.stride_tricks.sliding_window_view(y, 4)
        if direct:
            return [
                LinearRegression().fit(matrix[:-h], y[3 + h :]).predict(matrix[-1:])[0]
                for h in range(1, 5)
            ]
        return LinearRegression().fit(matrix[:-4], matrix[4:]).predict(matrix[-1:])[0]

    for direct, func in [(True, gt.direct_forecast), (False, gt.multi_output_forecast)]:
        run(
            "direct" if direct else "multi-output",
            "sklearn OLS",
            lambda: func(y, 4, lags=[1, 2, 3, 4]).mean,
            lambda: lm(direct),
        )


def patterns():
    train, test = gd.cbf(10, seed=8), gd.cbf(5, seed=19)
    x, z = train.x, test.x
    run(
        "DTW 1-NN",
        "sktime DTW",
        lambda: gt.dtw_knn(x, train.y).predict(z),
        lambda: KNeighborsTimeSeriesClassifier(distance="dtw", n_jobs=1)
        .fit(x[:, None, :], train.y)
        .predict(z[:, None, :]),
        truth=test.y,
        metric="accuracy",
        repeat=5,
    )
    train, test = gd.cbf(20, seed=8), gd.cbf(10, seed=19)

    def rocket(native):
        x, z = train.x, test.x
        transform = (
            ga.MiniRocket(x, features=10000, seed=42)
            if native
            else MiniRocket(num_kernels=10000, random_state=42, n_jobs=1).fit(
                x[:, None, :]
            )
        )

        def features(a):
            return np.asarray(
                transform.transform(a if native else a[:, None, :]), dtype=float
            )

        classifier = make_pipeline(StandardScaler(), RidgeClassifier(alpha=1.0))
        return classifier.fit(features(x), train.y).predict(features(z))

    run(
        "MiniROCKET + ridge",
        "sktime + ridge",
        lambda: rocket(True),
        lambda: rocket(False),
        truth=test.y,
        metric="accuracy",
        repeat=5,
    )
    y = gd.gasoline().values
    run(
        "matrix profile",
        "STUMPY stump",
        lambda: ga.matrix_profile(y, 32).distances,
        lambda: stumpy.stump(y, m=32).P_,
    )


def models():
    t = gd.tourism()
    bottom = t.values.reshape(76, 4, 80).sum(axis=1)
    states = np.array(t.state)[::4]
    s = np.vstack([np.ones(76), states == np.unique(states)[:, None], np.eye(76)])
    # Independent base forecasts, deliberately incoherent.
    base = s @ bottom[:, -4:] + np.random.default_rng(6).normal(size=(85, 4))
    run(
        "reconciliation",
        "SciPy pinv",
        lambda: ga.reconcile(base, s),
        lambda: s @ (scipy.linalg.pinv(s) @ base),
    )
    d = gd.uschange()
    x = np.column_stack((d.values, d.predictors))
    run(
        "VAR",
        "statsmodels VAR",
        lambda: ga.var(x, lags=2).forecast(8),
        lambda: VAR(x).fit(2).forecast(x[-2:], 8),
    )
    levels = np.cumsum(x[:, :2], axis=0)
    run(
        "VECM",
        "statsmodels VECM",
        lambda: ga.vecm(levels, rank=1, lags=2).forecast(8),
        lambda: VECM(levels, k_ar_diff=1, coint_rank=1, deterministic="co")
        .fit()
        .predict(steps=8),
    )
    y = 100 * np.diff(np.log(gd.gasoline().values))

    def arch():
        fit = arch_model(y, mean="Zero", p=1, q=1, rescale=False).fit(
            disp="off", tol=1e-10
        )
        return fit.forecast(horizon=8).variance.to_numpy()[-1]

    run("GARCH variance", "arch GARCH", lambda: ga.garch(y).forecast(8), arch)
    y = gd.ausbeer().values[:80]
    options = dict(use_box_cox=False, use_trend=False, use_arma_errors=False)

    def tbats():
        f, b = (
            TBATS(seasonal_periods=[4], n_jobs=1, **options)
            .fit(y)
            .forecast(steps=4, confidence_level=0.95)
        )
        return [f, b["lower_bound"], b["upper_bound"]]

    def adapter():
        f = ga.tbats_forecast(y, 4, periods=[4], **options)
        return [f.mean, f.lower, f.upper]

    run("TBATS adapter", "tbats direct", adapter, tbats, repeat=3)
    gas = gd.gasoline().values

    def stream():
        model = ga.OnlineSES(0.2)
        for v in gas:
            model.update(v)
        return model.forecast(8)

    run(
        "online SES",
        "statsmodels batch SES",
        stream,
        lambda: SimpleExpSmoothing(
            gas, initialization_method="known", initial_level=gas[0]
        )
        .fit(smoothing_level=0.2, optimized=False)
        .forecast(8),
    )

    beer = gd.ausbeer().values

    def incremental():
        state = ga.OnlineBaseline("seasonal_naive", period=4)
        result = []
        for i, v in enumerate(beer, 1):
            state.update(v)
            if i >= 8:
                f = state.forecast(4)
                result.append([f.mean, f.lower, f.upper])
        return result

    def refit():
        result = []
        for i in range(8, len(beer) + 1):
            f = gt.seasonal_naive_forecast(beer[:i], 4, period=4)
            result.append([f.mean, f.lower, f.upper])
        return result

    run("online seasonal naive", "Gannet batch refits", incremental, refit)


def foundation(path):
    from chronos import BaseChronosPipeline
    import torch

    torch.set_num_threads(1)
    model = BaseChronosPipeline.from_pretrained(
        path, local_files_only=True, device_map="cpu"
    )
    y = gd.a10().values[:-12]

    def direct():
        q, p = model.predict_quantiles(
            torch.tensor(y[None, :], dtype=torch.float32),
            prediction_length=12,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        return np.stack([p[0], q[0, :, 0], q[0, :, 2]])

    def adapter():
        f = ga.chronos_forecast(y, 12, pipeline=model)
        return [f.mean, f.lower, f.upper]

    run("Chronos-Bolt-Tiny adapter", "Chronos direct", adapter, direct)


if __name__ == "__main__":
    workflows()
    patterns()
    models()
    foundation(sys.argv[1])
    with (folder / "results.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "feature",
                "reference",
                "runs",
                "gannet_ms",
                "reference_ms",
                "metric",
                "difference_or_gannet",
                "reference_score",
            ]
        )
        writer.writerows(rows)
    print(platform.platform(), platform.python_version())
    if sys.platform == "darwin":
        print(
            subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            )
        )
    for package in [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "sktime",
        "stumpy",
        "arch",
        "tbats",
        "statsmodels",
        "ruptures",
        "chronos-forecasting",
        "torch",
    ]:
        print(package, version(package))
