"""Time the Python libraries that overlap with gannet's statistics,
diagnostics, evaluation, and exponential smoothing functions.

Pair with `examples/bench_stats.rs`, which times gannet on the same
series (both build them from the same integer generator):

    cargo run --release --example bench_stats > gannet.tsv
    python3 tests/golden/bench_stats_reference.py gannet.tsv

With the gannet file as an argument, prints a merged Markdown table.
Without it, prints the reference timings alone.

Needs numpy, scipy, pandas, statsmodels, scikit-learn, sktime,
statsforecast, pmdarima, and arch. A library that isn't installed is
skipped.
"""

import math
import sys
import time
import warnings
from statistics import median

import numpy as np

warnings.filterwarnings("ignore")

ROWS = []  # (group, op, n, library, ms)


def noise(n, seed):
    """Uniform noise in [-0.5, 0.5). bench_stats.rs repeats this exactly."""
    out = np.empty(n)
    x = seed
    for i in range(n):
        x = (x * 1103515245 + 12345) % 2147483648
        out[i] = x / 2147483648.0 - 0.5
    return out


def ar1(n, seed):
    u = noise(n, seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + u[t]
    return y


def walk(n, seed):
    u = noise(n, seed)
    u[0] = 0.0
    return np.cumsum(u)


def seasonal(n, seed, m):
    t = np.arange(n)
    return 10.0 + 0.01 * t + 3.0 * np.sin(2.0 * math.pi * (t % m) / m) + noise(n, seed)


def timed(fn):
    """Median seconds per call, on the same schedule as bench_stats.rs."""
    t0 = time.perf_counter()
    fn()
    first = time.perf_counter() - t0
    min_iters, budget = (3, 0.0) if first > 2.0 else (5, 0.25)
    samples, total = [], 0.0
    while len(samples) < min_iters or (total < budget and len(samples) < 300):
        t0 = time.perf_counter()
        fn()
        s = time.perf_counter() - t0
        samples.append(s)
        total += s
    return median(samples)


def report(group, op, n, library, fn):
    try:
        secs = timed(fn)
    except Exception as exc:  # a reference that can't run is left out
        print(f"skipped {op} n={n} ({library}): {exc!r}", file=sys.stderr)
        return
    ROWS.append((group, op, n, library, secs * 1e3))
    print(f"{group}\t{op}\t{n}\t{library}\t{secs * 1e3:.6f}", file=sys.stderr)


def optional(name):
    try:
        return __import__(name)
    except ImportError:
        print(f"{name} not installed, skipping its rows", file=sys.stderr)
        return None


def bench_stats():
    import pandas as pd
    import scipy.fft
    import scipy.signal
    import scipy.stats
    from statsmodels.tsa import stattools as st

    for n in [1_000, 10_000, 100_000, 1_000_000]:
        y = ar1(n, 1)
        report("stats", "acf (40 lags)", n, "statsmodels", lambda: st.acf(y, nlags=40, fft=True))
        # statsmodels' Levinson-Durbin path computes the full autocovariance
        # without an FFT, so it is quadratic in n. Skip the largest size.
        if n <= 100_000:
            report("stats", "pacf (40 lags)", n, "statsmodels", lambda: st.pacf(y, nlags=40, method="ldb"))
    for n in [1_000, 10_000, 100_000]:
        x, y = ar1(n, 1), ar1(n, 2)
        report("stats", "ccf (40 lags)", n, "statsmodels", lambda: st.ccf(x, y, adjusted=False, nlags=41))

    n = 1_000_000
    y = ar1(n, 1)
    s = pd.Series(y)
    report("stats", "skewness", n, "scipy", lambda: scipy.stats.skew(y))
    report("stats", "kurtosis", n, "scipy", lambda: scipy.stats.kurtosis(y))
    report("stats", "quantiles (0.1, 0.5, 0.9)", n, "numpy", lambda: np.quantile(y, [0.1, 0.5, 0.9]))
    report("stats", "rolling_mean (window 50)", n, "pandas", lambda: s.rolling(50).mean())
    report("stats", "rolling_std (window 50)", n, "pandas", lambda: s.rolling(50).std())
    report("stats", "rolling_max (window 50)", n, "pandas", lambda: s.rolling(50).max())
    report("stats", "rfft", n, "numpy", lambda: np.fft.rfft(y))
    report("stats", "rfft", n, "scipy", lambda: scipy.fft.rfft(y))
    report("stats", "welch (nperseg 256)", n, "scipy", lambda: scipy.signal.welch(y, nperseg=256))
    y = y[:100_000]
    report("stats", "periodogram", len(y), "scipy", lambda: scipy.signal.periodogram(y))


def bench_diagnostics():
    import scipy.stats
    from statsmodels.stats import diagnostic as sd
    from statsmodels.tools import add_constant
    from statsmodels.tsa import stattools as st
    from statsmodels.tsa.vector_ar.vecm import coint_johansen

    arch = optional("arch")
    pm = optional("pmdarima")

    for n in [10_000, 100_000]:
        y = ar1(n, 1)
        report("diagnostics", "ljung_box (20 lags)", n, "statsmodels", lambda: sd.acorr_ljungbox(y, lags=[20]))
    for n in [1_000, 10_000, 100_000]:
        y = walk(n, 3)
        report("diagnostics", "adf", n, "statsmodels", lambda: st.adfuller(y))
        report("diagnostics", "kpss", n, "statsmodels", lambda: st.kpss(y, regression="c", nlags="auto"))
        if arch:
            from arch.unitroot import PhillipsPerron

            report("diagnostics", "phillips_perron", n, "arch", lambda: PhillipsPerron(y).pvalue)
    for n in [500, 2_000]:
        y = walk(n, 3)
        report("diagnostics", "zivot_andrews", n, "statsmodels", lambda: st.zivot_andrews(y))

    y = ar1(100_000, 1)
    report("diagnostics", "jarque_bera", len(y), "scipy", lambda: scipy.stats.jarque_bera(y))
    report("diagnostics", "kolmogorov_smirnov", len(y), "scipy", lambda: scipy.stats.kstest(y, scipy.stats.norm(0.0, 0.36).cdf))
    y = y[:10_000]
    report("diagnostics", "lilliefors", len(y), "statsmodels", lambda: sd.lilliefors(y))
    y = y[:5_000]
    report("diagnostics", "shapiro_wilk", len(y), "scipy", lambda: scipy.stats.shapiro(y))
    y = y[:1_000]
    report("diagnostics", "kolmogorov_smirnov", len(y), "scipy", lambda: scipy.stats.kstest(y, scipy.stats.norm(0.0, 0.36).cdf))

    n = 10_000
    e = noise(n, 4)
    exog = add_constant(np.column_stack([noise(n, 5), noise(n, 6), noise(n, 7)]))
    report("diagnostics", "arch_lm (10 lags)", n, "statsmodels", lambda: sd.het_arch(e, nlags=10))
    report("diagnostics", "breusch_pagan (3 regressors)", n, "statsmodels", lambda: sd.het_breuschpagan(e, exog))
    report("diagnostics", "white (3 regressors)", n, "statsmodels", lambda: sd.het_white(e, exog))

    y = seasonal(12_000, 8, 12)
    blocks = y.reshape(-1, 12)
    groups = [blocks[:, j] for j in range(12)]
    report("diagnostics", "friedman_test (period 12)", len(y), "scipy", lambda: scipy.stats.friedmanchisquare(*groups))
    report("diagnostics", "kruskal_wallis_test (period 12)", len(y), "scipy", lambda: scipy.stats.kruskal(*groups))
    y = y[:1_200]
    if pm:
        from pmdarima.arima import CHTest

        report(
            "diagnostics",
            "canova_hansen (period 12)",
            len(y),
            "pmdarima",
            lambda: CHTest(m=12).estimate_seasonal_differencing_term(y),
        )

    for n in [1_000, 10_000]:
        x, y = ar1(n, 1), ar1(n, 2)
        pair = np.column_stack([y, x])
        report(
            "diagnostics",
            "granger_causality (4 lags)",
            n,
            "statsmodels",
            lambda: st.grangercausalitytests(pair, [4]),
        )
        a, b, c = walk(n, 3), walk(n, 9), walk(n, 10)
        system = np.column_stack([a, b, c])
        report("diagnostics", "engle_granger", n, "statsmodels", lambda: st.coint(a, b))
        report("diagnostics", "johansen (3 series)", n, "statsmodels", lambda: coint_johansen(system, 0, 1))


def bench_evaluation():
    n = 1_000_000
    actual, forecast, train = noise(n, 11) + 2.0, noise(n, 12) + 2.0, noise(n, 13) + 2.0
    y = np.arange(10_000.0)

    if optional("sklearn"):
        from sklearn import metrics as sk
        from sklearn.model_selection import TimeSeriesSplit

        report("evaluation", "mae", n, "scikit-learn", lambda: sk.mean_absolute_error(actual, forecast))
        report("evaluation", "rmse", n, "scikit-learn", lambda: sk.root_mean_squared_error(actual, forecast))
        report("evaluation", "mape", n, "scikit-learn", lambda: sk.mean_absolute_percentage_error(actual, forecast))
        report(
            "evaluation",
            "pinball_loss (q 0.9)",
            n,
            "scikit-learn",
            lambda: sk.mean_pinball_loss(actual, forecast, alpha=0.9),
        )
        splitter = TimeSeriesSplit(n_splits=900, test_size=10)
        report("evaluation", "expanding_window_split (900 folds)", len(y), "scikit-learn", lambda: list(splitter.split(y)))

    if optional("sktime"):
        from sktime.performance_metrics.forecasting import (
            mean_absolute_error,
            mean_absolute_scaled_error,
        )
        from sktime.split import ExpandingWindowSplitter

        report("evaluation", "mae", n, "sktime", lambda: mean_absolute_error(actual, forecast))
        report(
            "evaluation",
            "mase",
            n,
            "sktime",
            lambda: mean_absolute_scaled_error(actual, forecast, y_train=train, sp=1),
        )
        splitter = ExpandingWindowSplitter(fh=list(range(1, 11)), initial_window=1_000, step_length=10)
        report("evaluation", "expanding_window_split (900 folds)", len(y), "sktime", lambda: list(splitter.split(y)))


def bench_models():
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    sf = optional("statsforecast")
    pm = optional("pmdarima")

    for n in [240, 2_400, 24_000]:
        y = seasonal(n, 8, 12)
        op = "auto_holt_winters (additive, period 12)"
        report(
            "models",
            op,
            n,
            "statsmodels",
            lambda: ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12).fit(),
        )
        if sf:
            from statsforecast.models import HoltWinters

            report("models", op, n, "statsforecast", lambda: HoltWinters(season_length=12, error_type="A").fit(y))
    for n in [720, 2_880]:
        y = walk(n, 3)
        if sf:
            from statsforecast.models import AutoARIMA

            report("models", "auto_arima", n, "statsforecast", lambda: AutoARIMA().fit(y))
        if pm:
            report("models", "auto_arima", n, "pmdarima", lambda: pm.auto_arima(y))
    y = seasonal(288, 8, 12)
    if sf:
        from statsforecast.models import AutoARIMA

        report("models", "auto_arima (period 12)", len(y), "statsforecast", lambda: AutoARIMA(season_length=12).fit(y))
    if pm:
        report("models", "auto_arima (period 12)", len(y), "pmdarima", lambda: pm.auto_arima(y, m=12))


def fmt(ms):
    if ms >= 100:
        return f"{ms:,.0f}".replace(",", " ")
    if ms >= 10:
        return f"{ms:.1f}"
    if ms >= 1:
        return f"{ms:.2f}"
    return f"{ms:.3f}" if ms >= 0.01 else f"{ms:.4f}"


def merged(path):
    gannet = {}
    for line in open(path):
        group, op, n, ms = line.rstrip("\n").split("\t")
        gannet[(group, op, int(n))] = float(ms)
    group = None
    for g, op, n, library, ms in ROWS:
        if g != group:
            group = g
            print(f"\n**{g}**\n")
            print("| Operation | n | gannet | reference | library | gannet is |")
            print("| --- | ---: | ---: | ---: | --- | ---: |")
        ours = gannet.get((g, op, n))
        if ours is None:
            continue
        ratio = ms / ours
        verdict = f"{ratio:,.1f}× faster".replace(",", " ") if ratio >= 1 else f"**{1 / ratio:.1f}× slower**"
        size = f"{n:,}".replace(",", " ")
        print(f"| {op} | {size} | {fmt(ours)} | {fmt(ms)} | {library} | {verdict} |")


if __name__ == "__main__":
    bench_stats()
    bench_diagnostics()
    bench_evaluation()
    bench_models()
    if len(sys.argv) > 1:
        merged(sys.argv[1])
    else:
        for row in ROWS:
            print("\t".join(str(v) for v in row))
