"""Time the same operation three ways: native Rust, the NumPy binding
(`gannet_ts`), and the Polars expression (`gannet_ts.polars`).

Shows what each binding layer costs on top of the Rust call. Uses the
series generators of `bench_stats_reference.py`, so the native numbers
come straight from `examples/bench_stats.rs`:

    cargo run --release --all-features --example bench_stats > gannet.tsv
    python3 tests/golden/bench_bindings.py gannet.tsv

Needs numpy, polars, and an installed `gannet_ts`
(`cd gannet-py && maturin develop --release`).
"""

import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bench_stats_reference import ar1, fmt, noise, seasonal, timed, walk  # noqa: E402

import gannet_ts as gt  # noqa: E402
import gannet_ts.polars as gp  # noqa: E402

ROWS = []  # (group, op, n, numpy ms, polars ms, polars-with-by ms)


def frame(**columns):
    n = len(next(iter(columns.values())))
    return pl.DataFrame({"t": np.arange(n, dtype=np.int64), **columns})


def report(group, op, n, numpy_fn, expr=None, by_expr=None, df=None):
    row = [group, op, n, timed(numpy_fn) * 1e3, None, None]
    if expr is not None:
        row[4] = timed(lambda: df.select(expr)) * 1e3
    if by_expr is not None:
        row[5] = timed(lambda: df.select(by_expr)) * 1e3
    ROWS.append(tuple(row))
    print("\t".join(str(v) for v in row), file=sys.stderr)


def bench():
    # Fixed cost of a call: a series too short for the work to matter.
    y = ar1(100, 1)
    f = y + noise(100, 2)
    df = frame(y=y, f=f)
    report("call overhead", "mae", 100, lambda: gt.mae(y, f), gp.mae("y", "f"), df=df)
    report(
        "call overhead",
        "standardize",
        100,
        lambda: gt.standardize(y),
        gp.standardize("y"),
        df=df,
    )
    report(
        "call overhead",
        "ewma (alpha 0.3)",
        100,
        lambda: gt.ewma(y, 0.3),
        gp.ewma("y", 0.3),
        gp.ewma("y", 0.3, by="t"),
        df=df,
    )

    n = 1_000_000
    y = ar1(n, 1)
    f = y + noise(n, 2)
    lower, upper = f - 0.4, f + 0.4
    gappy = y.copy()
    gappy[3::10] = np.nan
    df = frame(y=y, f=f, lower=lower, upper=upper, gappy=gappy)
    report("evaluation", "mae", n, lambda: gt.mae(y, f), gp.mae("y", "f"), df=df)
    report("evaluation", "r2_score", n, lambda: gt.r2_score(y, f), gp.r2_score("y", "f"), df=df)
    report(
        "evaluation",
        "winkler_score (alpha 0.1)",
        n,
        lambda: gt.winkler_score(y, lower, upper, level=90),
        gp.winkler_score("y", "lower", "upper", level=90),
        df=df,
    )
    report("transforms", "standardize", n, lambda: gt.standardize(y), gp.standardize("y"), df=df)
    report("transforms", "robust_scale", n, lambda: gt.robust_scale(y), gp.robust_scale("y"), df=df)
    report(
        "transforms",
        "ewma (alpha 0.3)",
        n,
        lambda: gt.ewma(y, 0.3),
        gp.ewma("y", 0.3),
        gp.ewma("y", 0.3, by="t"),
        df=df,
    )
    report(
        "transforms",
        "sma (window 51)",
        n,
        lambda: gt.sma(y, 51),
        gp.sma("y", 51),
        gp.sma("y", 51, by="t"),
        df=df,
    )
    report(
        "transforms",
        "difference",
        n,
        lambda: gt.difference(y),
        gp.difference("y"),
        gp.difference("y", by="t"),
        df=df,
    )
    report(
        "transforms",
        "forward_fill",
        n,
        lambda: gt.forward_fill(gappy),
        gp.forward_fill("gappy"),
        gp.forward_fill("gappy", by="t"),
        df=df,
    )
    report(
        "stats",
        "acf (40 lags)",
        n,
        lambda: gt.acf(y, 40),
        gp.acf("y", 40),
        gp.acf("y", 40, by="t"),
        df=df,
    )

    n = 100_000
    y = ar1(n, 1)
    positive = np.exp(0.5 * y)
    df = frame(y=y, positive=positive)
    report(
        "transforms",
        "box_cox (lambda by MLE)",
        n,
        lambda: gt.box_cox(positive),
        gp.box_cox("positive"),
        gp.box_cox("positive", by="t"),
        df=df,
    )
    report(
        "transforms",
        "quantile_transform (normal)",
        n,
        lambda: gt.quantile_transform(y, output="normal"),
        gp.quantile_transform("y", output="normal"),
        df=df,
    )
    report(
        "diagnostics",
        "ljung_box (20 lags)",
        n,
        lambda: gt.ljung_box(y, 20),
        gp.ljung_box("y", lags=20),
        gp.ljung_box("y", lags=20, by="t"),
        df=df,
    )
    report("diagnostics", "jarque_bera", n, lambda: gt.jarque_bera(y), gp.jarque_bera("y"), df=df)
    w = walk(n, 3)
    df = frame(w=w)
    report("diagnostics", "adf", n, lambda: gt.adf(w), gp.adf("w"), gp.adf("w", by="t"), df=df)
    report("diagnostics", "kpss", n, lambda: gt.kpss(w), gp.kpss("w"), gp.kpss("w", by="t"), df=df)

    for n in [2_400, 24_000]:
        y = seasonal(n, 8, 12)
        df = frame(y=y)
        report(
            "models",
            "theta (period 12)",
            n,
            lambda: gt.theta_forecast(y, 12, period=12),
            gp.theta_forecast("y", steps=12, period=12),
            df=df,
        )
    y = walk(720, 3)
    df = frame(y=y)
    report(
        "models",
        "auto_arima",
        720,
        lambda: gt.auto_arima_forecast(y, 12),
        gp.auto_arima_forecast("y", steps=12),
        df=df,
    )


def cell(ms, native):
    if ms is None:
        return "", ""
    if native is None:
        return fmt(ms), ""
    return fmt(ms), f"{(ms - native) * 1e3:+,.0f} µs".replace(",", " ")


def merged(path):
    native = {}
    for line in open(path):
        group, op, n, ms = line.rstrip("\n").split("\t")
        native[(op, int(n))] = float(ms)
    print("| Operation | n | Rust | NumPy | added | Polars | added | Polars, `by=` | added |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group, op, n, np_ms, pl_ms, by_ms in ROWS:
        rust = native.get((op, n))
        size = f"{n:,}".replace(",", " ")
        cells = [c for ms in (np_ms, pl_ms, by_ms) for c in cell(ms, rust)]
        print(f"| {op} | {size} | {fmt(rust) if rust is not None else ''} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    bench()
    if len(sys.argv) > 1:
        merged(sys.argv[1])
    else:
        for row in ROWS:
            print("\t".join(str(v) for v in row))
