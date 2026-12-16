"""Check two Gannet probes against independent references, then time both."""
import json
import subprocess
import sys
from statistics import median

import numpy as np
from scipy.stats import norm
from sklearn.metrics import r2_score
from statsmodels.tsa.stattools import acf


def series(seed):
    values = []
    for _ in range(1025):
        seed = (seed * 1103515245 + 12345) % 2147483648
        values.append(seed / 2147483648 - 0.5)
    return np.array(values)


def references():
    a, b = series(11), series(12)
    windows = np.lib.stride_tricks.sliding_window_view(a, 32)
    _, bounds = acf(a, nlags=24, alpha=0.05, fft=False)
    expected = {
        "r2": r2_score(a, b),
        "smape": 200 * np.mean(np.abs(a - b) / (np.abs(a) + np.abs(b))),
        "coverage": np.mean((b - 0.4 <= a) & (a <= b + 0.4)),
        "rolling": windows.var(axis=1, ddof=1),
        "standardize": (a - a.mean()) / a.std(ddof=1),
        "fft": np.fft.rfft(a).view(float),
        "acf": bounds.ravel(),
        "backtest": np.repeat(a[255:len(a) - 15:12], 12),
        "constant_r2": np.nan,  # Gannet defines constant-series R² as undefined.
        "large_smape": 200 / 19,
        "large_coverage": 1,
    }
    sd = np.sqrt(np.mean(np.diff(a) ** 2) * np.arange(1, 25))
    for name, alpha in [("interval_5e-2", 0.05), ("interval_1e-18", 1e-18)]:
        width = norm.isf(alpha / 2) * sd
        expected[name] = np.concatenate((a[-1] - width, a[-1] + width))
    return expected


def run(binary, *args):
    output = subprocess.check_output([binary, *args], text=True)
    return dict(line.split(" ", 1) for line in output.splitlines())


def validate(binary):
    actual = run(binary, "check")
    failed = []
    for name, expected in references().items():
        values = np.asarray(json.loads(actual[name]))
        tol = 1e-7 if name.startswith(("interval_", "acf")) else 1e-10
        if values.shape != np.shape(expected) or not np.allclose(
            values, expected, atol=tol, rtol=0, equal_nan=True
        ):
            failed.append(name)
            print(name, "FAIL")
        else:
            error = np.max(np.abs(values - expected)) if name != "constant_r2" else "NaN matched"
            print(name, error)
    return failed


def compare(base, current):
    print("Baseline maximum absolute errors")
    validate(base)
    print("Candidate maximum absolute errors")
    if validate(current):
        raise SystemExit("Candidate failed the reference checks")
    print("pair,build,operation,microseconds")
    samples = {}
    for pair in range(8):
        order = [("base", base), ("current", current)]
        for label, binary in (order if pair % 2 == 0 else reversed(order)):
            for op, value in run(binary).items():
                print(f"{pair},{label},{op},{value}")
                samples.setdefault(op, {"base": [], "current": []})[label].append(float(value))
    print("operation,base_us,current_us,change_percent")
    for op, times in samples.items():
        before, after = median(times["base"]), median(times["current"])
        print(f"{op},{before:.3f},{after:.3f},{100*(after/before-1):+.1f}")


if __name__ == "__main__":
    compare(*sys.argv[1:])
