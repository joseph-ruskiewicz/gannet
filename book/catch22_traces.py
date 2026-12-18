"""Rebuild the teaching plots and check each reduction against the v1.0 C library."""

import json
from importlib.metadata import version
from pathlib import Path

import gannet_ts as gt
import numpy as np
import pycatch22
from scipy.interpolate import LSQUnivariateSpline
from scipy.signal import resample_poly

ROOT = Path(__file__).parent


def edges(x, count):
    bounds = np.linspace(x.min(), x.max(), count + 1)
    eps = (bounds[1] - bounds[0]) * 1e-6
    bounds[:-1] -= eps
    bounds[-1] += eps
    return bounds


def acf(x):
    x = x - x.mean()
    return np.correlate(x, x, "full")[len(x) - 1 :] / (x @ x)


def crossing(a, threshold):
    i = np.flatnonzero(a < threshold)[0]
    return i - 1 + (a[i - 1] - threshold) / (a[i - 1] - a[i])


def minimum(a):
    return np.flatnonzero((a[1:-1] < a[:-2]) & (a[1:-1] < a[2:]))[0] + 1


def pairs(x):
    codes = np.searchsorted(np.quantile(x, [1 / 3, 2 / 3], method="hazen"), x)
    return np.bincount(codes[:-1] * 3 + codes[1:], minlength=9) / (len(x) - 1)


def scaling(z, step):
    profile = np.cumsum(z[::step])
    sizes = np.unique(np.geomspace(5, len(profile) // 2, 50).round().astype(int))
    fluctuations = []
    for size in sizes:
        windows = profile[: len(profile) // size * size].reshape(-1, size)
        t = np.arange(size) - (size - 1) / 2
        errors = (
            windows
            - windows.mean(axis=1, keepdims=True)
            - np.outer(windows @ t / (t @ t), t)
        )
        deviations = errors if step == 2 else np.ptp(errors, axis=1)
        fluctuations.append(np.sqrt(np.mean(deviations**2)))
    x, y = np.log(sizes), np.log(fluctuations)

    def sse(section):
        fit = np.polyfit(x[section], y[section], 1)
        return np.sum((np.polyval(fit, x[section]) - y[section]) ** 2)

    n = len(x)
    limit = max(8, int(n / 4 + 0.5))
    splits = np.arange(limit, n - limit + 1)
    loss = np.array([(sse(slice(i)) + sse(slice(i - 1, None))) / n for i in splits])
    best = np.flatnonzero(loss <= loss.min() * (1 + 1e-9))[0]
    return splits, loss, best, n, sizes[splits[best] - 1]


def traces(raw):
    y = np.array(raw, dtype=float)
    reference = pycatch22.catch22_all(y, short_names=True, mask_nans=False)
    values = dict(zip(reference["short_names"], reference["values"], strict=True))
    result = gt.catch22(y)
    assert list(result) == reference["names"]
    np.testing.assert_allclose(
        list(result.values()), reference["values"], rtol=1e-7, atol=1e-10
    )
    names = dict(zip(reference["short_names"], reference["names"], strict=True))
    plots = {}

    def plot(
        key, value, label, data, note, *, ticks=None, bar=False, mark=None, guide=None
    ):
        np.testing.assert_allclose(
            value, values[key], rtol=1e-7, atol=1e-10, err_msg=key
        )
        name = names[key]
        row = dict(
            name=name,
            reference=values[key],
            gannet=result[name],
            label=label,
            data=np.round(data, 9).tolist(),
            note=note,
            bar=bar,
        )
        if ticks is not None:
            row["ticks"] = list(map(str, ticks))
        if guide is not None:
            row["guide"] = float(guide)
        if mark is not None:
            row["mark"] = float(mark)
        plots[key] = row

    n = len(y)
    z = (y - y.mean()) / y.std(ddof=1)
    for count in (5, 10):
        bins = edges(z, count)
        centers = (bins[:-1] + bins[1:]) / 2
        counts = np.histogram(z, bins)[0]
        modes = np.flatnonzero(counts == counts.max())
        plot(
            f"mode_{count}",
            centers[modes].mean(),
            "Count by bin center (z)",
            counts,
            f"The busiest bin contains {counts.max()} observations."
            if len(modes) == 1
            else f"{len(modes)} bins tie with {counts.max()} observations each.",
            ticks=[f"{v:.2f}" for v in centers],
            bar=True,
            mark=modes[0] if len(modes) == 1 else None,
        )

    for sign, key in [(1, "pos"), (-1, "neg")]:
        x = z * sign
        total = (x >= 0).sum()
        med = []
        for i in range(int(x.max() * 100) + 1):
            hits = np.flatnonzero(x >= i / 100) + 1
            if (len(hits) - 1) * 100 <= 2 * total:
                break
            med.append(np.median(hits) * 2 / n - 1)
        plot(
            "outlier_timing_" + key,
            np.median(med),
            "Median time by threshold magnitude (z)",
            med,
            f"Across {len(med)} thresholds the typical event falls {(np.median(med)+1)/2:.1%} of the way through the series.",
            ticks=[f"{i/100:.2f}" for i in range(len(med))],
            guide=np.median(med),
        )

    a = acf(z)
    tau = crossing(a, 1 / np.e)
    plot(
        "acf_timescale",
        tau,
        "Autocorrelation by lag",
        a[: int(tau) + 10],
        f"The curve crosses 0.368 between lags {int(tau)} and {int(tau)+1}.",
        mark=tau,
        guide=1 / np.e,
    )
    i = minimum(a)
    plot(
        "acf_first_min",
        i,
        "Autocorrelation by lag",
        a[: max(24, 3 * i)],
        f"The first trough has correlation {a[i]:.3f} at lag {i}.",
        mark=i,
    )
    fft_size = 1 << (n - 1).bit_length()
    power = 2 * abs(np.fft.rfft(z, fft_size)[1:]) ** 2 / (n * fft_size)
    power = np.maximum(power, power.max() * 1e-12)
    w = np.arange(1, len(power) + 1) * 2 * np.pi / fft_size
    freq = [f"{v:.3f}" for v in w]
    k = len(power) // 5
    plot(
        "low_freq_power",
        power[:k].sum(),
        "Power per bin by frequency (rad/sample)",
        power,
        f"Sum the first {k} bins, through {w[k-1]:.3f} rad/sample.",
        ticks=freq,
        mark=k - 1,
    )
    share = np.cumsum(power) / power.sum()
    i = np.searchsorted(share, 0.5)
    plot(
        "median_freq",
        w[i],
        "Cumulative power share by frequency (rad/sample)",
        share,
        f"Bin {i+1} brings the cumulative share to {share[i]:.1%}.",
        ticks=freq,
        mark=i,
        guide=0.5,
    )
    residual = z[3:] - np.convolve(z, np.ones(3) / 3, "valid")[:-1]
    plot(
        "forecast_error",
        residual.std(ddof=1),
        "Actual minus forecast (z) by sample",
        residual,
        f"The {len(residual)} errors have mean {residual.mean():.3f} before centering.",
        ticks=range(4, n + 1),
        guide=0,
    )
    d = np.diff(z)
    b = acf(d)
    before, after = crossing(a, 0), crossing(b, 0)
    plot(
        "whiten_timescale",
        after / before,
        "Autocorrelation of differences by lag",
        b[: max(15, int(after) + 6)],
        f"Divide the new crossing ({after:.3f} samples) by the original ({before:.3f}).",
        mark=after,
        guide=0,
    )
    large = abs(d) > 0.04
    plot(
        "high_fluctuation",
        large.mean(),
        "Absolute change (z) by step",
        abs(d),
        f"{large.sum()} of {n-1} steps clear 0.04.",
        ticks=range(1, n),
        guide=0.04,
    )
    for key, mask in [("stretch_high", z > 0), ("stretch_decreasing", d <= 0)]:
        lengths = np.arange(1, len(mask) + 1)
        runs = lengths - np.maximum.accumulate(lengths * (~mask))
        i = runs.argmax()
        unit = "sample" if key == "stretch_high" else "step"
        plot(
            key,
            runs[i],
            "Current run length by " + unit,
            runs,
            f"The first longest run spans {unit}s {i+2-runs[i]}–{i+1}.",
            ticks=lengths,
            mark=i,
        )
    labels = [a + "→" + b for a in "LMH" for b in "LMH"]
    p = pairs(z)
    occupied = p[p > 0]
    correction = max(0, len(occupied) - 5) / (2 * (n - 1))
    plot(
        "entropy_pairs",
        -occupied @ np.log(occupied) + correction,
        "Fraction of adjacent pairs",
        p,
        f"{len(occupied)} pairs occur. The correction adds {correction:.4f} nats.",
        ticks=labels,
        bar=True,
    )
    bins = edges(z, 5)
    p = np.histogram2d(z[:-2], z[2:], bins=[bins, bins])[0] / (n - 2)
    expected = np.outer(p.sum(axis=1), p.sum(axis=0))
    cells = p > 0
    terms = np.zeros_like(p)
    terms[cells] = p[cells] * np.log(p[cells] / expected[cells])
    correction = (
        cells.sum() - cells.any(axis=0).sum() - cells.any(axis=1).sum() + 1
    ) / (2 * (n - 2))
    plot(
        "ami2",
        terms.sum() - correction,
        "Information by bin pair (nats)",
        terms.ravel(),
        f"The contributions sum to {terms.sum():.4f} nats. Subtract {correction:.4f} for bias.",
        ticks=[f"{i+1}→{j+1}" for i, j in np.ndindex(5, 5)],
        bar=True,
    )
    plot(
        "trev",
        np.mean(d**3),
        "Cubed change by step",
        d**3,
        f"Sum the signed cubes ({sum(d**3):.3f}) and divide by {len(d)}.",
        ticks=range(1, n),
        guide=0,
    )
    ami = np.array(
        [-0.5 * np.log(1 - np.corrcoef(z[i:], z[:-i])[0, 1] ** 2) for i in range(1, 41)]
    )
    i = minimum(ami)
    plot(
        "ami_timescale",
        i + 1,
        "Gaussian information (nats) by lag",
        ami,
        f"The first trough occurs at lag {i+1} with {ami[i]:.4f} nats.",
        ticks=range(1, 41),
        mark=i,
    )
    delay = np.flatnonzero(a < 0)[0]
    q = min(delay, n // 50)
    p = pairs(resample_poly(z, 1, q))
    variances = p.reshape(3, 3).var(axis=0, ddof=1)
    plot(
        "transition_variance",
        variances.sum(),
        "Fraction of transitions after resampling",
        p,
        f"Sampling stride {q}. Column variances are "
        + ", ".join(f"{v:.5f}" for v in variances)
        + ".",
        ticks=labels,
        bar=True,
    )
    t = np.arange(n)
    detrended = z - LSQUnivariateSpline(t, z, [n // 2 - 1])(t)
    cov = np.array(
        [
            np.mean(detrended[i:] * detrended[:-i])
            for i in range(1, int(np.ceil(n / 3)) + 1)
        ]
    )
    trough = None
    period = 0
    for i in range(1, len(cov) - 1):
        if cov[i - 1] > cov[i] < cov[i + 1]:
            trough = cov[i]
        if (
            cov[i - 1] < cov[i] > cov[i + 1]
            and trough is not None
            and cov[i] >= 0
            and cov[i] - trough >= 0.01
        ):
            period = i + 1
            break
    plot(
        "periodicity",
        period,
        "Detrended mean lag product by lag",
        cov,
        f"The first qualifying peak is {period} samples from the origin."
        if period
        else "No peak qualifies.",
        ticks=range(1, len(cov) + 1),
        mark=period - 1 if period else None,
    )
    delay = min(delay, n // 10)
    distances = np.hypot(d[delay:], d[:-delay])
    width = (
        2
        * np.ptp(np.quantile(distances, [0.25, 0.75], method="hazen"))
        / len(distances) ** (1 / 3)
    )
    count = int(np.ceil(max(np.log2(len(distances)) + 1, np.ptp(distances) / width)))
    bins = edges(distances, count)
    centers = (bins[1:] + bins[:-1]) / 2
    density = np.histogram(distances, bins, density=True)[0]
    avg = distances.mean()
    gap = abs(density - np.exp(-centers / avg) / avg)
    plot(
        "embedding_dist",
        gap.mean(),
        "Absolute density gap by distance",
        gap,
        f"Delay {delay} samples. The exponential fit uses mean distance {avg:.3f}. Average all {count} gaps.",
        ticks=[f"{v:.2f}" for v in centers],
        bar=True,
    )
    for key, step in [("rs_range", 1), ("dfa", 2)]:
        splits, loss, i, total, size = scaling(z, step)
        plot(
            key,
            splits[i] / total,
            "Two-line fit error by split index",
            loss,
            f"Window {size} gives the best split at scale {splits[i]} of {total}.",
            ticks=splits,
            mark=i,
        )
    assert plots.keys() == values.keys()
    return plots


if __name__ == "__main__":
    assert version("pycatch22") == "1.0.2"
    source = json.loads((ROOT / "variants.json").read_text())
    output = {}
    for key in ["air_passengers", *source["pages"]["catch22"]]:
        print(key)
        output[key] = traces(source["series"][key])
    (ROOT / "catch22.json").write_text(
        json.dumps(output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
