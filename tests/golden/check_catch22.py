"""Stress-test local gannet-ts against pycatch22 1.0.2, including near ties."""

from collections import Counter
from importlib.metadata import version

import gannet_ts as gt
import numpy as np
import pycatch22


def series():
    sizes = (
        79,
        80,
        99,
        100,
        101,
        127,
        128,
        129,
        199,
        200,
        201,
        255,
        256,
        500,
        1000,
        2000,
        2048,
        3001,
    )
    for n in (*range(1, 55), *sizes):
        for seed in range(4):
            x = np.random.default_rng(seed).standard_normal(n)
            yield f"noise {seed}", x
            yield f"walk {seed}", x.cumsum()
            yield f"rounded {seed}", x.round()
        t = np.arange(n, dtype=float)
        yield "ramp", t
        yield "monthly sine", np.sin(t * 2 * np.pi / 12)
        yield "alternating", t % 2

    for n in (
        4,
        7,
        8,
        12,
        20,
        40,
        64,
        100,
        101,
        127,
        128,
        144,
        200,
        256,
        512,
        1000,
        1024,
    ):
        t = np.arange(n, dtype=float)
        for period in (2, 3, 4, 5, 8, 10, 12, 20):
            yield f"sine {period}", np.sin(t * 2 * np.pi / period)
            yield f"sawtooth {period}", t % period
            yield f"pulse train {period}", (t % period == 0).astype(float)
        yield "impulse", (t == n // 2).astype(float)


def main():
    assert version("pycatch22") == "1.0.2"
    failures = Counter()
    for count, (label, x) in enumerate(series(), 1):
        expected = pycatch22.catch22_all(x, catch24=True)
        actual = gt.catch24(x)
        assert list(actual) == expected["names"]
        matches = np.isclose(
            list(actual.values()),
            expected["values"],
            rtol=1e-6,
            atol=1e-9,
            equal_nan=True,
        )
        for index in np.flatnonzero(~matches):
            name = expected["names"][index]
            if not failures[name]:
                print(label, len(x), name, actual[name], expected["values"][index])
            failures[name] += 1
    print(f"{count} series, {24 * count} values, {failures.total()} mismatches")
    if failures:
        raise SystemExit(dict(failures))


if __name__ == "__main__":
    main()
