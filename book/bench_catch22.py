"""Time the two public Python APIs on the same contiguous float64 inputs."""

from importlib.metadata import version
from statistics import median
from timeit import Timer

import gannet_ts as gt
import numpy as np
import pycatch22


def main():
    print(
        "gannet-ts",
        gt.__version__,
        "pycatch22",
        version("pycatch22"),
        "numpy",
        np.__version__,
    )
    for n in (200, 1000, 10000):
        x = np.random.default_rng(22).standard_normal(n)
        result = gt.catch22(x)
        reference = pycatch22.catch22_all(x)
        assert list(result) == reference["names"]
        np.testing.assert_allclose(
            list(result.values()), reference["values"], rtol=1e-6, atol=1e-9
        )
        timers = [Timer(lambda: gt.catch22(x)), Timer(lambda: pycatch22.catch22_all(x))]
        for timer in timers:
            timer.timeit(3)
        times = [[], []]
        for i in range(15):
            for j in (i % 2, 1 - i % 2):
                times[j].append(timers[j].timeit(5) * 1e6 / 5)
        g, c = map(median, times)
        print(f"{n:,} samples | {g:.1f} µs | {c:.1f} µs | {c/g:.2f}×")


if __name__ == "__main__":
    main()
