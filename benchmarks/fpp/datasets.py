"""Verify bundled values against R objects and time warm loader calls."""

import csv
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np
from gannet_ts import datasets as gd

# Binary export avoids differences between decimal parsers in R and Python.
EXPORT = """
args <- commandArgs(trailingOnly=TRUE)
x <- get(load(args[1]))
if (args[2]=="tourism") {
    t <- unclass(x)
    writeLines(paste(t$State,t$Region,t$Purpose,sep="\\t"),args[4])
    x <- t$Trips
} else x <- t(as.matrix(x))
writeBin(as.double(x),args[3],size=8,endian="little")
"""


def elapsed(f):
    f()
    times = []
    for _ in range(25):
        start = perf_counter_ns()
        f()
        times.append(perf_counter_ns() - start)
    return round(median(times) / 1e6, 6)


def compare(name, source, tmp):
    path = Path("src/datasets/data")
    raw = tmp / "original.bin"
    keys = tmp / "keys.tsv"
    subprocess.run(
        [
            "Rscript",
            "--vanilla",
            "-e",
            EXPORT,
            source / (name + ".rda"),
            name,
            raw,
            keys,
        ],
        check=True,
    )
    expected = np.fromfile(raw, dtype="<f8")
    load = getattr(gd, name)
    d = load()
    if name == "tourism":
        for key, row in zip(
            zip(d.state, d.region, d.purpose),
            keys.read_text().splitlines()[::80],
            strict=True,
        ):
            assert tuple(row.split("\t")) == key
        values = d.values

        def reference():
            return np.loadtxt(
                path / "tourism.tsv", delimiter="\t", usecols=range(3, 83)
            )
    else:
        values = (
            d.values
            if d.predictors is None
            else np.column_stack((d.values, d.predictors))
        )

        def reference():
            return np.loadtxt(path / (name + ".csv"), delimiter=",")

    np.testing.assert_array_equal(values.ravel(), expected)
    np.testing.assert_array_equal(reference(), values)
    return [name, expected.size, 0, elapsed(load), elapsed(reference)]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        results = [
            compare(n, Path(sys.argv[1]), Path(temp))
            for n in (
                "a10",
                "elecequip",
                "uschange",
                "elecdemand",
                "gasoline",
                "tourism",
            )
        ]
    with Path(__file__).with_name("loaders.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "dataset",
                "numeric_values",
                "differences_from_R",
                "gannet_ms",
                "numpy_loadtxt_ms",
            ]
        )
        writer.writerows(results)
