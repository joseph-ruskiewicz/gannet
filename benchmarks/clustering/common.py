"""Shared helpers for the clustering quality and speed scripts: build and
call the gannet example binary, load datasets, and score clusterings
the same way for every implementation."""

import json
import os
import subprocess
import tempfile
import warnings

import numpy as np

warnings.filterwarnings("ignore")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BIN = None


def gannet_binary():
    """Build examples/bench_clustering in release mode once and return
    the path of the executable."""
    global _BIN
    if _BIN is None:
        out = subprocess.run(
            ["cargo", "build", "--release", "--example", "bench_clustering",
             "--message-format=json"],
            cwd=REPO, check=True, capture_output=True, text=True,
        ).stdout
        for line in out.splitlines():
            msg = json.loads(line)
            if msg.get("reason") == "compiler-artifact" and msg.get("executable"):
                _BIN = msg["executable"]
        if _BIN is None:
            raise RuntimeError("could not find the bench_clustering executable")
    return _BIN


def run_gannet(job, threads=None, matrix=None):
    """Run one job through the example binary and return its JSON output.

    `threads` sets RAYON_NUM_THREADS. `matrix`, when given, is written as
    raw little-endian f64 and passed as `matrix_f64le`."""
    job = dict(job)
    if "series" in job:
        job["series"] = [np.asarray(s, dtype=float).tolist() for s in job["series"]]
    if "init" in job:
        job["init"] = np.asarray(job["init"], dtype=float).tolist()
    env = dict(os.environ)
    if threads is not None:
        env["RAYON_NUM_THREADS"] = str(threads)
    with tempfile.TemporaryDirectory(prefix="gannet_bench_") as tmpdir:
        if matrix is not None:
            m = np.ascontiguousarray(matrix, dtype="<f8")
            mpath = os.path.join(tmpdir, "matrix.f64")
            m.tofile(mpath)
            job["matrix_f64le"] = mpath
            job["n"] = int(m.shape[0])
        path = os.path.join(tmpdir, "job.json")
        with open(path, "w") as f:
            json.dump(job, f)
        out = subprocess.run([gannet_binary(), path], check=True, capture_output=True,
                             text=True, env=env).stdout
    return json.loads(out)


def znorm_rows(X):
    X = np.asarray(X, dtype=float)
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def load_dataset(name):
    """Train and test splits of a UCR dataset, merged, z-normalised per
    series. Returns (X, y) with X of shape (n, length), or None when the
    dataset can't be loaded."""
    from tslearn.datasets import CachedDatasets, UCR_UEA_datasets

    try:
        if name == "Trace":
            Xtr, ytr, Xte, yte = CachedDatasets().load_dataset("Trace")
        else:
            Xtr, ytr, Xte, yte = UCR_UEA_datasets().load_dataset(name)
    except Exception as e:  # network or parse failure
        print(f"# {name}: could not load ({e!r})")
        return None
    if Xtr is None:
        print(f"# {name}: could not load")
        return None
    X = np.concatenate([Xtr[:, :, 0], Xte[:, :, 0]])
    y = np.concatenate([ytr, yte])
    _, y = np.unique(y, return_inverse=True)
    return znorm_rows(X), y


def sbd_to(x, c):
    """1 - max normalised cross-correlation, the definition gannet,
    tslearn and the kshape package share."""
    n = len(x)
    size = 1 << (2 * n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(c, size)), size)
    cc = np.concatenate([cc[-(n - 1):], cc[:n]]) if n > 1 else cc[:1]
    den = np.linalg.norm(x) * np.linalg.norm(c)
    if den == 0:
        return 1.0
    return 1.0 - cc.max() / den


def common_inertia(X, labels, centroids, kind, gamma=None):
    """The same inertia for every implementation, from its labels and
    centroids: summed squared DTW, summed soft-DTW, or summed SBD of each
    series to the centroid of its cluster."""
    from tslearn.metrics import dtw, soft_dtw

    total = 0.0
    for x, l in zip(X, labels):
        c = np.asarray(centroids[l], dtype=float).reshape(-1)
        if kind == "dtw":
            total += dtw(x, c) ** 2
        elif kind == "softdtw":
            total += soft_dtw(x, c, gamma=gamma)
        elif kind == "sbd":
            total += sbd_to(x, c)
        elif kind == "euclidean":
            total += float(((x - c) ** 2).sum())
        else:
            raise ValueError(kind)
    return float(total)


def medoid_inertia(D, labels, medoids):
    return float(sum(D[i, medoids[l]] for i, l in enumerate(labels)))


def versions(names):
    import importlib.metadata

    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out
