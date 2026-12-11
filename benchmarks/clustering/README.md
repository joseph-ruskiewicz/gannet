# Clustering benchmarks

Scripts that compare gannet's time-series distances and clustering
models with tslearn, dtaidistance, aeon, the kshape package,
scikit-learn-extra and kmedoids. Results from the last run are in
`RESULTS.md`.

## Setup

```sh
uv venv --python 3.12 venv
uv pip install --python venv/bin/python numpy scipy scikit-learn tslearn \
    dtaidistance aeon scikit-learn-extra kmedoids kshape
```

dtaidistance builds from source on macOS arm64 and links
`/usr/local/lib/libomp.dylib`. With Homebrew's libomp elsewhere, run
every script with `DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib`, or
its C code (`distance_fast`, `distance_matrix_fast`) fails to import.

The scripts build `examples/bench_clustering.rs` with
`cargo build --release` and call it through `subprocess`, so they need
a Rust toolchain. The example reads a JSON job file and prints JSON with
labels, inertia and wall times; see its header for the job format.

## Running

From the repository root:

```sh
# Parity fixtures for the Rust tests (tests/golden/clustering_*.json).
venv/bin/python tests/golden/gen_clustering_reference.py
cargo test --release --test distances_reference --test clustering_reference \
    --test clustering_upstream_ported -- --nocapture

# End-to-end quality on UCR datasets (downloads CBF, ECG200, GunPoint,
# TwoPatterns through tslearn on first use; Trace ships with tslearn).
venv/bin/python benchmarks/clustering/quality.py --out benchmarks/clustering/quality.json

# Speed.
venv/bin/python benchmarks/clustering/speed.py --out benchmarks/clustering/speed.json
```

`quality.py --seeds N --datasets ... --skip "<impl name>"` limits a run,
and `--only "<impl name>" ...` runs just those implementations. An
implementation that raises is recorded as an error row and the run
goes on. `speed.py --only pair pairwise_dtw pairwise_sbd dba kmeans
kshape kmedoids` runs a subset. The random-walk inputs are drawn from
one generator in group order, so a subset run times different random
walks from a full run. Run the speed script on an otherwise idle
machine.

## Files

- `common.py`: builds and calls the gannet example, loads datasets,
  scores every implementation the same way.
- `quality.py`: ARI and inertia per dataset and implementation.
- `speed.py`: wall times.
- `quality.json`, `speed.json`: raw output of the last run.
- `RESULTS.md`: environment, parity table, quality table, timing table.
