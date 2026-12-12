# Clustering parity, quality and speed results

Date: 2026-12-11. Worktree `clustering` at commit 4a7f4e9 plus the
uncommitted clustering sources (`src/stats/distances.rs`,
`src/models/clustering/`). Every number below was measured on that tree:
slanted DTW band on unequal lengths, two-row DTW fill, polynomial
soft-DTW softmin, PAM BUILD with eager FasterPAM-style swaps, greedy
k-means++ seeding, and k-means stopping on the inertia tolerance under
DTW and soft-DTW.

## Environment

- CPU: Apple M2 Pro, 12 cores (8 performance, 4 efficiency), 16 GB RAM.
- OS: macOS 27.2.1 (build 26B131).
- Rust: rustc 1.100.1, cargo 1.100.1, `--release`.
- Python 3.12.14 (uv venv). numpy 2.3.5, scipy 1.17.1, scikit-learn 1.9.1,
  tslearn 0.10.0, dtaidistance 2.5.1 (C core, OpenMP through Homebrew
  libomp), aeon 1.6.0, numba 0.63.1, kshape 1.0.6, kmedoids 0.5.5,
  scikit-learn-extra 0.3.1.
- The timing runs had the machine to themselves. The 1-minute load
  average, recorded with every row in `speed.json`, stayed between 2.4
  and 4.7.

## How to rerun

See `README.md` in this folder for the Python environment. From the
repository root:

```sh
# Parity (fixtures are in tests/golden/, so no Python is needed).
cargo test --release --test distances_reference --test clustering_reference \
    -- --nocapture --test-threads 1
cargo test --release --test clustering_upstream_ported

# Quality on UCR datasets, and speed.
DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib \
    venv/bin/python benchmarks/clustering/quality.py --out benchmarks/clustering/quality.json
DYLD_LIBRARY_PATH=$(brew --prefix libomp)/lib \
    venv/bin/python benchmarks/clustering/speed.py --out benchmarks/clustering/speed.json
```

## Parity

From the `PARITY |` lines of
`cargo test --release --test distances_reference --test clustering_reference -- --nocapture --test-threads 1`.
All 18 tests pass. Fixtures come from
`tests/golden/gen_clustering_reference.py`.

| Comparison | Cases | Max abs diff | Max rel diff | Tolerance | Result |
| --- | --- | --- | --- | --- | --- |
| `dtw` vs `tslearn.metrics.dtw` | 90 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `dtw` vs dtaidistance `distance_fast(use_pruning=False)` | 90 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `dtw` vs dtaidistance `distance` (Python) | 90 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `dtw` vs sqrt(aeon `dtw_distance`) | 90 | 1.8e-15 | 2.6e-16 | 1e-10 | pass |
| `dtw_with_window(r)` vs tslearn `sakoe_chiba_radius=r`, equal lengths | 318 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `dtw_with_window(r)` vs dtaidistance `window=r+1`, equal lengths | 318 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `dtw_with_window(r)` vs sqrt(aeon `window=r/n`), equal lengths | 282 | 1.4e-14 | 4.0e-16 | 1e-10 | pass |
| `dtw_with_window(r)` vs tslearn `sakoe_chiba_radius=r`, unequal lengths | 282 | 1.4e-14 | 2.3e-16 | 1e-10 | pass |
| `dtw_with_window(r)` vs dtaidistance `window=r+1`, unequal lengths | 282 | 1.4e-14 | 2.3e-16 | 1e-10 | pass |
| tslearn radius r vs dtaidistance window r+1, all lengths (check on the references) | 600 | 0 | 0 | 1e-10 | pass |
| `dtw_path` cost vs `tslearn.metrics.dtw_path` | 90 | 7.1e-15 | 3.1e-16 | 1e-10 | pass; 138 of 138 paths identical |
| `dtw_path(r=2)` cost vs tslearn radius 2, equal lengths | 48 | 7.1e-15 | 3.1e-16 | 1e-10 | pass |
| `soft_dtw` vs `tslearn.metrics.soft_dtw` (gamma 0.01, 0.1, 1, 10) | 360 | 7.3e-12 | 6.1e-15 | 1e-10 | pass |
| `soft_dtw_divergence` vs `tslearn.metrics.soft_dtw_normalized` | 360 | 7.3e-12 | 1.5e-13 | 1e-9 | pass |
| abs(`soft_dtw`) vs aeon `soft_dtw_distance` | 360 | 6.2e-11 | 2.5e-14 | 1e-10 | pass |
| `sbd` vs 1 - max(tslearn `cdist_normalized_cc`), length > 1 | 42 | 4.4e-16 | 1.2e-14 | 1e-10 | pass |
| `sbd` vs 1 - max(kshape `_ncc_c_3dim`), length > 1 | 42 | 3.3e-16 | 1.2e-14 | 1e-10 | pass |
| `sbd` vs aeon `sbd_distance(standardize=False)` | 90 | 5.6e-16 | 1.0 (see below) | 1e-10 | pass |
| `lb_keogh` vs `tslearn.metrics.lb_keogh` | 192 | 2.8e-14 | 1.7e-15 | 1e-10 | pass |
| `dba_with_init` vs tslearn `dtw_barycenter_averaging`, same init and passes | 24 | 3.3e-16 | | 1e-10 | pass; DTW cost equal |
| `dba_with_init` vs aeon `petitjean_barycenter_average` | 15 | 3.3e-16 | | 1e-10 | pass |
| `shape_extraction(ref)` vs tslearn `KShape._shape_extraction`, up to sign | 8 | 2.3e-12 | | 1e-6 | pass; sign agrees 8 of 8 |
| `shape_extraction(None)` x sqrt((n-1)/n) vs kshape `_extract_shape` | 8 | 1.3e-10 | | 1e-6 | pass; sign agrees 8 of 8 |
| kshape's pipeline rebuilt from `sbd_with_shift` + `shape_extraction` vs kshape `_extract_shape(ref)` | 8 | 8.8e-13 | | 1e-6 | pass |
| `shape_extraction(ref)` vs kshape `_extract_shape(ref)` directly | 8 | 0.16 | | | differ: kshape re-z-normalises after the shift |
| `silhouette_score` / `silhouette_samples` vs sklearn (precomputed) | 12 | 3.3e-16 | | 1e-12 | pass |
| `adjusted_rand_index` vs sklearn `adjusted_rand_score` | 28 | 1.1e-16 | | 1e-12 | pass |

Convention notes:

- dtaidistance `window=w` keeps |i-j| < w, so it equals radius w-1.
- On unequal lengths all three use the same slanted band: for `x`
  longer than `y` by `d`, point `i` may match `i-d-r ..= i+r`.
- aeon's `soft_dtw_distance` returns the absolute value.
- The relative difference of 1.0 for SBD against aeon is on a pair whose
  SBD is zero up to round-off. The absolute difference there is at most
  5.6e-16.
- Six SBD cases with two length-1 series are checked on their own, see
  "Bugs found in the references".

`cargo test --release --test clustering_upstream_ported`: 68 tests ported
from the test suites of tslearn, dtaidistance and aeon (commits and
licences in the file header), 68 pass. kshape-python ships no tests.

### Soft-DTW barycenter

Mean soft-DTW to the inputs, from the same init, gannet's L-BFGS against
tslearn's scipy L-BFGS-B. Lower is better. gannet is lower in 23 of 24
cases. It is behind in one: seed 3003, gamma 0.1, max_iter 10, where
it stops at -5.268167 against tslearn's -5.279520. That gap is 3.8% of
tslearn's improvement over the start. At max_iter 50 the same case
gives gannet -5.337502 and tslearn -5.307308.

| Seed | n | gamma | max_iter | At init | gannet | tslearn | gannet - tslearn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 3000 | 3 | 0.1 | 10 | -0.707268 | -0.801456 | -0.801216 | -2.401e-4 |
| 3000 | 3 | 0.1 | 50 | -0.707268 | -0.801456 | -0.801216 | -2.401e-4 |
| 3000 | 3 | 1 | 10 | -12.524870 | -13.170235 | -13.170234 | -2.873e-7 |
| 3000 | 3 | 1 | 50 | -12.524870 | -13.170235 | -13.170234 | -2.873e-7 |
| 3001 | 5 | 0.1 | 10 | -1.960242 | -2.283708 | -2.279773 | -3.935e-3 |
| 3001 | 5 | 0.1 | 50 | -1.960242 | -2.283708 | -2.279773 | -3.935e-3 |
| 3001 | 5 | 1 | 10 | -29.063469 | -29.784220 | -29.784153 | -6.634e-5 |
| 3001 | 5 | 1 | 50 | -29.063469 | -29.784220 | -29.784153 | -6.634e-5 |
| 3002 | 8 | 0.1 | 10 | -3.671209 | -3.854343 | -3.847125 | -7.219e-3 |
| 3002 | 8 | 0.1 | 50 | -3.671209 | -3.887269 | -3.847125 | -4.014e-2 |
| 3002 | 8 | 1 | 10 | -45.400113 | -46.409196 | -46.407461 | -1.734e-3 |
| 3002 | 8 | 1 | 50 | -45.400113 | -46.409196 | -46.407461 | -1.734e-3 |
| 3003 | 10 | 0.1 | 10 | -4.978890 | -5.268167 | -5.279520 | +1.135e-2 |
| 3003 | 10 | 0.1 | 50 | -4.978890 | -5.337502 | -5.307308 | -3.019e-2 |
| 3003 | 10 | 1 | 10 | -60.664661 | -62.456954 | -62.445989 | -1.096e-2 |
| 3003 | 10 | 1 | 50 | -60.664661 | -62.456954 | -62.445989 | -1.096e-2 |
| 3004 | 6 | 0.1 | 10 | -2.547487 | -2.872663 | -2.851499 | -2.116e-2 |
| 3004 | 6 | 0.1 | 50 | -2.547487 | -2.883258 | -2.851499 | -3.176e-2 |
| 3004 | 6 | 1 | 10 | -35.454290 | -36.810602 | -36.809843 | -7.599e-4 |
| 3004 | 6 | 1 | 50 | -35.454290 | -36.810602 | -36.809843 | -7.599e-4 |
| 3005 | 12 | 0.1 | 10 | -3.553773 | -3.960378 | -3.955101 | -5.277e-3 |
| 3005 | 12 | 0.1 | 50 | -3.553773 | -4.005288 | -3.984232 | -2.106e-2 |
| 3005 | 12 | 1 | 10 | -46.708829 | -48.922312 | -48.920760 | -1.553e-3 |
| 3005 | 12 | 1 | 50 | -46.708829 | -48.922312 | -48.920760 | -1.553e-3 |

### k-medoids

Total distance to the medoids on 16 precomputed matrices (n 20 to 60).
Lower is better. "First start" is gannet's default: one BUILD and eager
SWAP.

| Seed | Data | n | k | gannet first start | kmedoids.pam | sklearn-extra pam | gannet best of 10 | FasterPAM best of 10 | FasterPAM mean of 10 | sklearn-extra alternate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7000 | blobs, Euclidean | 20 | 2 | 20.915685355 | 20.915685355 | 20.915685355 | 20.915685355 | 20.915685355 | 20.915685355 | 20.915685355 |
| 7001 | blobs, Euclidean | 30 | 3 | 43.089305927 | 43.089305927 | 43.089305927 | 43.089305927 | 43.089305927 | 43.089305927 | 43.089305927 |
| 7002 | blobs, Euclidean | 40 | 4 | 44.232752477 | 44.232752477 | 44.232752477 | 44.232752477 | 44.232752477 | 44.232752477 | 46.936218660 |
| 7003 | blobs, Euclidean | 50 | 2 | 52.995514420 | 52.995514420 | 52.995514420 | 52.995514420 | 52.995514420 | 52.995514420 | 53.451346136 |
| 7004 | blobs, Euclidean | 60 | 4 | 70.350605579 | 70.350605579 | 70.350605579 | 70.350605579 | 70.350605579 | 70.350605579 | 70.403302695 |
| 7005 | blobs, Euclidean | 45 | 5 | 44.281219800 | 44.281219800 | 44.281219800 | 44.281219800 | 44.281219800 | 44.281219800 | 44.829056622 |
| 7006 | blobs, Euclidean | 20 | 3 | 24.069460124 | 24.069460124 | 24.069460124 | 24.069460124 | 24.069460124 | 24.069460124 | 24.069460124 |
| 7007 | blobs, Euclidean | 30 | 4 | 41.465319036 | 41.465319036 | 41.465319036 | 41.465319036 | 41.465319036 | 41.465319036 | 41.465319036 |
| 7008 | random walks, DTW | 40 | 7 | 152.044146445 | 152.044146445 | 152.044146445 | 145.170080779 | 145.170080779 | 146.229750831 | 149.507409888 |
| 7009 | random walks, DTW | 50 | 4 | 235.015896134 | 235.015896134 | 235.015896134 | 227.175971640 | 227.175971640 | 227.959964089 | 227.175971640 |
| 7010 | random walks, DTW | 60 | 5 | 280.768524337 | 280.768524337 | 280.768524337 | 276.618685865 | 276.618685865 | 277.093085376 | 282.863403541 |
| 7011 | random walks, DTW | 45 | 7 | 164.762360540 | 166.219249183 | 166.219249183 | 164.727866010 | 164.727866010 | 166.435568763 | 169.536890103 |
| 7012 | random walks, DTW | 20 | 5 | 69.155083517 | 69.155083517 | 69.155083517 | 69.155083517 | 69.155083517 | 69.178917165 | 71.022321378 |
| 7013 | random walks, DTW | 30 | 7 | 98.167323787 | 98.167323787 | 98.167323787 | 98.167323787 | 98.167323787 | 98.341812984 | 103.036736541 |
| 7014 | random walks, DTW | 40 | 10 | 121.334806742 | 121.334806742 | 121.334806742 | 120.533067655 | 120.533067655 | 120.933937198 | 126.382434966 |
| 7015 | random walks, DTW | 50 | 5 | 231.835707995 | 231.835707995 | 231.835707995 | 231.835707995 | 231.835707995 | 231.835707995 | 239.504114177 |

gannet's first start equals `kmedoids.pam` and scikit-learn-extra's PAM
in 15 of 16 cases and is lower in one (7011). gannet's best of 10 starts
equals FasterPAM's best of 10 in all 16. The single BUILD start is
behind scikit-learn-extra's `alternate` method on two cases: 7008
(152.044 vs 149.508) and 7009 (235.016 vs 227.176). Both PAM references
land on the same worse values there.

## Quality (ARI and inertia on UCR datasets)

`quality.py`, 10 seeds, one start per seed, max_iter 50, 10 barycenter
passes per round, soft-DTW gamma 0.1. Train and test splits are merged
and every series is z-normalised. ARI is against the true classes.
Inertia is recomputed the same way for every library from its labels
and centres: summed squared DTW (DTW k-means), summed soft-DTW (soft-DTW
k-means), summed SBD (k-Shape), summed DTW (k-medoids). Lower inertia is
better. "Best of 5" is the seed with the lowest inertia among the first
five, which is what `n_init=5` would return. Raw rows are in
`quality.json`.

The rows came from two runs on the same tree. The first ran the five
datasets as five parallel processes and crashed on the aeon KShape row
(aeon 1.6.0 renamed `cluster_centers_` to `cluster_centres_`, and the
error path fell through to scoring). Its finished rows were taken from
its logs. The script now records a failing implementation as an error
row and carries on, and the four rows the crash cut off (aeon KShape,
kshape package, both k-medoids) were run afterwards with `--only`, one
dataset at a time. Per-seed values were not kept for the first run. The
s/run column comes from those runs and is not a speed measurement:
five processes shared the machine in the first run. See the timing
section for speed.

tslearn's soft-DTW k-means took 30 to 67 s per run, so it ran 3 seeds
(its best of 5 is best of 3), and it was not run on Trace, CBF and
TwoPatterns, where `n * length` exceeds the script's 30 000 cell limit.

| Dataset (n x length, k) | Implementation | Seeds | Mean ARI | ARI sd | Mean inertia | Best-of-5 ARI | Best-of-5 inertia | s/run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Trace (200x275, 4) | gannet kmeans DTW | 10 | 0.699 | 0.101 | 104.9049 | 0.664 | 97.1750 | 0.41 |
| | tslearn TimeSeriesKMeans DTW | 10 | 0.664 | 0.004 | 100.9381 | 0.664 | 95.4665 | 10.25 |
| | aeon TimeSeriesKMeans DTW+BA | 10 | 0.669 | 0.012 | 234.1730 | 0.664 | 232.9278 | 18.90 |
| | gannet kmeans soft-DTW | 10 | 0.696 | 0.101 | -8720.1402 | 0.663 | -8777.5583 | 7.58 |
| | tslearn TimeSeriesKMeans soft-DTW | not run | | | | | | too slow (55 000 cells) |
| | gannet kshape | 10 | 0.612 | 0.106 | 4.9082 | 0.662 | 4.5374 | 0.05 |
| | tslearn KShape | 10 | 0.508 | 0.144 | 9.6982 | 0.662 | 4.6189 | 2.34 |
| | aeon KShape | 10 | 0.423 | 0.102 | 8.3375 | 0.326 | 5.3733 | 0.44 |
| | kshape package | 10 | 0.381 | 0.028 | 9.6117 | 0.328 | 5.2706 | 6.06 |
| | gannet kmedoids DTW | 10 | 0.666 | 0.000 | 173.7934 | 0.666 | 173.7934 | 0.28 |
| | aeon TimeSeriesKMedoids DTW PAM | 10 | 0.666 | 0.000 | 173.7934 | 0.666 | 173.7934 | 6.04 |
| CBF (930x128, 3) | gannet kmeans DTW | 10 | 0.751 | 0.022 | 11507.3592 | 0.724 | 11163.8835 | 0.86 |
| | tslearn TimeSeriesKMeans DTW | 10 | 0.748 | 0.019 | 11451.0962 | 0.757 | 11368.0143 | 24.22 |
| | aeon TimeSeriesKMeans DTW+BA | 10 | 0.763 | 0.015 | 11760.9684 | 0.758 | 11714.6625 | 80.61 |
| | gannet kmeans soft-DTW | 10 | 0.734 | 0.020 | 5862.8036 | 0.725 | 5559.5160 | 8.99 |
| | tslearn TimeSeriesKMeans soft-DTW | not run | | | | | | too slow (119 040 cells) |
| | gannet kshape | 10 | 0.701 | 0.081 | 176.6541 | 0.727 | 172.4314 | 0.11 |
| | tslearn KShape | 10 | 0.667 | 0.119 | 182.1617 | 0.731 | 173.4943 | 2.71 |
| | aeon KShape | 10 | 0.696 | 0.085 | 185.7824 | 0.731 | 177.7255 | 1.07 |
| | kshape package | 10 | 0.723 | 0.004 | 179.5516 | 0.730 | 177.7691 | 6.58 |
| | gannet kmedoids DTW | 10 | 0.810 | 0.000 | 3515.9511 | 0.810 | 3515.9511 | 1.00 |
| | aeon TimeSeriesKMedoids DTW PAM | 10 | 0.810 | 0.000 | 3515.9511 | 0.810 | 3515.9511 | 29.96 |
| ECG200 (200x96, 2) | gannet kmeans DTW | 10 | 0.058 | 0.061 | 1056.4592 | 0.032 | 973.7487 | 0.36 |
| | tslearn TimeSeriesKMeans DTW | 10 | 0.074 | 0.036 | 1024.3263 | 0.051 | 974.9005 | 3.11 |
| | aeon TimeSeriesKMeans DTW+BA | 10 | 0.108 | 0.042 | 1027.6629 | 0.062 | 977.3514 | 10.32 |
| | gannet kmeans soft-DTW | 10 | 0.115 | 0.055 | -939.0604 | 0.051 | -1014.9688 | 1.66 |
| | tslearn TimeSeriesKMeans soft-DTW | 3 | 0.095 | 0.054 | -1008.7883 | 0.054 | -1027.4243 | 29.69 |
| | gannet kshape | 10 | 0.215 | 0.067 | 22.1550 | 0.201 | 20.0220 | 0.03 |
| | tslearn KShape | 10 | 0.238 | 0.046 | 22.1044 | 0.203 | 19.9347 | 0.82 |
| | aeon KShape | 10 | 0.238 | 0.043 | 21.3119 | 0.203 | 20.0669 | 0.14 |
| | kshape package | 10 | 0.220 | 0.014 | 20.5402 | 0.213 | 20.0924 | 5.46 |
| | gannet kmedoids DTW | 10 | 0.038 | 0.000 | 487.1986 | 0.038 | 487.1986 | 0.08 |
| | aeon TimeSeriesKMedoids DTW PAM | 10 | 0.040 | 0.000 | 487.9384 | 0.040 | 487.9384 | 0.74 |
| GunPoint (200x150, 2) | gannet kmeans DTW | 10 | -0.004 | 0.002 | 191.4831 | -0.005 | 174.8543 | 0.36 |
| | tslearn TimeSeriesKMeans DTW | 10 | -0.005 | 0.000 | 182.0368 | -0.005 | 173.1524 | 3.74 |
| | aeon TimeSeriesKMeans DTW+BA | 10 | -0.005 | 0.000 | 189.1895 | -0.005 | 189.1895 | 6.18 |
| | gannet kmeans soft-DTW | 10 | -0.005 | 0.000 | -3977.2266 | -0.005 | -3981.4599 | 3.27 |
| | tslearn TimeSeriesKMeans soft-DTW | 3 | -0.005 | 0.000 | -3968.9027 | -0.005 | -3974.2474 | 66.95 |
| | gannet kshape | 10 | -0.005 | 0.000 | 10.8497 | -0.005 | 10.2034 | 0.05 |
| | tslearn KShape | 10 | -0.004 | 0.002 | 10.5074 | -0.005 | 10.2030 | 1.11 |
| | aeon KShape | 10 | -0.005 | 0.000 | 10.3635 | -0.005 | 10.2126 | 0.12 |
| | kshape package | 10 | -0.005 | 0.000 | 10.2388 | -0.005 | 10.2039 | 2.38 |
| | gannet kmedoids DTW | 10 | -0.005 | 0.000 | 238.6687 | -0.005 | 238.6687 | 0.11 |
| | aeon TimeSeriesKMedoids DTW PAM | 10 | -0.005 | 0.000 | 240.5896 | -0.005 | 240.5896 | 1.73 |
| TwoPatterns (1000x128, 4) | gannet kmeans DTW | 10 | 0.886 | 0.019 | 7909.4194 | 0.921 | 7686.4510 | 0.68 |
| | tslearn TimeSeriesKMeans DTW | 10 | 0.900 | 0.030 | 8244.4921 | 0.902 | 7742.6657 | 16.72 |
| | aeon TimeSeriesKMeans DTW+BA | 10 | 0.886 | 0.024 | 8215.2133 | 0.879 | 8032.1111 | 109.25 |
| | gannet kmeans soft-DTW | 10 | 0.891 | 0.021 | -3644.9876 | 0.921 | -3549.2311 | 11.28 |
| | tslearn TimeSeriesKMeans soft-DTW | not run | | | | | | too slow (128 000 cells) |
| | gannet kshape | 10 | 0.196 | 0.021 | 280.7639 | 0.201 | 279.1691 | 0.12 |
| | tslearn KShape | 10 | 0.211 | 0.038 | 280.8062 | 0.236 | 280.1824 | 3.34 |
| | aeon KShape | 10 | 0.192 | 0.024 | 281.0372 | 0.191 | 279.6774 | 4.12 |
| | kshape package | 10 | 0.205 | 0.025 | 282.0809 | 0.204 | 281.0349 | 14.55 |
| | gannet kmedoids DTW | 10 | 0.937 | 0.000 | 2909.7621 | 0.937 | 2909.7621 | 1.18 |
| | aeon TimeSeriesKMedoids DTW PAM | 10 | 0.932 | 0.000 | 2916.3442 | 0.932 | 2916.3442 | 44.59 |

Ten seeds cannot separate gaps of a few percent in inertia: gannet's
single-start inertia on ECG200 ranges from 949 to 1274 across those
seeds. A 50-seed rerun of gannet and tslearn on the three smallest
datasets (`quality_50seeds.json`, same settings) gives these means:

| Dataset | Method | gannet mean inertia | tslearn mean inertia | gannet mean ARI | tslearn mean ARI |
| --- | --- | --- | --- | --- | --- |
| ECG200 | DTW k-means | 1029.42 | 1035.69 | 0.060 | 0.065 |
| GunPoint | DTW k-means | 188.74 | 188.17 | -0.005 | -0.005 |
| Trace | DTW k-means | 101.68 | 100.75 | 0.670 | 0.665 |
| ECG200 | k-Shape | 21.49 | 21.74 | 0.216 | 0.232 |
| GunPoint | k-Shape | 10.71 | 10.44 | -0.005 | -0.004 |
| Trace | k-Shape | 4.88 | 7.40 | 0.646 | 0.541 |

Over 50 seeds the two DTW k-means implementations are within 1% of
each other on all three datasets. The 10-seed differences listed below
for those datasets are mostly seed noise.

Where gannet is behind in the 10-seed table:

- DTW k-means, mean single-start inertia: tslearn is lower on Trace
  (100.94 vs 104.90), CBF (11451.10 vs 11507.36), ECG200 (1024.33 vs
  1056.46) and GunPoint (182.04 vs 191.48). aeon is also lower on
  ECG200 (1027.66) and GunPoint (189.19). gannet is lower on
  TwoPatterns (7909.42 vs tslearn 8244.49). gannet's spread across seeds
  is wider, and its best of 5 is lowest on CBF, ECG200 and TwoPatterns
  and behind tslearn on Trace (97.18 vs 95.47) and GunPoint (174.85 vs
  173.15).
- DTW k-means, mean ARI: aeon is higher on CBF (0.763 vs 0.751) and
  ECG200 (0.108 vs 0.058), tslearn on ECG200 (0.074) and TwoPatterns
  (0.900 vs 0.886).
- Soft-DTW k-means on ECG200: tslearn's 3-seed mean inertia is -1008.79
  against gannet's 10-seed -939.06, and its best of 3 is -1027.42
  against gannet's best of 5, -1014.97. On GunPoint gannet is lower
  (-3977.23 vs -3968.90).
- k-Shape, mean inertia: on ECG200 and GunPoint gannet's is the highest
  of the four (22.155 and 10.850; the kshape package has 20.540 and
  10.239). Best of 5 on those two is within 0.09 of the lowest, with
  tslearn lowest (19.935 and 10.2030 vs gannet's 20.022 and 10.2034).
  gannet's mean is lowest on Trace, CBF and TwoPatterns. tslearn has the
  higher mean ARI on ECG200 (0.238 vs 0.215) and TwoPatterns (0.211 vs
  0.196).
- k-medoids: gannet's inertia equals aeon's PAM on Trace and CBF and is
  lower on ECG200, GunPoint and TwoPatterns. aeon's ARI on ECG200 is
  0.040 against gannet's 0.038.

## Timing

Median wall time in ms, taken on 2026-12-11 at load 2.4 to 4.7. gannet
is timed inside `examples/bench_clustering.rs`, so process start-up and
input parsing are excluded. Python libraries are timed around the call
after one untimed warm-up call (numba JIT excluded), except tslearn
KShape and the kshape package, which run without a warm-up. Threads:
"1" is one thread (`RAYON_NUM_THREADS=1` for gannet), "12" all cores.
Each group was run on its own with `speed.py --only <group>`; the pair
group with `--repeats 21`, the rest with the default 5 (3 for k-means
and k-Shape, 1 for the kshape package and scikit-learn-extra). Raw rows,
with the load average of each, are in `speed.json`.

| Task | Implementation | Threads | Median ms |
| --- | --- | --- | --- |
| DTW pair n=100 | gannet | 1 / 12 | 0.018 / 0.020 |
| | aeon `dtw_distance` | 1 | 0.032 |
| | dtaidistance C, no pruning / pruning | 1 | 0.056 / 0.056 |
| | tslearn `dtw` | 1 | 0.224 |
| DTW pair n=100, r=10 | gannet | 1 | 0.002 |
| | aeon | 1 | 0.005 |
| | dtaidistance C | 1 | 0.010 |
| | tslearn | 1 | 0.190 |
| DTW pair n=1000 | gannet | 1 | 1.114 |
| | aeon | 1 | 3.925 |
| | dtaidistance C, no pruning / pruning | 1 | 5.504 / 4.856 |
| | tslearn | 1 | 7.284 |
| DTW pair n=1000, r=100 | gannet | 1 | 0.211 |
| | aeon | 1 | 0.680 |
| | dtaidistance C | 1 | 1.046 |
| | tslearn | 1 | 3.046 |
| DTW pair n=5000 | gannet | 1 | 28.014 |
| | aeon | 1 | 100.042 |
| | dtaidistance C, no pruning / pruning | 1 | 137.758 / 105.714 |
| | tslearn | 1 | 151.160 |
| DTW pair n=5000, r=500 | gannet | 1 | 5.321 |
| | aeon | 1 | 18.667 |
| | dtaidistance C | 1 | 26.207 |
| | tslearn | 1 | 38.488 |
| Pairwise DTW 200x256 | gannet | 1 / 12 | 1443.9 / 166.6 |
| | aeon `n_jobs=1` / `-1` | 1 / 12 | 4798.6 / 849.0 |
| | dtaidistance `distance_matrix_fast` serial / OpenMP | 1 / 12 | 7172.6 / 697.1 |
| | tslearn `cdist_dtw` `n_jobs=1` / `-1` | 1 / 12 | 7182.3 / 985.8 |
| Pairwise DTW 200x256, r=26 | gannet | 1 / 12 | 268.1 / 32.4 |
| | aeon | 1 | 586.5 |
| | dtaidistance serial / OpenMP | 1 / 12 | 978.7 / 103.9 |
| | tslearn | 1 | 2044.9 |
| Pairwise SBD 200x256 | gannet | 1 / 12 | 29.7 / 6.0 |
| | kshape `_ncc_c_3dim`, Python loop over pairs | 1 | 490.2 |
| | aeon `n_jobs=1` / `-1` | 1 / 12 | 670.4 / 1197.7 |
| | tslearn `1 - cdist_normalized_cc` | 1 | 907.9 |
| Pairwise SBD 1000x256 | gannet | 1 / 12 | 743.7 / 89.0 |
| | aeon `n_jobs=1` / `-1` | 1 / 12 | 17268.1 / 30153.7 |
| | tslearn | 1 | 22860.8 |
| DBA 100x256, 10 passes | gannet | 1 / 12 | 75.4 / 15.4 |
| | tslearn | 1 | 460.3 |
| | aeon | 1 | 492.5 |
| k-means DTW 300x128 k=4 (TwoPatterns), 1 start, max_iter 10 | gannet (7 iterations) | 1 / 12 | 333.2 / 48.1 |
| | tslearn (6 iterations) `n_jobs=1` / `-1` | 1 / 12 | 3929.1 / 6170.3 |
| | aeon (7 iterations) | 1 | 5033.1 |
| k-Shape 1000x256 k=5, 1 start | gannet (26 iterations) | 1 / 12 | 323.9 / 61.7 |
| | aeon (20 iterations) | 1 | 4416.0 |
| | tslearn (31 iterations) | 1 | 10161.4 |
| | kshape package (one run) | 1 | 22116.0 |
| k-medoids, precomputed 2000x2000, k=10 | kmedoids `fasterpam` random init | 1 | 27.8 |
| | gannet BUILD + eager SWAP | 1 / 12 | 52.8 / 25.1 |
| | kmedoids `fasterpam` BUILD init | 1 | 69.0 |
| | kmedoids `fasterpam` random init, `n_cpu=-1` | 12 | 150.9 |
| | kmedoids `pam` | 1 | 325.2 |
| | scikit-learn-extra PAM (one run) | 1 | 606.3 |

Every k-medoids row reached the same loss, 5839.087422, except the
parallel FasterPAM row, whose loss the script does not record.

Where gannet is behind on speed:

- k-medoids on a precomputed matrix: `kmedoids.fasterpam` from a random
  init takes 27.8 ms on one thread, against gannet's 52.8 ms on one
  thread and 25.1 ms on 12. From a BUILD init, as gannet starts,
  FasterPAM takes 69.0 ms.
  gannet has since gained `KMedoidsInit::Random`, which skips BUILD. A
  later run of the k-medoids rows alone, on a machine busy with other
  work (load average 32, so compare the rows only with each other),
  gave these one-thread medians: gannet random init 26.1 ms,
  FasterPAM random init 45.4 ms, gannet BUILD 60.0 ms, FasterPAM BUILD
  83.8 ms. A subset run draws a different matrix than the full run.
- DTW pair n=100, unconstrained: gannet's median was 0.018 ms here. The
  previous tree, before the two-row fill, measured 0.012 ms at load 6.
  A 5-repeat run just before the 21-repeat one gave 0.027 ms (1 thread)
  and 0.069 ms (12). Those runs were not interleaved, so this
  comparison does not show whether the two-row fill or run-to-run noise
  causes the difference at this size. At n=1000 and above the current
  tree is faster than the earlier measurements (1.114 vs 1.159 ms,
  28.0 vs 29.2 ms).

The iteration counts differ between libraries in the k-means and
k-Shape rows, so those rows compare whole fits, not time per iteration.
On one thread gannet's k-means DTW fit takes 333 ms for 7 iterations
and tslearn's 3929 ms for 6. Parallel tslearn (`n_jobs=-1`) is slower
than its serial run on this size, as are aeon's parallel SBD and
FasterPAM's `n_cpu=-1`.

## Bugs found in the references

- dtaidistance `distance_fast` with its default pruning (`use_pruning`
  on) returned infinity in 60 of 690 fixture cases, those where the DTW
  value equals the upper bound it prunes against. With
  `use_pruning=False` it matches gannet, tslearn and aeon to 7.1e-15.
  The test `dtaidistance_pruning_returns_inf_at_the_bound` records it.
- SBD between two length-1 series: tslearn's `cdist_normalized_cc` and
  the kshape package return 1 when the signs differ, where the
  definition gives 2 (and gannet and aeon return 0 or 2). kshape's
  cross-correlation slice `cc[-(n-1):]` is the whole array when n = 1.
  These 6 cases are checked separately from the parity rows above.
