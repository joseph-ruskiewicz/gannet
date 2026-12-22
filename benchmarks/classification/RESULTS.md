# UCR classification results

Each pair shows **Gannet / aeon**. A ratio above 1 means Gannet took less time.
Accuracy averages three seeds. Times are medians across those runs, including
a separate median for fit plus prediction on the entire test split.

The summary weights all six datasets equally for accuracy and sums their
median times. See [method and reproduction steps](README.md) and [raw runs](results.json).

## Six-dataset summary

| Model or dataset | Accuracy (%) | Fit (ms) | Predict (ms) | Total (ms) | aeon time / Gannet time |
|---|---:|---:|---:|---:|---:|
| DTW-1NN | 88.72 / 88.72 | 0.49 / 3.86 | 621.69 / 4695.12 | 622.22 / 4699.07 | 7.55× |
| Catch22 | 89.45 / 89.81 | 28.37 / 359.62 | 25.27 / 77.24 | 53.54 / 437.12 | 8.16× |
| MiniROCKET | 95.57 / 95.29 | 159.33 / 278.36 | 190.32 / 278.72 | 349.24 / 556.47 | 1.59× |

## MiniROCKET before and after optimization

Gannet median fit plus prediction time in milliseconds. Accuracy changes
are in percentage points. The [baseline](baseline.json) is a separate
run on the same machine, so small differences can reflect timing noise.

| Dataset | Before | After | Speedup | Accuracy change |
|---|---:|---:|---:|---:|
| GunPoint | 75.60 | 47.90 | 1.58× | +0.00 |
| Coffee | 48.34 | 30.18 | 1.60× | +0.00 |
| ECG200 | 48.81 | 31.64 | 1.54× | +0.00 |
| ArrowHead | 145.16 | 86.54 | 1.68× | +0.00 |
| ItalyPowerDemand | 49.86 | 43.34 | 1.15× | +0.00 |
| SyntheticControl | 163.41 | 109.64 | 1.49× | +0.00 |
| All six | 531.18 | 349.24 | 1.52× | +0.00 |

## DTW-1NN

| Model or dataset | Accuracy (%) | Fit (ms) | Predict (ms) | Total (ms) | aeon time / Gannet time |
|---|---:|---:|---:|---:|---:|
| GunPoint | 90.67 / 90.67 | 0.07 / 0.61 | 54.02 / 685.24 | 54.09 / 685.85 | 12.68× |
| Coffee | 100.00 / 100.00 | 0.06 / 0.77 | 52.88 / 264.53 | 52.95 / 265.30 | 5.01× |
| ECG200 | 77.00 / 77.00 | 0.08 / 0.52 | 27.65 / 363.51 | 27.75 / 364.16 | 13.12× |
| ArrowHead | 70.29 / 70.29 | 0.07 / 0.62 | 203.88 / 1626.41 | 203.94 / 1626.99 | 7.98× |
| ItalyPowerDemand | 95.04 / 95.04 | 0.07 / 0.57 | 23.41 / 524.94 | 23.49 / 525.51 | 22.38× |
| SyntheticControl | 99.33 / 99.33 | 0.15 / 0.78 | 259.86 / 1230.48 | 260.00 / 1231.26 | 4.74× |

## Catch22

| Model or dataset | Accuracy (%) | Fit (ms) | Predict (ms) | Total (ms) | aeon time / Gannet time |
|---|---:|---:|---:|---:|---:|
| GunPoint | 95.33 / 95.56 | 2.51 / 55.36 | 3.92 / 11.65 | 6.42 / 66.99 | 10.43× |
| Coffee | 100.00 / 100.00 | 1.94 / 55.33 | 1.32 / 6.57 | 3.23 / 62.22 | 19.26× |
| ECG200 | 82.33 / 82.67 | 5.12 / 58.14 | 1.91 / 8.11 | 7.03 / 66.28 | 9.43× |
| ArrowHead | 76.00 / 74.86 | 2.61 / 57.35 | 7.12 / 16.88 | 9.72 / 74.23 | 7.64× |
| ItalyPowerDemand | 86.26 / 87.76 | 2.35 / 55.36 | 7.12 / 21.16 | 9.47 / 76.62 | 8.09× |
| SyntheticControl | 96.78 / 98.00 | 13.85 / 78.09 | 3.89 / 12.88 | 17.68 / 90.78 | 5.14× |

## MiniROCKET

| Model or dataset | Accuracy (%) | Fit (ms) | Predict (ms) | Total (ms) | aeon time / Gannet time |
|---|---:|---:|---:|---:|---:|
| GunPoint | 99.33 / 99.33 | 14.85 / 42.73 | 33.05 / 47.31 | 47.90 / 89.76 | 1.87× |
| Coffee | 100.00 / 100.00 | 17.88 / 51.42 | 12.30 / 17.20 | 30.18 / 68.62 | 2.27× |
| ECG200 | 92.00 / 91.33 | 19.17 / 43.51 | 12.50 / 19.86 | 31.64 / 63.25 | 2.00× |
| ArrowHead | 86.86 / 85.90 | 19.23 / 52.32 | 67.30 / 92.80 | 86.54 / 145.13 | 1.68× |
| ItalyPowerDemand | 96.57 / 96.60 | 5.55 / 20.31 | 37.80 / 62.38 | 43.34 / 82.49 | 1.90× |
| SyntheticControl | 98.67 / 98.56 | 82.65 / 68.07 | 27.36 / 39.16 | 109.64 / 107.22 | 0.98× |

## Original splits

| Dataset | Train | Test | Length | Classes |
|---|---:|---:|---:|---:|
| GunPoint | 50 | 150 | 150 | 2 |
| Coffee | 28 | 28 | 286 | 2 |
| ECG200 | 100 | 100 | 96 | 2 |
| ArrowHead | 36 | 175 | 251 | 3 |
| ItalyPowerDemand | 67 | 1029 | 24 | 2 |
| SyntheticControl | 300 | 300 | 60 | 6 |

macOS-27.2.1-arm64-arm-64bit, Python 3.12.11, aeon 1.7.0, gannet-ts 0.1.5, numpy 2.5.5, numba 0.68.1, scikit-learn 1.9.1, scipy 1.18.1.
