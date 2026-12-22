# Gannet 0.1.5 development benchmarks

Recorded December 18, 2026 on an Apple M2 Pro, macOS 27.2.1 arm64, Python 3.12.11, rustc 1.100.1. The release-mode extension includes the new code and still reports the base package version 0.1.4. See [pinned dependencies](requirements.txt), [summary CSV](results.csv) and [all timed runs](timings.csv).

## Results

Times are medians in milliseconds. Both implementations scored the same to the precision shown. Scores are holdout mean absolute error in each dataset's units, except for bootstrap coverage.

| Task | Reference | Runs | Gannet ms | Reference ms | Score |
|---|---|---:|---:|---:|---:|
| Recursive | sktime Ridge | 7 | 0.695 | 2.342 | 2.59683 |
| Direct | sktime Ridge | 7 | 3.427 | 6.414 | 2.62791 |
| Multi-output | sktime Ridge | 7 | 0.439 | 1.857 | 2.65985 |
| Global | sktime pooled Ridge | 5 | 6.024 | 2125.931 | 15.58304 |
| Global | NumPy + sklearn Ridge | 7 | 5.564 | 1.048 | 15.58304 |
| DTW regression | sktime DTW | 7 | 5.113 | 22.223 | 0.19406 |
| Bootstrap | sklearn resample + NumPy | 7 | 6.487 | 5.901 | 85.53% |
| Save, load and forecast | sktime seasonal naive | 15 | 0.400 | 7.187 | 8.50000 |

Each pair gets one untimed warm-up and an output check. The script checks shape, finiteness and agreement with absolute tolerance 1e-7 and relative tolerance 1e-8. The largest observed absolute difference was 4.45e-11. Timed calls alternate which library runs first. Data loading, initial input construction and compilation warm-up are excluded. The script requests one thread for numerical libraries.

## What each comparison measures

- **Reduction.** Fit scikit-learn Ridge on a10 with 12 lags and predict the last 12 months. Direct models use every available window for each lead. Both libraries use the same solver, so the timings include the cost of preparing windows and calling the forecasting API.
- **Global forecasting.** Pool the 304 tourism series, train on 76 quarters per row with eight lags and predict the final four recursively. The sktime call includes hierarchical index handling and output sorting. A second comparison runs a vectorized NumPy implementation specific to equal-length arrays. It skips the general API, input validation and fitted residuals. The large gap with sktime depends on this workload.
- **DTW regression.** Use the first 36 half-hours of each electricity demand day to predict the mean of its last 12 readings. Train on 120 days and test on the next 30 with three uniformly weighted neighbors.
- **Bootstrap.** Backtest four-quarter naive forecasts on ausbeer at 19 origins spaced four quarters apart, starting after 140 observations. At each origin, collect signed four-step errors starting after 40 observations, then resample 2,000 whole paths with replacement using seed 7. The independent reference computes naive errors directly and uses sklearn resample and NumPy quantiles. The 5th and 95th percentiles matched exactly. Both covered 65 of 76 observations, below the nominal 90%. This measures one series and split schedule. It doesn't establish calibration on other data.
- **Persistence.** Fit seasonal naive once on ausbeer excluding the final year, then time local save, restore and four-quarter prediction together. Gannet wrote 7,979 bytes and sktime wrote a 1,620-byte ZIP. The formats and compression differ. Gannet snapshots use pickle and require a trusted source and matching version.

## Reproduce

From the repository root in a clean Python 3.12 environment with Rust installed, run

```sh
python -m pip install -r benchmarks/release_015/requirements.txt './gannet-py[sklearn]'
python benchmarks/release_015/compare.py
```

The script replaces both CSV files after all comparisons pass. Timings vary by hardware and system load.
