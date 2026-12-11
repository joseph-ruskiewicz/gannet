# Benchmarks

Milliseconds per call, median of warmed runs, on an Apple M2 Pro
(12 threads), rustc 1.100, Python 3.12. Reference libraries:
NumPy 2.4.4, SciPy 1.17.1, pandas 2.3.3, statsmodels 0.14.6,
scikit-learn 1.10.0, statsforecast 2.1.1, pmdarima 2.1.1, arch 9.0.0,
pycatch22 0.4.5, Polars 2.2.0.

Both sides build each series from the same integer generator, so they
time the same data. To reproduce:

```sh
cargo run --release --all-features --example bench_stats > gannet.tsv
python3 tests/golden/bench_stats_reference.py gannet.tsv   # vs Python
python3 tests/golden/bench_bindings.py gannet.tsv          # binding overhead
cargo run --release --all-features --example bench_catch22
python3 tests/golden/bench_catch22_pycatch22.py
```

## What got faster

Before and after the December 2026 performance pass, same machine.

| Operation | n | before | after | speedup |
| --- | ---: | ---: | ---: | ---: |
| `adf` | 1 000 | 3.63 | 0.038 | 96× |
| `adf` | 100 000 | 7 492 | 4.4 | 1 700× |
| `zivot_andrews` | 2 000 | 69.3 | 0.19 | 368× |
| `engle_granger` | 10 000 | 143.8 | 0.40 | 360× |
| `canova_hansen` (period 12) | 1 200 | 5.47 | 0.64 | 8.5× |
| `kpss` | 100 000 | 6.3 | 1.2 | 5.1× |
| `lilliefors` | 10 000 | 0.61 | 0.22 | 2.8× |
| `kolmogorov_smirnov` | 1 000 | 2.48 | 0.91 | 2.7× |
| `ljung_box` (20 lags) | 100 000 | 2.04 | 0.40 | 5.1× |
| `jarque_bera` | 100 000 | 0.35 | 0.074 | 4.8× |
| `acf` (40 lags) | 1 000 000 | 38.2 | 6.8 | 5.6× |
| `ccf` (40 lags) | 100 000 | 4.12 | 0.97 | 4.2× |
| `skewness`, `kurtosis` | 1 000 000 | 1.85 | 0.38 | 4.9× |
| `quantiles` (3 levels) | 1 000 000 | 15.5 | 5.5 | 2.8× |
| `rolling_max` (window 50) | 1 000 000 | 13.3 | 2.2 | 6.1× |
| `rfft` | 1 000 000 | 12.6 | 3.6 | 3.5× |
| `welch` (nperseg 256) | 1 000 000 | 5.1 | 3.4 | 1.5× |
| `periodogram` | 100 000 | 1.44 | 0.47 | 3.1× |
| `mae`, `rmse` | 1 000 000 | 0.88 | 0.20 | 4.4× |
| `pinball_loss` | 1 000 000 | 0.89 | 0.20 | 4.4× |
| `r2_score` | 1 000 000 | 2.61 | 0.42 | 6.2× |
| `coverage` | 1 000 000 | 1.45 | 0.54 | 2.7× |
| `box_cox` (λ = 0.5) | 1 000 000 | 11.3 | 3.9 | 2.9× |
| `yeo_johnson` (λ by MLE) | 100 000 | 54.5 | 8.8 | 6.2× |
| `sma` (window 51) | 1 000 000 | 11.5 | 2.5 | 4.6× |
| `robust_scale` | 1 000 000 | 16.4 | 7.2 | 2.3× |
| `difference` | 1 000 000 | 0.86 | 0.17 | 5.0× |
| `auto_arima` | 2 880 | 228 | 103 | 2.2× |
| `auto_arima` (period 12) | 288 | 99.8 | 48.5 | 2.1× |
| `catch24` | 5 000 | 0.47 | 0.21 | 2.2× |
| `catch24` | 100 000 | 7.0 | 2.7 | 2.6× |
| `catch24_batch` | 50 × 100 000 | 214 | 100 | 2.1× |

Where the time went:

- **Unit-root tests.** `adf` picks its lag by fitting one regression
  per candidate. Those regressions are nested, so one Cholesky
  factorisation of the largest gives every residual sum of squares.
  `zivot_andrews` scans break dates the same way: the regression is
  fixed apart from the break dummies, so each break is a small update.
  `engle_granger` runs on `adf`.
- **Sums.** Dot products and sums of squares accumulate in eight lanes,
  which the compiler turns into SIMD. That covers the autocorrelations,
  moments, error metrics, KPSS, Canova-Hansen, and the QR solver.
- **Order statistics.** A few quantiles of a long series come from
  selection, not a full sort. Rolling minimum and maximum use the van
  Herk / Gil-Werman block method: three comparisons per point whatever
  the window.
- **FFT.** A mixed-radix real transform (radices 2, 3, 4, 5, generic
  odd primes, Bluestein for large primes) with NEON butterflies and a
  plan cache. See [Periodogram and Welch PSD](./spectral.md).
- **Power transforms.** The λ search takes logarithms once and then
  costs one `exp_m1` per value per trial. Long series run on all cores.
- **Kolmogorov-Smirnov.** The exact distribution needs one entry of a
  matrix power. Matrix-vector products get it without the full power.
- **`auto_arima`.** Each step of the search fits its candidate models
  on separate threads. The chosen model is the same.
- **catch22.** Rebuilt around shared intermediates: one pass over the
  values feeds seven features, one FFT feeds eight. See
  [catch22](./catch22.md).

## Against Python libraries

"reference" is the named library on the same series. Rows where gannet
loses are bold.

**stats**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| acf (40 lags) | 1 000 | 0.0057 | 0.054 | statsmodels | 9.4× faster |
| pacf (40 lags) | 1 000 | 0.0071 | 0.502 | statsmodels | 70.9× faster |
| acf (40 lags) | 10 000 | 0.069 | 0.410 | statsmodels | 6.0× faster |
| pacf (40 lags) | 10 000 | 0.070 | 17.2 | statsmodels | 245.5× faster |
| acf (40 lags) | 100 000 | 0.833 | 4.39 | statsmodels | 5.3× faster |
| pacf (40 lags) | 100 000 | 0.826 | 1 783 | statsmodels | 2 157.9× faster |
| acf (40 lags) | 1 000 000 | 8.34 | 51.7 | statsmodels | 6.2× faster |
| ccf (40 lags) | 1 000 | 0.0083 | 0.086 | statsmodels | 10.4× faster |
| ccf (40 lags) | 10 000 | 0.118 | 0.327 | statsmodels | 2.8× faster |
| ccf (40 lags) | 100 000 | 1.18 | 2.78 | statsmodels | 2.4× faster |
| skewness | 1 000 000 | 0.456 | 2.53 | scipy | 5.6× faster |
| kurtosis | 1 000 000 | 0.453 | 2.35 | scipy | 5.2× faster |
| quantiles (0.1, 0.5, 0.9) | 1 000 000 | 6.47 | 11.7 | numpy | 1.8× faster |
| rolling_mean (window 50) | 1 000 000 | 4.09 | 6.24 | pandas | 1.5× faster |
| rolling_std (window 50) | 1 000 000 | 8.95 | 13.6 | pandas | 1.5× faster |
| rolling_max (window 50) | 1 000 000 | 2.20 | 21.0 | pandas | 9.5× faster |
| rfft | 1 000 000 | 3.62 | 4.83 | numpy | 1.3× faster |
| rfft | 1 000 000 | 3.62 | 4.61 | scipy | 1.3× faster |
| welch (nperseg 256) | 1 000 000 | 3.43 | 87.3 | scipy | 25.5× faster |
| periodogram | 100 000 | 0.546 | 5.34 | scipy | 9.8× faster |

**diagnostics**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| ljung_box (20 lags) | 10 000 | 0.041 | 17.0 | statsmodels | 410.9× faster |
| ljung_box (20 lags) | 100 000 | 0.478 | 1 770 | statsmodels | 3 705.1× faster |
| adf | 1 000 | 0.047 | 7.43 | statsmodels | 157.2× faster |
| kpss | 1 000 | 0.0061 | 0.059 | statsmodels | 9.7× faster |
| phillips_perron | 1 000 | 0.027 | 1.17 | arch | 43.4× faster |
| adf | 10 000 | 0.340 | 175 | statsmodels | 513.0× faster |
| kpss | 10 000 | 0.082 | 0.242 | statsmodels | 3.0× faster |
| phillips_perron | 10 000 | 0.459 | 4.18 | arch | 9.1× faster |
| adf | 100 000 | 5.21 | 6 334 | statsmodels | 1 216.8× faster |
| kpss | 100 000 | 1.43 | 3.49 | statsmodels | 2.4× faster |
| phillips_perron | 100 000 | 7.71 | 47.0 | arch | 6.1× faster |
| zivot_andrews | 500 | 0.042 | 8.42 | statsmodels | 199.3× faster |
| zivot_andrews | 2 000 | 0.181 | 69.2 | statsmodels | 383.5× faster |
| jarque_bera | 100 000 | 0.083 | 0.637 | scipy | 7.7× faster |
| kolmogorov_smirnov | 100 000 | 2.95 | 91.2 | scipy | 30.9× faster |
| lilliefors | 10 000 | 0.264 | 0.410 | statsmodels | 1.6× faster |
| shapiro_wilk | 5 000 | 0.140 | 0.172 | scipy | 1.2× faster |
| kolmogorov_smirnov | 1 000 | 0.913 | 1.12 | scipy | 1.2× faster |
| arch_lm (10 lags) | 10 000 | 1.68 | 2.07 | statsmodels | 1.2× faster |
| breusch_pagan (3 regressors) | 10 000 | 0.262 | 1.06 | statsmodels | 4.0× faster |
| white (3 regressors) | 10 000 | 1.41 | 2.27 | statsmodels | 1.6× faster |
| friedman_test (period 12) | 12 000 | 0.154 | 0.542 | scipy | 3.5× faster |
| kruskal_wallis_test (period 12) | 12 000 | 0.215 | 0.837 | scipy | 3.9× faster |
| canova_hansen (period 12) | 1 200 | 0.644 | 1.48 | pmdarima | 2.3× faster |
| granger_causality (4 lags) | 1 000 | 0.188 | 0.919 | statsmodels | 4.9× faster |
| engle_granger | 1 000 | 0.053 | 12.1 | statsmodels | 228.8× faster |
| johansen (3 series) | 1 000 | 0.113 | 0.621 | statsmodels | 5.5× faster |
| granger_causality (4 lags) | 10 000 | 1.98 | 4.27 | statsmodels | 2.2× faster |
| engle_granger | 10 000 | 0.463 | 307 | statsmodels | 662.8× faster |
| johansen (3 series) | 10 000 | 1.18 | 2.13 | statsmodels | 1.8× faster |

**evaluation**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| mae | 1 000 000 | 0.257 | 1.17 | scikit-learn | 4.6× faster |
| rmse | 1 000 000 | 0.255 | 1.49 | scikit-learn | 5.8× faster |
| mape | 1 000 000 | 0.296 | 1.99 | scikit-learn | 6.7× faster |
| pinball_loss (q 0.9) | 1 000 000 | 0.210 | 3.08 | scikit-learn | 14.6× faster |
| expanding_window_split (900 folds) | 10 000 | 0.0038 | 0.252 | scikit-learn | 66.4× faster |
| r2_score | 1 000 000 | 0.429 | 2.07 | scikit-learn | 4.8× faster |
| coverage | 1 000 000 | 0.542 | 1.20 | numpy | 2.2× faster |
| winkler_score (alpha 0.1) | 1 000 000 | 0.766 | 2.55 | numpy | 3.3× faster |

**transforms**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| standardize | 1 000 000 | 1.10 | 2.52 | scikit-learn | 2.3× faster |
| min_max_scale | 1 000 000 | 0.504 | 1.10 | scikit-learn | 2.2× faster |
| robust_scale | 1 000 000 | 7.22 | 19.4 | scikit-learn | 2.7× faster |
| difference | 1 000 000 | 0.171 | 0.153 | numpy | **1.1× slower** |
| ewma (alpha 0.3) | 1 000 000 | 2.55 | 4.73 | pandas | 1.9× faster |
| sma (window 51) | 1 000 000 | 3.04 | 6.37 | pandas | 2.1× faster |
| detrend (linear) | 1 000 000 | 9.06 | 9.62 | scipy | 1.1× faster |
| forward_fill | 1 000 000 | 0.726 | 0.708 | pandas | **1.0× slower** |
| backward_fill | 1 000 000 | 0.698 | 0.708 | pandas | 1.0× faster |
| linear_interpolate | 1 000 000 | 0.619 | 24.8 | pandas | 40.1× faster |
| quantile_transform (normal) | 10 000 | 1.04 | 2.28 | scikit-learn | 2.2× faster |
| box_cox (lambda by MLE) | 10 000 | 1.50 | 29.1 | scipy | 19.3× faster |
| yeo_johnson (lambda by MLE) | 10 000 | 2.03 | 5.84 | scipy | 2.9× faster |
| quantile_transform (normal) | 100 000 | 10.8 | 17.0 | scikit-learn | 1.6× faster |
| box_cox (lambda by MLE) | 100 000 | 6.31 | 147 | scipy | 23.3× faster |
| yeo_johnson (lambda by MLE) | 100 000 | 8.81 | 47.7 | scipy | 5.4× faster |
| mstl (periods 24, 168) | 2 016 | 11.1 | 296 | statsmodels | 26.7× faster |
| mstl (periods 24, 168) | 2 016 | 11.1 | 306 | statsforecast | 27.6× faster |
| mstl (periods 24, 168) | 8 064 | 35.9 | 1 181 | statsmodels | 32.9× faster |
| mstl (periods 24, 168) | 8 064 | 35.9 | 1 176 | statsforecast | 32.8× faster |

**models**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| auto_holt_winters (additive, period 12) | 240 | 5.46 | 47.5 | statsmodels | 8.7× faster |
| auto_holt_winters (additive, period 12) | 240 | 5.46 | 19.4 | statsforecast | 3.6× faster |
| auto_holt_winters (additive, period 12) | 2 400 | 26.4 | 298 | statsmodels | 11.3× faster |
| auto_holt_winters (additive, period 12) | 2 400 | 26.4 | 184 | statsforecast | 7.0× faster |
| auto_holt_winters (additive, period 12) | 24 000 | 210 | 2 612 | statsmodels | 12.5× faster |
| auto_holt_winters (additive, period 12) | 24 000 | 210 | 2 252 | statsforecast | 10.7× faster |
| auto_arima | 720 | 4.08 | 572 | statsforecast | 140.3× faster |
| auto_arima | 720 | 4.08 | 4 503 | pmdarima | 1 104.3× faster |
| auto_arima | 2 880 | 103 | 289 | statsforecast | 2.8× faster |
| auto_arima | 2 880 | 103 | 1 622 | pmdarima | 15.7× faster |
| auto_arima (period 12) | 288 | 48.5 | 1 024 | statsforecast | 21.1× faster |
| auto_arima (period 12) | 288 | 48.5 | 48 114 | pmdarima | 991.1× faster |
| theta (period 12) | 240 | 0.575 | 4.66 | statsmodels | 8.1× faster |
| theta (period 12) | 240 | 0.575 | 3.10 | statsforecast | 5.4× faster |
| dynamic_theta (period 12) | 240 | 0.622 | 2.25 | statsforecast | 3.6× faster |
| theta (period 12) | 2 400 | 6.31 | 15.9 | statsmodels | 2.5× faster |
| theta (period 12) | 2 400 | 6.31 | 63.5 | statsforecast | 10.1× faster |
| dynamic_theta (period 12) | 2 400 | 5.69 | 67.6 | statsforecast | 11.9× faster |
| theta (period 12) | 24 000 | 64.7 | 190 | statsmodels | 2.9× faster |
| theta (period 12) | 24 000 | 64.7 | 5 162 | statsforecast | 79.8× faster |
| dynamic_theta (period 12) | 24 000 | 56.2 | 5 834 | statsforecast | 103.9× faster |
| croston (classic) | 1 000 | 0.0030 | 0.030 | statsforecast | 10.0× faster |
| croston (sba) | 1 000 | 0.0030 | 0.029 | statsforecast | 9.9× faster |
| croston (tsb) | 1 000 | 0.0030 | 0.025 | statsforecast | 8.4× faster |
| croston (classic) | 100 000 | 0.332 | 1.10 | statsforecast | 3.3× faster |
| croston (sba) | 100 000 | 0.330 | 1.12 | statsforecast | 3.4× faster |
| croston (tsb) | 100 000 | 0.331 | 1.05 | statsforecast | 3.2× faster |

Notes:

- `pacf`, `ljung_box`, and `adf` look lopsided because statsmodels
  computes them by routes that are quadratic in `n` or refit every lag
  from scratch.
- `auto_arima` fits by conditional sum of squares by default. pmdarima
  and statsforecast fit by maximum likelihood, which costs more per
  candidate.
- `auto_holt_winters` is timed against one fixed additive model in each
  library, not a search over model forms.
- `difference` and `forward_fill` are memory-bound. They tie with
  NumPy and pandas.

## catch24 against pycatch22

Same Gaussian series on both sides.

| n | gannet `catch24` | pycatch22 | gannet is |
| ---: | ---: | ---: | ---: |
| 200 | 0.025 | 0.421 | 17× faster |
| 1 000 | 0.100 | 2.43 | 24× faster |
| 5 000 | 0.208 | 26.9 | 129× faster |
| 20 000 | 0.615 | 205 | 333× faster |
| 50 000 | 1.32 | 863 | 655× faster |
| 100 000 | 2.69 | 2 975 | 1 106× faster |

pycatch22 wraps the reference C code, whose cost grows faster than
linearly in `n`. gannet's stays close to linear. For many series,
`catch24_batch` runs 5 000 series of length 200 in 20 ms and 50 series
of length 100 000 in 100 ms.

## What the bindings cost

The same call three ways: from Rust, through the NumPy binding
(`gannet_ts`), and as a Polars expression (`gannet_ts.polars`), with
and without a `by=` time column. "added" is the time on top of the
Rust call. Differences of a few percent either way are noise.

| Operation | n | Rust | NumPy | added | Polars | added | Polars, `by=` | added |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| mae | 100 |  | 0.0007 |  | 0.052 |  |  |  |
| standardize | 100 |  | 0.0021 |  | 0.018 |  |  |  |
| ewma (alpha 0.3) | 100 |  | 0.0030 |  | 0.019 |  | 0.049 |  |
| mae | 1 000 000 | 0.194 | 0.205 | +11 µs | 0.251 | +56 µs |  |  |
| r2_score | 1 000 000 | 0.420 | 0.421 | +1 µs | 0.469 | +49 µs |  |  |
| winkler_score (alpha 0.1) | 1 000 000 | 0.599 | 0.602 | +4 µs | 0.663 | +65 µs |  |  |
| standardize | 1 000 000 | 1.10 | 1.13 | +32 µs | 1.11 | +16 µs |  |  |
| robust_scale | 1 000 000 | 7.16 | 7.03 | -125 µs | 7.25 | +96 µs |  |  |
| ewma (alpha 0.3) | 1 000 000 | 2.08 | 2.09 | +7 µs | 2.10 | +24 µs | 2.73 | +651 µs |
| sma (window 51) | 1 000 000 | 2.47 | 2.60 | +136 µs | 3.34 | +871 µs | 3.96 | +1 495 µs |
| difference | 1 000 000 | 0.162 | 0.151 | -11 µs | 1.14 | +973 µs | 1.81 | +1 649 µs |
| forward_fill | 1 000 000 | 0.591 | 0.594 | +2 µs | 0.611 | +20 µs | 1.23 | +643 µs |
| acf (40 lags) | 1 000 000 | 6.82 | 7.16 | +334 µs | 7.18 | +352 µs | 7.81 | +981 µs |
| box_cox (lambda by MLE) | 100 000 | 4.84 | 5.15 | +306 µs | 5.35 | +502 µs | 5.41 | +566 µs |
| quantile_transform (normal) | 100 000 | 9.06 | 9.15 | +86 µs | 9.33 | +266 µs |  |  |
| ljung_box (20 lags) | 100 000 | 0.397 | 0.433 | +37 µs | 0.473 | +76 µs | 0.580 | +183 µs |
| jarque_bera | 100 000 | 0.074 | 0.119 | +45 µs | 0.145 | +71 µs |  |  |
| adf | 100 000 | 4.36 | 4.71 | +350 µs | 4.70 | +340 µs | 4.66 | +302 µs |
| kpss | 100 000 | 1.20 | 1.29 | +92 µs | 1.32 | +117 µs | 1.40 | +201 µs |
| theta (period 12) | 2 400 | 7.62 | 6.74 | -882 µs | 6.50 | -1 121 µs |  |  |
| theta (period 12) | 24 000 | 74.8 | 67.0 | -7 853 µs | 65.2 | -9 687 µs |  |  |
| auto_arima | 720 | 4.73 | 4.02 | -707 µs | 4.00 | -731 µs |  |  |

- **NumPy** reads the input array in place, releases the interpreter
  lock, and hands the result buffer to NumPy without a copy. A call
  costs about a microsecond plus the work.
- **Polars** borrows a single-chunk Float64 column as a slice. A call
  costs about 20 µs for the expression machinery. Transforms that leave
  nulls (`sma`, `difference`) pay for building the null mask.
- **`by=`** checks that the time column is in order with one pass. Only
  a column that is out of order gets sorted.

## Size

Installed sizes on macOS arm64.

| Package | Installed size |
| --- | ---: |
| `gannet_ts` (one shared library plus Python wrappers) | 15.7 MB |
| NumPy (needed by both sides) | 33 MB |
| SciPy | 100 MB |
| statsmodels | 55 MB |
| pandas | 49 MB |
| scikit-learn | 38 MB |
| arch | 5.9 MB |
| statsforecast | 2.5 MB |
| pmdarima | 2.2 MB |

The functions in the comparison tables above come from seven Python
packages totalling about 250 MB on top of NumPy. `gannet_ts` covers
them in 15.7 MB, and its wheel is a 4.6 MB download. About two thirds
of that is the Polars plugin runtime; the numerical code itself is
small:

| Rust binary (release, static) | Size |
| --- | ---: |
| ADF and KPSS example (`examples/stationarity`) | 0.49 MB |
| Holt-Winters example | 0.49 MB |
| ARIMA workflow example | 0.88 MB |
| catch22 example | 1.26 MB |

The wheel is built with thin link-time optimisation and stripped
symbols, which took the shared library from 23.3 MB to 15.8 MB with no
change in speed. Fat LTO with one codegen unit gets it to 11.8 MB but
measured 10 to 30% slower on several calls, so it isn't used.
