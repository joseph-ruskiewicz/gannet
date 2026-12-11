# gannet

Fast time-series analysis and feature extraction in pure Rust,
statsmodels-inspired. LOESS smoothing, STL and classical seasonal
decomposition, ARIMA, Holt-Winters, and the catch22 feature set.

## Documentation

- **API reference** — <https://docs.rs/gannet>
- **User guide** — <https://joseph-ruskiewicz.github.io/gannet/>
  (worked examples per module; the long-form companion to the API
  reference)

## Python

The same code is available from Python as `gannet-ts`, with functions
on NumPy arrays and Polars expressions that take a date column. See
[`gannet-py/`](gannet-py/README.md).

```sh
pip install gannet-ts            # NumPy functions
pip install "gannet-ts[polars]"  # plus Polars expressions
```

## Quick start

Add the dependency:

```toml
[dependencies]
gannet = "0.1"
```

Everything ships in one crate, and Cargo features choose the parts:

| Feature | Default | Module | What it adds |
| --- | --- | --- | --- |
| `models` | yes | `gannet::models` | ARIMA, Holt-Winters, Theta, STL forecasting, baselines, linear regression |
| `catch22` | yes | `gannet::transforms::features::catch22` | The catch22 / catch24 feature set. Pulls in `realfft`. |
| `spectral` | yes | `gannet::stats` | Periodogram, Welch PSD, and FFT helpers. Pulls in `realfft`. |
| `arrow` | no | `gannet::arrow_compat` | Apache Arrow adapters. Turns on `models`. |
| `polars` | no | `gannet::polars_compat` | Polars adapters. Turns on `models`. |

`gannet::transforms` (scalers, power transforms, differencing, LOESS,
and the STL, MSTL, and classical decompositions), the rest of
`gannet::stats` (moments, quantiles, rolling windows, `acf`, `pacf`,
`ccf`), `gannet::metrics` (MAE, RMSE, MAPE, sMAPE, MASE, RMSSE,
pinball loss), `gannet::splitters` (time-series CV splits), and `gannet::diagnostics` (Ljung-Box; Jarque-Bera, Shapiro-Wilk, and
Kolmogorov-Smirnov; ARCH-LM, Breusch-Pagan, and White; KPSS, ADF,
Phillips-Perron, and Zivot-Andrews; QS, Friedman, Kruskal-Wallis,
Canova-Hansen, and OCSB; period detection; Granger causality,
Engle-Granger, and Johansen; `ndiffs`)
are always available. To build only what you use:

```toml
gannet = { version = "0.1", default-features = false, features = ["catch22"] }
```

Decompose a seasonal series:

```rust
use gannet::{stl, StlOpts};

fn main() {
    // 12 years of monthly data (n = 144, period = 12).
    let y: Vec<f64> = monthly_series();

    let d = stl(&y, StlOpts::new(12)).unwrap();
    // d.trend, d.seasonal, d.residual each have length n=144.
    // Reconstruction holds: y[i] == d.trend[i] + d.seasonal[i] + d.residual[i].

    println!("first trend value: {:.2}", d.trend[0]);
    println!("january seasonality: {:.2}", d.seasonal[0]);
}
# fn monthly_series() -> Vec<f64> { vec![0.0; 144] }
```

Common options are set with `with_*` builder methods. For example, robust STL on
data with outliers, with a stationary seasonal pattern and NaN handling:

```rust
use gannet::{stl, StlOpts, SeasonalWindow, Missing};

let d = stl(
    &y,
    StlOpts::new(12)
        .with_seasonal_window(SeasonalWindow::Periodic)
        .with_outer_iters(15) // R's `robust = TRUE` default
        .with_missing(Missing::Interpolate), // linear-fill NaNs
)?;
```

For multiplicative series (e.g. AirPassengers, where seasonal amplitude
grows with the level):

```rust
use gannet::{stl, StlOpts, DecomposeMode};

let d = stl(&y, StlOpts::new(12).with_mode(DecomposeMode::Multiplicative))?;
// d.trend in original units; d.seasonal and d.residual are
// dimensionless ratios centred around 1.
// y[i] == d.trend[i] * d.seasonal[i] * d.residual[i]
```

LOESS on its own:

```rust
use gannet::loess;

let smoothed = loess(&y, 0.3, 1)?;  // span = 30%, degree = 1
```

Classical centered-MA decomposition (faster than STL, NaN edges at the
first/last `period/2` positions):

```rust
use gannet::{seasonal_decompose, SeasonalDecomposeOpts};

let d = seasonal_decompose(&y, SeasonalDecomposeOpts::new(12))?;
```

For multi-series workloads, enable the `arrow` feature and use the
batched variants (`stl_batch`, `loess_batch`, `seasonal_decompose_batch`)
— see the [Apache Arrow interop](#apache-arrow-interop) section below.

## Features

- **LOESS** — single-pass tricube-weighted local polynomial smoother
  (degree 0/1/2), parallelised with rayon.
- **STL** — Cleveland 1990 STL with the standard inner-loop, additive and
  multiplicative; supports `seasonal_jump` / `trend_jump` / `low_pass_jump`
  to trade accuracy for speed (Cleveland 1990, §3).
- **seasonal_decompose** — classical centered moving-average decomposition,
  additive and multiplicative, matching statsmodels exactly.
- **MSTL** — STL for several seasonal periods at once (Bandara, Hyndman
  & Bergmeir 2021), returning one seasonal component per period.
- **Detrending and seasonal adjustment** — `Detrender` / `detrend`
  remove a polynomial trend and `Deseasonalizer` / `deseasonalize`
  remove a fixed seasonal pattern. Both put it back onto forecasts.
- **Gap filling** — `forward_fill`, `backward_fill`, and
  `linear_interpolate` for missing values.
- **Moving averages** — `sma`, a centred simple moving average that
  uses the 2×m form for even windows, and `ewma`, the one-sided
  exponentially weighted moving average.
- **Theta** — `theta` and `dynamic_theta`, the Theta method and its
  dynamic variant (Fiorucci et al. 2016), with optional seasonal
  adjustment and prediction intervals.
- **Croston** — `croston` for intermittent demand, in the classic,
  Syntetos-Boylan (SBA), and Teunter-Syntetos-Babai (TSB) forms.
- **STL forecasting** — `stl_forecast` pairs an STL decomposition with
  any forecaster (ARIMA, exponential smoothing, Theta, drift) and puts
  the seasonal pattern back onto its forecasts.
- **ARIMA / SARIMA / ARIMAX** — full ARIMA(p, d, q) and seasonal
  SARIMA(p, d, q)(P, D, Q)[m] with optional exogenous regressors;
  three estimation paths (CSS, Kalman MLE, CSS-ML), point forecasts,
  Gaussian prediction intervals, and AIC / AICc / BIC.
- **`auto_arima`** — Hyndman-Khandakar stepwise model selection with
  KPSS-driven non-seasonal differencing, strength-of-seasonality
  driven seasonal differencing, and AICc as the search criterion.
- **Diagnostics** — Ljung-Box test for serial correlation in residuals;
  KPSS test for level / trend stationarity (used by `auto_arima`).
- **Holt-Winters** — additive and multiplicative exponential smoothing
  with caller-supplied α, β, γ (`holt_winters`) or with the parameters
  estimated by least squares (`auto_holt_winters`).
- **Baselines** — `naive`, `seasonal_naive`, `drift`, and
  `historic_average`, with prediction intervals. The forecasts every
  other model has to beat.
- **Backtesting** — `backtest` refits any forecaster on each
  cross-validation fold and scores it, by fold or by horizon.
  `coverage` and `winkler_score` check prediction intervals, and
  `r2_score` scores regressions.
- **Linear regression** — `linear_regression` (OLS, with standard
  errors and p-values), `ridge`, and `lasso`, all with `predict`.
  `lag_regression` regresses a series on its own lags, with optional
  rolling means, trend, seasonal dummies, Fourier terms, and outside
  regressors, and forecasts recursively with intervals.
- **Transforms** — `center`, `standardize`, `min_max_scale`,
  `robust_scale`, `quantile_transform`, `box_cox`, `yeo_johnson`,
  `difference`, and `seasonal_difference`, each with a fitted type
  (`StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `QuantileTransformer`, `BoxCox`, `YeoJohnson`, `Differencer`,
  `SeasonalDifferencer`) that inverts the transform. The
  three reductions go through hand-rolled `core::arch` SIMD with
  runtime ISA dispatch (AVX2 + FMA on x86_64, NEON on aarch64).
- **catch22 / catch24** — the 22-feature canonical time-series feature
  set of Lubba et al. 2019 (`catch22`), plus the two `catch24` extras
  (`DN_Mean`, `DN_Spread_Std`). Verified bit-for-bit against
  [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22)
  (the canonical C implementation) at `~1e-6` relative tolerance.
  One FFT-based autocorrelation pass is shared across six features;
  the 22-way fan-out is parallelised with rayon. `catch22_batch` runs
  many series one per thread, and `Catch22` with the `Feature` enum
  computes a chosen subset without paying for the rest.
- **Apache Arrow interop** (optional, `arrow` feature) — thin adapters so
  the same routines accept `Float64Array` / `RecordBatch` and return
  Arrow outputs.
- **Polars interop** (optional, `polars` feature) — thin adapters so the
  same routines accept Polars `Series` / `DataFrame` and return Polars
  outputs. When combined with `arrow`, `loess_batch` routes through the
  shared SIMD kernel.

## Apache Arrow interop

Enable the `arrow` feature:

```toml
gannet = { version = "...", features = ["arrow"] }
```

```rust
use gannet::arrow_compat;
use gannet::StlOpts;

let smoothed = arrow_compat::loess(&series, 0.3, 1)?;
let decomp   = arrow_compat::stl(&series, StlOpts::new(12))?;
// decomp is a RecordBatch with `trend | seasonal | residual` columns —
// drop straight into Polars, DataFusion, or DuckDB.
```

### Batched (multi-column) variants

`loess_batch`, `stl_batch`, and `seasonal_decompose_batch` apply the same
operation to every column of a `RecordBatch` in parallel (rayon over
columns), preserving the input schema:

```rust
use gannet::arrow_compat;
use gannet::StlOpts;

// stocks: a RecordBatch with one Float64 column per ticker
let trends = arrow_compat::stl_batch(&stocks, StlOpts::new(252))?.trend;
// trends has the SAME schema as stocks — column `AAPL` is AAPL's trend.

let smoothed = arrow_compat::loess_batch(&stocks, 0.3, 1)?;
```

`stl_batch` and `seasonal_decompose_batch` return a `DecompositionBatch`
with three `RecordBatch`es (`trend`, `seasonal`, `residual`), each
sharing the input schema. Validation runs up front for the whole batch
— any column with the wrong type or any null fails fast before compute
starts.

Inputs must be `Float64`; any null returns `ArrowError::HasNulls` rather
than silently substituting. Use `arrow::compute::filter` or Polars'
`drop_nulls` upstream for statsmodels-style `missing='drop'` semantics.

The feature is off by default; users without it see zero impact on
compile time, binary size, or dependency graph.

## Polars interop

Enable the `polars` feature:

```toml
gannet = { version = "...", features = ["polars"] }
```

```rust
use gannet::polars_compat;
use gannet::{StlOpts, Missing};
use polars::prelude::*;

let y_series: Series = /* ... */;

let smoothed: Series = polars_compat::loess(&y_series, 0.3, 1, Missing::Error)?;
let decomp = polars_compat::stl(&y_series, StlOpts::new(12))?;
// decomp.trend, decomp.seasonal, decomp.residual are each a Series of
// length s.len() (PolarsDecomposition struct).
```

Multi-series workloads use `loess_batch` / `stl_batch` /
`seasonal_decompose_batch`, taking a `DataFrame` and preserving its
column schema:

```rust
// prices: a DataFrame with one Float64 column per ticker
let trends = polars_compat::stl_batch(&prices, StlOpts::new(252))?.trend;
// trends has the same schema as prices — column "AAPL" is AAPL's trend.

let smoothed = polars_compat::loess_batch(&prices, 0.3, 1, Missing::Error)?;
```

`stl` and `seasonal_decompose` return a `PolarsDecomposition` with
three `Series` fields (`trend`, `seasonal`, `residual`) of length
`s.len()`. The batched variants `stl_batch` and
`seasonal_decompose_batch` return a `PolarsDecompositionBatch` with
three `DataFrame`s (`trend`, `seasonal`, `residual`), each sharing the
input schema.

Validation runs up front: input columns must be `Float64`. By default
any Polars null returns `PolarsCompatError::HasNulls`. To linearly fill
nulls instead, pass `Missing::Interpolate` — for `stl` /
`seasonal_decompose` it is set with `.with_missing(...)` on the options, for `loess` /
`loess_batch` it's a function parameter:

```rust
use gannet::{StlOpts, Missing};

// STL: per-opts
let d = polars_compat::stl(
    &y_with_nulls,
    StlOpts::new(12).with_missing(Missing::Interpolate),
)?;
// trend / seasonal are finite everywhere; residual is NaN at the rows
// that were originally null (so callers can still see which rows the
// decomposition imputed).

// LOESS: per-call
let smoothed = polars_compat::loess(&y_with_nulls, 0.3, 1, Missing::Interpolate)?;
// Every output value is finite — there's no residual concept for
// LOESS, so the smoother just sees a linearly-filled input.

// Batched variants too:
let smoothed_df = polars_compat::loess_batch(&prices_with_gaps, 0.3, 1, Missing::Interpolate)?;
let decomp = polars_compat::stl_batch(
    &prices_with_gaps,
    StlOpts::new(252).with_missing(Missing::Interpolate),
)?;
```

When both `polars` and `arrow` features are on, `loess_batch` routes
through the shared SIMD batched-LOESS kernel; with just `polars`, it
falls back to rayon-over-columns scalar LOESS.

## statsmodels parity

Every numerical routine has a parity test against statsmodels — see
`tests/golden/`. Goldens are regenerated by
`python3 tests/golden/generate.py` and committed to the repo so cargo test
runs without Python.

| Module | Tolerance vs statsmodels |
| --- | --- |
| `seasonal_decompose` (additive, multiplicative) | 1e-12 |
| `loess` (degree 1) vs `statsmodels.nonparametric.lowess(it=0)` | ≤ 0.04 abs |
| `stl` — reconstruction identity (`y = T+S+R` or `y = T·S·R`) | 1e-10 |
| `stl` — components vs `statsmodels.STL(robust=False)` | a few units abs |

`stl` shares Cleveland's algorithm with statsmodels but differs in low-level
LOESS internals, so component-wise drift is on the order of a few units on
AirPassengers. The reconstruction identity is checked tightly and is
independent of statsmodels.

## Benchmarks

Wall-clock per call, median of warmed runs, on **Apple M2 Pro / macOS**
(rustc 1.95, statsmodels 0.14.6, numpy 2.4.4, scipy 1.17.1, R 4.6).

R is `stats::stl()` / `lowess()` / `decompose()` with the jump/delta
approximations disabled (`s.jump = t.jump = l.jump = 1`, `delta = 0`)
so we're comparing per-point fits in both directions.

**Highlights** — milliseconds per call, lower is better, fastest **bolded**.

Single-series, large n:

| Operation | size | gannet | statsmodels / pycatch22 | R 4.6 |
| --- | --- | ---: | ---: | ---: |
| LOESS                  | n=5 000              | **7.9** | 79.6 | 40.1 |
| STL                    | n=2 880, period=24   | **1.7** | 11.7 |  2.4 |
| seasonal_decompose     | n=2 880              | **0.02** |  0.22 |  1.19 |
| ARIMA(1,1,1) MLE       | n=2 880              | **12.1** | 57.2 | – |
| SARIMA airline MLE     | n=288, m=12          | **125.7** | 285.6 | – |
| catch24                | n=5 000              | **0.6** | 27.4 (pycatch22) ≈ 26.6 (canonical C) | – |
| catch24                | n=100 000            | **10.5** | 3 035 (pycatch22) ≈ 3 007 (canonical C) | – |

Batched, 50 series at a time:

| Operation | size | gannet | statsmodels loop | R loop |
| --- | --- | ---: | ---: | ---: |
| `stl_batch`                | 50 × n=2 880  | **30.5** |   574 |   122 |
| `loess_batch` (simd)       | 50 × n=5 000  | **36.6** |  3 914 |  2 016 |
| `seasonal_decompose_batch` | 50 × n=2 880  |  **0.47** |    11.0 |    59.3 |

R's stl/lowess Fortran beats statsmodels' Python port by 2–27× single-
series; statsmodels' `seasonal_decompose` beats R's `decompose()` by
5–6×. gannet wins both at large n and dominates the multi-series
workloads (R and statsmodels have no native batched form).

Full tables below.

| Operation | Size | gannet | statsmodels | R 4.6 |
| --- | --- | ---: | ---: | ---: |
| LOESS (deg=1, span=0.3)   | n=100              | 0.034 ms | 0.558 ms |    0.021 ms |
| LOESS (deg=1, span=0.3)   | n=1 000            | 0.528 ms | 7.547 ms |    1.652 ms |
| LOESS (deg=1, span=0.3)   | n=5 000            | 7.903 ms | 79.613 ms |  40.113 ms |
| STL                       | n=144,  period=12  | 0.176 ms | 0.316 ms |    0.111 ms |
| STL                       | n=720,  period=12  | 0.653 ms | 1.602 ms |    0.356 ms |
| STL                       | n=2 880, period=24 | 1.723 ms | 11.669 ms |   2.397 ms |
| seasonal_decompose (+)    | n=144,  period=12  | 0.001 ms | 0.117 ms |    0.578 ms |
| seasonal_decompose (+)    | n=720,  period=12  | 0.004 ms | 0.121 ms |    0.704 ms |
| seasonal_decompose (+)    | n=2 880, period=24 | 0.024 ms | 0.223 ms |    1.194 ms |
| seasonal_decompose (×)    | n=144,  period=12  | 0.001 ms | 0.120 ms |    0.562 ms |
| seasonal_decompose (×)    | n=720,  period=12  | 0.005 ms | 0.129 ms |    0.678 ms |
| seasonal_decompose (×)    | n=2 880, period=24 | 0.024 ms | 0.227 ms |    1.108 ms |

### catch22 / catch24 vs pycatch22 vs canonical C

`gannet::transforms::features::catch22::catch24(&y)` (22 catch22 features + `DN_Mean` +
`DN_Spread_Std`) versus
[`pycatch22.catch22_all(y, catch24=True)`](https://github.com/DynamicsAndNeuralSystems/pycatch22)
versus the upstream
[catch22 C kernel](https://github.com/DynamicsAndNeuralSystems/catch22)
built locally with `gcc -O3`. Same Gaussian inputs in all three columns
(xorshift64 + Box–Muller, identical seeds). Reproduce with
`cargo run --release --example bench_catch22`,
`python3 tests/golden/bench_catch22_pycatch22.py`, and the harness in
[`benchmarks/catch22_c/`](benchmarks/catch22_c/).

| n        | gannet | canonical C | pycatch22 | rust speedup vs C |
| ---:     |       ---: |        ---: |      ---: |              ---: |
| 200      |   0.075 ms |    0.466 ms |  0.449 ms |              6.2× |
| 1 000    |   0.139 ms |    2.311 ms |  2.524 ms |             16.6× |
| 5 000    |   0.629 ms |   26.571 ms | 27.411 ms |             42.2× |
| 20 000   |   2.050 ms |  202.577 ms |  205.4 ms |             98.8× |
| 50 000   |   6.670 ms |  860.885 ms |  879.9 ms |            129.1× |
| 100 000  |  10.520 ms | 3 006.954 ms | 3 035 ms |            285.8× |

`pycatch22` and the bare C kernel agree to within noise — the Python
wrapper's overhead is negligible, so the speedup is genuine
kernel-vs-kernel, not a Python-overhead artifact. The C reference scales
superlinearly at large n (≈3.5× slower for 2× data at n=100k vs 50k);
ours stays close to linear (≈1.6× for the same step), which is why the
gap widens with n.

The 22 features fan out across `rayon` workers; one FFT-based
autocorrelation pass is shared by 6 of them; a single
[order-statistic Fenwick tree](src/features/catch22/features.rs)
replaces the O(n_thresh × N) outlier-threshold scan in
`DN_OutlierInclude` with O((N + n_thresh) log N). At n=20 000 this
matches the polars-timeseries plugin benchmark (~113× over pycatch22)
since polars-timeseries delegates to this crate.

### ARIMA / SARIMA

Three estimation methods are exposed via `ArimaOpts.method`:

- **CSS** — Conditional Sum of Squares (default). Skips the Kalman filter
  entirely; minimises squared one-step prediction errors with the
  recursion conditioned on zero pre-sample innovations.
- **MLE** — Exact Gaussian likelihood via Kalman filter on a Harvey 1989
  state-space form. Same objective as statsmodels' `SARIMAX.fit()`.
- **CSS-ML** — CSS for initial values, then MLE refinement. R's
  `arima(method = "CSS-ML")` default.

statsmodels' SARIMAX has no plain-CSS option; everything goes through
Kalman + L-BFGS. R's `stats::arima` defaults to CSS-ML (CSS for
starting values, then exact MLE via Kalman). So the strict
like-for-like cells are **rust CSS-ML vs R arima** and **rust MLE vs
statsmodels SARIMAX**; CSS is reported separately because it's a
different (faster, slightly less efficient at finite n) estimator.

| Workload | n | rust CSS | rust MLE | rust CSS-ML | R arima | statsmodels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA(1,0,0) | 144   | **0.06** |  0.41  |  0.35  |   1.12 |   5.06 |
| ARIMA(1,0,0) | 720   | **0.28** |  0.96  |  0.93  |   2.22 |  14.71 |
| ARIMA(1,0,0) | 2 880 | **0.85** |  3.47  |  3.66  |   4.84 |  44.86 |
| ARIMA(0,0,1) | 144   | **0.08** |  0.24  |  0.27  |   1.11 |   5.45 |
| ARIMA(0,0,1) | 720   | **0.39** |  1.04  |  1.24  |   2.50 |  17.97 |
| ARIMA(0,0,1) | 2 880 | **1.58** |  4.23  |  4.91  |   7.76 |  56.16 |
| ARIMA(1,0,1) | 144   | **0.18** |  0.52  |  0.62  |   1.69 |   7.95 |
| ARIMA(1,0,1) | 720   | **0.81** |  2.19  |  2.72  |   4.11 |  22.61 |
| ARIMA(1,0,1) | 2 880 | **3.16** |  8.93  | 10.38  |  16.23 |  76.93 |
| ARIMA(0,1,1) | 144   | **0.08** |  0.23  |  0.25  |   0.37 |   3.70 |
| ARIMA(0,1,1) | 720   | **0.39** |  1.00  |  1.24  |   1.06 |  10.43 |
| ARIMA(0,1,1) | 2 880 | **1.58** |  4.01  |  4.63  |   2.25 |  27.75 |
| ARIMA(1,1,1) | 144   | **0.20** |  0.61  |  0.68  |  13.28 |   7.42 |
| ARIMA(1,1,1) | 720   | **0.90** |  2.30  |  3.03  |   4.47 |  17.23 |
| ARIMA(1,1,1) | 2 880 | **3.49** |  9.50  | 11.48  |   9.53 |  57.21 |
| SARIMA(0,1,1)(0,1,1)[12] | 144 | **1.17** |  **7.12** |  **6.56** |  16.24 | 214.37 |
| SARIMA(0,1,1)(0,1,1)[12] | 288 | **2.33** |  **7.64** |  **6.74** |  31.63 | 285.61 |

(All times in ms, median of 3–50 iters.) Rust numbers include both
the per-fit standard-error pass (Hessian + inversion of the natural-
space NLL — same convention as R's `var.coef`) and the Kalman pass
that produces one-step-ahead `fitted` values. The Kalman filter and
its gradient propagation now exploit the ARMA companion-form
structure of `T` (column 0 + super-diagonal shift) — every step of
`T·X·Tᵀ`, `T·X`, and `T·v` runs in O(r²) instead of O(r³), which
cut the SARIMA times roughly **5×** and pulled non-seasonal MLE down
~30 % as well.

**gannet CSS-ML vs R arima** (both Kalman MLE with CSS seeds):
gannet is **1.5–3× faster** on non-seasonal models and **2.5-4.7×
faster on SARIMA** (6.6 ms vs 16.2 ms at n=144; 6.7 ms vs 31.6 ms at
n=288). The companion-form structure-aware Kalman kernel + analytic
gradient (with branch-free hot loops and no per-step allocation)
beat R's Fortran reference implementation across the board.

**gannet MLE vs statsmodels SARIMAX** (same Gaussian Kalman
objective, both default-optimised): gannet is **3–18× faster**
across every workload.

**CSS path** (different objective — faster, slightly less efficient
at finite n): **3–410× faster** than the references, with the biggest
multiplier on SARIMA at long horizons.

R wins one cell strictly (ARIMA(0,1,1) n=2880, where its IMA(1,1)
fast path is essentially free), and beats us on SARIMA where the
optimizer choice matters more than the kernel speed. Everywhere else,
gannet is at least competitive and usually faster.

Reproduce with:

```sh
cargo run --release --example bench_arima
python3 tests/golden/bench_arima_statsmodels.py
Rscript tests/golden/bench_arima_r.R
```

#### auto_arima vs pmdarima

For *automated* model selection — `auto_arima(y)` / `pm.auto_arima(y)`
end-to-end — the relevant comparison is how long it takes to go from
raw series to a fitted model. Both implementations run the
Hyndman-Khandakar stepwise search; the difference is per-candidate fit
cost.

| Workload | n | rust CSS (default) | rust MLE | pmdarima |
| --- | ---: | ---: | ---: | ---: |
| auto_arima                      | 144   |    **6.6** |       96.3 |    105.5 |
| auto_arima                      | 720   |   **97.4** |    7 019.4 |    633.8 |
| auto_arima                      | 2 880 |  **255.3** |    8 248.6 |  1 410.5 |
| auto_arima [m=12 airline model] | 144   |  **102.3** |  174 530.6 | 25 848.3 |
| auto_arima [m=12 airline model] | 288   |  **134.7** |  374 913.1 | 70 536.5 |

(All times in ms, median of 1–10 iters. The 6-minute rust MLE cell at
airline n=288 is honest: our Nelder-Mead × iterative Lyapunov ×
stepwise candidates is a slow inner triple on a 13-dimensional state
space.)

- **gannet CSS (default) vs pmdarima**: gannet is **6–525×
  faster** end-to-end on `auto_arima`, with the biggest multiplier on
  seasonal models (where pmdarima fits ~50 SARIMAX candidates each at
  ~1 s).
- **gannet MLE vs pmdarima** (same Gaussian Kalman objective):
  pmdarima wins. Our Nelder-Mead optimiser is slower than scipy's
  L-BFGS-B once the parameter space gets non-trivial. A
  strong-Wolfe-L-BFGS port is the natural fix; see Roadmap.

Reproduce with:

```sh
cargo run --release --example bench_auto_arima
python3 tests/golden/bench_auto_arima_pmdarima.py
```

#### Scaling: ARIMA(1, 1, 1) from n=10⁴ to n=10⁷

How does each implementation scale as the series gets longer? One
fit per cell, no warmup, ARIMA(1, 1, 1) with `φ = 0.5`, `θ = -0.3`,
drift `= 0.1`.

| n | rust CSS | rust CSS-ML | rust MLE | R arima | statsmodels |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 000      |   **0.010 s** | 0.072 s |  0.043 s |   0.038 s |   0.250 s |
| 100 000     |   **0.069 s** | 0.518 s |  0.422 s |   0.143 s |   2.080 s |
| 1 000 000   |   **0.710 s** | 6.046 s |  5.385 s |   1.394 s |  20.355 s |
| 10 000 000  |   **9.819 s** |    —    |     —    |  13.777 s | 204.011 s |

Throughput, in µs per data point (constant means linear scaling):

| n | rust CSS | rust CSS-ML | rust MLE | R arima | statsmodels |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 000      | 1.05 |  7.17  |  4.32 |  3.85 | 25.04 |
| 100 000     | 0.69 |  5.18  |  4.22 |  1.43 | 20.80 |
| 1 000 000   | 0.71 |  6.05  |  5.39 |  1.39 | 20.35 |
| 10 000 000  | 0.98 |   —    |   —   |  1.38 | 20.40 |

Everything is **O(n)** as expected — Kalman filters and CSS recursions
all touch each point a constant number of times. What varies is the
constant:

- **gannet CSS** wins overall at ~0.7-1.0 µs/pt — it skips the
  Kalman filter entirely.
- **R `stats::arima`** is the standout at ~1.4 µs/pt for the Kalman
  MLE objective: mature Fortran/C, decades of tuning. We lose to R by
  ~4× on the like-for-like CSS-ML / MLE columns.
- **statsmodels SARIMAX** is ~15× slower than R per point. The
  hot-path Kalman filter is Cython, but each L-BFGS optim step pays
  Python wrapping overhead that compounds at large n.
- **gannet MLE / CSS-ML at n=10⁷** would project to ~50-70 s
  (linear extrapolation); we skip them in the script because they're
  not interesting numbers — the time is dominated by Nelder-Mead
  iterations, not by the per-point cost.

Closing the CSS-ML / MLE column to match R's per-fit constant needs
a strong-Wolfe L-BFGS — see the Roadmap section below for why
backtracking-Armijo L-BFGS isn't enough on the Kalman likelihood
surface.

Reproduce with:

```sh
cargo run --release --example bench_scaling
Rscript tests/golden/bench_scaling_r.R
python3 tests/golden/bench_scaling_statsmodels.py
```

### Transforms — `min_max_scale` from n=10⁴ to n=10⁹

The SIMD transforms scale linearly until DRAM bandwidth takes over. One
fit per cell, uniform-random doubles, single-threaded — the AVX2 + FMA
kernel runs four lanes wide on the M2 Pro.

| n | gannet | R 4.6 | rust speedup |
| ---: | ---: | ---: | ---: |
| 10 000        |     0.02 ms |       0.14 ms |     7× |
| 100 000       |     0.20 ms |       2.59 ms |    13× |
| 1 000 000     |     1.93 ms |      12.85 ms |     7× |
| 10 000 000    |    14.54 ms |     154.42 ms |    11× |
| 100 000 000   |   108.54 ms |   1 763.33 ms |    16× |
| 500 000 000   | 2 694.26 ms |  13 352.94 ms |     5× |
| 1 000 000 000 |   20.83 s   |     86.24 s   |     4× |

Throughput in ns per element (constant means linear scaling):

| n | gannet | R 4.6 |
| ---: | ---: | ---: |
| 10 000      |  1.96 | 13.90 |
| 100 000     |  1.98 | 25.92 |
| 1 000 000   |  1.93 | 12.85 |
| 10 000 000  |  1.45 | 15.44 |
| 100 000 000 |  1.09 | 17.63 |
| 500 000 000 |  5.39 | 26.71 |
| 1 000 000 000 | 20.83 | 86.24 |

Three regimes:

- **n ≤ 10⁸ (compute-bound)**: gannet holds ~1–2 ns/elem — close to
  the theoretical limit of one AVX2 cycle per 4-element chunk. R sits at
  13–18 ns/elem because it makes three passes (`min(x)`, `max(x)`, then
  the rescale expression) and allocates intermediates that scale with
  `n`.
- **n = 10⁸ sweet spot**: 1.09 ns/elem — large enough to amortize the
  fixed dispatch + allocation overhead, small enough that the working
  set stays warm in DRAM.
- **n ≥ 5 × 10⁸ (bandwidth-bound)**: peak resident memory exceeds the
  last-level cache and both implementations slow down per-element.
  gannet stays ~4× ahead because it does **two passes** (fused
  `finite_min_max` + `affine_into`) vs R's three, and writes into a
  single pre-allocated `Vec` rather than allocating fresh result
  vectors at each step.

The 1B run consumed ~16 GB peak resident on a 17 GB box; that's the
practical wall on this hardware. To push to n = 2B+ you need either a
32+ GB machine or a streaming algorithm that doesn't materialize the
output vector.

Reproduce with:

```sh
cargo run --release --example bench_minmax_huge
Rscript -e 'minmax <- function(x) (x - min(x)) / (max(x) - min(x))
            for (n in c(1e4, 1e5, 1e6, 1e7, 1e8, 5e8, 1e9)) {
              x <- runif(n); t0 <- Sys.time(); y <- minmax(x)
              cat(sprintf("%12.0f %10.2f ms\n", n,
                  as.numeric(Sys.time() - t0, units="secs") * 1000))
              rm(x, y); gc(verbose = FALSE)
            }'
```

### Batched (50 series per call)

Decomposing 50 independent series at once. gannet parallelises over
columns with rayon (`arrow_compat::*_batch`, `arrow` feature enabled);
`loess_batch` (degree 0/1) additionally runs through a hand-rolled
`core::arch` cross-column SIMD kernel — AVX2 + FMA on x86_64 (gated on
runtime CPUID detection) or NEON on aarch64, with a per-column scalar
fallback elsewhere.
statsmodels has no native batched form, so the Python column is a
straight Python loop over the same 50 series.

| Operation | Size | gannet `*_batch` | statsmodels loop | R loop |
| --- | --- | ---: | ---: | ---: |
| `stl_batch`                | 50 × n=720,   period=12 |   5.7 ms |    76.2 ms |    18.3 ms |
| `stl_batch`                | 50 × n=1 000, period=12 |   7.7 ms |   105.2 ms |    24.2 ms |
| `stl_batch`                | 50 × n=2 880, period=24 |  30.5 ms |   574.1 ms |   121.8 ms |
| `seasonal_decompose_batch` | 50 × n=720,   period=12 |   0.15 ms |    5.95 ms |    35.6 ms |
| `seasonal_decompose_batch` | 50 × n=1 000, period=12 |   0.18 ms |    5.98 ms |    38.7 ms |
| `seasonal_decompose_batch` | 50 × n=2 880, period=24 |   0.47 ms |    11.0 ms |    59.3 ms |
| `loess_batch`              | 50 × n=1 000, span=0.3  |   1.7 ms |   381.5 ms |    82.0 ms |
| `loess_batch`              | 50 × n=5 000, span=0.3  |  36.6 ms |  3914.1 ms |  2016.2 ms |

Reproduce with:

```sh
cargo run --release --example bench                  # core benches
cargo run --release --features arrow --example bench # + batched (uses core::arch SIMD)
python3 tests/golden/bench_statsmodels.py
Rscript tests/golden/bench_r.R
```

LOESS gains a parallel inner loop. `seasonal_decompose` is an O(n) routine
where Python-side overhead dominates at small n. Batched variants add a
second layer of parallelism (rayon over columns) for multi-series workloads.

**vs R**: R's Fortran inner loops are extremely tight, so R beats us on
small-n single-series (n ≤ ~500 for LOESS, n ≤ ~1500 for STL). Past that
crossover, gannet' rayon parallelism amortizes its overhead and we
overtake — sometimes by a lot at large n. R's `decompose()` has heavy
R-side per-call overhead; we beat it by 50–550× across all sizes.
On batched workloads R has no native form and we lead consistently
(3–4× on `stl_batch`, ~40× on `loess_batch`, ~180× on
`seasonal_decompose_batch`).

### Statistics, diagnostics, evaluation, and smoothing vs Python

The same series (built from one integer generator on both sides) run
through gannet and through the Python library that offers the same
function. Milliseconds per call, median of warmed runs, Apple M2 Pro,
rustc 1.100, statsmodels 0.15.0, SciPy 1.18.1, NumPy 2.5.5, pandas
3.1.2, scikit-learn 1.10.0, sktime 1.3.0, statsforecast 2.1.1,
pmdarima 2.1.1, arch 9.0.0. Rows where gannet loses are bolded.

**stats**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| acf (40 lags) | 1 000 | 0.050 | 0.051 | statsmodels | 1.0× faster |
| pacf (40 lags) | 1 000 | 0.042 | 0.489 | statsmodels | 11.6× faster |
| acf (40 lags) | 10 000 | 0.363 | 0.380 | statsmodels | 1.0× faster |
| pacf (40 lags) | 10 000 | 0.359 | 16.9 | statsmodels | 47.1× faster |
| acf (40 lags) | 100 000 | 3.69 | 4.17 | statsmodels | 1.1× faster |
| pacf (40 lags) | 100 000 | 3.79 | 1 766 | statsmodels | 466.2× faster |
| acf (40 lags) | 1 000 000 | 37.8 | 49.6 | statsmodels | 1.3× faster |
| ccf (40 lags) | 1 000 | 0.034 | 0.084 | statsmodels | 2.4× faster |
| ccf (40 lags) | 10 000 | 0.388 | 0.324 | statsmodels | **1.2× slower** |
| ccf (40 lags) | 100 000 | 3.97 | 3.58 | statsmodels | **1.1× slower** |
| skewness | 1 000 000 | 1.73 | 13.1 | scipy | 7.5× faster |
| kurtosis | 1 000 000 | 1.76 | 12.9 | scipy | 7.3× faster |
| quantiles (0.1, 0.5, 0.9) | 1 000 000 | 15.3 | 11.3 | numpy | **1.4× slower** |
| rolling_mean (window 50) | 1 000 000 | 3.36 | 6.38 | pandas | 1.9× faster |
| rolling_std (window 50) | 1 000 000 | 7.52 | 13.3 | pandas | 1.8× faster |
| rolling_max (window 50) | 1 000 000 | 13.0 | 21.2 | pandas | 1.6× faster |
| rfft | 1 000 000 | 13.3 | 4.73 | numpy | **2.8× slower** |
| rfft | 1 000 000 | 13.3 | 6.98 | scipy | **1.9× slower** |
| welch (nperseg 256) | 1 000 000 | 5.07 | 92.4 | scipy | 18.2× faster |
| periodogram | 100 000 | 1.37 | 5.39 | scipy | 3.9× faster |

**diagnostics**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| ljung_box (20 lags) | 10 000 | 0.188 | 17.2 | statsmodels | 91.5× faster |
| ljung_box (20 lags) | 100 000 | 1.91 | 1 768 | statsmodels | 923.5× faster |
| adf | 1 000 | 2.82 | 7.61 | statsmodels | 2.7× faster |
| kpss | 1 000 | 0.020 | 0.057 | statsmodels | 2.9× faster |
| phillips_perron | 1 000 | 0.023 | 1.15 | arch | 50.1× faster |
| adf | 10 000 | 120 | 173 | statsmodels | 1.4× faster |
| kpss | 10 000 | 0.354 | 0.242 | statsmodels | **1.5× slower** |
| phillips_perron | 10 000 | 0.384 | 4.20 | arch | 10.9× faster |
| adf | 100 000 | 5 744 | 6 346 | statsmodels | 1.1× faster |
| kpss | 100 000 | 6.14 | 3.46 | statsmodels | **1.8× slower** |
| phillips_perron | 100 000 | 6.46 | 47.5 | arch | 7.3× faster |
| zivot_andrews | 500 | 3.54 | 8.42 | statsmodels | 2.4× faster |
| zivot_andrews | 2 000 | 53.8 | 70.1 | statsmodels | 1.3× faster |
| jarque_bera | 100 000 | 0.343 | 2.73 | scipy | 8.0× faster |
| kolmogorov_smirnov | 100 000 | 6.44 | 92.6 | scipy | 14.4× faster |
| lilliefors | 10 000 | 0.614 | 0.414 | statsmodels | **1.5× slower** |
| shapiro_wilk | 5 000 | 0.216 | 0.440 | scipy | 2.0× faster |
| kolmogorov_smirnov | 1 000 | 2.48 | 1.16 | scipy | **2.1× slower** |
| arch_lm (10 lags) | 10 000 | 1.34 | 2.25 | statsmodels | 1.7× faster |
| breusch_pagan (3 regressors) | 10 000 | 0.210 | 1.03 | statsmodels | 4.9× faster |
| white (3 regressors) | 10 000 | 1.13 | 1.81 | statsmodels | 1.6× faster |
| friedman_test (period 12) | 12 000 | 0.125 | 0.547 | scipy | 4.4× faster |
| kruskal_wallis_test (period 12) | 12 000 | 0.177 | 0.938 | scipy | 5.3× faster |
| canova_hansen (period 12) | 1 200 | 5.28 | 1.45 | pmdarima | **3.6× slower** |
| granger_causality (4 lags) | 1 000 | 0.150 | 0.830 | statsmodels | 5.5× faster |
| engle_granger | 1 000 | 2.53 | 12.2 | statsmodels | 4.8× faster |
| johansen (3 series) | 1 000 | 0.090 | 0.618 | statsmodels | 6.9× faster |
| granger_causality (4 lags) | 10 000 | 1.58 | 4.30 | statsmodels | 2.7× faster |
| engle_granger | 10 000 | 110 | 315 | statsmodels | 2.9× faster |
| johansen (3 series) | 10 000 | 0.939 | 2.18 | statsmodels | 2.3× faster |

**evaluation**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| mae | 1 000 000 | 0.860 | 1.17 | scikit-learn | 1.4× faster |
| rmse | 1 000 000 | 0.860 | 1.08 | scikit-learn | 1.3× faster |
| mape | 1 000 000 | 0.875 | 2.02 | scikit-learn | 2.3× faster |
| pinball_loss (q 0.9) | 1 000 000 | 0.861 | 2.99 | scikit-learn | 3.5× faster |
| expanding_window_split (900 folds) | 10 000 | 0.0020 | 0.232 | scikit-learn | 118.4× faster |
| mae | 1 000 000 | 0.860 | 1.18 | sktime | 1.4× faster |
| mase | 1 000 000 | 1.72 | 2.78 | sktime | 1.6× faster |
| expanding_window_split (900 folds) | 10 000 | 0.0020 | 49.9 | sktime | 25 502.3× faster |

**models**

| Operation | n | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| auto_holt_winters (additive, period 12) | 240 | 3.66 | 46.4 | statsmodels | 12.7× faster |
| auto_holt_winters (additive, period 12) | 240 | 3.66 | 19.7 | statsforecast | 5.4× faster |
| auto_holt_winters (additive, period 12) | 2 400 | 18.4 | 296 | statsmodels | 16.1× faster |
| auto_holt_winters (additive, period 12) | 2 400 | 18.4 | 186 | statsforecast | 10.1× faster |
| auto_holt_winters (additive, period 12) | 24 000 | 170 | 2 447 | statsmodels | 14.4× faster |
| auto_holt_winters (additive, period 12) | 24 000 | 170 | 1 902 | statsforecast | 11.2× faster |
| auto_arima | 720 | 4.68 | 526 | statsforecast | 112.4× faster |
| auto_arima | 720 | 4.68 | 3 755 | pmdarima | 801.9× faster |
| auto_arima | 2 880 | 224 | 255 | statsforecast | 1.1× faster |
| auto_arima | 2 880 | 224 | 1 329 | pmdarima | 5.9× faster |
| auto_arima (period 12) | 288 | 100 | 906 | statsforecast | 9.0× faster |
| auto_arima (period 12) | 288 | 100 | 45 151 | pmdarima | 450.3× faster |

Notes on reading this:

- `pacf` and `ljung_box` look lopsided because statsmodels computes a
  full autocovariance without an FFT on those paths, which is quadratic
  in n. `pacf` is timed against `method="ldb"`, the same estimator
  gannet uses.
- gannet's `auto_arima` fits by CSS by default. pmdarima and
  statsforecast fit by maximum likelihood, so they do more work per
  candidate. See the `auto_arima` section above for the MLE comparison.
- `auto_holt_winters` is timed against a fixed additive model in each
  library (`ExponentialSmoothing(...).fit()` and statsforecast's
  `HoltWinters`), not against a search over model forms.
- The splitter rows time building every fold. sktime's splitter does
  index bookkeeping per fold that the others skip.
- Known slow spots: `rfft` (NumPy's pocketfft is faster at this size),
  `canova_hansen`, `kpss` at large n, and the exact
  `kolmogorov_smirnov` p-value at n = 1 000. `adf` at n = 100 000 takes
  seconds in both libraries.

Reproduce with:

```sh
cargo run --release --example bench_stats > gannet.tsv
python3 tests/golden/bench_stats_reference.py gannet.tsv
```

## Roadmap

Things that are known to be missing or suboptimal in the current
code, roughly ordered by user-visible impact:

### ARIMA / SARIMA

- ~~**Optimiser tuning for the MLE path.**~~ Done. Four stages
  total: (1) Nelder-Mead default for the inner CSS / MLE objective;
  (2) strong-Wolfe L-BFGS for the seasonal MLE path
  (`src/models/arima/lbfgs.rs`); (3) analytic Kalman gradient
  (Koopman-style forward sensitivity propagation through the filter,
  with column-0 sparsity of `∂T` exploited so most per-parameter
  contributions are O(r²)); (4) companion-form structure-aware
  kernels (`t_x_tt`, `t_x`, `t_vec`) that exploit
  `T = phi · e_0ᵀ + S` to drop every `T·X·Tᵀ`, `T·X`, and `T·v` from
  O(r³) / O(r²) to one order lower. Net result: gannet is now
  **faster than R's `arima`** on the SARIMA airline model (10.3 ms
  vs 16.2 ms at n=144).
- ~~**Joint ARIMAX MLE.**~~ Done. `arima_with_exog` now fits
  `(β₀, β, φ, Φ, θ, Θ)` jointly against one likelihood, same approach
  R's `arima(xreg=)` and statsmodels' SARIMAX take. Two-stage seed
  (OLS for β, HR for φ/θ) still feeds the optimiser. Cost: ~2× slower
  per fit on non-seasonal, ~3-7× slower on SARIMAX (the optimiser
  now searches over a larger parameter vector). Benefit: tighter σ̂²
  and slightly more accurate β when residual ARMA is strong, matching
  the standard reference implementations.
- ~~**Kalman one-step-ahead predictions for in-sample fitted values.**~~
  Done. `fit.fitted` and `fit.residuals` are now the Kalman filter's
  one-step-ahead predictions and innovations on the centered,
  fully-differenced series (then lifted back to the original scale
  via integration). The diffuse start handles early observations
  naturally — no more zero warm-up — matching what R's `fitted(arima)`
  and statsmodels' `SARIMAX.fittedvalues` return. Applies to all fit
  methods (CSS, MLE, CSS-ML), same convention R uses.
- ~~**Coefficient standard errors.**~~ Done. `ArimaFit` exposes
  `phi_se`, `theta_se`, `seasonal_phi_se`, `seasonal_theta_se`,
  `beta_se`, `intercept_se`. SEs are the square roots of the diagonal
  of the inverse numerical Hessian of the Kalman concentrated
  log-likelihood at the optimum, computed in the *natural* parameter
  space (no PACF reparameterisation) — same convention R's `arima`
  uses (`var.coef` is from the Kalman likelihood regardless of `method`).
  Returns `NaN` when the Hessian fails to be positive definite (rare;
  happens near a stationarity boundary). Cost: ~25-50% on top of the
  fit time itself (one extra `2 n² + 1`-eval Hessian pass per fit).

### Transforms

- **Vectorised transcendentals for `box_cox`.** The SIMD kernels
  cover `center` / `standardize` / `min_max_scale`; `box_cox` stays
  scalar because `core::arch` has no `pow` / `ln` intrinsics. A
  `sleef`-bound variant would unlock another ~3× on the lambda ≠ 0
  path.

### Time-series

- **Multiple seasonalities** (TBATS-style daily + weekly + yearly).
  Currently we model one seasonal period.
- **Non-Gaussian innovations** (Student-t residuals, etc.).
- **GARCH / volatility models.**
- **Multivariate models** (VAR, VARMA).

If any of these would unblock you, open an issue.

## License

MIT OR Apache-2.0.
