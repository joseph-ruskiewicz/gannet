# gannet

Fast time-series analysis and feature extraction in pure Rust,
statsmodels-inspired. LOESS smoothing, STL and classical seasonal
decomposition, ARIMA, Holt-Winters, time-series clustering, and the
catch22 feature set.

## Documentation

- [Gannet skill for coding agents](skills/gannet/SKILL.md) covers Rust, Python and Polars. Install with `npx skills add joseph-ruskiewicz/gannet --skill gannet`.

- **API reference** — <https://docs.rs/gannet>
- **User guide** — <https://gannet-ts.dev/>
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

The [Python examples](gannet-py/README.md#regression-forecasting-and-saved-models)
cover scikit-learn forecasting, pooled series, bootstrap intervals, DTW regression
and saved fits. See the [0.1.5 development benchmarks](benchmarks/release_015/README.md)
for accuracy, timings and reference implementations.

## Quick start

The default build requires Rust 1.88. Use Rust 1.89 or newer for
`neural` because its x86 dependencies use AVX-512 types. The `polars` and
`polars-lazy` features require Rust 1.91 or newer. Building the Python
bindings from source requires Rust 1.95. Prebuilt wheels don't require Rust.

Add the dependency:

```toml
[dependencies]
gannet = "0.1"
```

Everything ships in one crate, and Cargo features choose the parts:

| Feature | Default | Module | What it adds |
| --- | --- | --- | --- |
| `models` | yes | `gannet::models` | ARIMA, Holt-Winters, Theta, STL forecasting, baselines, linear regression, clustering |
| `serde` | no | Fitted transforms and models | Serialize supported fits for trusted snapshots from the same version. Enable `models,serde` for forecasting with defaults disabled. |
| `neural` | no | `gannet::models::neural` | Train DLinear and N-BEATS on CPU with Burn. Enables `models`. [PyTorch comparison](benchmarks/neural/README.md) |
| `catch22` | yes | `gannet::transforms::features::catch22` | The catch22 / catch24 feature set. Pulls in `realfft`. |
| `spectral` | yes | `gannet::stats` | Periodogram, Welch PSD, and FFT helpers. Pulls in `realfft`. |
| `arrow` | no | `gannet::arrow_compat` | Apache Arrow adapters. Turns on `models`. |
| `polars` | no | `gannet::polars_compat` | Polars adapters. Turns on `models`. |
| `polars-lazy` | no | `gannet::polars_compat::GannetExpr` | Lazy transforms, smoothing, gap filling, decomposition, ARIMA forecasts and forecast metrics. Enables `polars` and `models`. |
| `datasets` | no | `gannet::datasets` | Classic series, bike demand, smartphone activity windows and timestamped series and six seeded generators. |

`gannet::transforms` (scalers, power transforms, differencing, LOESS,
and the STL, MSTL, and classical decompositions), the rest of
`gannet::stats` (moments, quantiles, rolling windows, `acf`, `pacf`,
`ccf`, and the DTW, soft-DTW, and shape-based distances), `gannet::metrics` (MAE, RMSE, MAPE, sMAPE, MASE, RMSSE,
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
    let y: Vec<_> = (0..144).map(|i| 10.0 + i as f64 * 0.2 + (i % 12) as f64).collect();

    let d = stl(&y, StlOpts::new(12)).unwrap();
    // d.trend, d.seasonal, d.residual each have length n=144.
    // Reconstruction holds: y[i] == d.trend[i] + d.seasonal[i] + d.residual[i].

    println!("first trend value: {:.2}", d.trend[0]);
    println!("january seasonality: {:.2}", d.seasonal[0]);
}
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

Cluster series by shape, with DTW so that shifted or stretched copies
land together:

```rust
use gannet::stats::Metric;
use gannet::{kmeans, KMeansOpts};

let fit = kmeans(
    &series, // a Vec<Vec<f64>>. Lengths may differ under DTW.
    KMeansOpts::new(3).with_metric(Metric::Dtw { window: Some(10) }).with_n_init(5),
)?;
// fit.labels[i] is the cluster of series i. fit.centroids are DBA averages.
let labels = fit.predict(&new_series)?;
```

## Examples

Run these commands from the repository root. Each command disables the
default features to show the smallest build for that example. Cargo
enables dependencies of the selected feature automatically.

```sh
cargo run --no-default-features --example stationarity
cargo run --no-default-features --features models --example arima_workflow
cargo run --no-default-features --features catch22 --example catch22_features
cargo run --no-default-features --features spectral --example spectral_cycle
cargo run --no-default-features --features datasets --example decomposition
cargo run --no-default-features --features arrow --example arrow_loess
cargo run --no-default-features --features polars --example polars_gaps
cargo run --no-default-features --features polars-lazy --example polars_decomposition
cargo run --no-default-features --features polars-lazy --example polars_forecast
cargo run --no-default-features --features polars-lazy --example polars_metrics
cargo run --no-default-features --features polars-lazy --example polars_transforms
cargo run --no-default-features --features polars-lazy --example polars_time
```

| Required features | [Examples](examples) | What to look for |
| --- | --- | --- |
| None | `stationarity`, `loess_smoothing`, `distances` | Differencing decisions, smoother settings and distances between signals |
| None | `standard_scaler`, `min_max_scaler` | Fit a scaler and invert the transformation |
| `models` | `arima_workflow`, `arimax` | Model diagnostics and external predictors |
| `neural,datasets` | [`bench_neural`](examples/bench_neural.rs), [`ablate_nbeats`](examples/ablate_nbeats.rs) | Compare CPU forecasts and N-BEATS settings |
| `models,datasets` | `clustering` | Group Cylinder–Bell–Funnel signals and inspect the medoids |
| `catch22` | `catch22_features` | Compare fingerprints of four simulated signals |
| `spectral` | [`spectral_cycle`](examples/spectral_cycle.rs) | Recover a 24-hour cycle and check the inverse FFT |
| `datasets` | `decomposition` | Compare classical decomposition and STL on CO2 and AirPassengers |
| `models,datasets` | `holt_winters`, `box_cox_workflow` | Forecast AirPassengers and back-transform prediction intervals |
| `arrow` | [`arrow_loess`](examples/arrow_loess.rs) | Smooth two sensor columns while preserving the record batch schema |
| `polars` | [`polars_gaps`](examples/polars_gaps.rs) | Interpolate a missing reading before exponential smoothing |
| `polars-lazy` | [`polars_decomposition`](examples/polars_decomposition.rs) | Separate daily and weekly demand at each site |
| `polars-lazy` | [`polars_metrics`](examples/polars_metrics.rs) | Score forecasts per store using separate training and test rows |
| `polars-lazy` | [`polars_transforms`](examples/polars_transforms.rs) | Fill gaps, smooth sales and fit a scaler on training rows per store |
| `polars-lazy` | [`polars_time`](examples/polars_time.rs) | Compute daily changes for each store from shuffled observations |
| `polars-lazy` | [`polars_forecast`](examples/polars_forecast.rs) | Forecast three days of demand and read the mean from a struct column |

With default features enabled, `cargo run --features datasets --example holt_winters`
includes both `models` and `datasets`. The `bench_*` examples reproduce the
benchmarks below.

### Time-series classification

With default features, fit one label per univariate series. Both classifiers
return labels in the original encoding and expose sorted `classes()`.

```rust
use gannet::{Catch22Classifier, MiniRocketClassifier};

let x: Vec<Vec<f64>> = (1..=12)
    .map(|i| (0..64).map(|t| (t as f64 * 0.1 * i as f64).sin()).collect())
    .collect();
let labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
let forest = Catch22Classifier::fit(&x, &labels, 100, 42).unwrap();
let rocket = MiniRocketClassifier::fit(&x, &labels, 10_000, 1.0, 42).unwrap();
let query: Vec<_> = (0..64).map(|t| (t as f64 * 0.35).sin()).collect();
let label = forest.predict(&query).unwrap();
let scores = rocket.predict_proba(&query).unwrap();
```

Catch22 uses a seeded random forest and accepts unequal lengths. It needs
both `models` and `catch22`. MiniROCKET uses standardized features and
one-vs-rest ridge regression. It needs `models` and equal lengths of at
least nine. Its softmax scores are uncalibrated.
See the [Python examples](gannet-py/README.md#feature-classifiers).

### Pattern matching and online forecasts

With the default models feature, use `gannet::models::patterns::MiniRocket`
for equal-length series and `gannet::models::patterns::matrix_profile` for
subsequence searches. `gannet::models::OnlineBaseline` accepts one observation
per update and produces point forecasts and intervals for naive, seasonal
naive, drift and historic average models. See the [Python examples](gannet-py/README.md#pattern-discovery-reconciliation-and-forecasting)
and [reference comparisons](benchmarks/fpp/README.md).

### Datasets

With the `datasets` feature, `gannet::datasets` loads 12 regular
series with no file and no network. Each comes with its seasonal
period, frequency, start date, and source:

```rust
let air = gannet::datasets::air_passengers();   // 144 monthly values
let parts = air.stl().unwrap();
```

Use `air.train_test_split(12)?` for a dated holdout. Contiguous slices made
with `air.slice(12..48)?` preserve the start, frequency and aligned predictors.
`air.plot_svg()?` produces a standalone chart. Import
`gannet::datasets::DatasetTable` to export irregular series, panels,
and dated forecasts to Polars or Arrow.

A regular dataset dereferences to the target slice. With the corresponding
optional features, `air.to_polars()?` returns a DataFrame and
`air.to_arrow()?` returns a RecordBatch. Both include `date`, `y` and
any named predictors in observation order.

The *Forecasting: Principles and Practice* loaders include `ausbeer`,
`a10`, `elecequip`, `gasoline`, `uschange` and `elecdemand`. The last two
include predictor matrices. `datasets::tourism()` returns 304 series keyed by
state, region and purpose. See [data sources](src/datasets/data/SOURCES.md).

`co2`, `sunspots`, `lynx` and `nile` load the same way as `air_passengers`.

`datasets::cbf(n_per_class, seed)` generates the labeled
Cylinder-Bell-Funnel set for clustering.

For irregular observations use `datasets::old_faithful()`, `online_retail()`,
`bike_sharing_hourly()`, `co2_observed()` or `irregular_sampling(120, 7)?`.
Pass the resulting `TimedSeries` to `gannet::loess_timed(&d.values, &d.timestamps, 0.12, 1)?`.
Use `loess_timed_at` for one query time. Both expect strictly increasing numeric times.

`bike_sharing()` provides 731 daily rental counts with 11 predictors.
`human_activity(Split::Train)` and `human_activity(Split::Test)` load
a balanced sample of smartphone sensor windows from separate subjects.
See the [UCI data attribution and CC BY 4.0 license](src/datasets/data/UCI.md).
The seeded generators `anomalies`, `change_points`, `intermittent_demand`
and `hierarchical_sales` provide labeled events, known shifts, sparse
orders and reconciled store sales. See the [Datasets chapter](https://gannet-ts.dev/datasets.html).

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
  SARIMA(p, d, q)(P, D, Q)[m] with optional predictors;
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
- [Forecasting workflows](src/models/workflow.rs) use `compare_models`
  and `parameter_grid` for rolling model selection. `WorkflowFit`
  combines models, reverses pipeline transforms and calibrates
  conformal intervals. It implements `Forecaster` for use in backtests.
  See the [NumPy and Polars examples](gannet-py/README.md#model-comparison-and-search).
- **Linear regression** — `linear_regression` (OLS, with standard
  errors and p-values), `ridge`, and `lasso`, all with `predict`.
  `lag_regression` regresses a series on its own lags, with optional
  rolling means, trend, seasonal dummies, Fourier terms, and outside
  regressors, and forecasts recursively with intervals. It implements
  `TryForecaster`, as does every existing `Forecaster`. Use `backtest`
  for lags alone or `backtest_with_predictors` for known future inputs.
  ARIMA and lag regression take one finite slice per predictor. Supply
  future slices in training order with one value per step. Backtests
  validate the full predictor history, including lag and gap rows.
- `auto_ets` selects smoothing models by AICc. `multi_step` forecasts
  observed lags with direct or multi-output regression.
- `anomaly_scores` and `detect_anomalies` support Hampel, rolling
  Z-scores, global MAD and robust STL residuals. `change_points`
  finds mean shifts with PELT or binary segmentation.
- `DtwKnn` classifies unequal-length series with uniform or
  inverse-distance votes. See the [worked examples](gannet-py/README.md#autoets-and-multi-step-regression).
- **Clustering** — `kmeans` under Euclidean, DTW (with DTW barycenter
  averaging), or soft-DTW. `kshape` for shapes that differ by shift and
  scale, and `kmedoids` (PAM with FasterPAM swaps) under any distance.
  Every fit has `predict` for new series. The barycenters (`dba`,
  `soft_dtw_barycenter`, `shape_extraction`) are public, and
  `silhouette_score` and `adjusted_rand_index` score the result. Seeded,
  with results that don't depend on the thread count.
- **Elastic distances** — `dtw` (with a Sakoe-Chiba window and the
  alignment path), `soft_dtw` and its divergence, the shape-based
  distance `sbd` (FFT, with the best shift), the `lb_keogh` lower
  bound, and parallel `pairwise_distances` / `cross_distances`.
- **Transforms** — `center`, `standardize`, `min_max_scale`,
  `robust_scale`, `quantile_transform`, `box_cox`, `yeo_johnson`,
  `difference`, and `seasonal_difference`, each with a fitted type
  (`StandardScaler`, `MinMaxScaler`, `RobustScaler`,
  `QuantileTransformer`, `BoxCox`, `YeoJohnson`, `Differencer`,
  `SeasonalDifferencer`) that inverts the transform. The
  three reductions go through hand-rolled `core::arch` SIMD with
  runtime AVX2 and FMA detection on x86_64 and compile-time NEON
  selection on aarch64.
- **catch22 / catch24** — the 22-feature canonical time-series feature
  set of Lubba et al. 2019 (`catch22`), plus the two `catch24` extras
  (`DN_mean`, `DN_Spread_std`). Checked against
  [pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22)
  1.0.2 and its C reference. Gannet 0.1.3 uses v1.0 names, order,
  calculations and masks. Recompute vectors stored by Gannet 0.1.2 and earlier.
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
gannet = { version = "0.1", features = ["arrow"] }
arrow = { version = "59", default-features = false }
```

```rust
use gannet::arrow_compat;
use gannet::StlOpts;

let series = arrow::array::Float64Array::from_iter_values(
    (0..72).map(|i| 10.0 + (i % 12) as f64),
);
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
gannet = { version = "0.1", features = ["polars"] }
polars = { version = "0.54", default-features = false }
```

```rust
use gannet::polars_compat;
use gannet::{StlOpts, Missing};
use polars::prelude::*;

let y_series = Series::new("sales".into(), (0..72).map(|i| 10.0 + (i % 12) as f64).collect::<Vec<_>>());

let smoothed: Series = polars_compat::loess(&y_series, 0.3, 1, Missing::Error)?;
let decomp = polars_compat::stl(&y_series, StlOpts::new(12))?;
// decomp.trend, decomp.seasonal, decomp.residual are each a Series of
// length y_series.len() (PolarsDecomposition struct).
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

### Lazy decomposition and forecasting

With `polars-lazy`, use `.stl(...)` for one period, `.mstl(...)` for
multiple periods, or `.seasonal_decompose(...)` for classical decomposition.
For hourly observations ordered by time within each site, this window
keeps the original row order and fits each site separately.

```rust
use gannet::{MstlOpts, polars_compat::GannetExpr};
use polars::prelude::*;

let parts = col("demand")
    .mstl(MstlOpts::new(&[24, 168]))
    .over([col("site")])?
    .alias("parts");
let out = history.lazy().with_column(parts).collect()?;
```

The `parts` struct contains `trend`, `seasonal_24`, `seasonal_168` and
`residual`. For one list per site, put the decomposition directly inside
`.group_by([col("site")]).agg(...)` and omit `.over(...)`.

For a lazy query, enable `polars-lazy` and import `gannet::polars_compat::GannetExpr`.
Use `col("sales").by(col("day")).every("1d").difference(1)` to
compute daily changes in time order and return them on the original rows.
`by` sorts within groups. `every` checks Date or Datetime spacing and
rejects duplicate or missing timestamps. See the [grouped example](examples/polars_time.rs).

The [forecast example](examples/polars_forecast.rs)
uses `select` to produce one row per forecast step. Each struct contains
`step`, `mean`, `lower` and `upper`.

```toml
[dependencies]
gannet = { version = "0.1", default-features = false, features = ["polars-lazy"] }
polars = { version = "0.54", default-features = false, features = ["lazy", "dtype-struct"] }
```

### Lazy transforms and smoothing

Use `col("sales").forward_fill().ewma(0.5).over([col("store")])?`
to fill gaps and smooth each store's sales in time order. The
[worked example](examples/polars_transforms.rs) also shows how to fit a
scaler on training rows and apply it to held-out observations.

### Forecast metrics in lazy queries

With `polars-lazy`, call a metric on the actual observations. Each
expression returns one Float64 per group. For example, given a frame
of forecasts and their 95% prediction intervals, score each store with

```rust
use gannet::polars_compat::GannetExpr;
use polars::prelude::*;

let scores = forecasts.lazy().group_by([col("store")]).agg([
    col("actual").rmse(col("forecast")),
    col("actual").smape(col("forecast")),
    col("actual").coverage(col("lower"), col("upper")),
    col("actual").winkler_score(col("lower"), col("upper"), 95.0),
]).collect()?;
```

Coverage is a fraction from 0 to 1. The lazy Winkler expression takes
a percentage such as `95.0`. The [Polars guide](https://gannet-ts.dev/polars.html#forecast-metrics)
lists all eleven metrics and shows how to use separate training rows for
MASE and RMSSE.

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

## Property tests

Run `cargo test --test properties` to check metric bounds, reversible
transforms, additive and multiplicative STL reconstruction, and window
splits on generated inputs. The `models` feature adds forecast checks,
and `spectral` adds real FFT round trips.

For a longer run, use `PROPTEST_CASES=4096 cargo test --test properties`.
If an integration property fails, proptest saves the seed in `tests/properties.regressions`.
Commit that file with the fix so future runs replay the failing case.

## SIMD and unsafe code

Run `cargo test --features arrow --lib -- simd stats::spectral` on both
x86_64 and aarch64. The tests exercise the backend selected on that host.
Scaling, catch22 and batched LOESS use AVX2 with FMA when both are
available on x86_64. The native FFT uses scalar code on x86_64. All four
use NEON on aarch64 targets that enable it and have portable fallbacks.

| Kernel | Safety checks |
| --- | --- |
| Scaling | Full lane arrays for loads and stores, scalar tails, guard values around offset outputs |
| catch22 | Two NEON loads per four-value block, including shifted slices for first differences |
| Batched LOESS | Checked allocation size, zero-padded column groups, disjoint output slices per worker |
| Native FFT | Compile-time complex layout checks, validated leaf offsets and radix lengths, guarded round trips with reused scratch space |

Both crates deny implicit unsafe operations inside unsafe functions.
Clippy requires a safety comment for each unsafe block. When changing a
kernel, document how the caller satisfies CPU and memory requirements.

To run the focused tests under AddressSanitizer on Apple silicon, use

```sh
RUSTFLAGS="-Zsanitizer=address" cargo +nightly test --target aarch64-apple-darwin \
  --features arrow --lib -- simd stats::spectral
```

## Benchmarks

Wall-clock per call, median of warmed runs, on **Apple M2 Pro / macOS**
(rustc 1.100, statsmodels 0.14.6, numpy 2.4.4, scipy 1.17.1, R 4.6).
The [benchmarks page of the guide](https://gannet-ts.dev/benchmarks.html) has the full
report: what got faster in the last performance pass, every comparison
with Python, what the bindings cost, and sizes.

R is `stats::stl()` / `lowess()` / `decompose()` with the jump/delta
approximations disabled (`s.jump = t.jump = l.jump = 1`, `delta = 0`)
so we're comparing per-point fits in both directions.

**Highlights** — milliseconds per call, lower is better, fastest **bolded**.

Single-series, large n:

| Operation | size | gannet | statsmodels / pycatch22 | R 4.6 |
| --- | --- | ---: | ---: | ---: |
| LOESS                  | n=5 000              | **7.3** | 79.6 | 40.1 |
| STL                    | n=2 880, period=24   | **1.8** | 11.7 |  2.4 |
| seasonal_decompose     | n=2 880              | **0.02** |  0.22 |  1.19 |
| ARIMA(1,1,1) MLE       | n=2 880              | **12.1** | 57.2 | – |
| SARIMA airline MLE     | n=288, m=12          | **125.7** | 285.6 | – |
| catch24                | n=5 000              | **0.2492** | 8.436 (pycatch22) | – |
| catch24                | n=100 000            | **4.3377** | 168.850 (pycatch22) | – |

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

### catch22 / catch24 vs pycatch22

Gannet 0.1.3 uses catch22 v1.0. Median times in milliseconds on
an Apple M2 Pro compare Rust `catch24` and `pycatch22.catch22_all(y, catch24=True)`
1.0.2 on independent Gaussian inputs of the same lengths. Reproduce with
`cargo run --release --example bench_catch22` and
`python3 tests/golden/bench_catch22_pycatch22.py`.

| Samples | Rust catch24 | pycatch22 | Speedup |
| ---: | ---: | ---: | ---: |
| 200 | 0.0248 | 0.185 | 7.5× |
| 1,000 | 0.1186 | 1.169 | 9.9× |
| 5,000 | 0.2492 | 8.436 | 33.9× |
| 20,000 | 0.9329 | 36.409 | 39.0× |
| 50,000 | 2.1180 | 87.979 | 41.5× |
| 100,000 | 4.3377 | 168.850 | 38.9× |

For a direct 22-feature comparison on identical inputs, use the
[C harness](benchmarks/catch22_c) with the Rust example or run
`python book/bench_catch22.py` with both Python packages installed.
Gannet shares a transform across the spectral and autocorrelation features
and uses Rayon for series of at least 1,024 samples.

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
| auto_arima                      | 144   |    **4.8** |       24.2 |    105.5 |
| auto_arima                      | 720   |   **85.8** |    1 175.1 |    633.8 |
| auto_arima                      | 2 880 |  **195.0** |    1 550.1 |  1 410.5 |
| auto_arima [m=12 airline model] | 144   |  **440.7** |   27 494.8 | 25 848.3 |
| auto_arima [m=12 airline model] | 288   |  **220.0** |   29 056.4 | 70 536.5 |

(All times in ms, median of 1–10 iters. The pmdarima column is from an
earlier run on the same machine.)

- **gannet CSS (default) vs pmdarima**: gannet is 7 to 320× faster
  end-to-end. Each step of the stepwise search fits its candidates on
  separate threads.
- **gannet MLE vs pmdarima** (same Gaussian Kalman objective): mixed.
  gannet is 4× faster at n=144 and 2.4× faster on the seasonal n=288
  case, about even at n=2 880 and seasonal n=144, and 1.9× slower at
  n=720.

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
rustc 1.100, statsmodels 0.14.6, SciPy 1.17.1, NumPy 2.4.4, pandas
2.3.3, scikit-learn 1.10.0, statsforecast 2.1.1, pmdarima 2.1.1,
arch 9.0.0. Rows where gannet loses are bolded.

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

Notes on reading this:

- `pacf`, `ljung_box`, and `adf` look lopsided because statsmodels
  computes them by routes that are quadratic in n or refit every lag
  from scratch. `pacf` is timed against `method="ldb"`, the same
  estimator gannet uses.
- gannet's `auto_arima` fits by CSS by default. pmdarima and
  statsforecast fit by maximum likelihood, so they do more work per
  candidate. See the `auto_arima` section above for the MLE comparison.
- `auto_holt_winters` is timed against a fixed additive model in each
  library (`ExponentialSmoothing(...).fit()` and statsforecast's
  `HoltWinters`), not against a search over model forms.
- `difference` and `forward_fill` are memory-bound and tie with NumPy
  and pandas.

Reproduce with:

```sh
cargo run --release --example bench_stats > gannet.tsv
python3 tests/golden/bench_stats_reference.py gannet.tsv
```

### What the bindings cost

The same call from Rust, through the NumPy binding (`gannet_ts`), and
as a Polars expression (`gannet_ts.polars`), with and without a `by=`
time column. Milliseconds per call; "added" is the time on top of the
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

The NumPy binding reads the array in place, releases the interpreter
lock, and returns the result buffer without a copy. A Polars expression
borrows the column as a slice and costs about 20 µs of fixed overhead.
`by=` checks the time column's order in one pass and sorts only when it
has to. Reproduce with
`python3 tests/golden/bench_bindings.py gannet.tsv`.

### Size

Installed sizes on macOS arm64.

| Package | Installed size |
| --- | ---: |
| `gannet_ts` (one shared library plus Python wrappers) | 15.9 MB |
| NumPy (needed by both sides) | 33 MB |
| SciPy | 100 MB |
| statsmodels | 55 MB |
| pandas | 49 MB |
| scikit-learn | 38 MB |
| arch | 5.9 MB |
| statsforecast | 2.5 MB |
| pmdarima | 2.2 MB |

The Python functions in the tables above come from seven packages
totalling about 250 MB on top of NumPy. `gannet_ts` covers them in
15.9 MB (a 4.7 MB wheel), most of which is the Polars plugin runtime.
A static Rust binary that runs ADF and KPSS is 0.49 MB; one that runs
catch22 is 1.26 MB.

### Time-series classification vs aeon

MiniROCKET had the highest mean test accuracy in both libraries across
30 UCR datasets. DTW-1NN matched aeon's accuracy on every dataset.

| Classifier | Gannet accuracy | aeon accuracy | Total speedup | Gannet faster on |
| --- | ---: | ---: | ---: | ---: |
| DTW-1NN | 84.88% | 84.88% | 9.73× | 30 of 30 |
| Catch22 + random forest | 84.19% | 84.05% | 6.70× | 30 of 30 |
| MiniROCKET + ridge | 94.02% | 94.04% | 1.54× | 28 of 30 |

We ran Gannet 0.1.5 and aeon 1.7.0 on one thread using the original
train/test splits and three seeds. Accuracy gives each dataset equal weight.
Total speedup divides aeon's total time by Gannet's, summing each dataset's
median time to fit and predict the full test split after warm-up.

See the [per-dataset results](benchmarks/classification/EXPANDED.md)
and [reproduction instructions](benchmarks/classification/README.md).

### Clustering and distances vs tslearn, aeon, dtaidistance, kmedoids

Milliseconds per call, median of warmed runs, one thread on both sides,
Apple M2 Pro, rustc 1.100.1, tslearn 0.10.0, dtaidistance 2.5.1 (C),
aeon 1.6.0, kmedoids 0.5.5, measured 2026-12-11 on an idle machine.
Random-walk inputs unless noted. Rows where gannet loses are bolded.

| Operation | size | gannet | reference | library | gannet is |
| --- | ---: | ---: | ---: | --- | ---: |
| dtw | n=1 000 | 1.11 | 3.93 | aeon | 3.5× faster |
| dtw | n=1 000 | 1.11 | 5.50 | dtaidistance | 4.9× faster |
| dtw (window 500) | n=5 000 | 5.32 | 18.7 | aeon | 3.5× faster |
| pairwise dtw | 200 × 256 | 1 444 | 4 799 | aeon | 3.3× faster |
| pairwise sbd | 1 000 × 256 | 744 | 17 268 | aeon | 23.2× faster |
| dba (10 passes) | 100 × 256 | 75.4 | 460 | tslearn | 6.1× faster |
| kmeans, DTW (TwoPatterns, 1 start) | 300 × 128, k=4 | 333 | 3 929 | tslearn | 11.8× faster |
| kshape (1 start) | 1 000 × 256, k=5 | 324 | 4 416 | aeon | 13.6× faster |
| kmedoids_precomputed (Euclidean, Gaussian blobs) | 2 000 × 2 000, k=10 | 52.8 | 27.8 | kmedoids (FasterPAM, random init) | **1.9× slower** |

On 12 threads gannet's pairwise DTW takes 167 ms against
dtaidistance's OpenMP 697 ms, and `kmedoids_precomputed` takes 25.1 ms.
The k-means and k-Shape rows time whole fits, and the libraries ran
different numbers of iterations (k-means: gannet 7, tslearn 6).

Every distance matches tslearn, dtaidistance and aeon to within
`1e-10` (largest difference 6.2e-11, on soft-DTW). DTW k-means
reaches the same quality as tslearn's: over 50 single starts on ECG200,
GunPoint and Trace the mean inertias are within 1% of each other
(1029.4 vs 1035.7, 188.7 vs 188.2, 101.7 vs 100.7). Full parity, quality and timing tables are in
[`benchmarks/clustering/RESULTS.md`](benchmarks/clustering/RESULTS.md).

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
- ~~**Joint ARIMAX MLE.**~~ Done. `arima_with_predictors` now fits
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
  of the inverse numerical Hessian of the objective the fit minimised,
  computed in the *natural* parameter space (no PACF
  reparameterisation). That's the conditional sum-of-squares
  likelihood for CSS and the Kalman likelihood for MLE and CSS-ML, the
  same split R's `arima` makes for `var.coef`. On an ARMA(2, 1) they
  agree with R to three significant figures for all three methods.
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
