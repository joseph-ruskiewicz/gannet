# Polars adapter

Enable `polars` and add the matching crate to use its types directly.

```toml
gannet = { version = "0.1", features = ["polars"] }
polars = { version = "0.54", default-features = false }
```

Same shape as the [Arrow adapter](./arrow.md), but the input is a
Polars `Series` or `DataFrame` and the output is too. Cost: one
`rechunk` per call (free for single-chunk, no-null `Series`).

## Fill a gap before smoothing

The missing second reading falls halfway between 18 and 22. Filling it
with 20 keeps all four hours in the series before exponential smoothing.

```rust
{{#include ../../examples/polars_gaps.rs}}
```

## Time ordering and frequency

Enable `polars-lazy` and import `gannet::polars_compat::GannetExpr`.
Call `by` before a transform, smoother, fill, decomposition or ARIMA fit.
It orders the observations within each group and moves training masks
and historical predictors with them. Row-wise results go back to the
original rows. Without `by`, the expression uses the input order.

```rust
{{#include ../../examples/polars_time.rs}}
```

The first row is store A's latest day. Its change is 19 minus 13, even
though the previous day's sale appears later in the table. Each store's
earliest day has a null change.

`by` accepts a non-null sort key. Ties keep their relative input order.
Add `every` to check a regular Date or Datetime series. Examples include
`15m` for fifteen minutes, `1d` for a calendar day and `1mo` for a
calendar month. For a timezone-aware Datetime, `1d` follows local time
across daylight saving changes, while `24h` counts elapsed hours.

The interval must be positive and representable at the key's precision.
Duplicate or missing timestamps fail the check. Insert missing rows before
running the query if you need a regular grid. A fill expression only fills
values on existing rows. Periods and lags still count observations.

Each operation returns a regular Polars expression. For a chain on
shuffled rows, repeat `by` for each order-sensitive operation, or sort
the frame once. For an ordered inverse transform, supply a reference
aligned with the same rows and time key.

## Lazy transforms and smoothing

Enable `polars-lazy` and import `gannet::polars_compat::GannetExpr`.
Use `by` or keep rows in time order within each series.
`.over([col("store")])?` keeps each store separate and returns values
in the original rows. Windows and lags count rows, including gaps.

```rust
{{#include ../../examples/polars_transforms.rs}}
```

Store A has sales of 2, a gap, 4 and 8. Forward filling gives 2, 2, 4
and 8. Exponential smoothing with `alpha = 0.5` gives 2, 2, 3 and 5.5.
The scaler learns the range 2 to 4 from the first three rows, so the
held-out 8 scales to 3. Values outside the training range can fall
outside the unit interval.

| Task | Methods |
| --- | --- |
| Fill nulls and non-finite values | `forward_fill`, `backward_fill`, `linear_interpolate` |
| Smooth a series | `sma(window)`, `ewma(alpha)`, `loess(span, degree)` |
| Change scale | `center`, `standardize`, `min_max_scale`, `robust_scale`, `quantile_transform` |
| Apply or undo a power transform | `box_cox`, `inv_box_cox`, `yeo_johnson`, `inv_yeo_johnson` |
| Remove a trend or seasonal pattern | `detrend(degree)`, `deseasonalize(period, mode)` |
| Compute changes | `difference(order)`, `seasonal_difference(period, order)` |

These methods return Float64 values and keep the input name unless you
use `alias`. For one estimated power per group, use `box_cox_lambda`
or `yeo_johnson_lambda` with `gannet::Lambda::Mle`.

Fill nulls before other transforms. Forward fill leaves leading gaps
and backward fill leaves trailing gaps. Linear interpolation extends
the nearest finite value at each end. Backward filling, interpolation
and centered smoothing can use future observations. Use forward fill
and EWMA for one-sided smoothing. EWMA requires `0 < alpha <= 1`.
`gannet::transforms::smoothing` provides `alpha_from_span` and
`alpha_from_half_life`.

Differencing pads unavailable leading rows with nulls. A centered SMA
requires a positive window and leaves `window / 2` nulls at each end.
A window wider than the group gives all nulls.

### Fit on training rows

`transform_on` treats null mask entries as false. Each group needs at
least one training row. Detrending and deseasonalizing require a
contiguous training prefix because they use row positions. To undo a
fit, supply the same original training values as a reference. For
time-dependent transforms, start the series at the same row as the fit.

```rust,ignore
let method = Transform::Standardize;
let scaled = col("sales").transform_on(method, col("train"));
let restored = scaled.inverse_transform(method, col("sales").filter(col("train")));
let out = sales.lazy().select([restored.over([col("store")])?]).collect()?;
```

## Lazy decomposition

Enable `polars-lazy` for the `GannetExpr` methods. Each expression
accepts the same options as the corresponding slice function.

```toml
[dependencies]
gannet = { version = "0.1", default-features = false, features = ["polars-lazy"] }
polars = { version = "0.54", default-features = false, features = ["lazy", "dtype-struct"] }
```

Supply a time key with `by` or sort each series first. Periods count observations, so fill in
missing timestamps before fitting. For hourly data, each site needs at
least 336 observations to fit a weekly period of 168.

```rust
{{#include ../../examples/polars_decomposition.rs}}
```

Use `select` for one series. Use `over` to keep rows aligned when groups
are interleaved. For a list of structs per site, use a grouped aggregation
instead of a window.

```rust,no_run
let grouped = history.lazy().group_by([col("site")]).agg([
    col("demand").stl(StlOpts::new(24)).alias("daily"),
    col("demand").mstl(MstlOpts::new(&[24, 168])).alias("multi"),
]).collect()?;
```

STL and `seasonal_decompose` return `trend`, `seasonal` and `residual`.
MSTL returns `trend`, one `seasonal_<period>` field per distinct period
in ascending order, then `residual`. For the additive model, sum the
components to reconstruct demand. For multiplicative mode, multiply them.

The lazy expressions cast numeric inputs to Float64. Nulls and non-finite
values fail by default. Set `.with_missing(Missing::Interpolate)` on the
options to fill gaps within each group. The residual stays NaN at each
imputed position. A group that is too short fails the query.

## Lazy ARIMA forecasts

Enable Gannet's `polars-lazy` feature and import `GannetExpr`.
The following query uses history already in time order and returns one
row for each of the next three days.

```rust
{{#include ../../examples/polars_forecast.rs}}
```

A forecast with `by` requires `every`. The first struct field then
contains future timestamps in place of `step`. It uses the column name
or alias. An unaliased computed key uses `time`.
Each group starts one interval after its last observation. The type,
precision and time zone match the history. Supply future predictors in
forecast order.

```rust,no_run
let forecast = col("sales")
    .by(col("day"))
    .every("1d")
    .arima(ArimaOpts::new(1, 1, 0))
    .forecast(3);
let out = history.lazy().group_by([col("store")]).agg([forecast]).collect()?;
```

### Adding predictors

Here `history` contains weekly sales and
two predictors. Each row of `future` gives the holiday and promotion flags
for one upcoming week, in order.

```rust,no_run
use gannet::{polars_compat::GannetExpr, ArimaOpts};
use polars::prelude::*;

let fc = col("sales")
    .arima(ArimaOpts::new(1, 1, 1))
    .with_predictors([col("holiday"), col("promo")], &future)
    .forecast(future.height())
    .alias("fc");

let result = history.lazy().select([fc]).collect()?;
```

Each row contains a struct with `step`, `mean`, `lower` and `upper`. The
bounds give a 95% prediction interval. Omit `.with_predictors(...)` for
plain ARIMA. Give a computed predictor an alias matching its future
column, for example `(col("discount") * lit(100.0)).alias("percent")`.

Use `.group_by([col("store")]).agg([fc])` in place of `.select([fc])`
to fit one model per store with a shared future schedule.

### A different schedule for each store

Add `store` to the future frame and match it to the grouping key in
history. Both columns must have the same type. Each store needs exactly
12 rows for a 12-week forecast. Stores can be interleaved. Within each
store, put the rows in forecast order.

```rust,no_run
let fc = col("sales")
    .arima(ArimaOpts::new(1, 1, 1))
    .with_predictors([col("holiday"), col("promo")], &future)
    .group_by("store")
    .forecast(12)
    .alias("fc");

let result = history.lazy()
    .group_by([col("store")])
    .agg([fc])
    .collect()?;
```

The outer `group_by` fits one model per store. The inner `group_by`
selects that store's schedule. Each result row contains the store key
and a list of forecasts. Missing schedules and null keys raise errors.

## Forecast metrics

Enable `polars-lazy` and import `gannet::polars_compat::GannetExpr`.
Call each method on the expression for the actual values. Here `p` is
a forecast expression, `train` is the training history in time order,
and `lo` and `hi` are prediction bounds.

| Method | Result |
| --- | --- |
| `mae(p)` | Mean absolute error in the original units |
| `mse(p)` | Mean squared error |
| `rmse(p)` | Root mean squared error in the original units |
| `mape(p)` | Mean absolute percentage error. Actual zeros can produce infinity or NaN. |
| `smape(p)` | Symmetric percentage error from 0 to 200. A pair of zeros contributes zero. |
| `r2_score(p)` | Coefficient of determination. Constant actuals yield NaN. |
| `pinball_loss(p, 0.9)` | Loss for a 90th percentile forecast. The quantile ranges from 0 to 1. |
| `mase(p, train, 12)` | Absolute error scaled by the training series' lag-12 naive error |
| `rmsse(p, train, 12)` | Root mean squared error scaled by the lag-12 naive RMSE |
| `coverage(lo, hi)` | Fraction of observations inside the bounds, including both endpoints |
| `winkler_score(lo, hi, 95.0)` | Width plus a penalty for observations outside a 95% interval |

The lazy Winkler argument is a **coverage percentage** strictly between
0 and 100, matching Python Polars. The Rust slice function takes the tail
probability instead, so 95% corresponds to `alpha = 0.05`.

Use `select` for one score over the frame, `group_by(...).agg(...)` for
one score per group, or `.over([col("store")])?` to repeat the group score
on each row. The default output name is the metric name. Use `.alias(...)`
to distinguish two forecasts scored with the same metric.

### Keep training and test rows separate

Filter the actuals and forecasts with the same test mask. For MASE
and RMSSE, use only training observations to compute the naive scale.
The training length may differ from the test length and vary by group.
A zero period or too little history for the lag yields NaN.

```rust
{{#include ../../examples/polars_metrics.rs}}
```

Store A has MAE 1.5 and MASE 1.0, so its errors match the training
baseline on average. Store B has MAE 0.5 and MASE about 0.17.

The expressions convert numeric columns to Float64. Nulls in selected
rows and mismatched score lengths return errors. Use the same row filter
on both sides to preserve alignment. The expressions use the supplied
row order and do not join observations by timestamp.

## Single-series

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::polars_compat;
use gannet::{StlOpts, Missing};
use polars::prelude::*;

let y: Series = /* ... */;

let smoothed: Series = polars_compat::loess(&y, 0.3, 1, Missing::Error)?;
let decomp = polars_compat::stl(&y, StlOpts::new(12))?;
// decomp.trend, decomp.seasonal, decomp.residual are Series of length y.len().
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Batched (multi-column)

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::polars_compat;
use gannet::{StlOpts, Missing};
use polars::prelude::*;

// prices: a DataFrame with one Float64 column per ticker
let trends = polars_compat::stl_batch(&prices, StlOpts::new(252))?.trend;
// trends has the same schema as prices — column "AAPL" is AAPL's trend.

let smoothed = polars_compat::loess_batch(&prices, 0.3, 1, Missing::Error)?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`stl` and `seasonal_decompose` return a `PolarsDecomposition` with
three `Series` (`trend`, `seasonal`, `residual`). The batched variants
return a `PolarsDecompositionBatch` with three `DataFrame`s, each
sharing the input schema.

## Missing values

Inputs must be `Float64`. By default any Polars null returns
`PolarsCompatError::HasNulls`. To linearly fill nulls before the
algorithm runs, pass `Missing::Interpolate`:

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::polars_compat;
use gannet::{StlOpts, Missing};

// STL: per-opts
let d = polars_compat::stl(
    &y_with_nulls,
    StlOpts::new(12).with_missing(Missing::Interpolate),
)?;
// trend / seasonal are finite everywhere; residual is NaN at the rows
// that were originally null (so callers can still see which rows were
// imputed).

// LOESS: per-call
let smoothed = polars_compat::loess(&y_with_nulls, 0.3, 1, Missing::Interpolate)?;
// Every output value is finite — there's no residual concept for
// LOESS, so the smoother just sees a linearly-filled input.
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Clustering

`kmeans`, `kshape`, `kmedoids`, and `pairwise_distances` each come in
two layouts. The `*_columns` functions read a `DataFrame` where each
Float64 column is one series. The `*_series` functions read a
`List(Float64)` `Series` where each row is one series, and the rows
may differ in length. Use that layout for DTW k-means or k-medoids on
uneven series. Euclidean k-means and k-Shape need equal lengths.

The fits are the core `KMeansFit`, `KShapeFit`, and `KMedoidsFit`.
Labels follow column order (wide) or row order (list).
`labels_series` turns them into a UInt32 `Series` named `"cluster"`,
and `centroids_frame` puts the centroids in a `DataFrame` with one
column per cluster.

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::models::clustering::{KMeansOpts, KMedoidsOpts};
use gannet::polars_compat;
use gannet::stats::Metric;
use polars::prelude::*;

// prices: one Float64 column per ticker, all the same length
let fit = polars_compat::kmeans_columns(&prices, KMeansOpts::new(3).with_seed(7))?;
// fit.labels[j] is the cluster of prices.columns()[j]
let centroids = polars_compat::centroids_frame(&fit.centroids)?;
// centroids has columns cluster_0, cluster_1, cluster_2

// sessions: a List(Float64) column, one series per row, uneven lengths
let fit = polars_compat::kmedoids_series(
    sessions.column("curve")?.as_materialized_series(),
    KMedoidsOpts::new(4).with_metric(Metric::Dtw { window: Some(10) }),
)?;
let sessions = sessions.hstack(&[polars_compat::labels_series(&fit.labels).into_column()])?;

// Square distance matrix, columns named after the input columns
let dist = polars_compat::pairwise_distances_columns(&prices, Metric::dtw())?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Nulls in any column, any row, or inside a row return `HasNulls`. A
`*_series` input that is not `List(Float64)` returns `NotFloat64List`.
Fixed-size `Array` columns are not read yet: cast them to `List`
first.

## Why turn on `arrow` too

When **both** `polars` and `arrow` are enabled, `polars_compat::loess_batch`
routes through the shared SIMD batched-LOESS kernel instead of the
scalar rayon-over-columns fallback. On a 50-column DataFrame at
`n = 5 000`, that's a ~40× speedup.

```toml
gannet = { version = "0.1", features = ["polars", "arrow"] }
```

## Transforms

The same-length transforms take a `Series` and return one of the same
length and name:

| Kind | Functions |
|------|-----------|
| Scaling | `center`, `standardize`, `min_max_scale`, `robust_scale`, `quantile_transform` |
| Power | `box_cox`, `inv_box_cox`, `yeo_johnson`, `inv_yeo_johnson` |
| Smoothing | `sma`, `ewma` |
| Trend and season | `detrend`, `deseasonalize` |
| Gap filling | `forward_fill`, `backward_fill`, `linear_interpolate` |

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::polars_compat;
use gannet::{DecomposeMode, Lambda};
use polars::prelude::*;

let y: Series = /* ... */;

let z = polars_compat::standardize(&y)?;
let smooth = polars_compat::ewma(&y, 0.3)?;
let adjusted = polars_compat::deseasonalize(&y, 12, DecomposeMode::Additive)?;

// Power transforms return the values and the lambda they used.
let bc = polars_compat::box_cox(&y, Lambda::Mle)?;
let back = polars_compat::inv_box_cox(&bc.transformed, bc.lambda)?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

A single-chunk `Series` with no nulls is read in place, and the output
buffer goes to Polars without a copy.

A null is an error here too, except in the three fills. They treat
nulls and `NaN` alike as gaps. A row a fill can't reach keeps what it
had, so a leading null stays null after `forward_fill`.

`sma` marks the ends it can't average with `NaN`, as the core function
does. Differencing isn't here because it returns a shorter series. Call
`gannet::difference` on the values.

## What's not in the adapter

Models, tests, and catch22 aren't exposed through the adapter. Pull a
`Vec<f64>` out of your `Series` and call the core API directly:

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::{arima, ArimaOpts};
use polars::prelude::*;

let s: Series = /* ... */;
let v: Vec<f64> = s.f64()?.into_no_null_iter().collect();
let fit = arima(&v, ArimaOpts::new(1, 1, 1))?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

From Python, the `gannet-ts` package has all of them as Polars
expressions that run inside `group_by` and `over`.

## Errors

`PolarsCompatError` covers `NotFloat64(col)`, `NotFloat64List(col)`,
`HasNulls { col, nulls }`, and transparent forwards from the core
errors (`LoessError`, `StlError`, `SeasonalDecomposeError`,
`BoxCoxError`, `YeoJohnsonError`, `DetrendError`, `ClusteringError`,
`DistanceError`) and from `PolarsError`.
