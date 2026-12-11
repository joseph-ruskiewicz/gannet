# Polars adapter

Enable the `polars` feature:

```toml
gannet = { version = "0.1", features = ["polars"] }
```

Same shape as the [Arrow adapter](./arrow.md), but the input is a
Polars `Series` or `DataFrame` and the output is too. Cost: one
`rechunk` per call (free for single-chunk, no-null `Series`).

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

`PolarsCompatError` covers `NotFloat64(col)`, `HasNulls { col, nulls }`,
and transparent forwards from the core errors (`LoessError`,
`StlError`, `SeasonalDecomposeError`, `BoxCoxError`, `YeoJohnsonError`,
`DetrendError`) and from `PolarsError`.
