# Polars adapter

Enable the `polars` feature:

```toml
gannet-stats = { version = "0.1", features = ["polars"] }
```

Same shape as the [Arrow adapter](./arrow.md), but the input is a
Polars `Series` or `DataFrame` and the output is too. Cost: one
`rechunk` per call (free for single-chunk, no-null `Series`).

## Single-series

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet_stats::polars_compat;
use gannet_stats::{StlOpts, Missing};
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
use gannet_stats::polars_compat;
use gannet_stats::{StlOpts, Missing};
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
use gannet_stats::polars_compat;
use gannet_stats::{StlOpts, Missing};

// STL: per-opts
let d = polars_compat::stl(&y_with_nulls, StlOpts {
    missing: Missing::Interpolate,
    ..StlOpts::new(12)
})?;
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
gannet-stats = { version = "0.1", features = ["polars", "arrow"] }
```

## What's not in the adapter

ARIMA, Holt-Winters, catch22, and the transforms aren't exposed through
the adapter. Pull a `Vec<f64>` out of your `Series` and call the core
API directly:

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet_stats::{arima, ArimaOpts};
use polars::prelude::*;

let s: Series = /* ... */;
let v: Vec<f64> = s.f64()?.into_no_null_iter().collect();
let fit = arima(&v, ArimaOpts::new(1, 1, 1))?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Errors

`PolarsCompatError` covers `NotFloat64(col)`, `HasNulls { col, nulls }`,
and transparent forwards from the core errors (`LoessError`,
`StlError`, `SeasonalDecomposeError`) and from `PolarsError`.
