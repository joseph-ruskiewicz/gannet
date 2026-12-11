# Apache Arrow adapter

Enable the `arrow` feature:

```toml
gannet = { version = "0.1", features = ["arrow"] }
```

The adapter is a thin wrapper around the core routines: pulls the
underlying `Float64Array` buffer, runs the algorithm, packs the result
back as Arrow. Nothing magic — but it saves the boilerplate of
extracting and re-packing every time, and on multi-series workloads it
unlocks the SIMD batched-LOESS kernel.

## Single-series

```rust,no_run
# #[cfg(feature = "arrow")]
# {
use gannet::arrow_compat;
use gannet::StlOpts;

let smoothed = arrow_compat::loess(&series, 0.3, 1)?;
let decomp   = arrow_compat::stl(&series, StlOpts::new(12))?;
// decomp is a RecordBatch with `trend | seasonal | residual` columns —
// drop straight into Polars, DataFusion, or DuckDB.
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Batched (multi-column)

`loess_batch`, `stl_batch`, and `seasonal_decompose_batch` apply the
same operation to every column of a `RecordBatch` in parallel (rayon
over columns), preserving the input schema:

```rust,no_run
# #[cfg(feature = "arrow")]
# {
use gannet::arrow_compat;
use gannet::StlOpts;

// stocks: a RecordBatch with one Float64 column per ticker
let trends = arrow_compat::stl_batch(&stocks, StlOpts::new(252))?.trend;
// trends has the SAME schema as stocks — column `AAPL` is AAPL's trend.

let smoothed = arrow_compat::loess_batch(&stocks, 0.3, 1)?;
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

`stl_batch` and `seasonal_decompose_batch` return a `DecompositionBatch`
with three `RecordBatch`es (`trend`, `seasonal`, `residual`), each
sharing the input schema.

## SIMD kernel

When the `arrow` feature is enabled, `loess_batch` (degree 0/1) routes
through a hand-rolled `core::arch` cross-column SIMD kernel — AVX2 +
FMA on x86_64 (gated on runtime CPUID detection), NEON on aarch64,
with a per-column scalar fallback elsewhere. Runtime ISA dispatch on
stable Rust.

Same SIMD kernel powers `polars_compat::loess_batch` when both
`polars` and `arrow` are enabled.

## Transforms

The same-length transforms take a `Float64Array` and return one of the
same length:

| Kind | Functions |
|------|-----------|
| Scaling | `center`, `standardize`, `min_max_scale`, `robust_scale`, `quantile_transform` |
| Power | `box_cox`, `inv_box_cox`, `yeo_johnson`, `inv_yeo_johnson` |
| Smoothing | `sma`, `ewma` |
| Trend and season | `detrend`, `deseasonalize` |
| Gap filling | `forward_fill`, `backward_fill`, `linear_interpolate` |

```rust,no_run
# #[cfg(feature = "arrow")]
# {
use gannet::arrow_compat;
use gannet::{DecomposeMode, Lambda};

let z = arrow_compat::standardize(&series)?;
let smooth = arrow_compat::ewma(&series, 0.3)?;
let adjusted = arrow_compat::deseasonalize(&series, 12, DecomposeMode::Additive)?;

// Power transforms return the values and the lambda they used.
let bc = arrow_compat::box_cox(&series, Lambda::Mle)?;
let back = arrow_compat::inv_box_cox(&bc.transformed, bc.lambda)?;

// The fills take nulls, so they can't fail.
let filled = arrow_compat::linear_interpolate(&with_gaps);
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

The input buffer is read in place. The three fills treat nulls and
`NaN` alike as gaps. A slot a fill can't reach keeps what it had, so a
leading null stays null after `forward_fill`.

`sma` marks the ends it can't average with `NaN`, as the core function
does. Differencing isn't here because it returns a shorter array. Call
`gannet::difference` on the values.

## Nulls and validation

Inputs must be `Float64`; any null returns `ArrowError::HasNulls`
rather than silently substituting. Use
`arrow::compute::filter` upstream for `missing = 'drop'` semantics.
The gap fills are the exception: nulls are what they fill.

Validation runs up front for the whole batch — any column with the
wrong type or any null fails before compute starts.

## What's not in the adapter

The Arrow and Polars adapters cover LOESS, STL, `seasonal_decompose`,
and the same-length transforms.

Models, tests, and catch22 are *not* exposed through the adapter. Call
the core APIs directly with a slice you've taken from your
`Float64Array` (`array.values()`). Open an issue if you want them
wrapped.
