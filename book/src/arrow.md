# Apache Arrow adapter

Enable the `arrow` feature:

```toml
gannet-stats = { version = "0.1", features = ["arrow"] }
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
use gannet_stats::arrow_compat;
use gannet_stats::StlOpts;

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
use gannet_stats::arrow_compat;
use gannet_stats::StlOpts;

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

## Nulls and validation

Inputs must be `Float64`; any null returns `ArrowError::HasNulls`
rather than silently substituting. Use
`arrow::compute::filter` upstream for `missing = 'drop'` semantics.

Validation runs up front for the whole batch — any column with the
wrong type or any null fails before compute starts.

## What's not in the adapter

The Arrow / Polars adapters cover the routines where multi-series
workloads are common: LOESS, STL, and `seasonal_decompose`.

ARIMA, Holt-Winters, catch22, and the transforms are *not* exposed
through the adapter — call the core APIs directly with a `Vec<f64>`
you've extracted from your `Float64Array`. Open an issue if you want
them wrapped.
