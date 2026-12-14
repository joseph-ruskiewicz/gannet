# STL (Cleveland 1990)

Seasonal-Trend decomposition by LOESS. Splits a series `y` into three
components:

```text
additive:        y[i] = trend[i] + seasonal[i] + residual[i]
multiplicative:  y[i] = trend[i] * seasonal[i] * residual[i]
```

The decomposition is exact (the reconstruction identity holds to
floating-point precision) and finite everywhere — no NaN edges, unlike
the [classical centered-MA decomposition](./seasonal_decompose.md).

## Minimal example

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
use gannet::{stl, StlOpts};

let y: Vec<f64> = monthly_observations();
let d = stl(&y, StlOpts::new(12))?;

// d.trend, d.seasonal, d.residual each have length y.len()
let trend_now = *d.trend.last().unwrap();
let december_pattern = d.seasonal[11];
# fn monthly_observations() -> Vec<f64> { vec![0.0; 144] }
# Ok::<(), gannet::StlError>(())
```

{{#endtab }}
{{#tab name="Rust + Polars" }}

```rust,no_run
# #[cfg(feature = "polars")]
# {
use gannet::polars_compat;
use gannet::StlOpts;
use polars::prelude::*;

let y: Series = /* ... */;
let d = polars_compat::stl(&y, StlOpts::new(12))?;
// d.trend, d.seasonal, d.residual are Series of length y.len()

// Every column of a DataFrame, in parallel:
let parts = polars_compat::stl_batch(&df, StlOpts::new(12))?;
// parts.trend, parts.seasonal, parts.residual share df's schema
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Needs the `polars` feature. See the [Polars adapter](./polars.md).

{{#endtab }}
{{#tab name="Rust + Arrow" }}

```rust,no_run
# #[cfg(feature = "arrow")]
# {
use gannet::arrow_compat;
use gannet::StlOpts;

// y: a Float64Array
let d = arrow_compat::stl(&y, StlOpts::new(12))?;
// d is a RecordBatch with columns trend, seasonal, residual

// Every column of a RecordBatch, in parallel:
let parts = arrow_compat::stl_batch(&batch, StlOpts::new(12))?;
// parts.trend, parts.seasonal, parts.residual share batch's schema
# }
# Ok::<(), Box<dyn std::error::Error>>(())
```

Needs the `arrow` feature. See the [Arrow adapter](./arrow.md).

{{#endtab }}
{{#tab name="Python" }}

```python
import gannet_ts as gt

d = gt.stl(y, 12)

# d.trend, d.seasonal, d.residual are arrays of length len(y)
trend_now = d.trend[-1]
december_pattern = d.seasonal[11]
```

{{#endtab }}
{{#tab name="Python + Polars" }}

```python
import polars as pl
import gannet_ts.polars as gp

df.with_columns(
    gp.stl("sales", by="month", every="1mo", period=12).over("store").alias("stl")
).unnest("stl")
# adds trend | seasonal | residual, one decomposition per store
```

{{#endtab }}
{{#endtabs }}

## Options

The options are set from Rust. The Python `stl` takes the period and
uses the defaults.

`StlOpts::new(period)` gives Cleveland's defaults. Change individual
settings with the `with_*` methods:

```rust,no_run
use gannet::{stl, StlOpts, SeasonalWindow, DecomposeMode, Missing};

let d = stl(
    &y,
    StlOpts::new(12)
        .with_seasonal_window(SeasonalWindow::Periodic) // exact-repeat seasonal pattern
        .with_outer_iters(15) // robust outer loop (R's default)
        .with_mode(DecomposeMode::Additive)
        .with_missing(Missing::Interpolate),
)?;
# Ok::<(), gannet::StlError>(())
```

### `period`

Length of one seasonal cycle. Monthly data with annual seasonality is
`12`; daily data with weekly seasonality is `7`; sub-daily data with a
24-hour cycle is the number of samples in a day.

### `seasonal_window`

How the cycle-subseries are smoothed:

- `SeasonalWindow::Window(n)` — LOESS span `n` (odd, `≥ 7`) within each
  phase's subseries. Lets the seasonal pattern *evolve* across cycles.
- `SeasonalWindow::Periodic` — each phase's seasonal value is the mean
  of that phase's observations, repeated for every cycle. Equivalent to
  R's `stl(s.window = "periodic")`. Use when seasonality is known to be
  stationary.

### `trend_window`

LOESS span for the trend smoother. `None` (default) uses Cleveland's
formula:

```text
smallest odd ≥ 1.5 × period / (1 − 1.5 / seasonal_window)
```

### `inner_iters` / `outer_iters`

- `inner_iters` (default `2`) — Cleveland's recommendation for the
  inner-loop iterations.
- `outer_iters` (default `0`) — the robust outer loop. Set to `15`
  to match R's `stl(robust = TRUE)` / statsmodels' `STL(robust = True)`.
  Each outer iteration recomputes per-point bisquare weights from the
  previous residuals and re-runs the inner loop.

Use `outer_iters > 0` when the series has outliers you don't want the
trend to chase.

### `mode`

- `DecomposeMode::Additive` — seasonal amplitude independent of level.
- `DecomposeMode::Multiplicative` — seasonal amplitude proportional to
  level. Internally `log → additive STL → exp`. Requires strictly
  positive `y`; `trend` is the geometric trend in original units;
  `seasonal` and `residual` are dimensionless ratios centred around 1.

### `seasonal_jump` / `trend_jump` / `low_pass_jump`

Cleveland's "jump" parameters. Fit LOESS at every `jump`-th point and
linearly interpolate between fits. `1` (default) is exact. Cleveland
recommends `round(period / 10)` for typical workloads — typically
~3× speedup with imperceptible error.

### `missing`

- `Missing::Error` (default) — fail fast on `NaN` or `±Inf`.
- `Missing::Interpolate` — linearly fill non-finite entries before the
  decomposition runs. `trend` and `seasonal` come back finite
  everywhere (they're the model's estimate at the imputed points);
  `residual` is `NaN` at the originally-missing positions so callers
  can still see which rows were imputed.

## When to use STL over `seasonal_decompose`

| Concern | STL | seasonal_decompose |
| --- | --- | --- |
| Evolving seasonality | yes (default) | no |
| Robustness to outliers | yes (`outer_iters > 0`) | no |
| Finite at edges | yes | no (`period/2` NaNs each end) |
| Speed | ~10× faster than statsmodels | faster than STL |

STL is the modern default. Reach for `seasonal_decompose` only when you
specifically want classical-centered-MA semantics or want to compare
against Python notebooks that use it.

## Errors

`StlError` covers `InvalidPeriod`, `SeriesTooShort`, `NonFinite`,
`InvalidSeasonalWindow`, `NonPositiveForMultiplicative`, and
internal LOESS errors.

## Parity

Reconstruction (`y = T + S + R` or `y = T·S·R`) is checked to `1e-10`.
Component-wise drift vs `statsmodels.STL(robust=False)` is on the order
of a few units on AirPassengers — STL shares Cleveland's algorithm with
statsmodels but differs in low-level LOESS internals.

## MSTL: more than one seasonal period

`mstl` decomposes a series with several seasonal cycles, such as
hourly data with daily and weekly patterns. It follows Bandara, Hyndman
& Bergmeir (2021): each seasonal component is fitted with STL on the
series with the other seasonal components removed, shortest period
first, and the cycle repeats to refine them.

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
use gannet::{mstl, MstlOpts};

let d = mstl(&y, MstlOpts::new(&[24, 168]))?;
let daily = &d.seasonal[0];    // d.periods == [24, 168]
let weekly = &d.seasonal[1];
# Ok::<(), gannet::MstlError>(())
```

{{#endtab }}
{{#tab name="Python" }}

```python
d = gt.mstl(y, [24, 168])
daily, weekly = d.seasonal      # one row per period, d.periods == (24, 168)
```

{{#endtab }}
{{#tab name="Python + Polars" }}

```python
df.with_columns(
    gp.mstl("load", periods=[24, 168], by="hour").alias("parts")
).unnest("parts")
# adds trend | seasonal_24 | seasonal_168 | residual
```

{{#endtab }}
{{#endtabs }}

`MstlDecomposition` carries `trend`, `periods` (ascending), one
`seasonal` series per period, and `residual`. The components sum (or,
in multiplicative mode, multiply) back to `y`.

| Option | Default | Meaning |
| --- | --- | --- |
| `with_windows` | `11, 15, 19, …` | STL seasonal window per period, in the order the periods were given. |
| `with_iterations` | `2` | Passes over the periods. One pass is used when there is a single period. |
| `with_inner_iters` | `2` | Inner iterations of each STL fit. |
| `with_outer_iters` | `0` | Robust iterations of each STL fit. |
| `with_mode` | `Additive` | `Multiplicative` works on `ln(y)`. |
| `with_missing` | `Error` | `Interpolate` fills gaps before fitting. |

The algorithm matches `statsmodels.tsa.seasonal.MSTL` and R
`forecast::mstl`. Component values differ from statsmodels by about 1%
of the seasonal amplitude, the same gap as single-period STL. A period
too long for the series (`2·period > n`) is an error here; statsmodels
and R drop it and carry on.
