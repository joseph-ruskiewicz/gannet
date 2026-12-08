# Classical seasonal_decompose

The classical seasonal-trend decomposition: trend via centered moving
average, seasonal as the per-phase mean of detrended observations.
Same shape as the result of [`stl`](./stl.md), but the trend uses an
arithmetic centered MA instead of LOESS — so trend and residual are
`NaN` at the first and last `period / 2` positions.

```rust,no_run
use gannet_stats::{seasonal_decompose, SeasonalDecomposeOpts};

let d = seasonal_decompose(&y, SeasonalDecomposeOpts::new(12))?;
# Ok::<(), gannet_stats::SeasonalDecomposeError>(())
```

## When to use this over STL

- You want bitwise-identical output to `statsmodels.seasonal_decompose`.
- You explicitly want classical-centered-MA semantics (e.g. for
  reproducing a paper or notebook).
- You want it to be even faster than STL — this routine is `O(n)`
  arithmetic with no LOESS calls. At `n = 2 880, period = 24`,
  gannet-stats does it in ~25 µs, vs 1.7 ms for STL.

Reach for [STL](./stl.md) when you want robust decomposition, evolving
seasonality, or finite output at the edges.

## Options

```rust,no_run
use gannet_stats::{seasonal_decompose, SeasonalDecomposeOpts, DecomposeMode, Missing};

let d = seasonal_decompose(&y, SeasonalDecomposeOpts {
    mode:    DecomposeMode::Multiplicative,
    missing: Missing::Interpolate,
    ..SeasonalDecomposeOpts::new(12)
})?;
# Ok::<(), gannet_stats::SeasonalDecomposeError>(())
```

### `mode`

- `DecomposeMode::Additive` — `y = T + S + R`. Centered MA for `T`,
  arithmetic per-phase mean of `y − T` for `S` (normalised to zero
  mean across one period).
- `DecomposeMode::Multiplicative` — `y = T · S · R`. Same centered MA
  for `T`, then `y / T` for the detrended ratio, then per-phase mean
  normalised so the pattern's arithmetic mean across one period is `1`.
  Requires strictly positive `y`. No log transform — direct algorithm
  matches `statsmodels.seasonal_decompose` bitwise.

### `missing`

Same semantics as STL — `Error` (default) or `Interpolate`.

## Edge behaviour

The trend is a centered MA of width `period`, so it can't be computed
within `period / 2` of either end. Those positions are `NaN` in `trend`
*and* in `residual` (since `R = y − T − S` and `T` is missing). `S` is
finite everywhere.

If you need finite edges, use [STL](./stl.md) instead.

## Parity

`seasonal_decompose` is checked against `statsmodels.tsa.seasonal_decompose`
at `1e-12` tolerance — bitwise-identical apart from the last digit of
floating-point rounding.
