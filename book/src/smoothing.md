# LOESS

`loess` is a non-parametric local-polynomial smoother. For each output
position it takes the nearest `span * n` points, weights them with the
tricube `w(d) = (1 − |d|³)³` of the distance from the centre, and fits
a weighted polynomial of degree 0, 1, or 2.

```rust,no_run
use gannet::loess;

let smoothed: Vec<f64> = loess(&y, 0.3, 1)?;   // 30% window, linear local fit
# Ok::<(), gannet::LoessError>(())
```

## Parameters

| Parameter | Type | Meaning |
| --- | --- | --- |
| `y` | `&[f64]` | The series to smooth (length `n`). |
| `span` | `f64 ∈ (0, 1]` | Fraction of points in each local window. |
| `degree` | `u8 ∈ {0, 1, 2}` | Local polynomial degree. |

## Picking `degree`

- **`degree = 0`** — tricube-weighted moving average. Cheapest. Use
  for noise reduction when you don't care about preserving the slope at
  inflection points.
- **`degree = 1`** — classic LOWESS. Preserves linear trends inside the
  window. The right default for most workloads.
- **`degree = 2`** — Cleveland's default. Preserves curvature inside the
  window. Slightly more expensive; the right choice when the underlying
  signal bends inside a typical span.

## Picking `span`

`span` is the only knob that really matters. A small `span` follows the
data closely (low bias, high variance); a large `span` is smoother
(higher bias, lower variance).

Rules of thumb:

- For visualisation: start at `0.3` and adjust.
- For STL's internal LOESS calls: Cleveland's defaults are derived in
  [the STL chapter](./stl.md).
- For detrending before a model: pick `span` so the smoother captures
  the trend but not the seasonal pattern — usually
  `span ≈ 2 × period / n`, snapped to give an odd window.

## Edge behaviour

LOESS uses the same fit at the boundary as in the interior — the
window just stops being centred. No special treatment, no NaN padding.

## Single-point queries

If you only need the smoother at one (possibly fractional) location:

```rust,no_run
use gannet::loess_at;

let y_hat: f64 = loess_at(&y, 17.5, 0.3, 1)?;
# Ok::<(), gannet::LoessError>(())
```

`xq` may lie outside `[0, n − 1]` — the window snaps to the nearest
boundary slice, giving an extrapolation by extension of the boundary
fit. STL uses this for one-period extrapolation in the cycle-subseries
smoother.

## Performance

The 22 input points → 22 weights → 22-point weighted polynomial fit
loop is parallelised across output positions with `rayon`. At
`n = 5 000`, we're ~10× faster than `statsmodels.lowess` and ~5× faster
than R's `stats::lowess`.

When you're smoothing many series at once and the `arrow` feature is
enabled, `arrow_compat::loess_batch` routes through a hand-rolled
`core::arch` cross-column SIMD kernel — see the [Arrow chapter](./arrow.md).

## Errors

`loess` returns `LoessError`:

- `InvalidSpan(f64)` — `span ≤ 0` or `span > 1`.
- `InvalidDegree(u8)` — `degree ∉ {0, 1, 2}`.
- `Empty` — `y.len() == 0`.
- `NonFinite` — `y` contains a `NaN` or `±Inf`. Clean the input first
  (see [transforms](./transforms.md)) or use the [Polars adapter](./polars.md)
  with `Missing::Interpolate`.

## Simple moving average

`sma(y, window)` is a centred moving average the same length as `y`,
with `NaN` at the first and last `window / 2` positions. An even
`window` uses the 2×m form, which weights the two end points by half so
the average stays centred. It matches R
`forecast::ma(y, order = window, centre = TRUE)` and is the trend
estimate inside [`seasonal_decompose`](./seasonal_decompose.md).

```rust,no_run
use gannet::sma;

let trend = sma(&y, 12);
```

For a trailing window, use `gannet::stats::rolling_mean`.

## Exponentially weighted moving average

`ewma(y, alpha)` starts at the first observation and then moves a
fraction `alpha` of the way toward each new value:

```text
s[0] = y[0]
s[t] = alpha · y[t] + (1 − alpha) · s[t−1]
```

The output is the same length as `y` with no missing edges. It is
one-sided: `s[t]` uses only the past, so it never looks ahead, and it
lags a trend. `sma` is centred and does the opposite on both counts.
Use `ewma` when the smoothed value has to be available at time `t`,
such as a feature for a forecast.

```rust,no_run
use gannet::ewma;
use gannet::transforms::smoothing::{alpha_from_half_life, alpha_from_span};

let fast = ewma(&y, 0.5);
let ema12 = ewma(&y, alpha_from_span(12.0));        // alpha = 2 / 13
let slow = ewma(&y, alpha_from_half_life(30.0));
```

`alpha` must lie in `(0, 1]`. Anything else returns all `NaN`. A `NaN`
in the input makes that value and every later one `NaN`. The result
matches pandas `Series.ewm(alpha=alpha, adjust=False).mean()`.
