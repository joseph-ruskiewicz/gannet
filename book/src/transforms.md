# Transforms

Pre-processing helpers: centering, scaling, power transforms,
differencing, detrending, and seasonal adjustment. They all live in
`gannet::transforms`, along with [LOESS](./smoothing.md) and the
[STL](./stl.md) and [classical](./seasonal_decompose.md)
decompositions. Free functions for one-shot use; fit/transform structs
for the train/test workflow where you compute the parameters once and
apply them again later.

## Free functions

```rust,no_run
use gannet::{center, standardize, min_max_scale};

let centered = center(&y);          // y − mean(y)
let z        = standardize(&y);     // (y − mean) / sd
let unit     = min_max_scale(&y);   // mapped into [0, 1]
```

All three skip non-finite entries when computing statistics and pass
`NaN` through untouched. The reductions go through hand-rolled
`core::arch` SIMD with runtime ISA dispatch — AVX2 + FMA on x86_64
(CPUID-gated), NEON on aarch64, scalar fallback elsewhere.

## Fit / transform / inverse_transform

The functions above are stateless: each call works from its input and
keeps nothing. The fitted scalers hold parameters. They live in the
same `gannet::transforms` module (and are re-exported at the crate
root):

```rust,no_run
use gannet::transforms::{StandardScaler, MinMaxScaler};

let s = StandardScaler::fit(&y_train);
let z_train = s.transform(&y_train);
let z_test  = s.transform(&y_test);     // same mean/sd used

// … forecast z_hat in the scaled space …
let y_hat = s.inverse_transform(&z_hat);
```

`MinMaxScaler` has the same shape. Test-time inputs that lie outside
the fitted range produce values outside `[0, 1]` — sklearn behaves the
same; the scaler is not a clamp.

Degenerate fits (`std = 0` or `min = max`) collapse every finite value
to `0` (or `min`) on `transform`. `inverse_transform` maps every
finite value back to the fitted parameter — the forward step was
lossy.

## Robust scaling

`RobustScaler` subtracts the median and divides by the interquartile
range. A spike barely moves either, so it doesn't squash the rest of
the series the way it does under `StandardScaler` or `MinMaxScaler`.
The spike itself stays in the output, far from zero.

```rust,no_run
use gannet::transforms::{robust_scale, RobustScaler};

let s = RobustScaler::fit(&y_train);
let z_train = s.transform(&y_train);
let y_hat = s.inverse_transform(&z_hat);

let wide = RobustScaler::fit_with_range(&y_train, 0.05, 0.95);
let once = robust_scale(&y);
```

`fit_with_range` scales by the distance between two other quantiles.
Results match sklearn's `RobustScaler`.

## Quantile transform

`QuantileTransformer` maps each value to its quantile level in the
training data, giving a uniform distribution on `[0, 1]`, or passes
that level through the normal quantile function to give a standard
normal. Order is kept and distances are not. Skew disappears and
outliers land at the edge of the range.

```rust,no_run
use gannet::transforms::{quantile_transform, OutputDistribution, QuantileTransformer};

let q = QuantileTransformer::fit(&y_train, OutputDistribution::Normal);
let z_train = q.transform(&y_train);
let y_hat = q.inverse_transform(&z_hat);

let coarse = QuantileTransformer::fit_with_quantiles(&y_train, OutputDistribution::Uniform, 100);
let once = quantile_transform(&y, OutputDistribution::Uniform);
```

`fit` keeps one landmark per observation, up to 1000.
`fit_with_quantiles` sets the count. Fewer landmarks give a coarser map
that follows the training sample less closely.

The inverse can't leave the training range: a forecast above the
largest training value comes back as that value. That makes this a poor
choice for a trending series unless you difference or detrend first.
With the normal output, levels are clipped to `[1e-7, 1 − 1e-7]`, so
values stay within about ±5.2.

Results match sklearn's `QuantileTransformer`, apart from a constant
training series, which maps to the middle of the range here.

## Box-Cox

`box_cox` stabilises variance — turns a series whose variance grows
with its mean into something approximately homoscedastic.

```rust,no_run
use gannet::{box_cox, inv_box_cox, Lambda};

// Caller-supplied λ
let out = box_cox(&y, 0.5)?;
let recovered = inv_box_cox(&out.transformed, out.lambda)?;

// Maximum-likelihood λ
let mle = box_cox(&y, Lambda::Mle)?;

// Pearson-correlation-with-normal-quantiles λ (Q-Q based, robust)
let qq = box_cox(&y, Lambda::Pearsonr)?;

// Guerrero (1993) variance-stabilisation λ
let g = box_cox(&y, Lambda::Guerrero { period: 12 })?;
# Ok::<(), gannet::BoxCoxError>(())
```

| `Lambda` variant | Matches | Use when |
| --- | --- | --- |
| `Fixed(f64)` | — | You already have a λ. |
| `Mle` | `scipy.stats.boxcox(x)` | Default for non-seasonal series. |
| `Pearsonr` | `scipy.stats.boxcox_normmax(x, method = "pearsonr")` | Robust to outliers. |
| `Guerrero { period }` | R `forecast::BoxCox.lambda(method = "guerrero")` | Forecasting workflows with seasonal data. |

`BoxCoxOutput` carries `transformed: Vec<f64>` and `lambda: f64`; the
`lambda` is always returned so `inv_box_cox` can be called without
extra bookkeeping.

`box_cox` requires strictly positive `y`. For series that include
zeros or negatives, use `yeo_johnson` instead.

## Yeo-Johnson

`yeo_johnson(y, lambda)` and the fitted `YeoJohnson` type extend
Box-Cox to any real value. They take the same `Lambda` argument:
`Fixed`, `Mle` (matches `scipy.stats.yeojohnson(x)`), or `Pearsonr`.
`Guerrero` assumes positive data and returns
`YeoJohnsonError::UnsupportedLambda`. The estimators search λ in
`[-2, 2]`. `inv_yeo_johnson(z, lambda)` undoes the transform and
returns `YeoJohnsonError::NonInvertible` when a value lies outside the
range the forward transform can produce.

## Differencing

`difference(y, d)` applies `y[t] − y[t−1]` `d` times, matching R
`diff(y, differences = d)`. `seasonal_difference(y, period, d)` does the same
at lag `period`. Both shorten the series: each order drops `lag`
leading values. Use `ndiffs` and `nsdiffs` to pick the orders.

`Differencer` and `SeasonalDifferencer` remember the values that
differencing discards, so they can undo it:

```rust,no_run
use gannet::{Differencer, SeasonalDifferencer};

let sdiff = SeasonalDifferencer::fit(&y_train, 12, 1)?;
let s = sdiff.transform(&y_train);
let diff = Differencer::fit(&s, 1)?;
let w = diff.transform(&s);
// … model on w, forecast w_hat …
let y_hat = sdiff.inverse_forecast(&diff.inverse_forecast(&w_hat));
```

`inverse_transform` rebuilds the fitted series from its differences.
`inverse_forecast` integrates forecasts, continuing from the end of the
fitted series. When chaining, invert in the reverse order.

## Filling gaps

Most of the crate rejects a series with a `NaN` in it, or lets the
`NaN` spread through the result. Fill the gaps first. All three
functions return a series the same length as the input and treat `NaN`
and infinities as missing.

```rust,no_run
use gannet::{backward_fill, forward_fill, linear_interpolate};

let held = forward_fill(&y);          // repeat the last known value
let pulled = backward_fill(&y);       // take the next known value
let lined = linear_interpolate(&y);   // straight line across each gap
```

| Function | A gap at the start | A gap at the end | Looks ahead |
| --- | --- | --- | --- |
| `forward_fill` | left missing | filled | no |
| `backward_fill` | filled | left missing | yes |
| `linear_interpolate` | nearest value | nearest value | yes |

`forward_fill` uses only the past, so it's the safe choice for data a
forecast will be tested on. The other two borrow from the future. To
cover a gap at the start as well, chain them:
`backward_fill(&forward_fill(&y))`.

`linear_interpolate` is the fill that `Missing::Interpolate` applies
inside `stl` and `seasonal_decompose`. A series with no finite value
comes back unchanged from all three.

## Detrending and seasonal adjustment

`detrend(y, degree)` subtracts a least-squares polynomial in time:
degree 1 removes a straight line, degree 0 the mean. For degree 1 it
matches `scipy.signal.detrend`. `deseasonalize(y, period, mode)`
removes the seasonal pattern estimated by
[`seasonal_decompose`](./seasonal_decompose.md): one value per phase of
the cycle, subtracted in additive mode and divided out in
multiplicative mode.

`Detrender` and `Deseasonalizer` are the fitted forms. Like the
differencers, they have `transform`, `inverse_transform`, and
`inverse_forecast`, which extrapolates the trend or continues the
seasonal phase past the end of the fitted series:

```rust,no_run
use gannet::{DecomposeMode, Deseasonalizer, Detrender};

let ds = Deseasonalizer::fit(&y_train, 12, DecomposeMode::Additive)?;
let adjusted = ds.transform(&y_train);
let dt = Detrender::fit(&adjusted, 1)?;
let r = dt.transform(&adjusted);
// … model on r, forecast r_hat …
let y_hat = ds.inverse_forecast(&dt.inverse_forecast(&r_hat));
```

Both skip `NaN` when fitting and leave it in place in the output.

## Errors

`BoxCoxError`:

- `NonPositive` — `y` contains a non-positive value.
- `NonFinite` — `y` contains `NaN` or `±Inf`.
- `NonInvertible { value, lambda }` — when running `inv_box_cox`, the
  transformed value violates `1 + λ·y > 0`.
- `OptimizationFailed` — the λ search didn't converge.

## Scaling

`min_max_scale` on uniform-random doubles, single-threaded, AVX2 + FMA
on an M2 Pro. R is `(x - min(x)) / (max(x) - min(x))`.

| n | gannet | R 4.6 | rust ns/elem |
| ---: | ---: | ---: | ---: |
| 10 000        |    0.02 ms |     0.14 ms |  1.96 |
| 100 000       |    0.20 ms |     2.59 ms |  1.98 |
| 1 000 000     |    1.93 ms |    12.85 ms |  1.93 |
| 10 000 000    |   14.54 ms |   154.42 ms |  1.45 |
| 100 000 000   |  108.54 ms | 1 763.33 ms |  1.09 |
| 500 000 000   |   2.69 s   |   13.35 s   |  5.39 |
| 1 000 000 000 |  20.83 s   |   86.24 s   | 20.83 |

Three regimes:

- **n ≤ 10⁸ (compute-bound)** — ~1–2 ns/elem, near the AVX2 limit of
  one cycle per 4-element chunk.
- **n = 10⁸ sweet spot** — 1.09 ns/elem; large enough to amortize
  dispatch overhead, small enough that working data stays warm in
  DRAM.
- **n ≥ 5 × 10⁸ (bandwidth-bound)** — both implementations slow per
  element. gannet stays ~4× ahead because the kernel makes
  **two** passes (`finite_min_max` then `affine_into`) versus R's
  three (`min`, `max`, then the rescale), and writes into a
  pre-allocated `Vec` rather than allocating fresh intermediates.

At n = 10⁹ the run consumes ~16 GB peak resident. That's the wall on
a 17 GB box; pushing further needs more RAM or a streaming algorithm.

Reproduce with `cargo run --release --example bench_minmax_huge`.
