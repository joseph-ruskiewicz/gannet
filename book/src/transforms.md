# Transforms

Pre-processing helpers: centering, scaling, and Box-Cox variance
stabilisation. Free functions for one-shot use; fit/transform structs
for the train/test workflow where you compute the parameters once and
apply them again later.

## Free functions

```rust,no_run
use rust_stats::{center, z_score, min_max_scale};

let centered = center(&y);          // y − mean(y)
let z        = z_score(&y);         // (y − mean) / sd
let unit     = min_max_scale(&y);   // mapped into [0, 1]
```

All three skip non-finite entries when computing statistics and pass
`NaN` through untouched. The reductions go through hand-rolled
`core::arch` SIMD with runtime ISA dispatch — AVX2 + FMA on x86_64
(CPUID-gated), NEON on aarch64, scalar fallback elsewhere.

## Fit / transform / inverse_transform

```rust,no_run
use rust_stats::{StandardScaler, MinMaxScaler};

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

## Box-Cox

`box_cox` stabilises variance — turns a series whose variance grows
with its mean into something approximately homoscedastic.

```rust,no_run
use rust_stats::{box_cox, inv_box_cox, Lambda};

// Caller-supplied λ
let out = box_cox(&y, 0.5)?;
let recovered = inv_box_cox(&out.transformed, out.lambda)?;

// Maximum-likelihood λ
let mle = box_cox(&y, Lambda::Mle)?;

// Pearson-correlation-with-normal-quantiles λ (Q-Q based, robust)
let qq = box_cox(&y, Lambda::Pearsonr)?;

// Guerrero (1993) variance-stabilisation λ
let g = box_cox(&y, Lambda::Guerrero { period: 12 })?;
# Ok::<(), rust_stats::BoxCoxError>(())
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
zeros or negatives, shift by `min + ε` first or use the
[Yeo-Johnson](https://en.wikipedia.org/wiki/Power_transform) transform
(not currently in rust-stats; open an issue if you need it).

## Errors

`BoxCoxError`:

- `NonPositive` — `y` contains a non-positive value.
- `NonFinite` — `y` contains `NaN` or `±Inf`.
- `NonInvertible { value, lambda }` — when running `inv_box_cox`, the
  transformed value violates `1 + λ·y > 0`.
- `OptimizationFailed` — the λ search didn't converge.
