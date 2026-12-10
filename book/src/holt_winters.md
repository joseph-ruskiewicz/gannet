# Holt-Winters

Three-parameter exponential smoothing. You pick `α` (level), `β`
(trend), and `γ` (seasonal), or have them [estimated](#estimating-the-parameters);
the routine builds the smoothing recursion and returns the in-sample
fit plus enough state to forecast forward.

```rust,no_run
use gannet::{holt_winters, HoltWintersOpts, DecomposeMode};

let fit = holt_winters(
    &y,
    HoltWintersOpts::new(0.4) // alpha
        .with_beta(0.1)
        .with_gamma(0.3)
        .with_seasonal_periods(12)
        .with_mode(DecomposeMode::Additive),
)?;
let forecast = fit.forecast(24);   // 24 steps ahead
# Ok::<(), gannet::HoltWintersError>(())
```

## Estimating the parameters

`auto_holt_winters` chooses `α`, `β`, and `γ` for you by minimising the
sum of squared one-step-ahead errors. Say which components the model
has, and it returns the same `HoltWintersFit`:

```rust,no_run
use gannet::{auto_holt_winters, AutoHoltWintersOpts, DecomposeMode};

// Simple exponential smoothing: estimate α.
let fit = auto_holt_winters(&y, AutoHoltWintersOpts::ses())?;

// Holt's linear method: estimate α and β.
let fit = auto_holt_winters(&y, AutoHoltWintersOpts::holt())?;

// Holt-Winters with a 12-step cycle: estimate α, β, and γ.
let fit = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12))?;
println!("α = {}, β = {}, γ = {}", fit.opts.alpha(), fit.opts.beta(), fit.opts.gamma());
println!("sse = {}", fit.sse);
let forecast = fit.forecast(24);

// Multiplicative seasonality, with α held at a value you chose.
let fit = auto_holt_winters(
    &y,
    AutoHoltWintersOpts::seasonal(12)
        .with_mode(DecomposeMode::Multiplicative)
        .with_alpha(Some(0.3)),
)?;
# Ok::<(), gannet::HoltWintersError>(())
```

Three things to know about the estimates:

- They lie in `[0.0001, 0.9999]`. An estimate at either end means the
  data wants the limit: `α` near 1 for a random walk, `β` near 0 for a
  steady trend.
- Only the smoothing parameters are estimated. The starting level,
  trend, and seasonal indices are the fixed textbook values described
  below. statsmodels estimates the starting state too by default, so
  its numbers differ unless you pin its state with
  `initialization_method="known"`. With the state pinned, the two
  agree: the test suite checks `α` and `β` against statsmodels 0.14.
- `γ` follows R's `HoltWinters`: the seasonal index is updated from
  the new level. statsmodels updates it from the previous level, so
  the same model has `γ · (1 − α)` there.
- The search is a coarse grid followed by Nelder-Mead from the best
  three grid points, which guards against the local minima this
  objective can have.

## Damped trend

Holt's trend runs on in a straight line for ever, which tends to
overshoot far ahead. A damped trend flattens out: `phi` shrinks the
trend a little more at each step.

```rust,no_run
use gannet::{auto_holt_winters, holt_winters, AutoHoltWintersOpts, HoltWintersOpts};

// Fixed parameters.
let fit = holt_winters(&y, HoltWintersOpts::new(0.4).with_beta(0.1).with_phi(0.9))?;

// Estimate phi along with the rest.
let fit = auto_holt_winters(&y, AutoHoltWintersOpts::holt().with_damped(true))?;
println!("phi = {}", fit.opts.phi());
# Ok::<(), gannet::HoltWintersError>(())
```

`phi = 1` is the ordinary straight-line trend, and the default. With
`phi < 1` the forecast `h` steps ahead adds
`(phi + phi² + … + phiʰ) · trend` and levels off at
`level + phi / (1 − phi) · trend`. It works with seasonal models too,
and does nothing without a trend.

`auto_holt_winters` estimates `phi` in `[0.8, 0.98]`, the range R's
`ets` and statsmodels use. Below it the trend barely matters, and
above it the model can't be told from an undamped one. Pass
`with_phi(Some(value))` to hold it at any value in `(0, 1]`.

## Prediction intervals

```rust,no_run
# use gannet::{holt_winters, HoltWintersOpts};
# let fit = holt_winters(&y, HoltWintersOpts::new(0.4))?;
let f = fit.forecast_with_intervals(12, 0.05);   // 95% intervals
for h in 0..12 {
    println!("{:.1}  [{:.1}, {:.1}]", f.mean[h], f.lower[h], f.upper[h]);
}
# Ok::<(), gannet::HoltWintersError>(())
```

The result is the same `ForecastResult` ARIMA returns: `mean`,
`variance`, `lower`, and `upper`. The error variance is
`sse / (n − p)`, with `p` the number of smoothing parameters in use.

- **Additive models** (SES, Holt, damped Holt, additive Holt-Winters)
  use the exact variance of the equivalent ETS model with additive
  errors. The interval widths match statsmodels' `ETSModel` when its
  starting state is pinned to the same values.
- **Multiplicative seasonal models** have no formula. Their bounds
  come from 5000 simulated future paths with a fixed seed, so they are
  repeatable but carry simulation error, and they need not be
  symmetric about the forecast.

The starting state is fixed, so the first cycle of fitted values sits
close to the data by construction. That makes the variance a little
optimistic on short series.

## Pick the variant by what you turn on

| What you want | `beta` | `gamma` | Equivalent name |
| --- | --- | --- | --- |
| Simple exponential smoothing (SES) | `0` | `0` | `HoltWintersOpts::new(α)` |
| Holt's linear method | `> 0` | `0` | Linear-trend smoothing |
| Holt-Winters additive | `> 0` | `> 0` | `mode = Additive` |
| Holt-Winters multiplicative | `> 0` | `> 0` | `mode = Multiplicative` |

`HoltWintersOpts::new(alpha)` is the SES shortcut — it sets `β = γ = 0`
and leaves you with a flat-line forecast at the final level.

## Multiplicative vs additive

- **`Additive`** — seasonal swing the same size regardless of level.
  `forecast_h = L + h·b + S_{h mod m}`.
- **`Multiplicative`** — seasonal swing scales with level. Requires
  strictly positive `y` (any zero or negative value returns an error).
  `forecast_h = (L + h·b) · S_{h mod m}`.

## What's in `HoltWintersFit`

| Field | Meaning |
| --- | --- |
| `fitted` | In-sample one-step-ahead fitted values, same length as `y`. |
| `level` | Final smoothed level. |
| `trend` | Final smoothed trend (`0.0` when `β = 0`). |
| `seasonal` | Final seasonal indices in time order (empty when `γ = 0`). |
| `opts` | The options the model was fitted with. After `auto_holt_winters`, these hold the estimates. |
| `sse` | Sum of squared one-step-ahead errors. |

`fit.forecast(h)` produces `h` steps ahead, cycling through `seasonal`
when seasonal smoothing is active. `fit.forecast_with_intervals(h,
alpha)` adds prediction intervals.

## Errors

`HoltWintersError` covers `InvalidAlpha`, `InvalidBeta`, `InvalidGamma`
(each requires `[0, 1]`), `InvalidPhi` (requires `(0, 1]`), `NonFinite`, `SeriesTooShort` (seasonal mode
needs `n ≥ 2m`; Holt's linear needs `n ≥ 2`), and
`NonPositiveForMultiplicative`. `auto_holt_winters` returns the same
errors, and needs at least 3 observations (`2m + 1` with a seasonal
term) so that different parameters give different fits.

## When to use Holt-Winters over ARIMA

- You want a simple, interpretable smoother with at most four
  parameters, set by hand or estimated.
- Speed matters and ARIMA is overkill.

Reach for [`arima`](./arima.md) or [`auto_arima`](./auto_arima.md) when
you want AIC-based model selection or exogenous regressors.
