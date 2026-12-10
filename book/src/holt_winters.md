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
- The search is a coarse grid followed by Nelder-Mead from the best
  three grid points, which guards against the local minima this
  objective can have.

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
when seasonal smoothing is active.

## Errors

`HoltWintersError` covers `InvalidAlpha`, `InvalidBeta`, `InvalidGamma`
(each requires `[0, 1]`), `NonFinite`, `SeriesTooShort` (seasonal mode
needs `n ≥ 2m`; Holt's linear needs `n ≥ 2`), and
`NonPositiveForMultiplicative`. `auto_holt_winters` returns the same
errors, and needs at least 3 observations (`2m + 1` with a seasonal
term) so that different parameters give different fits.

## When to use Holt-Winters over ARIMA

- You want a simple, interpretable smoother with at most three
  parameters, set by hand or estimated.
- Speed matters and ARIMA is overkill.

Reach for [`arima`](./arima.md) or [`auto_arima`](./auto_arima.md) when
you want prediction intervals or AIC-based model selection.
