# Holt-Winters

Three-parameter exponential smoothing. You pick `α` (level), `β`
(trend), and `γ` (seasonal); the routine builds the smoothing recursion
and returns the in-sample fit plus enough state to forecast forward.

```rust,no_run
use gannet_stats::{holt_winters, HoltWintersOpts, DecomposeMode};

let fit = holt_winters(&y, HoltWintersOpts {
    alpha: 0.4,
    beta:  0.1,
    gamma: 0.3,
    seasonal_periods: 12,
    mode: DecomposeMode::Additive,
})?;
let forecast = fit.forecast(24);   // 24 steps ahead
# Ok::<(), gannet_stats::HoltWintersError>(())
```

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
| `opts` | The options the model was fitted with. |

`fit.forecast(h)` produces `h` steps ahead, cycling through `seasonal`
when seasonal smoothing is active.

## Errors

`HoltWintersError` covers `InvalidAlpha`, `InvalidBeta`, `InvalidGamma`
(each requires `[0, 1]`), `NonFinite`, `SeriesTooShort` (seasonal mode
needs `n ≥ 2m`; Holt's linear needs `n ≥ 2`), and
`NonPositiveForMultiplicative`.

## When to use Holt-Winters over ARIMA

- You want a simple, interpretable smoother whose parameters you set
  directly.
- You don't want to fit a model — you've already chosen `α`, `β`, `γ`
  from somewhere (rule of thumb, last fit, manual tuning).
- Speed matters and ARIMA is overkill.

Reach for [`arima`](./arima.md) or [`auto_arima`](./auto_arima.md) when
you want statistically optimal parameter estimation, prediction
intervals, or AIC-based model selection.
