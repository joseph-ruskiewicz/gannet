# ARIMA / SARIMA / ARIMAX

Use [`arima`] to fit a series from its own history. Use [`arima_with_predictors`]
to include external predictors. Both accept seasonal orders through
`ArimaOpts::seasonal` and support the three estimation methods below.

```rust,no_run
use gannet::{arima, ArimaOpts};

let fit = arima(&y, ArimaOpts::new(1, 1, 1))?;     // ARIMA(1, 1, 1)
let forecast = fit.forecast(12);                    // 12-step-ahead
# Ok::<(), gannet::ArimaError>(())
```

If you don't know the order in advance, see [`auto_arima`](./auto_arima.md).

## Choosing the order

`(p, d, q)` are the AR, differencing, and MA orders. Rules of thumb:

1. Plot the series. If it's non-stationary, set `d = 1` (or `2` for
   strongly trending series). Use [`ndiffs`](./diagnostics.md) for a
   KPSS-driven automatic choice.
2. Plot the ACF and PACF of the differenced series. AR(p) shows
   geometric ACF + PACF cutting off at lag `p`; MA(q) shows ACF cutting
   off at lag `q` + geometric PACF.
3. Start small (`p, q ≤ 2`) and only add complexity if residual
   diagnostics ([`ljung_box`](./diagnostics.md)) fail.

For seasonal data:

```rust,no_run
use gannet::{arima, ArimaOpts};

// SARIMA(0, 1, 1)(0, 1, 1)[12] — the "airline model"
let fit = arima(&y, ArimaOpts::seasonal(0, 1, 1, 0, 1, 1, 12))?;
# Ok::<(), gannet::ArimaError>(())
```

## Estimation methods

```rust,no_run
use gannet::{arima, ArimaOpts, ArimaMethod};

let fit = arima(&y, ArimaOpts::new(1, 1, 1).with_method(ArimaMethod::CssMle))?;
# Ok::<(), gannet::ArimaError>(())
```

| Method | What it does | When to use |
| --- | --- | --- |
| `Css` (default) | Minimises CSS recursion (zero pre-sample innovations). | Speed-first. Slightly less efficient at finite `n` than MLE; asymptotically equivalent. |
| `Mle` | Exact Gaussian log-likelihood via Kalman filter on Harvey 1989 state-space form. | Like-for-like with `statsmodels.SARIMAX`. |
| `CssMle` | CSS for initial values, then MLE refinement. | Default in R's `stats::arima(method = "CSS-ML")`. Best accuracy. |

`Css` is ~3–4× faster than `Mle`; on the airline model it's >100×
faster. Use `Css` unless you have a specific reason to want MLE.

## Forecasting

```rust
use gannet::{arima, ArimaOpts};

let y = [10., 12., 11., 13., 12., 15., 14., 13., 15., 17., 16., 18.];
let fit = arima(&y, ArimaOpts::new(0, 1, 0))?;
let bands = fit.forecast_with_intervals(24, 0.05);
assert_eq!(bands.mean.len(), 24);
assert_eq!(bands.variance.len(), 24);
assert_eq!(bands.lower.len(), 24);
assert_eq!(bands.upper.len(), 24);
# Ok::<(), gannet::error::ArimaError>(())
```

For a 95% prediction interval, use `alpha = 0.05`. The tail probability
must be strictly between 0 and 1. For invalid values, including NaN,
`try_forecast_with_intervals` returns `ForecastInputError::InvalidAlpha`.
The convenience methods keep the point forecast and return NaN bounds.
Interval backtests reject invalid values before fitting the first fold.

For ARIMAX, pass one training column per predictor, each of length `y.len()`.
Use `forecast_with_predictors` or `forecast_intervals_with_predictors` with future columns in
the same order. Each future column must contain one value per forecast step.
Use `try_forecast(steps, future)` or `try_forecast_with_intervals(steps, future, alpha)`
to handle missing columns, incorrect lengths, or non-finite values as errors.
The convenience methods panic on invalid predictor inputs. Pass explicit
zero-filled columns to forecast a scenario with zero predictor values.

## What's in `ArimaFit`

| Field | Meaning |
| --- | --- |
| `phi`, `theta` | AR / MA coefficients. |
| `seasonal_phi`, `seasonal_theta` | Seasonal AR / MA coefficients. |
| `beta` | Predictor coefficients (empty for `arima`). |
| `intercept` | Mean of the differenced series when a constant is included. For ARIMAX, the level intercept from the joint fit. Differencing makes that intercept unidentifiable. |
| `*_se` | Standard errors from the numerical Hessian of the objective the fit minimised: the conditional sum of squares for CSS, the Kalman likelihood otherwise. |
| `sigma2` | Innovation variance. For CSS, the sum of squared innovations over the observations the recursion doesn't condition on. Otherwise the Kalman filter's estimate. |
| `log_likelihood`, `aic`, `aicc`, `bic` | Gaussian log-likelihood and the criteria built on it. Conditional for CSS, exact for MLE and CSS-ML. They match R's `arima`. |
| `fitted` | Kalman one-step-ahead predictions on the original scale, same length as `y`. |
| `residuals` | `y − fitted`. |
| `n_obs` | Observations left after differencing, `n - d - D·m`. |
| `opts` | The `ArimaOpts` that produced this fit. |

`fit.ljung_box(lags)` returns a Ljung-Box test on the residuals, with
χ² degrees of freedom reduced by `p + q + P + Q`.

## ARIMAX (predictors)

```rust,no_run
use gannet::{arima_with_predictors, ArimaOpts};

let temp:     Vec<f64> = vec![/* ... */];
let humidity: Vec<f64> = vec![/* ... */];
let predictors: &[&[f64]] = &[&temp, &humidity];

let fit = arima_with_predictors(&y, predictors, ArimaOpts::new(1, 1, 1))?;
// fit.beta has length 2 (one entry per predictor column).

let temp_future:     Vec<f64> = vec![/* ... */];
let humidity_future: Vec<f64> = vec![/* ... */];
let fcst = fit.try_forecast(temp_future.len(), &[&temp_future, &humidity_future])?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Ordinary least squares initializes the regression coefficients. The optimizer
then fits the regression and ARIMA coefficients jointly using the selected
method. This example uses the default, `Css`. Select `Mle` for Gaussian
maximum likelihood or `CssMle` to initialize the likelihood fit with CSS.

## Errors

`ArimaError` covers `InvalidOrder`, `SeriesTooShort`, `NonFinite`,
optimiser failure (`OptimizationFailed`), and ill-conditioned Kalman
states.

[`arima`]: https://docs.rs/gannet/latest/gannet/models/arima/fn.arima.html
[`arima_with_predictors`]: https://docs.rs/gannet/latest/gannet/models/arima/fn.arima_with_predictors.html
