# ARIMA / SARIMA / ARIMAX

[`arima`] fits an ARIMA(p, d, q) model by Conditional Sum of Squares,
exact Gaussian MLE via Kalman filter, or CSS-ML (CSS for initial values
then MLE refinement). Seasonal SARIMA(p, d, q)(P, D, Q)[m] and
exogenous regressors (ARIMAX) work through the same entry point.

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

```rust,no_run
# use gannet::{arima, ArimaOpts};
# let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
let point = fit.forecast(24);                              // 24 points ahead
let bands = fit.forecast_intervals_exog(&[], 0.05);        // 95% PI, no exog
// bands.mean / variance / lower / upper are length-24 vectors.
```

For ARIMAX you call [`arima_with_exog`] to fit and `forecast_exog` /
`forecast_intervals_exog` to forecast — each takes a slice of regressor
columns of length `steps`.

## What's in `ArimaFit`

| Field | Meaning |
| --- | --- |
| `phi`, `theta` | AR / MA coefficients. |
| `seasonal_phi`, `seasonal_theta` | Seasonal AR / MA coefficients. |
| `beta` | Exogenous-regressor coefficients (empty for `arima`). |
| `intercept` | Mean of the differenced series (or OLS intercept for ARIMAX). |
| `*_se` | Standard errors from the numerical Hessian of the objective the fit minimised: the conditional sum of squares for CSS, the Kalman likelihood otherwise. |
| `sigma2` | Innovation variance. For CSS, the sum of squared innovations over the observations the recursion doesn't condition on. Otherwise the Kalman filter's estimate. |
| `log_likelihood`, `aic`, `aicc`, `bic` | Gaussian log-likelihood and the criteria built on it. Conditional for CSS, exact for MLE and CSS-ML. They match R's `arima`. |
| `fitted` | Kalman one-step-ahead predictions on the original scale, same length as `y`. |
| `residuals` | `y − fitted`. |
| `n_obs` | Observations left after differencing, `n - d - D·m`. |
| `opts` | The `ArimaOpts` that produced this fit. |

`fit.ljung_box(lags)` returns a Ljung-Box test on the residuals, with
χ² degrees of freedom reduced by `p + q + P + Q`.

## ARIMAX (exogenous regressors)

```rust,no_run
use gannet::{arima_with_exog, ArimaOpts};

let temp:     Vec<f64> = vec![/* ... */];
let humidity: Vec<f64> = vec![/* ... */];
let exog: &[&[f64]] = &[&temp, &humidity];

let fit = arima_with_exog(&y, exog, ArimaOpts::new(1, 1, 1))?;
// fit.beta has length 2 (one entry per exog column).

let temp_future:     Vec<f64> = vec![/* ... */];
let humidity_future: Vec<f64> = vec![/* ... */];
let fcst = fit.forecast_exog(&[&temp_future, &humidity_future]);
# Ok::<(), gannet::ArimaError>(())
```

Fitting is joint MLE: `(β₀, β, φ, Φ, θ, Θ)` are estimated against the
same likelihood, matching R's `arima(xreg = ...)` and statsmodels'
`SARIMAX`.

## Errors

`ArimaError` covers `InvalidOrder`, `SeriesTooShort`, `NonFinite`,
optimiser failure (`OptimizationFailed`), and ill-conditioned Kalman
states.

[`arima`]: https://docs.rs/gannet/latest/gannet/models/arima/fn.arima.html
[`arima_with_exog`]: https://docs.rs/gannet/latest/gannet/models/arima/fn.arima_with_exog.html
