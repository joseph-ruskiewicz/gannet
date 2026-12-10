# Diagnostics

Tools for checking model residuals and deciding how to difference a
series. Most of these are used internally by [`auto_arima`](./auto_arima.md);
they're also `pub` so you can run them yourself. They all live in
`gannet::diagnostics`. `nsdiffs` and `seasonal_strength` decompose the
series, so they need the `models` feature (on by default).

## Ljung-Box test

Tests the null hypothesis that the first `lags` autocorrelations of a
series are jointly zero. The standard residual diagnostic for ARIMA:
small `p_value` → residuals still carry structure → the model is too
small.

```rust,no_run
use gannet::diagnostics::ljung_box;

let lb = ljung_box(&residuals, 10, 0);
println!("Q = {:.4}, p = {:.4}, df = {}", lb.q, lb.p_value, lb.df);
```

The third argument is the number of fitted ARMA parameters; the χ²
degrees of freedom are `lags − fitted_params`. For a raw white-noise
check pass `0`.

If you already have an `ArimaFit`, the convenience method handles the
bookkeeping for you:

```rust,no_run
# use gannet::{arima, ArimaOpts};
# let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
let lb = fit.ljung_box(10);   // df reduced by p + q + P + Q automatically
```

Rule of thumb on `lags`: `min(10, n / 5)` for non-seasonal series,
`2m` for seasonal.

## KPSS test

Tests the null hypothesis of (level- or trend-) stationarity. Small
`p_value` → reject stationarity → the series needs differencing.

```rust,no_run
use gannet::diagnostics::{kpss, KpssRegression};

let result = kpss(&y, KpssRegression::Constant);   // level-stationary
let trend  = kpss(&y, KpssRegression::Trend);      // trend-stationary
```

The default lag truncation matches `tseries::kpss.test` and
`statsmodels.tsa.stattools.kpss` (`floor(4·(n/100)^0.25)`). The result
includes `statistic`, `p_value`, and the lag used.

## ndiffs / nsdiffs

Automatic differencing-order selection — what [`auto_arima`](./auto_arima.md)
calls internally.

```rust,no_run
use gannet::diagnostics::{ndiffs, nsdiffs};

let d = ndiffs(&y, 2);          // KPSS-iterated, cap at d = 2
let big_d = nsdiffs(&y, 12, 1); // seasonal differencing for period 12
```

`ndiffs` iteratively differences and re-runs KPSS until it stops
rejecting stationarity (or hits `max_d`). `nsdiffs` uses the
strength-of-seasonality heuristic (Hyndman 2008):
seasonally-difference until the strength drops below the threshold.

## seasonal_strength

Hyndman & Khandakar's normalised strength measure: `1 − Var(R) / Var(R + S)`
on an STL decomposition with the given period. `0` means no
seasonality, `1` means the residual is much smaller than the
detrended-and-deseasonalised signal.

```rust,no_run
use gannet::diagnostics::seasonal_strength;

let strength = seasonal_strength(&y, 12);
println!("seasonal strength = {strength:.3}");
```

Use it to decide whether to model seasonality at all — below ~0.64
(Hyndman's `nsdiffs` cutoff) is "weak", above is "strong".
