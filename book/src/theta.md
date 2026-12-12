# Theta and Dynamic Theta

The Theta method forecasts with simple exponential smoothing plus a
share of the series' straight-line trend. It won the M3 competition and
is a strong, cheap benchmark for trended data.

```rust,no_run
use gannet::{dynamic_theta, theta, ThetaOpts};

let fit = theta(&y, ThetaOpts::new())?;
let next = fit.forecast(12);
let with_bands = fit.forecast_with_intervals(12, 0.05);   // 95% intervals

let dynamic = dynamic_theta(&y, ThetaOpts::new())?;
# Ok::<(), gannet::ThetaError>(())
```

Both live in `gannet::models::theta` and need the `models` feature,
which is on by default.

| Function | Trend line | Use it when |
| --- | --- | --- |
| `theta` | fitted once to the whole series | you want the classic method |
| `dynamic_theta` | refitted at each step from the data so far | the trend changes over the series, or you want in-sample errors that don't see the future |

## The model

These are the STM and DSTM models of Fiorucci et al. (2016). With
`c = 1 − 1/θ`, level `ℓ`, and a trend line with intercept `A` and slope
`B`:

```text
one-step forecast:  μ[t] = ℓ[t−1] + c · ( (1−α)^(t−1) · A + (1 − (1−α)^t)/α · B )
level update:       ℓ[t] = α · y[t] + (1−α) · ℓ[t−1]
```

Forecasts past the end of the series rise by `c · B` per step. With the
default `θ = 2` that is half the trend slope.

The smoothing weight `α` (kept in `[0.01, 0.99]`) and the initial level
are chosen to minimise the sum of squared one-step errors.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `with_theta` | `2.0` | θ ≥ 1. `1` gives plain exponential smoothing; larger values follow more of the trend. |
| `with_alpha` | `None` | Fix the smoothing weight instead of estimating it. |
| `with_seasonal_periods` | `0` | With a period of 2 or more, test for seasonality and adjust if it's there. |
| `with_mode` | `Multiplicative` | How the seasonal pattern is removed. |

## Seasonal data

Set the period and the series is tested for seasonality: the
autocorrelation at the seasonal lag must be significant at the 90%
level, the test R's `thetaf` uses. If it passes, the series is
seasonally adjusted with the classical decomposition before fitting,
and the pattern is put back onto the forecasts. `fit.seasonal_mode`
says whether that happened.

A series with zero or negative values is adjusted additively, since
multiplicative adjustment needs positive data. A strongly trended
series can pass the test without being seasonal, because trend raises
the autocorrelation at every lag.

## Prediction intervals

The forecast-error variance at step `h` is `sigma² · (1 + (h − 1) · α²)`
(Hyndman & Billah 2003). With multiplicative seasonal adjustment the
interval is scaled by the seasonal index along with the forecast.

## Parity

With `α` fixed at the value statsmodels estimates, `theta` reproduces
`statsmodels.tsa.forecasting.theta.ThetaModel` forecasts to nine
significant figures. The estimated `α` itself differs: statsmodels fits
it by maximum likelihood on an IMA(1, 1) model, and gannet by least
squares on the model above.

`dynamic_theta` follows the published DSTM equations. Past the end of
the data it feeds each forecast back in as the next observation, so the
trend line keeps updating over the horizon. With `α` fixed, its
forecasts match R's `forecTheta::dstm` to ten significant figures, and
`theta` matches `forecTheta::stm` the same way. With `α` estimated,
non-seasonal forecasts match statsforecast's `DynamicTheta` to
rounding, and seasonal ones to about 0.005 on a series near 100.
