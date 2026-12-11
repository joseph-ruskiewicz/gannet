# STL forecasting

`stl_forecast` pairs an STL decomposition with a forecaster of your
choice. STL removes the seasonal pattern, the forecaster projects the
seasonally adjusted series, and the last seasonal cycle is put back on
top.

```rust,no_run
use gannet::{arima, stl_forecast, ArimaOpts, StlOpts};

let fit = stl_forecast(&y, StlOpts::new(12), |adjusted| {
    arima(adjusted, ArimaOpts::new(1, 1, 0))
})?;
let next_year = fit.forecast(12);
let with_bands = fit.forecast_with_intervals(12, 0.05);
# Ok::<(), Box<dyn std::error::Error>>(())
```

It lives in `gannet::models::composite` and needs the `models` feature.
It is the counterpart of statsmodels' `STLForecast` and R's
`forecast::stlm`.

Use it when a series has a seasonal pattern that a non-seasonal model
would miss, or one that drifts over time, which STL tracks and a fixed
seasonal term does not.

## Choosing the forecaster

The third argument is any function from the adjusted series to a fitted
model:

| Forecaster | Call |
| --- | --- |
| ARIMA | `\|a\| arima(a, ArimaOpts::new(p, d, q))` |
| auto ARIMA | `\|a\| auto_arima(a, AutoArimaOpts::default())` |
| Exponential smoothing (ETS) | `\|a\| auto_holt_winters(a, AutoHoltWintersOpts::holt())` |
| Theta | `\|a\| theta(a, ThetaOpts::new())` |
| Random walk with drift | `drift` |

The fitted model must implement the `Forecaster` trait
(`gannet::models::Forecaster`), which `ArimaFit`, `HoltWintersFit`,
`BaselineFit`, and `ThetaFit` do. Implement it for your own type to
plug in another model. `StlForecast` implements it too, so a composite
can stand in wherever a forecaster is expected.

## What comes back

`StlForecast` holds the `decomposition`, the `adjusted` series, the
fitted `model`, and the `mode`. `seasonal_forecast(steps)` returns the
seasonal part of the forecast on its own.

In multiplicative mode (`StlOpts::with_mode`) the adjusted series is
`y / seasonal` and the forecast is multiplied by the seasonal pattern.

## Prediction intervals

The intervals are the model's, shifted or scaled by the seasonal
pattern. They treat that pattern as known, so they understate the
uncertainty a little. statsmodels makes the same simplification.

## Errors

`StlForecastError::Stl` wraps a failed decomposition, and
`StlForecastError::Model` wraps whatever error the forecaster returned.
