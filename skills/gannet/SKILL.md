---
name: gannet
description: Use the Gannet Rust crate or gannet-ts Python package for time-series analysis, forecasting, decomposition, diagnostics, feature extraction, and backtesting, including NumPy and Polars integrations. Use when writing, explaining, or debugging code that uses Gannet.
---

# Gannet

Match the project's language, installed version and data container. The [guide](https://gannet-ts.dev/) has Rust, Rust + Polars, Python and Python + Polars examples. Check signatures in [Rust API docs](https://docs.rs/gannet/) or the installed Python public modules. Python wrappers can reorder arguments and wrap native results.

## Choose the interface

- Rust uses slices of `f64`. The default features include `models`, `catch22` and `spectral`. Add `datasets` for fixtures, `arrow` for Arrow, `polars` for eager adapters or `polars-lazy` for `gannet::polars_compat::GannetExpr`.
- Python installs as `gannet-ts` and imports as `gannet_ts`. Pass a one-dimensional numeric sequence. Forecast functions return objects with a `.mean` array. Check whether the chosen model supports intervals before using `.lower` and `.upper`.
- For Python Polars, install `gannet-ts[polars]` and import `gannet_ts.polars as gp`. Sort each series by time. Use expressions such as `gp.ewma("sales", span=6, by="month").over("store")` for aligned output. Forecasts change row count. See the [Polars guide](https://gannet-ts.dev/polars.html) for grouping and future dates.

## Evaluate a forecast

Check cadence, duplicate timestamps and gaps before choosing a period. A period counts observations per cycle. Steps count future observations. Keep series separate and fit preprocessing inside each training fold. Compare models on identical dates and horizons using only predictors available at the forecast origin.

These examples hold out the final year of monthly airline data. Both should give RMSE near 50.71. Replace the training data and horizon for the user's series. Use a naive baseline when there's no seasonal cycle.

```python
import gannet_ts as gt
from gannet_ts.datasets import air_passengers

y = air_passengers().values
forecast = gt.seasonal_naive_forecast(y[:-12], 12, period=12)
print(gt.rmse(y[-12:], forecast.mean))
```

With `gannet = { version = "0.1.2", features = ["datasets"] }` in Cargo dependencies:

```rust
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let air = gannet::datasets::air_passengers();
    let (train, actual) = air.values.split_at(air.values.len() - 12);
    let fit = gannet::seasonal_naive(train, 12)?;
    println!("{}", gannet::metrics::rmse(actual, &fit.forecast(12)));
    Ok(())
}
```

For model selection use [time-series cross-validation](https://gannet-ts.dev/cross_validation.html). Reserve a final test window for reporting. Include the period, horizon, split dates and metric units with the result.
