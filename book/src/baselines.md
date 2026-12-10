# Baselines: naive, seasonal naive, drift, mean

Four forecasts that take no tuning and almost no time. Fit one before
anything else. If a bigger model can't beat it on held-out data, the
bigger model isn't worth running.

They live in `gannet::models::naive` and need the `models` feature,
which is on by default.

| Function | Forecast for step `h` | Use it when |
| --- | --- | --- |
| `naive(y)` | the last value | the series wanders with no clear trend or season |
| `seasonal_naive(y, period)` | the value one season earlier | the series has a seasonal pattern |
| `drift(y)` | the last value plus `h` × the average change | the series trends |
| `historic_average(y)` | the mean of the series | the series is stationary |

## Forecasting

```rust
use gannet::seasonal_naive;

let y = [10.0, 20.0, 30.0, 11.0, 21.0, 31.0];
let fit = seasonal_naive(&y, 3).unwrap();
assert_eq!(fit.forecast(4), [11.0, 21.0, 31.0, 11.0]);
```

Each function returns a `BaselineFit`:

- `fitted` holds the in-sample one-step forecasts, the same length as
  the input. It's `NaN` where the method has nothing to go on yet: the
  first point for `naive` and `drift`, the first season for
  `seasonal_naive`.
- `residuals` is `y − fitted`.
- `sigma` is the residual standard deviation.
- `slope` is the average change per step. It's zero unless you called
  `drift`.
- `method` says which baseline it is.

## Prediction intervals

```rust,no_run
use gannet::drift;

let fit = drift(&y).unwrap();
let f = fit.forecast_with_intervals(12, 0.05); // 95% intervals
for h in 0..12 {
    println!("{:.1}  [{:.1}, {:.1}]", f.mean[h], f.lower[h], f.upper[h]);
}
```

`forecast_with_intervals(steps, alpha)` returns the same
`ForecastResult` that ARIMA does: `mean`, `variance`, `lower`, and
`upper`. The standard error at step `h` is `sigma` times:

| Method | Multiplier |
| --- | --- |
| naive | `√h` |
| seasonal naive | `√(⌊(h − 1) / period⌋ + 1)` |
| drift | `√(h · (1 + h / (n − 1)))` |
| historic average | `√(1 + 1/n)` |

The intervals assume uncorrelated, normal residuals with constant
variance. Check that with the [residual tests](./residual_tests.md)
before leaning on them.

## Scoring a model against a baseline

`mase` in [`gannet::evaluation`](./evaluation.md) does this in one
number: it divides a forecast's error by the in-sample error of the
naive (or seasonal naive) forecast. Below 1 beats the baseline.

To compare on held-out data directly:

```rust,no_run
use gannet::evaluation::{expanding_window_split, mae};
use gannet::{auto_arima, seasonal_naive, AutoArimaOpts};

let (mut base, mut model) = (0.0, 0.0);
let folds = expanding_window_split(y.len(), 120, 12);
for fold in &folds {
    let (train, test) = fold.slices(&y);
    base += mae(test, &seasonal_naive(train, 12).unwrap().forecast(test.len()));
    let mut opts = AutoArimaOpts::new();
    opts.seasonal_period = 12;
    model += mae(test, &auto_arima(train, opts).unwrap().forecast(test.len()));
}
println!("seasonal naive {:.3}, auto_arima {:.3}", base / folds.len() as f64, model / folds.len() as f64);
```

## Errors

Every function returns `Err(BaselineError)` for a series that's too
short (fewer than 2 points, or no more than `period` points for
`seasonal_naive`), a `period` of zero, or a non-finite value.

## Reference

The formulas are from Hyndman & Athanasopoulos, *Forecasting:
Principles and Practice*, section 5.2. Forecasts, `sigma`, and
intervals match statsforecast's `Naive`, `SeasonalNaive`,
`RandomWalkWithDrift`, and `HistoricAverage`.
