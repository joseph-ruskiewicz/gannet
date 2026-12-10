# Forecast accuracy metrics

`gannet::evaluation` scores forecasts against what happened. It's
always built, with no Cargo features needed.

Every metric takes the observed values first and the forecasts second,
and returns one number where lower is better.

```rust,no_run
use gannet::evaluation::{mae, mape, mase, rmse};
use gannet::{arima, ArimaOpts};

// Hold out the last 12 points.
let (train, test) = y.split_at(y.len() - 12);
let fit = arima(train, ArimaOpts::new(1, 1, 1)).unwrap();
let forecast = fit.forecast(12);

println!("MAE  {:.3}", mae(test, &forecast));
println!("RMSE {:.3}", rmse(test, &forecast));
println!("MAPE {:.1}%", mape(test, &forecast));
println!("MASE {:.3}", mase(test, &forecast, train, 12));
```

## The metrics

| Function | Formula | Units |
| --- | --- | --- |
| `mae(actual, forecast)` | mean of `\|a − f\|` | the series' |
| `mse(actual, forecast)` | mean of `(a − f)²` | the series', squared |
| `rmse(actual, forecast)` | `√mse` | the series' |
| `mape(actual, forecast)` | `100 ·` mean of `\|a − f\| / \|a\|` | percent |
| `smape(actual, forecast)` | `100 ·` mean of `2\|a − f\| / (\|a\| + \|f\|)` | percent, 0 to 200 |
| `mase(actual, forecast, train, m)` | `mae /` mean of `\|train_t − train_{t−m}\|` | none |
| `rmsse(actual, forecast, train, m)` | `√(mse /` mean of `(train_t − train_{t−m})²)` | none |
| `pinball_loss(actual, forecast, q)` | mean of `q(a − f)` if `a ≥ f`, else `(1 − q)(f − a)` | the series' |

## Choosing one

`mae` and `rmse` are the easiest to read, since they're in the units
of the series. `rmse` punishes large misses more. Neither compares
across series of different size.

`mape` and `smape` are percentages. `mape` returns percent, not a
fraction: `5.0` means 5%. It blows up when an observed value is zero
and is dominated by values near zero. `smape` is the M3 / M4
competition form. It's bounded, but still jumpy near zero.

`mase` and `rmsse` divide by the in-sample error of the seasonal naive
forecast on the training data. Below 1 means you beat that naive
method. They have no units, so they compare across series, and they
stay defined when the series holds zeros. Pass the seasonal period as
`m`, or `1` for a non-seasonal series. `rmsse` with `m = 1` is the M5
competition metric.

`pinball_loss` scores a quantile forecast. Use it for the ends of a
prediction interval: score the lower bound of a 90% interval with
`q = 0.05` and the upper with `q = 0.95`. At `q = 0.5` it is half the
MAE.

## Edge cases

The slices must be the same length, or the function panics. Other
undefined cases return `NaN` or infinity instead:

- an empty pair of slices gives `NaN`;
- `mape` with a zero observed value gives infinity;
- `smape` counts a pair of zeros as zero error;
- `mase` and `rmsse` give `NaN` when `m` is zero or `train` has `m`
  points or fewer, and infinity when `train` is flat at lag `m`;
- `pinball_loss` gives `NaN` when `q` is outside `[0, 1]`.
