# Forecast accuracy metrics

`gannet::metrics` scores forecasts against what happened. It's
always built, with no Cargo features needed.

Every metric takes the observed values first and the forecasts second,
and returns one number. Lower is better, except for `r2_score` (higher
is better) and `coverage` (closer to the nominal level is better).

```rust,no_run
use gannet::metrics::{mae, mape, mase, rmse};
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
| `coverage(actual, lower, upper)` | fraction with `lower ≤ a ≤ upper` | none, 0 to 1 |
| `winkler_score(actual, lower, upper, alpha)` | mean of width `+ (2 / alpha) ·` distance outside | the series' |
| `r2_score(actual, forecast)` | `1 − Σ(a − f)² / Σ(a − mean(a))²` | none, at most 1 |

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

`coverage` and `winkler_score` score a whole prediction interval. Pass
them the `lower` and `upper` fields of a `ForecastResult`:

```rust,no_run
use gannet::metrics::{coverage, winkler_score};

let f = fit.forecast_with_intervals(test.len(), 0.05);
let hit_rate = coverage(&test, &f.lower, &f.upper);          // want about 0.95
let score = winkler_score(&test, &f.lower, &f.upper, 0.05);
```

`coverage` is the fraction of observations inside the interval. Compare
it with the nominal level: well below means the intervals are too
narrow. It ignores width, so an absurdly wide interval scores 1.
`winkler_score` fixes that. It is the interval's width plus a fine of
`2 / alpha` per unit of miss, so narrow intervals that still hold the
data win. Use `coverage` to check calibration and `winkler_score` to
rank models.

`r2_score` is the share of variance explained, and the one metric here
where higher is better. 1 is perfect, 0 matches predicting the mean,
and it goes negative below that. Pair it with the
[regressors](./regression.md) to score predictions on held-out data. On
the training data of an OLS fit with an intercept it equals
`fit.r_squared`. It's a weak guide for forecasts of a trending series,
where almost any model explains most of the variance.

## Edge cases

The slices must be the same length, or the function panics. Other
undefined cases return `NaN` or infinity instead:

- an empty pair of slices gives `NaN`;
- `mape` with a zero observed value gives infinity;
- `smape` counts a pair of zeros as zero error;
- `mase` and `rmsse` give `NaN` when `m` is zero or `train` has `m`
  points or fewer, and infinity when `train` is flat at lag `m`;
- `pinball_loss` gives `NaN` when `q` is outside `[0, 1]`;
- `winkler_score` gives `NaN` when `alpha` is outside `(0, 1)`;
- `r2_score` gives `NaN` when `actual` is constant.
