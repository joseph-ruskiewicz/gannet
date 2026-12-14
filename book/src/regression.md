# Linear regression: OLS, ridge, lasso, and lags

`gannet::models::regressors` fits a straight-line model of one series
on others: `y ≈ intercept + x · coefficients`. It needs the `models`
feature, which is on by default. The functions are also re-exported at
the crate root.

Regressors go in as columns, one slice per variable, the same way
[`arima_with_predictors`](./arima.md) takes them.

## Ordinary least squares

```rust,no_run
use gannet::{linear_regression, RegressionOpts};

// Sales explained by price and advertising.
let fit = linear_regression(&sales, &[&price, &ads], RegressionOpts::new())?;

println!("intercept {:.3}", fit.intercept);
for (j, b) in fit.coefficients.iter().enumerate() {
    println!("x{j}: {b:.3} ± {:.3}, p = {:.4}", fit.std_errors[j], fit.p_values()[j]);
}
println!("R² = {:.3}", fit.r_squared);

// Predict from new values of the same columns.
let predicted = fit.predict(&[&next_price, &next_ads])?;
# Ok::<(), gannet::RegressionError>(())
```

`linear_regression` solves by Householder QR, which stays accurate
when the regressors are correlated. Standard errors assume independent
errors with constant variance. Check that with the
[residual tests](./residual_tests.md): `breusch_pagan` and `white`
take the same columns.

`RegressionOpts::new().with_fit_intercept(false)` forces the fit
through the origin.

## Ridge

```rust,no_run
use gannet::{ridge, RegressionOpts};

let fit = ridge(&y, &[&a, &b, &c], 1.0, RegressionOpts::new())?;
# Ok::<(), gannet::RegressionError>(())
```

Ridge adds a penalty of `lambda` times the sum of squared
coefficients. That shrinks them toward zero, trading a little bias
for a steadier fit. Use it when regressors are many, or so correlated
that least squares can't tell them apart: collinear columns are an
error in `linear_regression` and fine in `ridge`.

`lambda = 0` is least squares. There's no rule for the right value.
Pick it by scoring forecasts on held-out data, for example with the
[cross-validation splitters](./cross_validation.md).

Two things to know:

- The penalty depends on the units of each column, so put the
  regressors on a common scale first, for example with
  [`StandardScaler`](./transforms.md). The intercept is never
  penalised.
- Ridge estimates are biased on purpose, so `std_errors`,
  `t_statistics()`, and `p_values()` are `NaN` for a ridge fit.

## Lasso

```rust,no_run
use gannet::{lasso, RegressionOpts};

let fit = lasso(&y, &[&a, &b, &c], 0.1, RegressionOpts::new())?;
let kept: Vec<usize> = (0..3).filter(|&j| fit.coefficients[j] != 0.0).collect();
# Ok::<(), gannet::RegressionError>(())
```

The lasso penalises the sum of the absolute coefficients. Ridge
shrinks every coefficient a little. The lasso sets the weakest to
exactly zero, so it also picks which regressors to keep. Raise
`lambda` and more drop out.

`lambda` is scikit-learn's `alpha`: the squared error is divided by
`2n` before the penalty is added. That puts it on a different scale
from ridge's `lambda`, so don't carry a value from one to the other.
The two notes under ridge apply here too: scale the columns first, and
there are no standard errors.

The fit runs coordinate descent to a tight tolerance. If it can't
settle it returns `NotConverged`, which in practice means the columns
are on wildly different scales.

## What's in `RegressionFit`

| Field | Meaning |
| --- | --- |
| `intercept` | The intercept, `0` when fitted without one. |
| `coefficients` | One per regressor column, in the order given. |
| `std_errors`, `intercept_std_error` | Standard errors. `NaN` for ridge. |
| `fitted`, `residuals` | In-sample predictions and `y − fitted`. |
| `sse`, `sigma2` | Sum of squared residuals, and `sse / df_residual`. |
| `r_squared`, `adj_r_squared` | Share of variance explained. Without an intercept, R² is measured against `Σy²`, as statsmodels does. |
| `n`, `df_residual` | Observations, and observations minus fitted terms. |
| `lambda` | The ridge or lasso penalty, `0` for least squares. |

Methods: `predict(x)`, `t_statistics()`, and `p_values()` (two-sided,
from the t distribution).

## Parity

Coefficients, standard errors, p-values, and R² match statsmodels'
`OLS`, with and without an intercept. Ridge coefficients match
scikit-learn's `Ridge(alpha = lambda)`, and lasso coefficients its
`Lasso(alpha = lambda)`, zeros included. Lag regressions match
statsmodels' `AutoReg`, with trend, seasonal dummies, Fourier terms,
and outside predictors.

## Errors

`RegressionError` covers `LengthMismatch` (a column's length differs),
`ColumnCount` (`predict` given the wrong number of columns),
`TooFewObservations`, `NoRegressors` (no columns and no intercept),
`NonFinite`, `Singular` (collinear regressors, or a constant column
alongside the intercept), `InvalidLambda`, and `NotConverged` (lasso).
Lag regressions add `InvalidLags` (an empty lag list, a zero, or a
repeat), `InvalidWindow` (a rolling window under 2, or a repeat), and
`InvalidPeriod` (a seasonal period under 2, or Fourier terms with more
than `period / 2` pairs).

## Forecasting from lags

`lag_regression` regresses a series on its own past values and
forecasts by feeding each prediction back in as the next step's lag.

```rust,no_run
use gannet::{lag_regression, LagRegressionOpts};

// Monthly data: the last two months and the same month last year.
let fit = lag_regression(&y, LagRegressionOpts::new(&[1, 2, 12]))?;

let forecast = fit.forecast(12)?;
let f = fit.forecast_with_intervals(12, 0.05)?;   // 95% intervals
# Ok::<(), gannet::RegressionError>(())
```

`LagRegressionOpts::ar(p)` uses every lag from 1 to `p`, which is an
AR(p) model fitted by conditional least squares. That's the estimator
statsmodels' `AutoReg` uses, and the coefficients, forecasts, and
interval widths match it. It is not the same fit as
[`arima`](./arima.md) with that order, which maximises the full
likelihood and can difference the series.

The fit keeps the underlying regression in `fit.regression`, so the
coefficients, standard errors, and R² described above are all there.
The coefficients come in this order: lags as given, rolling means,
trend, seasonal dummies, Fourier terms, then outside predictors.

### More features

The options add terms beyond plain lags. The forecast carries each of
them forward on its own.

```rust,no_run
use gannet::{lag_regression, LagRegressionOpts};

// Daily data with a weekly pattern and a drift.
let opts = LagRegressionOpts::new(&[1, 2, 7])
    .with_rolling_means(&[7, 28])
    .with_trend(true)
    .with_seasonal_dummies(7);
let fit = lag_regression(&y, opts)?;
# Ok::<(), gannet::RegressionError>(())
```

| Option | Adds |
| --- | --- |
| `with_rolling_means(&[7, 28])` | The mean of the 7 and of the 28 values before the one being predicted: a smoothed recent level. |
| `with_trend(true)` | A straight-line time trend. |
| `with_seasonal_dummies(7)` | A level for each season of that period. Best for short periods. |
| `with_fourier(365.25, 3)` | Three sine and cosine pairs of that period: a smooth seasonal pattern in six columns. Best for long or fractional periods. |
| `with_ridge(1.0)` | A ridge fit, for many lags on a short series. |
| `with_lasso(0.01)` | A lasso fit. Give it `LagRegressionOpts::ar(24)` and it keeps the lags that matter. |
| `with_fit_intercept(false)` | No intercept, for a series already centred on zero. |

The series is used as given. For a trending series, add the trend
term or difference first.

Seasons count from the first observation, which is season 0. Dummies
and a full set of Fourier terms (`k = period / 2`) describe the same
pattern, so using both for one period is `Singular`.

The same columns are available on their own in `gannet::transforms::features`,
for `linear_regression` or as `predictors` for ARIMA:
`linear_trend(n, start)`, `seasonal_dummies(n, period, start)`, and
`fourier_terms(n, period, k, start)`. Build the fitting columns with
`start = 0` and the forecast columns with `start = n`.

### With outside predictors

```rust,no_run
use gannet::{lag_regression_with_predictors, LagRegressionOpts};

let fit = lag_regression_with_predictors(&sales, &[&promo, &price], LagRegressionOpts::ar(2))?;

// Forecasting needs the regressors for the forecast period.
let forecast = fit.forecast_with_predictors(&[&next_promo, &next_price])?;
# Ok::<(), gannet::RegressionError>(())
```

Row `t` of each predictor goes with `sales[t]`, so the predictors
have to be known in advance: calendar terms, planned prices,
scheduled promotions. `forecast_intervals_with_predictors` adds intervals, which
take the future predictor values as known.

### Prediction intervals

The variance at step `h` is `σ² · (1 + ψ₁² + … + ψ²ₕ₋₁)`, with the
`ψ` weights built from the lag and rolling-mean coefficients and `σ²`
the regression's
residual variance. It treats the coefficients as known, so the
intervals are a little narrow on short series.

### Building lag columns yourself

`lag_matrix` is the piece underneath. It returns the lag columns and
the target they line up with, for a regression with your own extra
columns or for another model altogether.

```rust,no_run
use gannet::{lag_matrix, linear_regression, RegressionOpts};

let m = lag_matrix(&y, &[1, 7])?;
// m.columns[0] is lag 1, m.columns[1] is lag 7, m.target is y[7..].
let columns: Vec<&[f64]> = m.columns.iter().map(|c| c.as_slice()).collect();
let fit = linear_regression(&m.target, &columns, RegressionOpts::new())?;
# Ok::<(), gannet::RegressionError>(())
```

The first `max(lags)` observations have no complete history and are
dropped. `m.start` is the index of the first row kept.
