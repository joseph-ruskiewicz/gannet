# Linear regression: OLS and ridge

`gannet::models::regression` fits a straight-line model of one series
on others: `y ≈ intercept + x · coefficients`. It needs the `models`
feature, which is on by default. The functions are also re-exported at
the crate root.

Regressors go in as columns, one slice per variable, the same way
[`arima_with_exog`](./arima.md) takes them.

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
| `lambda` | The ridge penalty, `0` for least squares. |

Methods: `predict(x)`, `t_statistics()`, and `p_values()` (two-sided,
from the t distribution).

## Parity

Coefficients, standard errors, p-values, and R² match statsmodels'
`OLS`, with and without an intercept. Ridge coefficients match
scikit-learn's `Ridge(alpha = lambda)`.

## Errors

`RegressionError` covers `LengthMismatch` (a column's length differs),
`ColumnCount` (`predict` given the wrong number of columns),
`TooFewObservations`, `NoRegressors` (no columns and no intercept),
`NonFinite`, `Singular` (collinear regressors, or a constant column
alongside the intercept), and `InvalidLambda`.

## Regression for forecasting

To forecast with these, the columns have to be known at forecast
time: lags of the series, calendar terms, or outside variables you
have in advance. There is no helper yet that builds lag columns or
feeds each forecast back in as the next step's lag.
