//! Regression models: ordinary least squares, ridge, and lasso, and the
//! lag regression that applies them to a series' own past.
//!
//! - [`linear_regression`], [`ridge`], and [`lasso`] fit
//!   `y ≈ intercept + x · coefficients` to regressor columns you supply:
//!   lagged values, outside variables, or the trend, seasonal-dummy, and
//!   Fourier columns from
//!   [`transforms::features`](crate::transforms::features).
//! - [`lag_regression`] builds those columns from the series itself and
//!   forecasts recursively.
//!   [`lag_matrix`](crate::transforms::features::lag_matrix) is the
//!   builder on its own.

pub mod lag;
pub mod linear;

#[allow(deprecated)]
pub use lag::lag_regression_with_exog;
pub use lag::{
    lag_regression, lag_regression_with_predictors, LagRegressionFit, LagRegressionOpts, Penalty,
};
pub use linear::{lasso, linear_regression, ridge, RegressionFit, RegressionOpts};
