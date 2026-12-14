//! Forecasting models. Currently: ARIMA,
//! Holt-Winters exponential smoothing, Theta, Croston, STL forecasting, baseline forecasts, linear
//! regression, and regression on lags. [`clustering`] holds the
//! unsupervised models: k-means under DTW, k-Shape, and k-medoids.

pub mod arima;
pub mod backtest;
pub mod baselines;
pub mod clustering;
pub mod composite;
pub mod croston;
pub mod forecaster;
pub mod holt_winters;
pub mod regressors;
pub mod theta;

/// Seasonal mode for [`HoltWintersOpts`], re-exported from
/// [`transforms`](crate::transforms).
pub use crate::transforms::decomposition::DecomposeMode;
#[allow(deprecated)]
pub use arima::arima_with_exog;
pub use arima::{
    arima, arima_with_predictors, auto_arima, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts,
};
pub use backtest::{
    backtest, backtest_with_intervals, backtest_with_predictors, Backtest, BacktestError,
    BacktestFold,
};
pub use baselines::{drift, historic_average, naive, seasonal_naive, Baseline, BaselineFit};
pub use clustering::{
    kmeans, kmedoids, kshape, KMeansFit, KMeansOpts, KMedoidsFit, KMedoidsInit, KMedoidsOpts,
    KShapeFit, KShapeOpts,
};
pub use composite::{stl_forecast, StlForecast};
pub use croston::{croston, CrostonFit, CrostonOpts, CrostonVariant};
pub use forecaster::{ForecastInputError, ForecastResult, Forecaster};
pub use holt_winters::{
    auto_holt_winters, holt_winters, AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts,
};
#[allow(deprecated)]
pub use regressors::lag_regression_with_exog;
pub use regressors::{
    lag_regression, lag_regression_with_predictors, lasso, linear_regression, ridge,
    LagRegressionFit, LagRegressionOpts, Penalty, RegressionFit, RegressionOpts,
};
pub use theta::{dynamic_theta, theta, ThetaFit, ThetaOpts};
