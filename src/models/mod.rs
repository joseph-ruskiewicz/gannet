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
    ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts, arima, arima_with_predictors, auto_arima,
};
pub use backtest::{
    Backtest, BacktestError, BacktestFold, backtest, backtest_with_intervals,
    backtest_with_predictors,
};
pub use baselines::{Baseline, BaselineFit, drift, historic_average, naive, seasonal_naive};
pub use clustering::{
    KMeansFit, KMeansOpts, KMedoidsFit, KMedoidsInit, KMedoidsOpts, KShapeFit, KShapeOpts, kmeans,
    kmedoids, kshape,
};
pub use composite::{StlForecast, stl_forecast};
pub use croston::{CrostonFit, CrostonOpts, CrostonVariant, croston};
pub use forecaster::{ForecastInputError, ForecastResult, Forecaster};
pub use holt_winters::{
    AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts, auto_holt_winters, holt_winters,
};
#[allow(deprecated)]
pub use regressors::lag_regression_with_exog;
pub use regressors::{
    LagRegressionFit, LagRegressionOpts, Penalty, RegressionFit, RegressionOpts, lag_regression,
    lag_regression_with_predictors, lasso, linear_regression, ridge,
};
pub use theta::{ThetaFit, ThetaOpts, dynamic_theta, theta};
