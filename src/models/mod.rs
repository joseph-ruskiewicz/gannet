//! Forecasting, regression and clustering. The `models` feature is on by default.
//!
//! Start with a seasonal baseline. A period of three repeats the last
//! three observations in order.
//!
//! ```
//! let fit = gannet::seasonal_naive(&[1., 2., 3., 4., 5., 6.], 3).unwrap();
//! assert_eq!(fit.forecast(4), [4., 5., 6., 4.]);
//! ```
//!
//! # Choosing a model
//!
//! - [`mod@arima`] — [`fn@arima`], [`fn@arima_with_predictors`],
//!   [`fn@auto_arima`], with
//!   [`ArimaFit::forecast`](arima::ArimaFit::forecast) and
//!   prediction intervals.
//! - [`mod@holt_winters`] — [`fn@holt_winters`] and
//!   [`fn@auto_holt_winters`], which estimates the smoothing parameters, with multi-step
//!   [`HoltWintersFit::forecast`](holt_winters::HoltWintersFit::forecast).
//! - [`mod@theta`] — [`fn@theta`] and [`fn@dynamic_theta`], the
//!   Theta method and its dynamic variant.
//! - [`mod@croston`] — [`fn@croston`] for intermittent demand,
//!   in the classic, SBA, and TSB forms.
//! - [`composite`] — [`fn@stl_forecast`], which pairs an STL
//!   decomposition with any [`Forecaster`].
//! - [`mod@backtest`] — [`fn@backtest`], which refits a model on
//!   each cross-validation fold and scores the forecasts.
//! - [`workflow`] — cross-validated selection, parameter grids, ensembles,
//!   conformal intervals and target transformation pipelines.
//! - [`baselines`] — the baselines [`fn@naive`],
//!   [`fn@seasonal_naive`], [`fn@drift`], and [`fn@historic_average`].
//! - [`regressors`] — [`fn@linear_regression`] (OLS),
//!   [`fn@ridge`], and [`fn@lasso`], and [`fn@lag_regression`],
//!   which regresses a series on its own lags, rolling means, and
//!   seasonal terms and forecasts recursively.
//! - [`clustering`] — time-series clustering: [`fn@kmeans`]
//!   under Euclidean, DTW (with DTW barycenter averaging), or
//!   soft-DTW, [`fn@kshape`], and [`fn@kmedoids`], with silhouette
//!   and adjusted Rand scores.

pub mod arima;
pub mod backtest;
pub mod baselines;
pub mod classification;
pub mod clustering;
pub mod composite;
pub mod croston;
pub mod forecaster;
pub mod holt_winters;
pub mod multi_step;
#[cfg(feature = "neural")]
pub mod neural;
pub mod patterns;
pub mod regressors;
pub mod theta;
pub mod workflow;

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
pub use baselines::{
    Baseline, BaselineFit, OnlineBaseline, drift, historic_average, naive, seasonal_naive,
};
#[cfg(feature = "catch22")]
pub use classification::Catch22Classifier;
pub use classification::{DtwKnn, DtwKnnRegressor, MiniRocketClassifier};
pub use clustering::{
    KMeansFit, KMeansOpts, KMedoidsFit, KMedoidsInit, KMedoidsOpts, KShapeFit, KShapeOpts, kmeans,
    kmedoids, kshape,
};
pub use composite::{StlForecast, stl_forecast};
pub use croston::{CrostonFit, CrostonOpts, CrostonVariant, croston};
pub use forecaster::{ForecastInputError, ForecastResult, Forecaster, TryForecaster};
pub use holt_winters::ets::{EtsFit, auto_ets};
pub use holt_winters::{
    AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts, auto_holt_winters, holt_winters,
};
pub use multi_step::{MultiStepFit, Strategy, multi_step};
#[allow(deprecated)]
pub use regressors::lag_regression_with_exog;
pub use regressors::{
    LagRegressionFit, LagRegressionOpts, Penalty, RegressionFit, RegressionOpts, lag_regression,
    lag_regression_with_predictors, lasso, linear_regression, ridge,
};
pub use theta::{ThetaFit, ThetaOpts, dynamic_theta, theta};
pub use workflow::{
    Aggregation, Calibration, Comparison, Pipeline, Transform, WorkflowFit, compare_models,
    conformal_radii, parameter_grid,
};
