//! Time-series analysis. Currently: ARIMA, seasonal decomposition,
//! Holt-Winters exponential smoothing, baseline forecasts, and linear
//! regression.

pub mod arima;
pub mod baselines;
pub mod holt_winters;
pub mod regression;
pub mod seasonal;

pub use arima::{
    arima, arima_with_exog, auto_arima, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts,
    ForecastResult,
};
pub use baselines::{drift, historic_average, naive, seasonal_naive, Baseline, BaselineFit};
pub use holt_winters::{
    auto_holt_winters, holt_winters, AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts,
};
pub use regression::{linear_regression, ridge, RegressionFit, RegressionOpts};
pub use seasonal::{
    seasonal_decompose, stl, DecomposeMode, Decomposition, Missing, SeasonalDecomposeOpts,
    SeasonalWindow, StlOpts,
};
