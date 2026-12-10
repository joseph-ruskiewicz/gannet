//! Time-series analysis. Currently: ARIMA, seasonal decomposition,
//! Holt-Winters exponential smoothing, and baseline forecasts.

pub mod arima;
pub mod holt_winters;
pub mod naive;
pub mod seasonal;

pub use arima::{
    arima, arima_with_exog, auto_arima, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts,
    ForecastResult,
};
pub use holt_winters::{
    auto_holt_winters, holt_winters, AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts,
};
pub use naive::{drift, historic_average, naive, seasonal_naive, Baseline, BaselineFit};
pub use seasonal::{
    seasonal_decompose, stl, DecomposeMode, Decomposition, Missing, SeasonalDecomposeOpts,
    SeasonalWindow, StlOpts,
};
