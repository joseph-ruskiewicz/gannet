//! Time-series analysis. Currently: ARIMA, seasonal decomposition, and
//! Holt-Winters exponential smoothing.

pub mod arima;
pub mod holt_winters;
pub mod seasonal;

pub use arima::{
    arima, arima_with_exog, auto_arima, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts,
    ForecastResult,
};
pub use holt_winters::{
    auto_holt_winters, holt_winters, AutoHoltWintersOpts, HoltWintersFit, HoltWintersOpts,
};
pub use seasonal::{
    seasonal_decompose, stl, DecomposeMode, Decomposition, Missing, SeasonalDecomposeOpts,
    SeasonalWindow, StlOpts,
};
