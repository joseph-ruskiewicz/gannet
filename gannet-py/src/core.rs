//! The calls into gannet, shared by the NumPy functions and the Polars
//! expressions. Errors are plain strings so each side can wrap them in
//! its own exception type.

use gannet::diagnostics::{self, AdfOpts, OcsbOpts, OcsbResult, UnitRootResult};
use gannet::{AutoArimaOpts, Decomposition, ForecastResult, StlOpts};

/// Tail mass for a prediction interval given as a percentage, such as 95.
fn alpha(level: f64) -> Result<f64, String> {
    if level > 0.0 && level < 100.0 {
        Ok(1.0 - level / 100.0)
    } else {
        Err(format!("level must be between 0 and 100, got {level}"))
    }
}

pub fn auto_arima_forecast(
    y: &[f64],
    period: u32,
    steps: usize,
    level: f64,
) -> Result<ForecastResult, String> {
    let alpha = alpha(level)?;
    let opts = if period >= 2 {
        AutoArimaOpts::seasonal(period)
    } else {
        AutoArimaOpts::new()
    };
    let fit = gannet::auto_arima(y, opts).map_err(|e| e.to_string())?;
    Ok(fit.forecast_with_intervals(steps, alpha))
}

pub fn seasonal_naive_forecast(
    y: &[f64],
    period: u32,
    steps: usize,
    level: f64,
) -> Result<ForecastResult, String> {
    let alpha = alpha(level)?;
    let fit = gannet::seasonal_naive(y, period).map_err(|e| e.to_string())?;
    Ok(fit.forecast_with_intervals(steps, alpha))
}

pub fn stl(y: &[f64], period: u32) -> Result<Decomposition, String> {
    gannet::stl(y, StlOpts::new(period)).map_err(|e| e.to_string())
}

pub fn adf(y: &[f64]) -> UnitRootResult {
    diagnostics::adf(y, AdfOpts::default())
}

/// The strongest seasonal period, or `None` when the series shows no
/// repeating pattern.
pub fn detect_period(y: &[f64], max_period: Option<usize>) -> Option<usize> {
    diagnostics::detect_period(y, max_period)
}

pub fn ocsb(y: &[f64], period: usize) -> Result<OcsbResult, String> {
    if period < 2 {
        return Err(format!("period must be at least 2, got {period}"));
    }
    Ok(diagnostics::ocsb(y, period, OcsbOpts::new()))
}
