//! The calls into gannet, shared by the NumPy functions and the Polars
//! expressions. Errors are plain strings so each side can wrap them in
//! its own exception type.

use gannet::diagnostics::{self, AdfOpts, OcsbOpts, OcsbResult, UnitRootResult};
use gannet::{
    AutoArimaOpts, Decomposition, ForecastResult, LagRegressionFit, LagRegressionOpts,
    RegressionFit, RegressionOpts, StlOpts,
};
use serde::Deserialize;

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

/// Fit `y` on the columns of `x` by `method`: "ols", "ridge", or "lasso".
pub fn regression(
    y: &[f64],
    x: &[&[f64]],
    method: &str,
    penalty: f64,
    fit_intercept: bool,
) -> Result<RegressionFit, String> {
    let opts = RegressionOpts::new().with_fit_intercept(fit_intercept);
    match method {
        "ols" => gannet::linear_regression(y, x, opts),
        "ridge" => gannet::ridge(y, x, penalty, opts),
        "lasso" => gannet::lasso(y, x, penalty, opts),
        other => return Err(format!("unknown regression method {other:?}")),
    }
    .map_err(|e| e.to_string())
}

/// What a lag regression is built from. Zero switches a term off.
#[derive(Deserialize)]
pub struct LagSpec {
    pub lags: Vec<usize>,
    pub rolling_means: Vec<usize>,
    pub trend: bool,
    pub seasonal_dummies: usize,
    pub fourier_period: f64,
    pub fourier_k: usize,
    pub ridge: f64,
    pub lasso: f64,
    pub fit_intercept: bool,
}

impl LagSpec {
    fn opts(&self) -> Result<LagRegressionOpts, String> {
        let mut opts = LagRegressionOpts::new(&self.lags)
            .with_rolling_means(&self.rolling_means)
            .with_trend(self.trend)
            .with_fit_intercept(self.fit_intercept);
        if self.seasonal_dummies != 0 {
            opts = opts.with_seasonal_dummies(self.seasonal_dummies);
        }
        if self.fourier_k != 0 {
            opts = opts.with_fourier(self.fourier_period, self.fourier_k);
        }
        match (self.ridge != 0.0, self.lasso != 0.0) {
            (true, true) => return Err("give `ridge` or `lasso`, not both".into()),
            (true, false) => opts = opts.with_ridge(self.ridge),
            (false, true) => opts = opts.with_lasso(self.lasso),
            (false, false) => {}
        }
        Ok(opts)
    }
}

impl LagSpec {
    /// A name for each coefficient, in the order the fit returns them.
    pub fn term_names(&self, n_exog: usize) -> Vec<String> {
        let mut names: Vec<String> = self.lags.iter().map(|k| format!("lag_{k}")).collect();
        names.extend(
            self.rolling_means
                .iter()
                .map(|w| format!("rolling_mean_{w}")),
        );
        if self.trend {
            names.push("trend".into());
        }
        names.extend((1..self.seasonal_dummies).map(|s| format!("season_{s}")));
        for j in 1..=self.fourier_k {
            // The sine is left out where it is zero at every row.
            if 2.0 * j as f64 != self.fourier_period {
                names.push(format!("sin_{j}"));
            }
            names.push(format!("cos_{j}"));
        }
        names.extend((0..n_exog).map(|i| format!("exog_{i}")));
        names
    }
}

/// Fit a regression on lags.
pub fn lag_regression(
    y: &[f64],
    exog: &[&[f64]],
    spec: &LagSpec,
) -> Result<LagRegressionFit, String> {
    gannet::lag_regression_with_exog(y, exog, spec.opts()?).map_err(|e| e.to_string())
}

/// Forecast from a fitted lag regression. With outside regressors the
/// number of steps is the length of `exog_future`'s columns.
pub fn lag_forecast(
    fit: &LagRegressionFit,
    exog_future: &[&[f64]],
    steps: usize,
    level: f64,
) -> Result<ForecastResult, String> {
    let alpha = alpha(level)?;
    if fit.n_exog == 0 {
        fit.forecast_with_intervals(steps, alpha)
    } else {
        fit.forecast_intervals_exog(exog_future, alpha)
    }
    .map_err(|e| e.to_string())
}
