//! Nonrecursive linear forecasting from observed lags.
use super::forecaster::{validate_alpha, validate_predictors};
use super::{ForecastInputError, ForecastResult, Forecaster, RegressionOpts, ridge};
use crate::stats::distributions::interval_z;

/// Training origins used for each output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    /// Each lead uses all available observations for that target.
    Direct,
    /// One rectangular matrix of target vectors with a shared design.
    MultiOutput,
}

/// Lag regressions with one output per forecast lead.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MultiStepFit {
    /// Regression intercepts in lead order.
    pub intercepts: Vec<f64>,
    /// Coefficient rows in lead order, columns in lag order.
    pub coefficients: Vec<Vec<f64>>,
    /// One-step fitted values, padded with NaNs outside the training design.
    pub fitted: Vec<f64>,
    mean: Vec<f64>,
    variance: Vec<f64>,
}

/// Fit a direct or multi-output least squares model with optional ridge penalty.
/// Lag 1 is always the last observation at the forecast origin. For a
/// multi-output squared loss, fitting each column of the target matrix
/// against the same design solves the joint objective exactly.
pub fn multi_step(
    y: &[f64],
    lags: &[usize],
    horizon: usize,
    strategy: Strategy,
    lambda: f64,
) -> Result<MultiStepFit, String> {
    if horizon == 0 || lags.iter().any(|&k| k >= y.len()) || y.iter().any(|v| !v.is_finite()) {
        return Err(
            "need finite observations, lags shorter than the series and a positive horizon".into(),
        );
    }
    let data = crate::lag_matrix(y, lags).map_err(|e| e.to_string())?;
    let n = data.target.len();
    if horizon > n {
        return Err("training history too short for horizon".into());
    }
    let mut out = MultiStepFit {
        intercepts: vec![],
        coefficients: vec![],
        fitted: vec![f64::NAN; y.len()],
        mean: vec![],
        variance: vec![],
    };
    for j in 0..horizon {
        let rows = if strategy == Strategy::Direct {
            n - j
        } else {
            n - horizon + 1
        };
        let x: Vec<_> = data.columns.iter().map(|c| &c[..rows]).collect();
        let fit = ridge(&data.target[j..j + rows], &x, lambda, RegressionOpts::new())
            .map_err(|e| format!("lead {}: {e}", j + 1))?;
        if j == 0 {
            out.fitted[data.start..data.start + rows].copy_from_slice(&fit.fitted);
        }
        let pred = fit.intercept
            + lags
                .iter()
                .zip(&fit.coefficients)
                .map(|(&k, b)| y[y.len() - k] * b)
                .sum::<f64>();
        out.mean.push(pred);
        out.variance.push(fit.sigma2);
        out.intercepts.push(fit.intercept);
        out.coefficients.push(fit.coefficients);
    }
    Ok(out)
}

impl MultiStepFit {
    /// Maximum trained lead.
    pub fn horizon(&self) -> usize {
        self.mean.len()
    }
    fn check(&self, n: usize) -> Result<(), ForecastInputError> {
        if n > self.horizon() {
            return Err(ForecastInputError::Workflow(format!(
                "requested {n} steps beyond fitted horizon {}",
                self.horizon()
            )));
        }
        Ok(())
    }
}

impl Forecaster for MultiStepFit {
    fn forecast(&self, n: usize) -> Vec<f64> {
        self.try_forecast(n, &[])
            .unwrap_or_else(|_| vec![f64::NAN; n])
    }
    fn forecast_with_intervals(&self, n: usize, alpha: f64) -> ForecastResult {
        let mean = self.forecast(n);
        let variance = if self.check(n).is_ok() && validate_alpha(alpha).is_ok() {
            self.variance[..n].to_vec()
        } else {
            vec![f64::NAN; n]
        };
        let z = interval_z(alpha);
        let bound = |sign: f64| {
            mean.iter()
                .zip(&variance)
                .map(|(m, v)| m + sign * z * v.sqrt())
                .collect()
        };
        ForecastResult {
            lower: bound(-1.),
            upper: bound(1.),
            mean,
            variance,
        }
    }
    fn try_forecast(&self, n: usize, x: &[&[f64]]) -> Result<Vec<f64>, ForecastInputError> {
        validate_predictors(x, 0, n)?;
        self.check(n)?;
        Ok(self.mean[..n].to_vec())
    }
    fn try_forecast_with_intervals(
        &self,
        n: usize,
        x: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        validate_predictors(x, 0, n)?;
        validate_alpha(alpha)?;
        self.check(n)?;
        Ok(self.forecast_with_intervals(n, alpha))
    }
}
