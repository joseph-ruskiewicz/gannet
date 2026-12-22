//! Compare model configurations on identical folds, combine forecasts and
//! calibrate intervals with held-out errors.
//!
//! Search the Cartesian product of two parameter lists, then forecast
//! from the winning fit without re-running cross-validation.
//!
//! ```
//! use gannet::{holt_winters, HoltWintersOpts, metrics::mae};
//! use gannet::models::workflow::{compare_models, parameter_grid};
//! use gannet::splitters::ExpandingWindowSplit;
//!
//! let y: Vec<_> = (1..=40).map(f64::from).collect();
//! let folds = ExpandingWindowSplit::new(20, 4).split(y.len());
//! let alpha = [0.2, 0.5, 0.8];
//! let beta = [0.1, 0.2];
//! let grid: Vec<_> = parameter_grid(&[alpha.len(), beta.len()])?
//!     .map(|[i,j]| HoltWintersOpts::new(alpha[i]).with_beta(beta[j]))
//!     .collect();
//! let search = compare_models(&y, &folds, &grid,
//!     |opts, train| holt_winters(train, opts.clone()).map_err(|e| e.to_string()),
//!     |_, f| Ok(vec![mae(&f.actual, &f.forecast)]), false)?;
//! assert_eq!(search.scores.len(), 6);
//! assert_eq!(search.best.forecast(3).len(), 3);
//! # Ok::<(), String>(())
//! ```

use super::forecaster::{TryForecaster, validate_alpha};
use super::{Backtest, BacktestFold, ForecastInputError, ForecastResult, Forecaster, backtest};
use crate::splitters::Split;

/// Iterate over the Cartesian product of parameter indices, last axis
/// fastest. Map each tuple to a typed model configuration for [`compare_models`].
pub fn parameter_grid<const N: usize>(
    sizes: &[usize; N],
) -> Result<impl Iterator<Item = [usize; N]> + use<N>, String> {
    let sizes = *sizes;
    if N == 0 || sizes.contains(&0) {
        return Err("each grid axis needs at least one setting".into());
    }
    let count = sizes
        .iter()
        .try_fold(1usize, |n, &size| n.checked_mul(size))
        .ok_or("parameter grid too large")?;
    Ok((0..count).map(move |mut index| {
        let mut row = [0; N];
        for j in (0..N).rev() {
            row[j] = index % sizes[j];
            index /= sizes[j];
        }
        row
    }))
}

/// Cross-validation scores and a fresh fit on the full history.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Comparison<F> {
    /// Mean fold scores in candidate order, one column per metric.
    pub scores: Vec<Vec<f64>>,
    /// Candidate indices ordered by the first metric, best first.
    pub ranking: Vec<usize>,
    /// Winning configuration fitted to all observations.
    pub best: F,
}

/// Evaluate a list of models or hyperparameter settings. The scoring closure
/// sees the training slice (for scaled losses) and held-out predictions.
/// Ties preserve input order. Errors abort the comparison so that every
/// candidate is evaluated on the same observations.
pub fn compare_models<C, F: TryForecaster>(
    y: &[f64],
    folds: &[Split],
    candidates: &[C],
    mut fit: impl FnMut(&C, &[f64]) -> Result<F, String>,
    mut score: impl FnMut(&[f64], &BacktestFold) -> Result<Vec<f64>, String>,
    maximize: bool,
) -> Result<Comparison<F>, String> {
    if folds.is_empty() || candidates.is_empty() {
        return Err("need at least one fold and one candidate".into());
    }
    let mut scores = Vec::with_capacity(candidates.len());
    let mut width = None;
    for (i, candidate) in candidates.iter().enumerate() {
        let bt = backtest(y, folds.iter().cloned(), |train| fit(candidate, train))
            .map_err(|e| format!("candidate {i}: {e}"))?;
        let mut totals = Vec::new();
        for fold in &bt.folds {
            let values = score(&y[fold.split.train.clone()], fold)?;
            if values.is_empty() || *width.get_or_insert(values.len()) != values.len() {
                return Err("each fold must return the same nonzero number of metrics".into());
            }
            totals.resize(values.len(), 0.);
            for (total, v) in totals.iter_mut().zip(values) {
                *total += v / folds.len() as f64;
                if !total.is_finite() {
                    return Err(format!("non-finite score for candidate {i}"));
                }
            }
        }
        scores.push(totals);
    }
    let mut ranking: Vec<_> = (0..scores.len()).collect();
    ranking.sort_by(|&a, &b| {
        let cmp = scores[a][0].total_cmp(&scores[b][0]);
        if maximize { cmp.reverse() } else { cmp }
    });
    let best = fit(&candidates[ranking[0]], y)?;
    Ok(Comparison {
        scores,
        ranking,
        best,
    })
}

/// Aggregation rule for a collection of equal-length forecasts.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Aggregation {
    /// Coordinate-wise median, averaging the two middle values for even counts.
    Median,
    /// Nonnegative weights. An empty vector means equal weights.
    Mean(Vec<f64>),
}

impl Aggregation {
    /// Weight inversely to held-out losses. Perfect models share all weight.
    pub fn inverse_error(losses: &[f64]) -> Result<Self, String> {
        if losses.is_empty() || losses.iter().any(|v| !v.is_finite() || *v < 0.) {
            return Err("expected finite nonnegative losses".into());
        }
        let min = losses.iter().copied().fold(f64::INFINITY, f64::min);
        let mut weights: Vec<_> = losses
            .iter()
            .map(|&v| if v == 0. { 1. } else { min / v })
            .collect();
        let total: f64 = weights.iter().sum();
        for v in &mut weights {
            *v /= total;
        }
        Ok(Self::Mean(weights))
    }

    /// Check weights and return normalized weights, or an empty list for median.
    pub fn weights(&self, count: usize) -> Result<Vec<f64>, String> {
        if count == 0 {
            return Err("an ensemble needs at least one model".into());
        }
        let Self::Mean(w) = self else {
            return Ok(vec![]);
        };
        if w.is_empty() {
            return Ok(vec![1. / count as f64; count]);
        }
        let sum: f64 = w.iter().sum();
        if w.len() != count || !sum.is_finite() || sum <= 0. || w.iter().any(|&x| x < 0.) {
            return Err(
                "expected one nonnegative finite weight per model and a positive total".into(),
            );
        }
        Ok(w.iter().map(|x| x / sum).collect())
    }

    /// Combine point forecasts. Bounds require separate calibration.
    pub fn combine(&self, forecasts: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        let weights = self.weights(forecasts.len())?;
        let n = forecasts[0].len();
        if forecasts.iter().any(|f| f.len() != n) {
            return Err("unequal forecast lengths".into());
        }
        let mut out = vec![0.; n];
        match self {
            Self::Mean(_) => {
                for (f, w) in forecasts.iter().zip(weights) {
                    if w > 0. {
                        for (v, x) in out.iter_mut().zip(f) {
                            *v += w * x;
                        }
                    }
                }
            }
            Self::Median => {
                let mut col = Vec::with_capacity(forecasts.len());
                for (i, v) in out.iter_mut().enumerate() {
                    col.clear();
                    col.extend(forecasts.iter().map(|f| f[i]));
                    col.sort_unstable_by(f64::total_cmp);
                    *v = col[(col.len() - 1) / 2] * 0.5 + col[col.len() / 2] * 0.5;
                }
            }
        }
        Ok(out)
    }
}

/// Absolute residuals sorted separately for each forecast lead.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Calibration(Vec<Vec<f64>>);

impl Calibration {
    /// Number of residuals per lead.
    pub fn folds(&self) -> usize {
        self.0[0].len()
    }

    /// Use contiguous forecasts starting one step beyond each training cutoff.
    pub fn new(bt: &Backtest) -> Result<Self, String> {
        let n = bt.folds.first().map_or(0, |f| f.actual.len());
        if n == 0 {
            return Err("no calibration folds".into());
        }
        let mut errors = vec![Vec::with_capacity(bt.folds.len()); n];
        for f in &bt.folds {
            if f.split.test.start != f.split.train.end
                || f.actual.len() != n
                || f.forecast.len() != n
            {
                return Err("calibration needs equal horizons and zero gap".into());
            }
            for ((col, a), p) in errors.iter_mut().zip(&f.actual).zip(&f.forecast) {
                let e = (a - p).abs();
                if !e.is_finite() {
                    return Err("non-finite calibration error".into());
                }
                col.push(e);
            }
        }
        for col in &mut errors {
            col.sort_unstable_by(f64::total_cmp);
        }
        Ok(Self(errors))
    }
    /// Finite-sample corrected order statistic for coverage in (0,1).
    /// Rolling errors can be dependent, so nominal coverage is not guaranteed.
    pub fn radii(&self, coverage: f64) -> Result<Vec<f64>, String> {
        if !(0. < coverage && coverage < 1.) {
            return Err("coverage must be in (0,1)".into());
        }
        let n = self.0[0].len();
        let mut rank = (coverage * (n + 1) as f64).ceil() as usize;
        if rank > 1 && (rank - 1) as f64 / (n + 1) as f64 >= coverage {
            rank -= 1;
        }
        if rank > n {
            return Err(format!(
                "too few calibration folds ({n}) for coverage {coverage}"
            ));
        }
        Ok(self.0.iter().map(|col| col[rank - 1]).collect())
    }
}

/// Compute one symmetric conformal radius per lead from rolling-origin errors.
pub fn conformal_radii(bt: &Backtest, coverage: f64) -> Result<Vec<f64>, String> {
    Calibration::new(bt)?.radii(coverage)
}

/// A transform fitted on one series, to apply to others and to undo.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Transform {
    /// Fitted [`crate::StandardScaler`].
    Standard(crate::StandardScaler),
    /// Fitted [`crate::MinMaxScaler`].
    MinMax(crate::MinMaxScaler),
    /// Fitted [`crate::RobustScaler`].
    Robust(crate::RobustScaler),
    /// Fitted [`crate::QuantileTransformer`].
    Quantile(crate::QuantileTransformer),
    /// Fitted [`crate::BoxCox`].
    BoxCox(crate::BoxCox),
    /// Fitted [`crate::YeoJohnson`].
    YeoJohnson(crate::YeoJohnson),
    /// Fitted [`crate::Differencer`].
    Difference(crate::Differencer),
    /// Fitted [`crate::SeasonalDifferencer`].
    SeasonalDifference(crate::SeasonalDifferencer),
    /// Fitted [`crate::Detrender`].
    Detrend(crate::Detrender),
    /// Fitted [`crate::Deseasonalizer`].
    Deseasonalize(crate::Deseasonalizer),
}

impl Transform {
    /// Apply the fitted transform.
    pub fn transform(&self, y: &[f64]) -> Result<Vec<f64>, String> {
        Ok(match self {
            Transform::Standard(f) => f.transform(y),
            Transform::MinMax(f) => f.transform(y),
            Transform::Robust(f) => f.transform(y),
            Transform::Quantile(f) => f.transform(y),
            Transform::BoxCox(f) => f.transform(y).map_err(|e| e.to_string())?,
            Transform::YeoJohnson(f) => f.transform(y),
            Transform::Difference(f) => f.transform(y),
            Transform::SeasonalDifference(f) => f.transform(y),
            Transform::Detrend(f) => f.transform(y),
            Transform::Deseasonalize(f) => f.transform(y),
        })
    }

    /// Restore transformed observations.
    pub fn inverse_transform(&self, z: &[f64]) -> Result<Vec<f64>, String> {
        Ok(match self {
            Transform::Standard(f) => f.inverse_transform(z),
            Transform::MinMax(f) => f.inverse_transform(z),
            Transform::Robust(f) => f.inverse_transform(z),
            Transform::Quantile(f) => f.inverse_transform(z),
            Transform::BoxCox(f) => f.inverse_transform(z).map_err(|e| e.to_string())?,
            Transform::YeoJohnson(f) => f.inverse_transform(z).map_err(|e| e.to_string())?,
            Transform::Difference(f) => f.inverse_transform(z),
            Transform::SeasonalDifference(f) => f.inverse_transform(z),
            Transform::Detrend(f) => f.inverse_transform(z),
            Transform::Deseasonalize(f) => f.inverse_transform(z),
        })
    }

    /// Map forecasts made on the transformed scale back to original
    /// units, carrying on from the end of the fitted series.
    pub fn inverse_forecast(&self, z: &[f64]) -> Result<Vec<f64>, String> {
        match self {
            Transform::Difference(f) => Ok(f.inverse_forecast(z)),
            Transform::SeasonalDifference(f) => Ok(f.inverse_forecast(z)),
            Transform::Detrend(f) => Ok(f.inverse_forecast(z)),
            Transform::Deseasonalize(f) => Ok(f.inverse_forecast(z)),
            // The rest don't depend on position.
            _ => self.inverse_transform(z),
        }
    }
}

type Stage = (Transform, Option<(usize, Vec<f64>)>);

/// A sequence of fitted target transforms. Build inside the fitting closure
/// of a backtest so every stage sees only the current training fold.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pipeline {
    series: Vec<f64>,
    stages: Vec<Stage>,
}

impl Pipeline {
    /// Start with untransformed training observations.
    pub fn new(y: &[f64]) -> Self {
        Self {
            series: y.to_vec(),
            stages: vec![],
        }
    }

    /// Fit and apply a stage to the current training series.
    pub fn then(
        mut self,
        fit: impl FnOnce(&[f64]) -> Result<Transform, String>,
    ) -> Result<Self, String> {
        let stage = fit(&self.series)?;
        let next = stage.transform(&self.series)?;
        if next.is_empty() {
            return Err("transform left no training observations".into());
        }
        // A one-step prediction of a difference uses observed lagged values,
        // not the preceding fitted values. Store the observed correction.
        let correction = matches!(
            stage,
            Transform::Difference(_) | Transform::SeasonalDifference(_)
        )
        .then(|| {
            let mut offsets = self.series[self.series.len() - next.len()..].to_vec();
            for (v, z) in offsets.iter_mut().zip(&next) {
                *v -= z;
            }
            (self.series.len() - next.len(), offsets)
        });
        self.stages.push((stage, correction));
        self.series = next;
        Ok(self)
    }

    /// Transformed training observations for the final model.
    pub fn series(&self) -> &[f64] {
        &self.series
    }

    /// Invert model predictions beyond the training cutoff in reverse stage order.
    pub fn inverse_forecast(&self, mut values: Vec<f64>) -> Result<Vec<f64>, String> {
        for (stage, _) in self.stages.iter().rev() {
            values = stage.inverse_forecast(&values)?;
        }
        Ok(values)
    }

    /// Restore one-step fitted values, preserving alignment after differencing.
    pub fn inverse_fitted(&self, mut values: Vec<f64>) -> Result<Vec<f64>, String> {
        if values.len() != self.series.len() {
            return Err("wrong fitted length".into());
        }
        for (stage, correction) in self.stages.iter().rev() {
            if let Some((skip, offsets)) = correction {
                let mut restored = vec![f64::NAN; *skip];
                restored.extend(values.iter().zip(offsets).map(|(v, o)| v + o));
                values = restored;
            } else {
                values = stage.inverse_transform(&values)?;
            }
        }
        Ok(values)
    }

    /// Marginal interval endpoints cannot be integrated like point forecasts.
    pub fn differences(&self) -> bool {
        self.stages.iter().any(|(_, c)| c.is_some())
    }
}

/// A composed, fitted forecaster. The checked methods propagate failures
/// from inner models, inverse transforms, and insufficient calibration.
/// The infallible methods return NaNs on failure. Ensembles and pipelines
/// with differencing need an outer calibration for interval bounds.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WorkflowFit<F> {
    /// Target transforms followed by a model trained on Pipeline::series.
    Pipeline(Pipeline, F),
    /// A point forecast combined from several fitted models.
    Ensemble(Aggregation, Vec<F>),
    /// A refitted winner, with its score table.
    Search(Comparison<F>),
    /// Calibration errors and the model refitted on all observations.
    Conformal(Calibration, F),
}

impl<F: TryForecaster> WorkflowFit<F> {
    /// Validate ensemble membership and weights before forecasting.
    pub fn ensemble(rule: Aggregation, models: Vec<F>) -> Result<Self, String> {
        rule.weights(models.len())?;
        Ok(Self::Ensemble(rule, models))
    }

    /// Attach lead-specific calibration errors to a full-history model.
    pub fn conformal(bt: &Backtest, model: F) -> Result<Self, String> {
        Ok(Self::Conformal(Calibration::new(bt)?, model))
    }
}

fn points(mean: Vec<f64>) -> ForecastResult {
    let nan = vec![f64::NAN; mean.len()];
    ForecastResult {
        mean,
        variance: nan.clone(),
        lower: nan.clone(),
        upper: nan,
    }
}

impl<F: TryForecaster> Forecaster for WorkflowFit<F> {
    fn forecast(&self, steps: usize) -> Vec<f64> {
        self.try_forecast(steps, &[])
            .unwrap_or_else(|_| vec![f64::NAN; steps])
    }

    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        self.try_forecast_with_intervals(steps, &[], alpha)
            .unwrap_or_else(|_| points(vec![f64::NAN; steps]))
    }

    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        use ForecastInputError::Workflow;
        match self {
            Self::Pipeline(p, m) => p
                .inverse_forecast(m.forecast_checked(steps, future)?)
                .map_err(Workflow),
            Self::Ensemble(rule, models) => {
                let forecasts = models
                    .iter()
                    .map(|m| m.forecast_checked(steps, future))
                    .collect::<Result<Vec<_>, _>>()?;
                rule.combine(&forecasts).map_err(Workflow)
            }
            Self::Search(r) => r.best.forecast_checked(steps, future),
            Self::Conformal(_, m) => m.forecast_checked(steps, future),
        }
    }

    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        use ForecastInputError::Workflow;
        validate_alpha(alpha)?;
        match self {
            Self::Pipeline(p, m) if !p.differences() => {
                let f = m.forecast_with_intervals_checked(steps, future, alpha)?;
                let mut out = points(p.inverse_forecast(f.mean).map_err(Workflow)?);
                if !f.lower.iter().all(|x| x.is_nan()) {
                    out.lower = p.inverse_forecast(f.lower).map_err(Workflow)?;
                    out.upper = p.inverse_forecast(f.upper).map_err(Workflow)?;
                }
                Ok(out)
            }
            Self::Pipeline(..) | Self::Ensemble(..) => {
                Ok(points(self.try_forecast(steps, future)?))
            }
            Self::Search(r) => r.best.forecast_with_intervals_checked(steps, future, alpha),
            Self::Conformal(cal, m) => {
                if steps > cal.0.len() {
                    return Err(Workflow("steps exceed the calibrated horizon".into()));
                }
                let radii = cal.radii(1. - alpha).map_err(Workflow)?;
                let mut out = points(m.forecast_checked(steps, future)?);
                for (i, (v, r)) in out.mean.iter().zip(radii).enumerate() {
                    out.lower[i] = v - r;
                    out.upper[i] = v + r;
                }
                Ok(out)
            }
        }
    }
}
