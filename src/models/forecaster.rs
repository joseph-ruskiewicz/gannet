//! What every forecasting model has in common: the [`Forecaster`]
//! trait and the [`ForecastResult`] it returns.

use crate::models::arima::ArimaFit;
use crate::models::baselines::BaselineFit;
use crate::models::holt_winters::HoltWintersFit;
use crate::models::theta::ThetaFit;

/// Invalid inputs for a forecast or backtest.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ForecastInputError {
    /// A composed model could not produce the requested forecast.
    #[error("{0}")]
    Workflow(String),
    /// The tail probability must be strictly between zero and one.
    #[error("alpha must be strictly between 0 and 1")]
    InvalidAlpha,
    /// Predictor count differs from the fitted model.
    #[error("expected {expected} predictor columns, got {actual}")]
    ColumnCount {
        /// Number of predictors in the fitted model.
        expected: usize,
        /// Number of supplied columns.
        actual: usize,
    },
    /// Column length differs from the required number of rows.
    #[error("predictor column {column} needs {expected} rows, got {actual}")]
    ColumnLength {
        /// Zero-based predictor index.
        column: usize,
        /// Required row count.
        expected: usize,
        /// Supplied row count.
        actual: usize,
    },
    /// A predictor contains a NaN or infinity.
    #[error("predictor column {column} contains a non-finite value")]
    NonFinite {
        /// Zero-based predictor index.
        column: usize,
    },
}

pub(crate) fn validate_alpha(alpha: f64) -> Result<(), ForecastInputError> {
    if crate::stats::distributions::valid_alpha(alpha) {
        Ok(())
    } else {
        Err(ForecastInputError::InvalidAlpha)
    }
}

pub(crate) fn validate_predictors(
    columns: &[&[f64]],
    count: usize,
    rows: usize,
) -> Result<(), ForecastInputError> {
    if columns.len() != count {
        return Err(ForecastInputError::ColumnCount {
            expected: count,
            actual: columns.len(),
        });
    }
    validate_columns(columns, rows).map_err(Into::into)
}

// Training APIs retain their model-specific errors. Keep the column checks
// shared with forecasting, including rows discarded by lag construction.
pub(crate) enum ColumnError {
    Length {
        column: usize,
        expected: usize,
        actual: usize,
    },
    NonFinite {
        column: usize,
    },
}

impl From<ColumnError> for ForecastInputError {
    fn from(err: ColumnError) -> Self {
        match err {
            ColumnError::Length {
                column,
                expected,
                actual,
            } => Self::ColumnLength {
                column,
                expected,
                actual,
            },
            ColumnError::NonFinite { column } => Self::NonFinite { column },
        }
    }
}

pub(crate) fn validate_columns(columns: &[&[f64]], rows: usize) -> Result<(), ColumnError> {
    for (column, values) in columns.iter().enumerate() {
        if values.len() != rows {
            return Err(ColumnError::Length {
                column,
                expected: rows,
                actual: values.len(),
            });
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(ColumnError::NonFinite { column });
        }
    }
    Ok(())
}

/// Forecast result including pointwise prediction intervals.
#[derive(Debug, Clone)]
pub struct ForecastResult {
    /// Point forecasts (length = `steps`).
    pub mean: Vec<f64>,
    /// Forecast-error variance per horizon (length = `steps`).
    pub variance: Vec<f64>,
    /// Lower bound of the (1 − α) prediction interval per horizon.
    pub lower: Vec<f64>,
    /// Upper bound of the (1 − α) prediction interval per horizon.
    pub upper: Vec<f64>,
}

/// A fitted model that can report forecast failures without a fallback value.
///
/// Backtests call these methods with the entire requested horizon, including
/// any gap. Supply one future column per fitted predictor, in training order.
/// Each output vector must contain exactly `steps` values.
///
/// Every [`Forecaster`] automatically implements this trait through its
/// checked methods. Implement this trait directly for a fallible model such
/// as [`LagRegressionFit`](crate::LagRegressionFit). The distinct method names
/// keep existing [`Forecaster`] calls unambiguous when both traits are in scope.
pub trait TryForecaster {
    /// Return point predictions or an error describing the failed request.
    fn forecast_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError>;

    /// Return forecasts with prediction intervals for `0 < alpha < 1`.
    fn forecast_with_intervals_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError>;
}

impl<F: Forecaster + ?Sized> TryForecaster for F {
    fn forecast_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        self.try_forecast(steps, future)
    }

    fn forecast_with_intervals_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        self.try_forecast_with_intervals(steps, future, alpha)
    }
}

impl TryForecaster for Box<dyn TryForecaster + '_> {
    fn forecast_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        (**self).forecast_checked(steps, future)
    }

    fn forecast_with_intervals_checked(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        (**self).forecast_with_intervals_checked(steps, future, alpha)
    }
}

/// A fitted model that forecasts from the end of its training series.
/// Use the checked methods in generic code when a fit may require predictors.
///
/// Implemented for [`ArimaFit`], [`HoltWintersFit`], [`BaselineFit`],
/// [`ThetaFit`], and [`StlForecast`](crate::models::composite::StlForecast).
/// Each of those also has the point and interval methods as inherent methods, so the
/// trait only needs importing to write code generic over models, or to
/// implement it for your own type and use that with
/// [`stl_forecast`](crate::models::composite::stl_forecast).
///
/// Use [`TryForecaster`] to accept lag regression alongside these models.
pub trait Forecaster {
    /// Point forecasts for the next `steps` periods.
    fn forecast(&self, steps: usize) -> Vec<f64>;

    /// Point forecasts with `(1 − alpha)` prediction intervals.
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult;
    /// Checked point forecast with one future column per fitted predictor.
    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        validate_predictors(future, 0, steps)?;
        Ok(self.forecast(steps))
    }

    /// Checked interval forecast with one future column per fitted predictor.
    /// Returns [`ForecastInputError::InvalidAlpha`] unless `0 < alpha < 1`.
    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        validate_alpha(alpha)?;
        validate_predictors(future, 0, steps)?;
        Ok(self.forecast_with_intervals(steps, alpha))
    }
}

macro_rules! impl_forecaster {
    ($($fit:ty),+) => {$(
        impl Forecaster for $fit {
            fn forecast(&self, steps: usize) -> Vec<f64> {
                <$fit>::forecast(self, steps)
            }
            fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
                <$fit>::forecast_with_intervals(self, steps, alpha)
            }
        }
    )+};
}
impl_forecaster!(HoltWintersFit, BaselineFit, ThetaFit);

impl Forecaster for ArimaFit {
    fn forecast(&self, steps: usize) -> Vec<f64> {
        self.forecast(steps)
    }
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        self.forecast_with_intervals(steps, alpha)
    }

    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        self.try_forecast(steps, future)
    }
    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        self.try_forecast_with_intervals(steps, future, alpha)
    }
}

/// A boxed forecaster is a forecaster, so models chosen at run time
/// (`Box<dyn Forecaster>`) work with
/// [`stl_forecast`](crate::models::composite::stl_forecast) and
/// [`backtest`](crate::models::backtest::backtest).
impl<F: Forecaster + ?Sized> Forecaster for Box<F> {
    fn forecast(&self, steps: usize) -> Vec<f64> {
        (**self).forecast(steps)
    }
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        (**self).forecast_with_intervals(steps, alpha)
    }

    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        (**self).try_forecast(steps, future)
    }
    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        (**self).try_forecast_with_intervals(steps, future, alpha)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::baselines::{drift, naive};

    #[test]
    fn interval_levels_are_consistent_across_models() {
        use crate::models::{ArimaOpts, HoltWintersOpts, ThetaOpts, arima, holt_winters, theta};
        let y: Vec<_> = (0..50).map(|i| 4.0 + (i as f64).sin()).collect();
        let fits: Vec<Box<dyn Forecaster>> = vec![
            Box::new(arima(&y, ArimaOpts::new(1, 0, 0)).unwrap()),
            Box::new(naive(&y).unwrap()),
            Box::new(holt_winters(&y, HoltWintersOpts::new(0.5)).unwrap()),
            Box::new(theta(&y, ThetaOpts::new()).unwrap()),
        ];
        for fit in fits {
            for alpha in [0.0, -0.1, 1.0, 1.5, f64::NAN, f64::INFINITY] {
                let f = fit.forecast_with_intervals(1, alpha);
                assert_eq!(f.mean, fit.forecast(1));
                assert!(f.lower[0].is_nan() && f.upper[0].is_nan());
                assert_eq!(
                    fit.try_forecast_with_intervals(1, &[], alpha).unwrap_err(),
                    ForecastInputError::InvalidAlpha
                );
            }
            let f = fit.try_forecast_with_intervals(1, &[], 1e-18).unwrap();
            assert!(f.lower[0].is_finite() && f.upper[0].is_finite());
            assert!(f.lower[0] < f.mean[0] && f.mean[0] < f.upper[0]);
        }
    }

    #[test]
    fn extreme_interval_quantiles_match_scipy() {
        // -scipy.special.ndtri_exp(log(alpha) - log(2))
        let fit = naive(&[1.0, 2.0, 1.0]).unwrap();
        for (alpha, expected) in [
            (1e-18, 8.835109788175396),
            (1e-300, 37.06578788077213),
            (f64::from_bits(1), 38.48540833556734),
        ] {
            let f = fit.forecast_with_intervals(1, alpha);
            let z = (f.upper[0] - f.mean[0]) / f.variance[0].sqrt();
            assert!((z - expected).abs() < 1e-7, "alpha={alpha:e}, z={z}");
        }
    }

    #[test]
    fn boxed_models_chosen_at_run_time_forecast() {
        let y: Vec<f64> = (0..20).map(|t| 3.0 + 0.5 * t as f64).collect();
        let pick = |name: &str| -> Box<dyn Forecaster> {
            match name {
                "drift" => Box::new(drift(&y).unwrap()),
                _ => Box::new(naive(&y).unwrap()),
            }
        };
        assert_eq!(pick("drift").forecast(2), drift(&y).unwrap().forecast(2));
        assert_eq!(pick("naive").forecast(2), [12.5, 12.5]);
        let boxed = crate::models::backtest::backtest(
            &y,
            crate::splitters::ExpandingWindowSplit::new(10, 5).split(y.len()),
            |train| Ok::<_, std::convert::Infallible>(pick_for(train)),
        )
        .unwrap();
        assert_eq!(boxed.folds.len(), 2);
        fn pick_for(train: &[f64]) -> Box<dyn Forecaster> {
            Box::new(drift(train).unwrap())
        }
    }
}
