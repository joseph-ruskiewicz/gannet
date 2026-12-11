//! What every forecasting model has in common: the [`Forecaster`]
//! trait and the [`ForecastResult`] it returns.

use crate::models::arima::ArimaFit;
use crate::models::baselines::BaselineFit;
use crate::models::holt_winters::HoltWintersFit;
use crate::models::theta::ThetaFit;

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

/// A fitted model that can forecast from the end of its training
/// series with no further input.
///
/// Implemented for [`ArimaFit`], [`HoltWintersFit`], [`BaselineFit`],
/// [`ThetaFit`], and [`StlForecast`](crate::models::composite::StlForecast).
/// Each of those also has the two methods as inherent methods, so the
/// trait only needs importing to write code generic over models, or to
/// implement it for your own type and use that with
/// [`stl_forecast`](crate::models::composite::stl_forecast).
///
/// `LagRegressionFit` is not a `Forecaster`: its forecast can fail
/// when the model has outside regressors, so it returns a `Result`.
pub trait Forecaster {
    /// Point forecasts for the next `steps` periods.
    fn forecast(&self, steps: usize) -> Vec<f64>;

    /// Point forecasts with `(1 − alpha)` prediction intervals.
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult;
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
impl_forecaster!(ArimaFit, HoltWintersFit, BaselineFit, ThetaFit);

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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::baselines::{drift, naive};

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
