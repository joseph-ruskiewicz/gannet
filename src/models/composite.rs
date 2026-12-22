//! Composite models, built by pairing a decomposition with a forecaster.
//!
//! [`stl_forecast`] splits a series with STL, hands the seasonally
//! adjusted part to a forecaster of your choice, and puts the seasonal
//! pattern back onto that forecaster's output. It lets a non-seasonal
//! model (ARIMA, exponential smoothing, Theta, drift) forecast a
//! seasonal series, and it handles seasonal patterns that drift over
//! time, which the model's own seasonal terms may not.
//!
//! Any fitted model that implements [`Forecaster`] can be the second
//! half. The fits in this crate that forecast without further input
//! already do, and so does [`StlForecast`] itself.

use crate::error::{StlError, StlForecastError};
use crate::models::forecaster::{ForecastInputError, ForecastResult, Forecaster};
use crate::transforms::decomposition::{DecomposeMode, Decomposition, StlOpts, stl};

/// An STL decomposition paired with a model fitted to the seasonally
/// adjusted series. Returned by [`stl_forecast`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StlForecast<F> {
    /// The STL decomposition of the input.
    pub decomposition: Decomposition,
    /// The seasonally adjusted series the model was fitted to:
    /// `y − seasonal`, or `y / seasonal` in multiplicative mode.
    pub adjusted: Vec<f64>,
    /// The model fitted to [`adjusted`](Self::adjusted).
    pub model: F,
    /// Additive or multiplicative, as set in the STL options.
    pub mode: DecomposeMode,
    /// The last full cycle of the seasonal component, which the
    /// forecast repeats.
    last_cycle: Vec<f64>,
}

impl<F> StlForecast<F> {
    /// The seasonal period.
    pub fn period(&self) -> usize {
        self.last_cycle.len()
    }

    /// The seasonal component for the next `steps` periods: the last
    /// fitted cycle, repeated.
    pub fn seasonal_forecast(&self, steps: usize) -> Vec<f64> {
        let m = self.last_cycle.len();
        (0..steps).map(|h| self.last_cycle[h % m]).collect()
    }

    fn reseasonalize(&self, values: &[f64], seasonal: &[f64]) -> Vec<f64> {
        values
            .iter()
            .zip(seasonal)
            .map(|(v, s)| match self.mode {
                DecomposeMode::Additive => v + s,
                DecomposeMode::Multiplicative => v * s,
            })
            .collect()
    }
}

impl<F: Forecaster> StlForecast<F> {
    /// Point forecasts for the next `steps` periods: the model's
    /// forecast of the adjusted series with the seasonal pattern put
    /// back.
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        self.reseasonalize(&self.model.forecast(steps), &self.seasonal_forecast(steps))
    }

    /// Point forecasts with prediction intervals.
    ///
    /// The intervals are the model's, shifted (additive) or scaled
    /// (multiplicative) by the seasonal pattern. They treat that
    /// pattern as known, so they understate the uncertainty a little.
    pub fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let inner = self.model.forecast_with_intervals(steps, alpha);
        self.restore_intervals(inner, steps)
    }

    fn restore_intervals(&self, inner: ForecastResult, steps: usize) -> ForecastResult {
        let seasonal = self.seasonal_forecast(steps);
        let variance = match self.mode {
            DecomposeMode::Additive => inner.variance,
            DecomposeMode::Multiplicative => inner
                .variance
                .iter()
                .zip(&seasonal)
                .map(|(v, s)| v * s * s)
                .collect(),
        };
        ForecastResult {
            mean: self.reseasonalize(&inner.mean, &seasonal),
            variance,
            lower: self.reseasonalize(&inner.lower, &seasonal),
            upper: self.reseasonalize(&inner.upper, &seasonal),
        }
    }
}

/// A composite is itself a forecaster, so it can be used wherever one
/// is expected.
impl<F: Forecaster> Forecaster for StlForecast<F> {
    fn forecast(&self, steps: usize) -> Vec<f64> {
        StlForecast::forecast(self, steps)
    }
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        StlForecast::forecast_with_intervals(self, steps, alpha)
    }
    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        let inner = self.model.try_forecast(steps, future)?;
        Ok(self.reseasonalize(&inner, &self.seasonal_forecast(steps)))
    }
    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        let inner = self
            .model
            .try_forecast_with_intervals(steps, future, alpha)?;
        Ok(self.restore_intervals(inner, steps))
    }
}

/// Forecast a seasonal series by STL decomposition plus a model for
/// the seasonally adjusted part.
///
/// 1. Decompose `y` with [`stl()`] and the given options.
/// 2. Remove the seasonal component.
/// 3. Call `fit_model` on the adjusted series.
/// 4. Forecast with the model, and put back the last seasonal cycle.
///
/// This is `statsmodels.tsa.forecasting.stl.STLForecast` and R
/// `forecast::stlm`. `fit_model` is any function from a series to a
/// fitted [`Forecaster`]:
///
/// ```
/// use gannet::models::composite::stl_forecast;
/// use gannet::{arima, drift, ArimaOpts, StlOpts};
///
/// let y: Vec<f64> = (0..96)
///     .map(|t| 20.0 + 0.3 * t as f64 + 5.0 * (t as f64 * std::f64::consts::PI / 6.0).sin())
///     .collect();
///
/// // STL + ARIMA(1, 1, 0).
/// let fit = stl_forecast(&y, StlOpts::new(12), |adj| arima(adj, ArimaOpts::new(1, 1, 0)))?;
/// let next_year = fit.forecast(12);
/// assert_eq!(next_year.len(), 12);
///
/// // STL + random walk with drift.
/// let fit = stl_forecast(&y, StlOpts::new(12), drift)?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// For exponential smoothing (ETS), pass
/// `|adj| auto_holt_winters(adj, AutoHoltWintersOpts::holt())`.
///
/// With `Missing::Interpolate`, the adjusted series takes the trend's
/// value wherever the input was missing.
pub fn stl_forecast<F, E, M>(
    y: &[f64],
    opts: StlOpts,
    fit_model: M,
) -> Result<StlForecast<F>, StlForecastError<E>>
where
    M: FnOnce(&[f64]) -> Result<F, E>,
    E: std::error::Error,
{
    let mode = opts.mode();
    let period = opts.period() as usize;
    let decomposition = stl(y, opts).map_err(StlForecastError::Stl)?;
    let n = y.len();
    if n < period {
        // Unreachable after a successful STL fit; kept as a guard.
        return Err(StlForecastError::Stl(StlError::SeriesTooShort {
            n,
            min: 2 * period,
        }));
    }

    let adjusted: Vec<f64> = (0..n)
        .map(|i| {
            let (t, r) = (decomposition.trend[i], decomposition.residual[i]);
            // The residual is NaN where the input was missing and
            // interpolated. Fall back to the trend there.
            match mode {
                _ if r.is_nan() => t,
                DecomposeMode::Additive => t + r,
                DecomposeMode::Multiplicative => t * r,
            }
        })
        .collect();
    let model = fit_model(&adjusted).map_err(StlForecastError::Model)?;
    let last_cycle = decomposition.seasonal[n - period..].to_vec();

    Ok(StlForecast {
        decomposition,
        adjusted,
        model,
        mode,
        last_cycle,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{ArimaError, BaselineError};
    use crate::models::arima::{ArimaOpts, arima};
    use crate::models::baselines::{drift, naive};
    use crate::models::holt_winters::{AutoHoltWintersOpts, auto_holt_winters};
    use crate::models::theta::{ThetaOpts, theta};
    use crate::transforms::decomposition::{Missing, SeasonalWindow};
    use approx::assert_relative_eq;

    const PATTERN: [f64; 12] = [
        4.0, 6.5, 5.0, 2.0, -1.0, -4.5, -6.0, -5.0, -2.5, 0.5, 0.0, 1.0,
    ];

    fn additive(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| 30.0 + 0.25 * i as f64 + PATTERN[i % 12] + 0.4 * (i as f64 * 1.7).sin())
            .collect()
    }

    fn multiplicative(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (30.0 + 0.25 * i as f64) * (1.0 + PATTERN[i % 12] / 20.0))
            .collect()
    }

    fn mape(forecast: &[f64], actual: &[f64]) -> f64 {
        forecast
            .iter()
            .zip(actual)
            .map(|(f, a)| ((f - a) / a).abs())
            .sum::<f64>()
            / actual.len() as f64
    }

    #[test]
    fn forecast_is_model_forecast_plus_last_seasonal_cycle() {
        let y = additive(120);
        let fit = stl_forecast(&y, StlOpts::new(12), drift).unwrap();
        assert_eq!(fit.period(), 12);
        let model = fit.model.forecast(30);
        let got = fit.forecast(30);
        let n = y.len();
        for h in 0..30 {
            let seasonal = fit.decomposition.seasonal[n - 12 + h % 12];
            assert_relative_eq!(got[h], model[h] + seasonal, max_relative = 1e-12);
        }
        assert_eq!(
            fit.seasonal_forecast(30)[12..24],
            fit.seasonal_forecast(12)[..]
        );
    }

    #[test]
    fn adjusted_series_is_y_minus_seasonal() {
        let y = additive(96);
        let fit = stl_forecast(&y, StlOpts::new(12), naive).unwrap();
        for i in 0..y.len() {
            assert_relative_eq!(
                fit.adjusted[i],
                y[i] - fit.decomposition.seasonal[i],
                max_relative = 1e-10
            );
        }
    }

    #[test]
    fn recovers_held_out_seasonal_data_with_each_forecaster() {
        let y = additive(132);
        let (train, test) = y.split_at(120);
        let opts = || StlOpts::new(12).with_seasonal_window(SeasonalWindow::Periodic);

        let with_arima =
            stl_forecast(train, opts(), |a| arima(a, ArimaOpts::new(1, 1, 0))).unwrap();
        let with_ets = stl_forecast(train, opts(), |a| {
            auto_holt_winters(a, AutoHoltWintersOpts::holt())
        })
        .unwrap();
        let with_theta = stl_forecast(train, opts(), |a| theta(a, ThetaOpts::new())).unwrap();
        let with_drift = stl_forecast(train, opts(), drift).unwrap();

        // The seasonal swing is about ±20% of the level, so a forecast
        // that missed it would be off by far more than this.
        assert!(mape(&with_arima.forecast(12), test) < 0.03);
        assert!(mape(&with_ets.forecast(12), test) < 0.03);
        assert!(mape(&with_theta.forecast(12), test) < 0.04);
        assert!(mape(&with_drift.forecast(12), test) < 0.03);

        // The same model without STL sees no season at all.
        let plain = drift(train).unwrap();
        assert!(mape(&plain.forecast(12), test) > 2.0 * mape(&with_drift.forecast(12), test));
    }

    #[test]
    fn multiplicative_mode_scales_forecast_and_intervals() {
        let y = multiplicative(132);
        let (train, test) = y.split_at(120);
        let opts = StlOpts::new(12)
            .with_mode(DecomposeMode::Multiplicative)
            .with_seasonal_window(SeasonalWindow::Periodic);
        let fit = stl_forecast(train, opts, drift).unwrap();
        assert_eq!(fit.mode, DecomposeMode::Multiplicative);
        assert!(mape(&fit.forecast(12), test) < 0.02);

        let r = fit.forecast_with_intervals(12, 0.05);
        let inner = fit.model.forecast_with_intervals(12, 0.05);
        let seasonal = fit.seasonal_forecast(12);
        for h in 0..12 {
            assert_relative_eq!(r.mean[h], inner.mean[h] * seasonal[h], max_relative = 1e-12);
            assert_relative_eq!(
                r.lower[h],
                inner.lower[h] * seasonal[h],
                max_relative = 1e-12
            );
            assert_relative_eq!(
                r.upper[h],
                inner.upper[h] * seasonal[h],
                max_relative = 1e-12
            );
            assert_relative_eq!(
                r.variance[h],
                inner.variance[h] * seasonal[h].powi(2),
                max_relative = 1e-12
            );
        }
    }

    #[test]
    fn additive_intervals_are_the_models_shifted_by_the_season() {
        let y = additive(120);
        let fit =
            stl_forecast(&y, StlOpts::new(12), |a| arima(a, ArimaOpts::new(0, 1, 1))).unwrap();
        let r = fit.forecast_with_intervals(8, 0.2);
        let inner = fit.model.forecast_with_intervals(8, 0.2);
        assert_eq!(r.mean, fit.forecast(8));
        assert_eq!(r.variance, inner.variance);
        for h in 0..8 {
            assert_relative_eq!(
                r.upper[h] - r.lower[h],
                inner.upper[h] - inner.lower[h],
                max_relative = 1e-10
            );
            assert!(r.lower[h] < r.mean[h] && r.mean[h] < r.upper[h]);
        }
    }

    #[test]
    fn interpolated_gaps_do_not_reach_the_model() {
        let mut y = additive(120);
        y[40] = f64::NAN;
        y[41] = f64::NAN;
        let opts = StlOpts::new(12).with_missing(Missing::Interpolate);
        let fit = stl_forecast(&y, opts, drift).unwrap();
        assert!(fit.adjusted.iter().all(|v| v.is_finite()));
        assert_eq!(fit.adjusted[40], fit.decomposition.trend[40]);
        assert!(fit.forecast(6).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn errors_say_which_half_failed() {
        let y = additive(120);
        let err = stl_forecast(&y[..10], StlOpts::new(12), drift).unwrap_err();
        assert!(matches!(
            err,
            StlForecastError::Stl(StlError::SeriesTooShort { n: 10, min: 24 })
        ));
        let err: StlForecastError<BaselineError> =
            stl_forecast(&y, StlOpts::new(1), drift).unwrap_err();
        assert!(matches!(
            err,
            StlForecastError::Stl(StlError::InvalidPeriod(1))
        ));
        let err =
            stl_forecast(&y, StlOpts::new(12), |a| arima(a, ArimaOpts::new(99, 0, 0))).unwrap_err();
        assert!(matches!(
            err,
            StlForecastError::Model(ArimaError::InvalidOrder { .. })
        ));
    }

    #[test]
    fn stl_forecast_is_itself_a_forecaster() {
        fn through_the_trait(f: &dyn Forecaster, steps: usize) -> (Vec<f64>, ForecastResult) {
            (f.forecast(steps), f.forecast_with_intervals(steps, 0.05))
        }
        let y = additive(120);
        let fit = stl_forecast(&y, StlOpts::new(12), drift).unwrap();
        let (mean, bands) = through_the_trait(&fit, 9);
        assert_eq!(mean, fit.forecast(9));
        assert_eq!(bands.lower, fit.forecast_with_intervals(9, 0.05).lower);
        // Every built-in fit goes through the same door.
        let plain = drift(&y).unwrap();
        assert_eq!(through_the_trait(&plain, 3).0, plain.forecast(3));
    }

    #[test]
    fn a_user_type_can_be_the_forecaster() {
        struct Flat(f64);
        impl Forecaster for Flat {
            fn forecast(&self, steps: usize) -> Vec<f64> {
                vec![self.0; steps]
            }
            fn forecast_with_intervals(&self, steps: usize, _alpha: f64) -> ForecastResult {
                ForecastResult {
                    mean: vec![self.0; steps],
                    variance: vec![0.0; steps],
                    lower: vec![self.0; steps],
                    upper: vec![self.0; steps],
                }
            }
        }
        let y = additive(96);
        let fit = stl_forecast(&y, StlOpts::new(12), |a| {
            Ok::<_, StlError>(Flat(a[a.len() - 1]))
        })
        .unwrap();
        let f = fit.forecast(12);
        let last = fit.adjusted[95];
        let seasonal = fit.seasonal_forecast(12);
        assert_eq!(f.len(), 12);
        assert_eq!(seasonal.len(), 12);
        for (&value, component) in f.iter().zip(seasonal) {
            assert_relative_eq!(value, last + component, max_relative = 1e-12);
        }
    }
}
