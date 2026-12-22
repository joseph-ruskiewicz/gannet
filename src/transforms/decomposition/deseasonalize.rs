//! Seasonal adjustment with a fixed seasonal pattern:
//! [`Deseasonalizer`] / [`deseasonalize`].
//!
//! The pattern is the seasonal component of the classical
//! [`seasonal_decompose`]: one value per phase of the cycle, repeated.
//! That makes it easy to remove from new data and to put back onto
//! forecasts, which a time-varying STL seasonal component is not.

use crate::error::SeasonalDecomposeError;
use crate::transforms::decomposition::{
    DecomposeMode, Missing, SeasonalDecomposeOpts, seasonal_decompose,
};

/// Remove the seasonal pattern of the given `period` from `y`. The
/// one-shot form of [`Deseasonalizer`].
///
/// Additive mode returns `y − seasonal`; multiplicative returns
/// `y / seasonal` and needs strictly positive input.
///
/// Non-finite entries are interpolated to estimate the pattern and
/// stay `NaN` in the output.
pub fn deseasonalize(
    y: &[f64],
    period: u32,
    mode: DecomposeMode,
) -> Result<Vec<f64>, SeasonalDecomposeError> {
    Ok(Deseasonalizer::fit(y, period, mode)?.transform(y))
}

/// A fitted seasonal pattern that can be removed and put back.
///
/// Time is the index into the fitted series, so the pattern's phase is
/// `t % period`: `0` for the fitted series' first value.
///
/// ```ignore
/// let ds = Deseasonalizer::fit(&y_train, 12, DecomposeMode::Additive)?;
/// let a_train = ds.transform(&y_train);
/// // …model on a_train, forecast a_hat…
/// let y_hat = ds.inverse_forecast(&a_hat);
/// ```
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Deseasonalizer {
    indices: Vec<f64>,
    mode: DecomposeMode,
    n: usize,
}

impl Deseasonalizer {
    /// Estimate the seasonal pattern of `y` with [`seasonal_decompose`].
    /// Non-finite entries are interpolated first.
    ///
    /// Errors are those of `seasonal_decompose`: a `period` below 2, a
    /// series shorter than two periods, no finite values, or
    /// non-positive values in multiplicative mode.
    pub fn fit(
        y: &[f64],
        period: u32,
        mode: DecomposeMode,
    ) -> Result<Self, SeasonalDecomposeError> {
        let opts = SeasonalDecomposeOpts::new(period)
            .with_mode(mode)
            .with_missing(Missing::Interpolate);
        let mut seasonal = seasonal_decompose(y, opts)?.seasonal;
        // The classical seasonal component repeats exactly, so its
        // first cycle is the whole pattern.
        seasonal.truncate(period as usize);
        Ok(Self {
            indices: seasonal,
            mode,
            n: y.len(),
        })
    }

    /// The seasonal period.
    #[inline]
    pub fn period(&self) -> usize {
        self.indices.len()
    }

    /// Additive or multiplicative.
    #[inline]
    pub fn mode(&self) -> DecomposeMode {
        self.mode
    }

    /// The seasonal pattern, one value per phase, starting at the
    /// phase of the fitted series' first value. Additive indices sum
    /// to zero; multiplicative indices average one.
    #[inline]
    pub fn seasonal_indices(&self) -> &[f64] {
        &self.indices
    }

    fn remove(&self, v: f64, t: usize) -> f64 {
        let s = self.indices[t % self.indices.len()];
        match self.mode {
            DecomposeMode::Additive => v - s,
            DecomposeMode::Multiplicative => v / s,
        }
    }

    fn restore(&self, v: f64, t: usize) -> f64 {
        let s = self.indices[t % self.indices.len()];
        match self.mode {
            DecomposeMode::Additive => v + s,
            DecomposeMode::Multiplicative => v * s,
        }
    }

    /// Remove the seasonal pattern from `y`, taking `y[0]` as time 0.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .enumerate()
            .map(|(t, &v)| self.remove(v, t))
            .collect()
    }

    /// Put the seasonal pattern back, taking `z[0]` as time 0.
    /// `inverse_transform(&transform(&y))` returns `y`.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        z.iter()
            .enumerate()
            .map(|(t, &v)| self.restore(v, t))
            .collect()
    }

    /// Put the seasonal pattern onto forecasts made on the adjusted
    /// scale. `z[0]` is taken as the first step after the end of the
    /// fitted series, so the phase carries on from there.
    pub fn inverse_forecast(&self, z: &[f64]) -> Vec<f64> {
        z.iter()
            .enumerate()
            .map(|(h, &v)| self.restore(v, self.n + h))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    const PATTERN: [f64; 4] = [3.0, -1.0, -4.0, 2.0];

    /// Line plus an exactly periodic, zero-sum pattern. The classical
    /// decomposition recovers both exactly.
    fn additive_fixture(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| 10.0 + 0.5 * t as f64 + PATTERN[t % 4])
            .collect()
    }

    #[test]
    fn recovers_an_exact_additive_pattern() {
        let y = additive_fixture(40);
        let ds = Deseasonalizer::fit(&y, 4, DecomposeMode::Additive).unwrap();
        assert_eq!(ds.period(), 4);
        assert_eq!(ds.mode(), DecomposeMode::Additive);
        for (got, want) in ds.seasonal_indices().iter().zip(PATTERN) {
            assert_relative_eq!(*got, want, max_relative = 1e-10);
        }
        let adjusted = ds.transform(&y);
        for (t, v) in adjusted.iter().enumerate() {
            assert_relative_eq!(*v, 10.0 + 0.5 * t as f64, max_relative = 1e-10);
        }
        assert_eq!(
            adjusted,
            deseasonalize(&y, 4, DecomposeMode::Additive).unwrap()
        );
    }

    #[test]
    fn matches_seasonal_decompose() {
        let y: Vec<f64> = (0..72)
            .map(|t| 50.0 + 0.2 * t as f64 + 6.0 * (t as f64 * 0.52).sin() + (t as f64 * 1.9).cos())
            .collect();
        let d = seasonal_decompose(&y, SeasonalDecomposeOpts::new(12)).unwrap();
        let adjusted = deseasonalize(&y, 12, DecomposeMode::Additive).unwrap();
        for i in 0..y.len() {
            assert_relative_eq!(adjusted[i], y[i] - d.seasonal[i], max_relative = 1e-12);
        }
    }

    #[test]
    fn multiplicative_divides_and_roundtrips() {
        let factors = [1.2, 0.9, 0.7, 1.2];
        let y: Vec<f64> = (0..40)
            .map(|t| (20.0 + t as f64) * factors[t % 4])
            .collect();
        let ds = Deseasonalizer::fit(&y, 4, DecomposeMode::Multiplicative).unwrap();
        let mean: f64 = ds.seasonal_indices().iter().sum::<f64>() / 4.0;
        assert_relative_eq!(mean, 1.0, max_relative = 1e-12);
        let z = ds.transform(&y);
        for (t, v) in z.iter().enumerate() {
            assert_relative_eq!(
                *v,
                y[t] / ds.seasonal_indices()[t % 4],
                max_relative = 1e-12
            );
        }
        let back = ds.inverse_transform(&z);
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn inverse_forecast_continues_the_phase() {
        // 42 points: the next step is phase 42 % 4 = 2.
        let y = additive_fixture(42);
        let ds = Deseasonalizer::fit(&y, 4, DecomposeMode::Additive).unwrap();
        let y_hat = ds.inverse_forecast(&[0.0; 6]);
        for (h, v) in y_hat.iter().enumerate() {
            assert_relative_eq!(*v, PATTERN[(42 + h) % 4], max_relative = 1e-10);
        }
        // And the full pipeline recovers held-out data.
        let full = additive_fixture(50);
        let trend_future: Vec<f64> = (42..50).map(|t| 10.0 + 0.5 * t as f64).collect();
        for (a, b) in ds.inverse_forecast(&trend_future).iter().zip(&full[42..]) {
            assert_relative_eq!(a, b, max_relative = 1e-10);
        }
    }

    #[test]
    fn nan_is_interpolated_for_the_fit_and_propagates() {
        let mut y = additive_fixture(40);
        y[13] = f64::NAN;
        let out = deseasonalize(&y, 4, DecomposeMode::Additive).unwrap();
        assert!(out[13].is_nan());
        assert_eq!(out.iter().filter(|v| v.is_nan()).count(), 1);
    }

    #[test]
    fn errors_come_from_seasonal_decompose() {
        assert_eq!(
            deseasonalize(&[1.0; 20], 1, DecomposeMode::Additive).unwrap_err(),
            SeasonalDecomposeError::InvalidPeriod(1)
        );
        assert_eq!(
            deseasonalize(&[1.0; 5], 4, DecomposeMode::Additive).unwrap_err(),
            SeasonalDecomposeError::SeriesTooShort { n: 5, min: 8 }
        );
        assert!(matches!(
            deseasonalize(
                &[1.0, -1.0, 2.0, 3.0, 1.0, 2.0, 2.0, 3.0],
                4,
                DecomposeMode::Multiplicative
            )
            .unwrap_err(),
            SeasonalDecomposeError::NonPositiveForMultiplicative { .. }
        ));
    }
}
