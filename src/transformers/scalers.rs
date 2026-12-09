//! Fitted scalers: transformers that learn their parameters from one
//! series and apply them to others.
//!
//! Each type has `fit`, `transform`, and `inverse_transform`. Fit on
//! training data, transform train and test alike, and map forecasts back
//! to original units with the inverse. For a one-shot rescale of a single
//! series, the stateless functions in [`crate::transforms`] are shorter.

use crate::error::BoxCoxError;
use crate::transforms::{box_cox_apply, estimate_lambda, inv_box_cox, simd_impl, Lambda};

/// Z-score (standard) scaler: subtracts mean, divides by sample
/// standard deviation (ddof = 1, matching R's `scale()`).
///
/// Use this when you need to apply the *same* scaling to multiple
/// series — typical ML train/test split or threading a forecast back
/// through `inverse_transform` to recover original units. For a
/// one-shot call, the free [`z_score`](crate::transforms::z_score) function is shorter.
///
/// ```ignore
/// let s = StandardScaler::fit(&y_train);
/// let z_train = s.transform(&y_train);
/// let z_test  = s.transform(&y_test);
/// // … model on z_train, forecast z_hat …
/// let y_hat   = s.inverse_transform(&z_hat);
/// ```
///
/// `fit` on empty or all-NaN input produces a degenerate scaler with
/// `mean = std_dev = 0`; `transform` then maps every finite value to
/// 0, matching the free-function behaviour.
#[derive(Debug, Clone, Copy)]
pub struct StandardScaler {
    mean: f64,
    std_dev: f64,
}

impl StandardScaler {
    /// Compute mean + sample SD (ddof = 1) over the finite entries.
    pub fn fit(y: &[f64]) -> Self {
        let (mean, std_dev) = simd_impl::mean_std(y);
        Self { mean, std_dev }
    }

    /// Apply `(y − mean) / std_dev`. When `std_dev == 0`, all finite
    /// entries collapse to 0 (NaNs propagate).
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        let inv = if self.std_dev == 0.0 {
            0.0
        } else {
            1.0 / self.std_dev
        };
        simd_impl::affine(y, self.mean, inv)
    }

    /// Undo the forward transform: `z · std_dev + mean`. When
    /// `std_dev == 0`, every finite `z` maps to `mean` (the forward
    /// step was lossy) and NaNs propagate.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        if self.std_dev == 0.0 {
            let m = self.mean;
            return z
                .iter()
                .map(|&v| if v.is_nan() { f64::NAN } else { m })
                .collect();
        }
        simd_impl::mul_add(z, self.std_dev, self.mean)
    }

    /// Fitted mean.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }
    /// Fitted sample standard deviation (ddof = 1).
    #[inline]
    pub fn std_dev(&self) -> f64 {
        self.std_dev
    }
}

/// Min-max scaler: maps `[min, max]` from the training data into
/// `[0, 1]`. Parallels [`StandardScaler`] in shape.
///
/// ```ignore
/// let s = MinMaxScaler::fit(&y_train);
/// let z_train = s.transform(&y_train);
/// let z_test  = s.transform(&y_test);     // may fall outside [0, 1]
/// let y_hat   = s.inverse_transform(&z_hat);
/// ```
///
/// Test-time inputs that lie outside the fitted range produce outputs
/// outside `[0, 1]` — that's the standard contract (sklearn behaves the
/// same; the scaler is not a clamp). `fit` on empty / all-NaN input
/// produces a degenerate scaler with `min = max = 0`, and `transform`
/// maps every finite value to 0.
#[derive(Debug, Clone, Copy)]
pub struct MinMaxScaler {
    min: f64,
    max: f64,
}

impl MinMaxScaler {
    /// Compute min + max over the finite entries.
    pub fn fit(y: &[f64]) -> Self {
        let (min, max) = simd_impl::finite_extrema(y);
        Self { min, max }
    }

    /// Apply `(y − min) / (max − min)`. Constant fits (`max == min`)
    /// collapse every finite value to 0.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        let range = self.max - self.min;
        let inv = if range == 0.0 { 0.0 } else { 1.0 / range };
        simd_impl::affine(y, self.min, inv)
    }

    /// Undo: `z · (max − min) + min`. Constant fits return `min` for
    /// every finite `z`; NaNs propagate.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        let range = self.max - self.min;
        if range == 0.0 {
            let m = self.min;
            return z
                .iter()
                .map(|&v| if v.is_nan() { f64::NAN } else { m })
                .collect();
        }
        simd_impl::mul_add(z, range, self.min)
    }

    /// Fitted minimum.
    #[inline]
    pub fn min(&self) -> f64 {
        self.min
    }
    /// Fitted maximum.
    #[inline]
    pub fn max(&self) -> f64 {
        self.max
    }
}

/// A Box-Cox transformer that owns its λ.
///
/// Use when you need to apply the *same* transform to multiple series
/// (train/test split, multiple sub-cohorts, etc.) or thread the
/// forward/inverse pair through a forecasting pipeline. For one-shot
/// "transform this single series" use the free [`box_cox`](crate::transforms::box_cox) function
/// instead — it's a thin wrapper around `BoxCox::fit` + `transform`.
///
/// ```ignore
/// // Auto-estimate λ from training data, then apply to test data:
/// let bc = BoxCox::fit(&y_train, Lambda::Guerrero { period: 12 })?;
/// let z_train = bc.transform(&y_train)?;
/// let z_test  = bc.transform(&y_test)?;
/// // …model on z_train, forecast z_hat…
/// let y_hat = bc.inverse_transform(&z_hat)?;
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BoxCox {
    lambda: f64,
}

impl BoxCox {
    /// Construct from a known λ. No data required.
    #[inline]
    pub fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Fit a `BoxCox` to `y` using the supplied [`Lambda`] (or a fixed
    /// numeric λ via `From<f64>`). For `Lambda::Fixed(v)` this is
    /// equivalent to [`BoxCox::new(v)`] and doesn't actually look at the
    /// data; for the estimator variants (`Mle`, `Pearsonr`, `Guerrero`)
    /// `y` is consumed to recover λ.
    pub fn fit(y: &[f64], lambda: impl Into<Lambda>) -> Result<Self, BoxCoxError> {
        let lambda = estimate_lambda(y, lambda.into())?;
        Ok(Self { lambda })
    }

    /// The fitted λ.
    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Apply the forward transform with the stored λ.
    pub fn transform(&self, y: &[f64]) -> Result<Vec<f64>, BoxCoxError> {
        box_cox_apply(y, self.lambda)
    }

    /// Invert the transform with the stored λ.
    pub fn inverse_transform(&self, y: &[f64]) -> Result<Vec<f64>, BoxCoxError> {
        inv_box_cox(y, self.lambda)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::{box_cox, min_max_scale, z_score};
    use approx::assert_relative_eq;

    #[test]
    fn boxcox_new_stores_lambda() {
        let bc = BoxCox::new(0.5);
        assert_eq!(bc.lambda(), 0.5);
    }

    #[test]
    fn boxcox_fit_with_fixed_lambda_doesnt_touch_data() {
        // Even on an empty slice, Lambda::Fixed should succeed.
        let bc = BoxCox::fit(&[], 0.7).unwrap();
        assert_eq!(bc.lambda(), 0.7);
    }

    #[test]
    fn boxcox_fit_runs_estimator_on_data() {
        // Lognormal data → MLE should pick λ near 0.
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = (i as f64) * 0.31;
                (t.sin() + (t * 1.7).cos() * 0.5).exp() * 10.0
            })
            .collect();
        let bc = BoxCox::fit(&y, Lambda::Mle).unwrap();
        assert!(bc.lambda().abs() < 0.5, "got λ = {}", bc.lambda());
    }

    #[test]
    fn boxcox_transform_inverse_roundtrips() {
        let y = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let bc = BoxCox::new(0.5);
        let z = bc.transform(&y).unwrap();
        let back = bc.inverse_transform(&z).unwrap();
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn boxcox_transform_matches_free_function() {
        // The struct path and the one-shot free function must produce
        // bit-identical transforms for the same λ.
        let y = vec![1.5, 2.5, 4.0, 8.5];
        let from_struct = BoxCox::new(0.75).transform(&y).unwrap();
        let from_free = box_cox(&y, 0.75).unwrap().transformed;
        for (a, b) in from_struct.iter().zip(from_free.iter()) {
            assert_eq!(a, b);
        }
    }

    #[test]
    fn standard_scaler_fit_matches_free_function() {
        // For the same input, transform via the struct must equal the
        // free `z_score` output to machine precision.
        let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s = StandardScaler::fit(&y);
        let z_struct = s.transform(&y);
        let z_free = z_score(&y);
        for (a, b) in z_struct.iter().zip(z_free.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn standard_scaler_transform_inverse_roundtrips() {
        let y = vec![10.0, 12.5, 9.0, 11.0, 13.0, 8.5];
        let s = StandardScaler::fit(&y);
        let z = s.transform(&y);
        let back = s.inverse_transform(&z);
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn standard_scaler_applies_train_params_to_test() {
        // Fitting on train and transforming test means the test mean is
        // *not* zero (only the train's would be).
        let train = vec![10.0, 11.0, 12.0, 13.0, 14.0];
        let test = vec![20.0, 21.0]; // shifted up by 10
        let s = StandardScaler::fit(&train);
        let z_test = s.transform(&test);
        // (20 - 12) / sd  where sd = sqrt(2.5) ≈ 1.5811
        let sd = (2.5f64).sqrt();
        assert_relative_eq!(z_test[0], 8.0 / sd, max_relative = 1e-12);
        assert_relative_eq!(z_test[1], 9.0 / sd, max_relative = 1e-12);
    }

    #[test]
    fn standard_scaler_constant_input_collapses_to_zero() {
        let y = vec![4.2; 5];
        let s = StandardScaler::fit(&y);
        assert_eq!(s.std_dev(), 0.0);
        let z = s.transform(&y);
        for v in &z {
            assert_eq!(*v, 0.0);
        }
        // Inverse maps every finite value back to the mean.
        let back = s.inverse_transform(&z);
        for v in &back {
            assert_eq!(*v, 4.2);
        }
    }

    #[test]
    fn standard_scaler_propagates_nan() {
        let y = vec![1.0, f64::NAN, 3.0, 5.0];
        let s = StandardScaler::fit(&y);
        let z = s.transform(&y);
        assert!(z[1].is_nan());
        let back = s.inverse_transform(&z);
        assert!(back[1].is_nan());
    }

    #[test]
    fn standard_scaler_accessors_match_fit() {
        let y = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let s = StandardScaler::fit(&y);
        assert_relative_eq!(s.mean(), 5.0, max_relative = 1e-12);
        // ddof=1 SD = sqrt(32/7).
        assert_relative_eq!(s.std_dev(), (32.0_f64 / 7.0).sqrt(), max_relative = 1e-12);
    }

    #[test]
    fn min_max_scaler_fit_matches_free_function() {
        let y = vec![-2.0, 0.5, 3.0, 7.0, 11.0];
        let s = MinMaxScaler::fit(&y);
        let z_struct = s.transform(&y);
        let z_free = min_max_scale(&y);
        for (a, b) in z_struct.iter().zip(z_free.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn min_max_scaler_endpoints_exact() {
        let y = vec![0.0, 5.0, 10.0];
        let s = MinMaxScaler::fit(&y);
        let z = s.transform(&y);
        assert_eq!(z[0], 0.0);
        assert_eq!(z[2], 1.0);
        assert_relative_eq!(z[1], 0.5, max_relative = 1e-12);
    }

    #[test]
    fn min_max_scaler_transform_inverse_roundtrips() {
        let y = vec![1.5, 7.25, 3.0, 4.5, 9.0, 2.25];
        let s = MinMaxScaler::fit(&y);
        let z = s.transform(&y);
        let back = s.inverse_transform(&z);
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn min_max_scaler_test_data_can_exit_unit_interval() {
        // Fit on train, transform test that's above train.max — the
        // standard sklearn contract: outputs above 1.0 are allowed.
        let train = vec![0.0, 5.0, 10.0];
        let test = vec![15.0, -5.0];
        let s = MinMaxScaler::fit(&train);
        let z = s.transform(&test);
        assert_relative_eq!(z[0], 1.5, max_relative = 1e-12);
        assert_relative_eq!(z[1], -0.5, max_relative = 1e-12);
    }

    #[test]
    fn min_max_scaler_constant_input_collapses_to_zero() {
        let y = vec![7.0, 7.0, 7.0];
        let s = MinMaxScaler::fit(&y);
        assert_eq!(s.min(), 7.0);
        assert_eq!(s.max(), 7.0);
        let z = s.transform(&y);
        for v in &z {
            assert_eq!(*v, 0.0);
        }
        let back = s.inverse_transform(&z);
        for v in &back {
            assert_eq!(*v, 7.0);
        }
    }

    #[test]
    fn boxcox_applies_to_multiple_series_with_same_lambda() {
        // The motivating use case: fit λ once, apply to several series.
        let y_train: Vec<f64> = (1..=50).map(|i| (i as f64).sqrt() * 5.0 + 10.0).collect();
        let y_test: Vec<f64> = (51..=60).map(|i| (i as f64).sqrt() * 5.0 + 10.0).collect();
        let bc = BoxCox::fit(&y_train, Lambda::Mle).unwrap();
        let z_train = bc.transform(&y_train).unwrap();
        let z_test = bc.transform(&y_test).unwrap();
        assert_eq!(z_train.len(), y_train.len());
        assert_eq!(z_test.len(), y_test.len());
        // Both calls used the same λ; the inverse on either round-trips.
        let back = bc.inverse_transform(&z_test).unwrap();
        for (a, b) in y_test.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-10);
        }
    }
}
