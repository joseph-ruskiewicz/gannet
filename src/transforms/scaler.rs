//! Scalers: [`StandardScaler`] / [`standardize`], [`MinMaxScaler`] /
//! [`min_max_scale`], [`RobustScaler`] / [`robust_scale`], and
//! [`QuantileTransformer`] / [`quantile_transform`].
//!
//! The first three are linear. The quantile transformer is monotone
//! but not linear: it reshapes the distribution.
//!
//! Each fitted type has `fit`, `transform`, and `inverse_transform`. Fit
//! on training data, transform train and test alike, and map forecasts
//! back to original units with the inverse. For a one-shot rescale of a
//! single series, the stateless functions are shorter.

use super::simd_impl;
use crate::stats::distributions::{norm_cdf, norm_ppf};

/// Standardise: `(x - mean) / std` with sample standard deviation
/// (ddof = 1). The one-shot form of [`StandardScaler`].
///
/// Aggregates are computed over the finite entries; `NaN` inputs
/// propagate. Constant inputs (and inputs with fewer than two finite
/// entries) produce an all-zero output at finite positions.
pub fn standardize(y: &[f64]) -> Vec<f64> {
    simd_impl::standardize(y)
}

/// Min-max rescaling into `[0, 1]`: `(x - min) / (max - min)`.
///
/// Aggregates are computed over the finite entries; `NaN` inputs
/// propagate. Constant inputs produce an all-zero output at finite
/// positions.
pub fn min_max_scale(y: &[f64]) -> Vec<f64> {
    simd_impl::min_max_scale(y)
}

/// Z-score (standard) scaler: subtracts mean, divides by sample
/// standard deviation (ddof = 1, matching R's `scale()`).
///
/// Use this when you need to apply the *same* scaling to multiple
/// series — typical ML train/test split or threading a forecast back
/// through `inverse_transform` to recover original units. For a
/// one-shot call, the free [`standardize`] function is shorter.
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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

/// Robust rescaling: `(x − median) / IQR`. The one-shot form of
/// [`RobustScaler`].
///
/// The median and interquartile range are computed over the finite
/// entries; `NaN` inputs propagate. Inputs whose IQR is zero produce
/// an all-zero output at finite positions.
pub fn robust_scale(y: &[f64]) -> Vec<f64> {
    RobustScaler::fit(y).transform(y)
}

/// Map a series onto a uniform or normal distribution by its own
/// quantiles. The one-shot form of [`QuantileTransformer`], with one
/// landmark per observation up to
/// [`QuantileTransformer::DEFAULT_QUANTILES`].
pub fn quantile_transform(y: &[f64], output: OutputDistribution) -> Vec<f64> {
    QuantileTransformer::fit(y, output).transform(y)
}

/// Robust scaler: subtracts the median and divides by the
/// interquartile range (the 75th minus the 25th percentile).
///
/// Outliers barely move the median and the quartiles, so one spike
/// doesn't squash the rest of the series the way it does under
/// [`StandardScaler`] or [`MinMaxScaler`]. The outliers themselves stay
/// in the output, far from zero.
///
/// ```
/// use gannet::transforms::RobustScaler;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 500.0];
/// let s = RobustScaler::fit(&y);
/// assert_eq!((s.center(), s.scale()), (3.0, 2.0));
/// assert_eq!(s.transform(&y)[..4], [-1.0, -0.5, 0.0, 0.5]);
/// ```
///
/// Quantiles use linear interpolation, the same rule as
/// [`quantile`](crate::stats::quantile), so results match sklearn's
/// `RobustScaler` with its defaults. `fit` on empty or all-NaN input
/// produces a degenerate scaler with `center = scale = 0`, and
/// `transform` maps every finite value to 0.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RobustScaler {
    center: f64,
    scale: f64,
}

impl RobustScaler {
    /// Compute the median and interquartile range over the finite
    /// entries.
    pub fn fit(y: &[f64]) -> Self {
        Self::fit_with_range(y, 0.25, 0.75)
    }

    /// Like [`fit`](Self::fit), but scale by the distance between the
    /// `lower` and `upper` quantiles instead of the quartiles. A wider
    /// range, such as `(0.05, 0.95)`, uses more of the data and is less
    /// resistant to outliers.
    ///
    /// The levels must satisfy `0 ≤ lower < upper ≤ 1`. If they don't,
    /// the scale is 0 and the scaler is degenerate.
    pub fn fit_with_range(y: &[f64], lower: f64, upper: f64) -> Self {
        let finite: Vec<f64> = y.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            return Self {
                center: 0.0,
                scale: 0.0,
            };
        }
        // Three order statistics by selection, not a full sort.
        let valid = 0.0 <= lower && lower < upper && upper <= 1.0;
        let levels = if valid {
            vec![lower, 0.5, upper]
        } else {
            vec![0.5]
        };
        let q = crate::stats::quantiles(&finite, &levels);
        let (center, scale) = if valid {
            (q[1], q[2] - q[0])
        } else {
            (q[0], 0.0)
        };
        Self { center, scale }
    }

    /// Apply `(y − center) / scale`. When `scale == 0`, all finite
    /// entries collapse to 0 (NaNs propagate).
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        let inv = if self.scale == 0.0 {
            0.0
        } else {
            1.0 / self.scale
        };
        simd_impl::affine(y, self.center, inv)
    }

    /// Undo the forward transform: `z · scale + center`. When
    /// `scale == 0`, every finite `z` maps to `center` and NaNs
    /// propagate.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        if self.scale == 0.0 {
            let c = self.center;
            return z
                .iter()
                .map(|&v| if v.is_nan() { f64::NAN } else { c })
                .collect();
        }
        simd_impl::mul_add(z, self.scale, self.center)
    }

    /// Fitted median.
    #[inline]
    pub fn center(&self) -> f64 {
        self.center
    }
    /// Fitted quantile range (the IQR for [`fit`](Self::fit)).
    #[inline]
    pub fn scale(&self) -> f64 {
        self.scale
    }
}

/// The distribution a [`QuantileTransformer`] maps onto.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum OutputDistribution {
    /// Uniform on `[0, 1]`: each value becomes its quantile level.
    #[default]
    Uniform,
    /// Standard normal: the quantile level passed through the normal
    /// quantile function.
    Normal,
}

/// Quantile transformer: maps values through the empirical CDF of the
/// training data, onto a uniform or a normal distribution.
///
/// `fit` records the training quantiles at evenly spaced levels (the
/// landmarks). `transform` finds each value's level by linear
/// interpolation between landmarks, and `inverse_transform` maps a
/// level back the same way. The map is monotone, so order is kept, but
/// distances are not: outliers are pulled in to the edge of the range
/// and any skew is removed.
///
/// ```
/// use gannet::transforms::{OutputDistribution, QuantileTransformer};
///
/// let y = [10.0, 20.0, 30.0, 1000.0, 40.0];
/// let q = QuantileTransformer::fit(&y, OutputDistribution::Uniform);
/// assert_eq!(q.transform(&y), [0.0, 0.25, 0.5, 1.0, 0.75]);
/// assert_eq!(q.inverse_transform(&[0.5, 0.875]), [30.0, 520.0]);
/// ```
///
/// Details:
///
/// - Values at or below the training minimum map to level 0, and
///   values at or above the maximum to level 1. The inverse can
///   therefore never leave the training range.
/// - A value tied with several landmarks gets the middle of their
///   levels.
/// - With [`OutputDistribution::Normal`], levels are clipped to
///   `[1e-7, 1 − 1e-7]` first, so the output stays within about ±5.2
///   instead of reaching infinity.
/// - `NaN` inputs propagate. `fit` uses the finite entries. Fitted on
///   empty or all-NaN input, `transform` maps every finite value to 0
///   and the inverse returns `NaN`. Fitted on a constant, every value
///   maps to the middle of the output range.
///
/// Agrees with sklearn's `QuantileTransformer` except in two places:
/// a constant fit (above), and the upper normal bound, which here is
/// the exact mirror of the lower one.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantileTransformer {
    /// Training quantiles at evenly spaced levels, ascending.
    quantiles: Vec<f64>,
    output: OutputDistribution,
}

/// Levels are clipped this far from 0 and 1 before the normal quantile
/// function is applied.
const LEVEL_CLIP: f64 = 1e-7;

impl QuantileTransformer {
    /// Most landmarks [`fit`](Self::fit) will keep.
    pub const DEFAULT_QUANTILES: usize = 1000;

    /// Record the quantiles of the finite entries of `y`: one landmark
    /// per observation, up to [`DEFAULT_QUANTILES`](Self::DEFAULT_QUANTILES).
    pub fn fit(y: &[f64], output: OutputDistribution) -> Self {
        Self::fit_with_quantiles(y, output, Self::DEFAULT_QUANTILES)
    }

    /// Like [`fit`](Self::fit), with a chosen number of landmarks.
    ///
    /// Fewer landmarks give a smoother, coarser map that is less tied
    /// to the training sample. The count is capped at the number of
    /// finite observations and raised to at least 2.
    pub fn fit_with_quantiles(y: &[f64], output: OutputDistribution, n_quantiles: usize) -> Self {
        let sorted = sorted_finite(y);
        if sorted.is_empty() {
            return Self {
                quantiles: Vec::new(),
                output,
            };
        }
        let k = n_quantiles.min(sorted.len()).max(2);
        let quantiles = (0..k)
            .map(|i| quantile_sorted(&sorted, i as f64 / (k - 1) as f64))
            .collect();
        Self { quantiles, output }
    }

    /// Map each value to the output distribution.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .map(|&v| {
                if v.is_nan() {
                    f64::NAN
                } else if self.quantiles.is_empty() {
                    0.0
                } else {
                    self.output_for(self.level(v))
                }
            })
            .collect()
    }

    /// Map values from the output distribution back to original units.
    ///
    /// The result always lies within the training range. With
    /// [`OutputDistribution::Uniform`], inputs outside `[0, 1]` are
    /// clamped to it.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        let q = &self.quantiles;
        z.iter()
            .map(|&v| {
                if v.is_nan() || q.is_empty() {
                    return f64::NAN;
                }
                let level = match self.output {
                    OutputDistribution::Uniform => v,
                    OutputDistribution::Normal => norm_cdf(v),
                }
                .clamp(0.0, 1.0);
                let pos = level * (q.len() - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = pos.ceil() as usize;
                q[lo] + (q[hi] - q[lo]) * (pos - lo as f64)
            })
            .collect()
    }

    /// The fitted landmarks: training quantiles at evenly spaced levels
    /// from 0 to 1, ascending. Empty if there was no finite data.
    pub fn quantiles(&self) -> &[f64] {
        &self.quantiles
    }

    /// The output distribution.
    pub fn output(&self) -> OutputDistribution {
        self.output
    }

    /// Quantile level of `v` in `[0, 1]`. `quantiles` is not empty.
    fn level(&self, v: f64) -> f64 {
        let q = &self.quantiles;
        let last = q.len() - 1;
        if q[0] == q[last] {
            // Constant fit: below, at, or above the one value.
            return match v.partial_cmp(&q[0]) {
                Some(std::cmp::Ordering::Less) => 0.0,
                Some(std::cmp::Ordering::Greater) => 1.0,
                _ => 0.5,
            };
        }
        if v <= q[0] {
            return 0.0;
        }
        if v >= q[last] {
            return 1.0;
        }
        let step = 1.0 / last as f64;
        // q[below] < v ≤ q[below + 1], and q[above] ≤ v < q[above + 1].
        // The two differ only when `v` ties with landmarks, and then
        // they bracket the run of ties.
        let below = q.partition_point(|&x| x < v) - 1;
        let above = q.partition_point(|&x| x <= v) - 1;
        let from_below = if q[below + 1] == v {
            (below + 1) as f64
        } else {
            below as f64 + (v - q[below]) / (q[below + 1] - q[below])
        };
        let from_above = above as f64 + (v - q[above]) / (q[above + 1] - q[above]);
        0.5 * (from_below + from_above) * step
    }

    /// Output value for a quantile level.
    fn output_for(&self, level: f64) -> f64 {
        match self.output {
            OutputDistribution::Uniform => level,
            OutputDistribution::Normal => norm_ppf(level.clamp(LEVEL_CLIP, 1.0 - LEVEL_CLIP)),
        }
    }
}

/// The finite entries of `y`, ascending.
fn sorted_finite(y: &[f64]) -> Vec<f64> {
    let mut sorted: Vec<f64> = y.iter().copied().filter(|v| v.is_finite()).collect();
    sorted.sort_unstable_by(f64::total_cmp);
    sorted
}

/// Linearly interpolated `q`-quantile of a sorted, non-empty slice.
fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn standard_scaler_fit_matches_free_function() {
        // For the same input, transform via the struct must equal the
        // free `standardize` output to machine precision.
        let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s = StandardScaler::fit(&y);
        let z_struct = s.transform(&y);
        let z_free = standardize(&y);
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

    const SKEWED: [f64; 12] = [3.0, 1.5, 4.0, 1.5, 9.0, 2.5, 6.0, 5.0, 3.5, 40.0, 1.5, 7.0];
    const UNSEEN: [f64; 7] = [0.0, 1.5, 2.0, 4.5, 10.0, 40.0, 100.0];

    fn all_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol, "index {i}: {g} vs {w}");
        }
    }

    #[test]
    fn robust_scaler_matches_sklearn() {
        // sklearn.preprocessing.RobustScaler().fit_transform, sklearn 1.8.0
        let s = RobustScaler::fit(&SKEWED);
        assert_eq!((s.center(), s.scale()), (3.75, 4.0));
        let want = [
            -0.1875, -0.5625, 0.0625, -0.5625, 1.3125, -0.3125, 0.5625, 0.3125, -0.0625, 9.0625,
            -0.5625, 0.8125,
        ];
        all_close(&s.transform(&SKEWED), &want, 1e-14);
        all_close(&robust_scale(&SKEWED), &want, 1e-14);
        all_close(&s.inverse_transform(&want), &SKEWED, 1e-13);
    }

    #[test]
    fn robust_scaler_ignores_an_outlier_that_moves_the_standard_scaler() {
        let mut y: Vec<f64> = (0..21).map(f64::from).collect();
        let clean = RobustScaler::fit(&y);
        let clean_sd = StandardScaler::fit(&y).std_dev();
        y[20] = 1e6;
        let spiked = RobustScaler::fit(&y);
        assert_eq!(spiked.center(), clean.center());
        assert_eq!(spiked.scale(), clean.scale());
        assert!(StandardScaler::fit(&y).std_dev() > 1000.0 * clean_sd);
    }

    #[test]
    fn robust_scaler_range_and_degenerate_cases() {
        let y: Vec<f64> = (0..=100).map(f64::from).collect();
        assert_eq!(RobustScaler::fit_with_range(&y, 0.05, 0.95).scale(), 90.0);
        for (lo, hi) in [
            (0.75, 0.25),
            (0.5, 0.5),
            (-0.1, 0.9),
            (0.1, 1.5),
            (f64::NAN, 0.9),
        ] {
            assert_eq!(RobustScaler::fit_with_range(&y, lo, hi).scale(), 0.0);
        }
        // Constant, empty, and NaN-bearing input.
        let flat = RobustScaler::fit(&[7.0; 5]);
        assert_eq!(flat.transform(&[7.0, 9.0]), [0.0, 0.0]);
        assert_eq!(flat.inverse_transform(&[0.3]), [7.0]);
        let empty = RobustScaler::fit(&[]);
        assert_eq!((empty.center(), empty.scale()), (0.0, 0.0));
        let gappy = RobustScaler::fit(&[1.0, f64::NAN, 2.0, 3.0]);
        assert_eq!((gappy.center(), gappy.scale()), (2.0, 1.0));
        let out = gappy.transform(&[1.0, f64::NAN]);
        assert!(out[0] == -1.0 && out[1].is_nan());
    }

    #[test]
    fn quantile_transformer_uniform_matches_sklearn() {
        // QuantileTransformer(n_quantiles=12), sklearn 1.8.0
        let q = QuantileTransformer::fit(&SKEWED, OutputDistribution::Uniform);
        assert_eq!(q.quantiles().len(), 12);
        let train = [
            0.36363636363636365,
            0.0,
            0.5454545454545454,
            0.0,
            0.9090909090909092,
            0.2727272727272727,
            0.7272727272727273,
            0.6363636363636364,
            0.4545454545454546,
            1.0,
            0.0,
            0.8181818181818182,
        ];
        all_close(&q.transform(&SKEWED), &train, 1e-14);
        all_close(
            &quantile_transform(&SKEWED, OutputDistribution::Uniform),
            &train,
            1e-14,
        );
        let unseen = [
            0.0,
            0.0,
            0.22727272727272727,
            0.5909090909090908,
            0.9120234604105573,
            1.0,
            1.0,
        ];
        let got = q.transform(&UNSEEN);
        all_close(&got, &unseen, 1e-14);
        all_close(
            &q.inverse_transform(&got),
            &[1.5, 1.5, 2.0, 4.5, 10.0, 40.0, 40.0],
            1e-13,
        );
    }

    #[test]
    fn quantile_transformer_with_fewer_landmarks_matches_sklearn() {
        // QuantileTransformer(n_quantiles=5), sklearn 1.8.0
        let q = QuantileTransformer::fit_with_quantiles(&SKEWED, OutputDistribution::Uniform, 5);
        assert_eq!(q.quantiles().len(), 5);
        all_close(
            &q.transform(&SKEWED),
            &[
                0.375,
                0.0,
                0.525,
                0.0,
                0.7703703703703704,
                0.2916666666666667,
                0.725,
                0.625,
                0.4583333333333333,
                1.0,
                0.0,
                0.7555555555555555,
            ],
            1e-14,
        );
        all_close(
            &q.transform(&UNSEEN),
            &[
                0.0,
                0.0,
                0.16666666666666669,
                0.575,
                0.7777777777777778,
                1.0,
                1.0,
            ],
            1e-14,
        );
    }

    #[test]
    fn quantile_transformer_normal_matches_sklearn() {
        // QuantileTransformer(n_quantiles=12, output_distribution="normal").
        // sklearn's upper bound is 5.19933758270342; ours mirrors the lower.
        const EDGE: f64 = 5.199337582605575;
        let q = QuantileTransformer::fit(&SKEWED, OutputDistribution::Normal);
        all_close(
            &q.transform(&SKEWED),
            &[
                -0.3487556955170447,
                -EDGE,
                0.11418529432142824,
                -EDGE,
                1.3351777361189372,
                -0.6045853465832371,
                0.6045853465832371,
                0.3487556955170447,
                -0.11418529432142824,
                EDGE,
                -EDGE,
                0.9084578685373853,
            ],
            1e-9,
        );
        let got = q.transform(&UNSEEN);
        all_close(
            &got,
            &[
                -EDGE,
                -EDGE,
                -0.7478585947633022,
                0.2298841175792319,
                1.3533210751663087,
                EDGE,
                EDGE,
            ],
            1e-9,
        );
        // The clip at the edges costs a little on the way back.
        all_close(
            &q.inverse_transform(&got),
            &[1.5, 1.5, 2.0, 4.5, 10.0, 40.0, 40.0],
            1e-4,
        );
        all_close(&q.inverse_transform(&got[2..5]), &[2.0, 4.5, 10.0], 1e-11);
    }

    #[test]
    fn quantile_transformer_is_monotone_and_handles_ties() {
        let y = [1.0, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0];
        let q = QuantileTransformer::fit(&y, OutputDistribution::Uniform);
        let levels = q.transform(&y);
        // Three landmarks hold 2.0, at levels 1/7, 2/7, 3/7.
        assert!((levels[1] - 2.0 / 7.0).abs() < 1e-15);
        assert_eq!(levels[1], levels[3]);
        // Two hold 4.0, at 5/7 and 6/7.
        assert!((levels[5] - 5.5 / 7.0).abs() < 1e-15);
        let grid: Vec<f64> = (0..=60).map(|i| 0.5 + 0.08 * f64::from(i)).collect();
        for output in [OutputDistribution::Uniform, OutputDistribution::Normal] {
            let out = QuantileTransformer::fit(&y, output).transform(&grid);
            assert!(out.windows(2).all(|w| w[0] <= w[1]), "{output:?}");
        }
    }

    #[test]
    fn quantile_transformer_degenerate_cases() {
        let empty = QuantileTransformer::fit(&[f64::NAN], OutputDistribution::Normal);
        assert!(empty.quantiles().is_empty());
        assert_eq!(empty.transform(&[3.0]), [0.0]);
        assert!(empty.inverse_transform(&[0.0])[0].is_nan());

        for y in [&[7.0][..], &[7.0; 4]] {
            let u = QuantileTransformer::fit(y, OutputDistribution::Uniform);
            assert_eq!(u.transform(&[6.0, 7.0, 8.0]), [0.0, 0.5, 1.0]);
            assert_eq!(u.inverse_transform(&[0.0, 0.4, 1.0]), [7.0; 3]);
            let n = QuantileTransformer::fit(y, OutputDistribution::Normal);
            assert_eq!(n.transform(&[7.0]), [0.0]);
        }

        let q = QuantileTransformer::fit(&[1.0, f64::NAN, 3.0], OutputDistribution::Uniform);
        assert_eq!(q.quantiles(), [1.0, 3.0]);
        let out = q.transform(&[2.0, f64::NAN]);
        assert!(out[0] == 0.5 && out[1].is_nan());
        // Levels outside [0, 1] clamp to the training range.
        assert_eq!(q.inverse_transform(&[-0.5, 1.5]), [1.0, 3.0]);
        // Asking for one landmark still gives two.
        let two = QuantileTransformer::fit_with_quantiles(&SKEWED, OutputDistribution::Uniform, 1);
        assert_eq!(two.quantiles(), [1.5, 40.0]);
    }
}
