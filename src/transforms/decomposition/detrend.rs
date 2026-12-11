//! Polynomial detrending: [`Detrender`] / [`detrend`].
//!
//! Fits a polynomial in time by least squares and subtracts it. Degree
//! 1 removes a straight-line trend; degree 0 removes the mean.

use crate::error::DetrendError;
use crate::transforms::smoothing::loess::gauss_solve_n;

/// Subtract a least-squares polynomial trend of the given `degree`
/// from `y`. The one-shot form of [`Detrender`].
///
/// Matches `scipy.signal.detrend(y, type = "linear")` for `degree = 1`
/// and `type = "constant"` for `degree = 0`.
///
/// The fit uses the finite entries; `NaN` inputs propagate. Returns
/// [`DetrendError::TooFewObservations`] when `y` has `degree` or fewer
/// finite values.
pub fn detrend(y: &[f64], degree: usize) -> Result<Vec<f64>, DetrendError> {
    Ok(Detrender::fit(y, degree)?.transform(y))
}

/// A fitted polynomial time trend that can be removed and put back.
///
/// Time is the index into the fitted series: `0` for its first value,
/// `n` for the first step after its end.
///
/// ```ignore
/// let dt = Detrender::fit(&y_train, 1)?;
/// let r_train = dt.transform(&y_train);
/// // …model on r_train, forecast r_hat…
/// let y_hat = dt.inverse_forecast(&r_hat);
/// ```
#[derive(Debug, Clone)]
pub struct Detrender {
    /// Coefficients in the scaled time `x = (t − centre) / scale`,
    /// constant term first.
    coeffs: Vec<f64>,
    centre: f64,
    scale: f64,
    n: usize,
}

impl Detrender {
    /// Fit a polynomial of the given `degree` to `y` against its index.
    /// Non-finite entries are skipped.
    ///
    /// Returns [`DetrendError::TooFewObservations`] when `y` has
    /// `degree` or fewer finite values, and
    /// [`DetrendError::IllConditioned`] when the degree is too high for
    /// the fit to be solved in double precision.
    pub fn fit(y: &[f64], degree: usize) -> Result<Self, DetrendError> {
        let n = y.len();
        let p = degree + 1;
        let n_finite = y.iter().filter(|v| v.is_finite()).count();
        if n_finite < p {
            return Err(DetrendError::TooFewObservations {
                n: n_finite,
                min: p,
            });
        }
        // Map the index onto [−1, 1] so high powers stay well scaled.
        let centre = (n as f64 - 1.0) / 2.0;
        let scale = centre.max(1.0);

        // Normal equations: Σ x^(i+j) · c_j = Σ x^i · y.
        let mut power_sums = vec![0.0f64; 2 * degree + 1];
        let mut rhs = vec![0.0f64; p];
        for (t, &v) in y.iter().enumerate() {
            if !v.is_finite() {
                continue;
            }
            let x = (t as f64 - centre) / scale;
            let mut xp = 1.0;
            for (i, s) in power_sums.iter_mut().enumerate() {
                *s += xp;
                if i < p {
                    rhs[i] += xp * v;
                }
                xp *= x;
            }
        }
        let mut mat = vec![0.0f64; p * p];
        for i in 0..p {
            for j in 0..p {
                mat[i * p + j] = power_sums[i + j];
            }
        }
        let coeffs = gauss_solve_n(p, mat, rhs)
            .filter(|c| c.iter().all(|v| v.is_finite()))
            .ok_or(DetrendError::IllConditioned { degree })?;
        Ok(Self {
            coeffs,
            centre,
            scale,
            n,
        })
    }

    /// The polynomial degree.
    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len() - 1
    }

    /// The fitted trend at time indices `start..start + len`. Indices
    /// at or past the fitted length extrapolate the polynomial.
    pub fn trend(&self, start: usize, len: usize) -> Vec<f64> {
        (start..start + len).map(|t| self.trend_at(t)).collect()
    }

    fn trend_at(&self, t: usize) -> f64 {
        let x = (t as f64 - self.centre) / self.scale;
        self.coeffs.iter().rev().fold(0.0, |acc, &c| acc * x + c)
    }

    /// Subtract the trend from `y`, taking `y[0]` as time 0.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .enumerate()
            .map(|(t, &v)| v - self.trend_at(t))
            .collect()
    }

    /// Add the trend back, taking `z[0]` as time 0.
    /// `inverse_transform(&transform(&y))` returns `y`.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        z.iter()
            .enumerate()
            .map(|(t, &v)| v + self.trend_at(t))
            .collect()
    }

    /// Add the extrapolated trend to forecasts made on the detrended
    /// scale. `z[0]` is taken as the first step after the end of the
    /// fitted series.
    pub fn inverse_forecast(&self, z: &[f64]) -> Vec<f64> {
        z.iter()
            .enumerate()
            .map(|(h, &v)| v + self.trend_at(self.n + h))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn wiggle(i: usize) -> f64 {
        (i as f64 * 0.9).sin() + 0.5 * (i as f64 * 0.37).cos()
    }

    #[test]
    fn linear_detrend_matches_scipy() {
        // scipy 1.17.1: signal.detrend([1, 3, 2, 6, 5, 9, 8], type="linear")
        let y = [1.0, 3.0, 2.0, 6.0, 5.0, 9.0, 8.0];
        let want = [
            0.0,
            0.7142857142857157,
            -1.5714285714285698,
            1.1428571428571441,
            -1.1428571428571423,
            1.571428571428573,
            -0.7142857142857135,
        ];
        let got = detrend(&y, 1).unwrap();
        for (g, w) in got.iter().zip(want.iter()) {
            assert_relative_eq!(g, w, max_relative = 1e-10, epsilon = 1e-12);
        }
    }

    #[test]
    fn degree_zero_subtracts_the_mean() {
        let got = detrend(&[1.0, 2.0, 6.0], 0).unwrap();
        for (g, w) in got.iter().zip([-2.0, -1.0, 3.0]) {
            assert_relative_eq!(*g, w, max_relative = 1e-12);
        }
    }

    #[test]
    fn exact_polynomial_detrends_to_zero() {
        for degree in 0..=4usize {
            let y: Vec<f64> = (0..50)
                .map(|i| {
                    let t = i as f64;
                    (0..=degree)
                        .map(|k| (k as f64 + 1.0) * 0.1 * t.powi(k as i32))
                        .sum()
                })
                .collect();
            let scale = y.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            for r in detrend(&y, degree).unwrap() {
                assert!(r.abs() < 1e-9 * scale, "degree {degree}: residual {r}");
            }
        }
    }

    #[test]
    fn residuals_are_orthogonal_to_the_trend_terms() {
        let y: Vec<f64> = (0..80).map(|i| 4.0 + 0.3 * i as f64 + wiggle(i)).collect();
        let r = detrend(&y, 1).unwrap();
        let sum: f64 = r.iter().sum();
        let sum_t: f64 = r.iter().enumerate().map(|(t, v)| t as f64 * v).sum();
        assert!(sum.abs() < 1e-9 && sum_t.abs() < 1e-7, "{sum}, {sum_t}");
    }

    #[test]
    fn transform_then_inverse_roundtrips() {
        let y: Vec<f64> = (0..60).map(|i| 2.0 - 0.1 * i as f64 + wiggle(i)).collect();
        let dt = Detrender::fit(&y, 2).unwrap();
        assert_eq!(dt.degree(), 2);
        let back = dt.inverse_transform(&dt.transform(&y));
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12, epsilon = 1e-12);
        }
    }

    #[test]
    fn inverse_forecast_extrapolates_the_trend() {
        // A pure line: detrended forecasts of zero must land on the line.
        let line = |t: usize| 5.0 + 0.25 * t as f64;
        let y: Vec<f64> = (0..40).map(line).collect();
        let dt = Detrender::fit(&y, 1).unwrap();
        let y_hat = dt.inverse_forecast(&[0.0; 5]);
        for (h, v) in y_hat.iter().enumerate() {
            assert_relative_eq!(*v, line(40 + h), max_relative = 1e-10);
        }
        assert_eq!(dt.trend(40, 5), y_hat);
        assert!(dt.inverse_forecast(&[]).is_empty());
    }

    #[test]
    fn nan_is_skipped_in_the_fit_and_propagates() {
        let line = |t: usize| 1.0 + 2.0 * t as f64;
        let mut y: Vec<f64> = (0..20).map(line).collect();
        y[7] = f64::NAN;
        let r = detrend(&y, 1).unwrap();
        assert!(r[7].is_nan());
        for (t, v) in r.iter().enumerate() {
            if t != 7 {
                assert!(v.abs() < 1e-9, "t={t}: {v}");
            }
        }
    }

    #[test]
    fn rejects_too_few_observations() {
        assert_eq!(
            detrend(&[1.0, f64::NAN], 1).unwrap_err(),
            DetrendError::TooFewObservations { n: 1, min: 2 }
        );
        assert_eq!(
            detrend(&[], 0).unwrap_err(),
            DetrendError::TooFewObservations { n: 0, min: 1 }
        );
    }
}
