//! The Ljung-Box test for serial correlation, most often run on the
//! residuals of a fitted ARMA / ARIMA / SARIMA.
//!
//! It turns the first `h` autocorrelations (see
//! [`acf`](crate::stats::acf)) into one statistic. Under the null that
//! the residuals are uncorrelated white noise,
//!
//! ```text
//! Q = n · (n + 2) · Σ_{k=1..h} ρ̂_k² / (n − k)
//! ```
//!
//! is asymptotically χ²(h − m), where `n` is the residual count, `h` is
//! the lag cutoff, and `m` is the number of fitted ARMA parameters
//! (`p + q` for non-seasonal, `p + q + P + Q` for seasonal). Reject the
//! null (residuals show autocorrelation) when `Q` exceeds the χ² critical
//! value or, equivalently, when `p_value < α`.

use crate::stats::acf;

/// Result of a Ljung-Box test.
#[derive(Debug, Clone, Copy)]
pub struct LjungBox {
    /// Q statistic.
    pub q: f64,
    /// Degrees of freedom = `lags − fitted_params`. Always at least 1
    /// (we clamp internally to keep the χ² approximation usable).
    pub df: usize,
    /// Approximate two-sided p-value via the Wilson-Hilferty
    /// transformation of `Q ∼ χ²(df)`. Reject the null of white-noise
    /// residuals when `p_value < α` (typically `α = 0.05`).
    pub p_value: f64,
}

/// Ljung-Box test on a residual series.
///
/// - `lags` is the cutoff `h`. Box-Jenkins-style guidance: `min(10, n/5)`
///   for non-seasonal residuals, `2·m` for seasonal.
/// - `fitted_params` is the number of ARMA-side parameters consumed by
///   the original fit (`p + q + P + Q`) — these reduce the χ² degrees
///   of freedom. Pass `0` if you're testing a raw series rather than
///   model residuals.
pub fn ljung_box(residuals: &[f64], lags: usize, fitted_params: usize) -> LjungBox {
    let n = residuals.len();
    // Autocorrelations are undefined for a constant series; count them as
    // zero so the test reports "no evidence" instead of NaN.
    let rho = acf(residuals, lags.min(n.saturating_sub(1)));

    let mut q = 0.0;
    for (k, &rho_k) in rho.iter().enumerate().skip(1) {
        if rho_k.is_finite() {
            q += rho_k * rho_k / (n - k) as f64;
        }
    }
    q *= (n as f64) * (n as f64 + 2.0);

    let df = lags.saturating_sub(fitted_params).max(1);
    let p_value = chi2_survival(q, df as f64);
    LjungBox { q, df, p_value }
}

// Reference distributions
// ----------------------------------------------------------------------

/// `P[X > x]` where `X ∼ χ²(df)`. Returns 1 for `x ≤ 0`.
pub(crate) fn chi2_survival(x: f64, df: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 || df <= 0.0 {
        return 1.0;
    }
    super::dist::chi2_sf(x, df)
}

/// Standard-normal CDF `Φ(z)`.
pub(crate) fn phi_cdf(z: f64) -> f64 {
    crate::stats::distributions::norm_cdf(z)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chi2_survival_known_values() {
        // scipy.stats.chi2.sf
        assert!((chi2_survival(0.4549, 1.0) - 0.5000171607517765).abs() < 1e-12);
        assert!((chi2_survival(3.841, 1.0) - 0.05001368376395669).abs() < 1e-12);
        // The case the Python tests check against statsmodels and R.
        assert!((chi2_survival(9.42493833, 10.0) - 0.4923050736904453).abs() < 1e-9);
        assert_eq!(chi2_survival(0.0, 3.0), 1.0);
    }
    fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| ((t * t * 7 + 3 * t) % 23) as f64 + 0.1 * t as f64)
            .collect()
    }
    #[test]
    fn ljung_box_matches_statsmodels() {
        // `acorr_ljungbox(series(60), lags=[8])`: Q = 19.023829.
        let r = ljung_box(&series(60), 8, 0);
        assert!((r.q - 19.023829).abs() < 1e-6, "got {}", r.q);
        assert_eq!(r.df, 8);
    }

    #[test]
    fn ljung_box_constant_series_is_not_flagged() {
        let r = ljung_box(&[3.0; 50], 10, 0);
        assert_eq!(r.q, 0.0);
        assert_eq!(r.p_value, 1.0);
    }

    #[test]
    fn ljung_box_white_noise_not_rejected() {
        // A truly white-noise series should not be flagged.
        let mut s = 1u64;
        let n = 500usize;
        let mut e = vec![0.0f64; n];
        for v in e.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u1 = (s as f64 / u64::MAX as f64).max(1e-300);
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u2 = s as f64 / u64::MAX as f64;
            *v = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        }
        let r = ljung_box(&e, 10, 0);
        assert!(
            r.p_value > 0.01,
            "white-noise residuals flagged: Q={} p={}",
            r.q,
            r.p_value
        );
    }

    #[test]
    fn ljung_box_autocorrelated_rejected() {
        // AR(1) series should be flagged on its own — strong serial
        // correlation at lag 1.
        let mut s = 1u64;
        let n = 500usize;
        let mut y = vec![0.0f64; n];
        for t in 1..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u1 = (s as f64 / u64::MAX as f64).max(1e-300);
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u2 = s as f64 / u64::MAX as f64;
            let eps = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            y[t] = 0.7 * y[t - 1] + eps;
        }
        let r = ljung_box(&y, 10, 0);
        assert!(
            r.p_value < 0.01,
            "autocorrelated series not flagged: Q={} p={}",
            r.q,
            r.p_value
        );
    }
}
