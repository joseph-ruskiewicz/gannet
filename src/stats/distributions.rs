//! Distribution functions shared across the crate.

/// Inverse standard-normal CDF (the normal quantile function) via
/// Acklam's rational approximation, accurate to about `1.15e-9`.
///
/// Used for prediction intervals in the models, the ACF confidence
/// band, the Q-Q λ estimators in the power transforms, and the
/// normality tests.
pub(crate) fn inv_phi(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Upper tail of the standard normal, `P[Z > z]`, to full precision.
pub(crate) fn norm_sf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    let tail = 0.5 * crate::diagnostics::dist::chi2_sf(z * z, 1.0);
    if z >= 0.0 {
        tail
    } else {
        1.0 - tail
    }
}

/// Standard normal CDF, to full precision.
pub(crate) fn norm_cdf(z: f64) -> f64 {
    norm_sf(-z)
}

/// Standard normal quantile. Acklam's approximation, polished with one
/// Halley step against [`norm_cdf`].
pub(crate) fn norm_ppf(p: f64) -> f64 {
    let x = inv_phi(p);
    if !x.is_finite() {
        return x;
    }
    let err = norm_cdf(x) - p;
    let u = err * std::f64::consts::TAU.sqrt() * (x * x / 2.0).exp();
    x - u / (1.0 + x * u / 2.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_quantiles() {
        assert!((inv_phi(0.975) - 1.959963984540054).abs() < 1e-7);
        assert!((inv_phi(0.95) - 1.6448536269514722).abs() < 1e-7);
        assert!(inv_phi(0.5).abs() < 1e-9);
        assert!((inv_phi(0.025) + 1.959963984540054).abs() < 1e-7);
        // Both tails use the same branch, mirrored.
        assert!((inv_phi(0.001) + inv_phi(0.999)).abs() < 1e-9);
    }

    #[test]
    fn cdf_and_polished_quantile_round_trip() {
        assert!((norm_cdf(1.959963984540054) - 0.975).abs() < 1e-13);
        assert!((norm_sf(-1.0) - 0.8413447460685429).abs() < 1e-14);
        for p in [1e-7, 0.01, 0.3, 0.5, 0.8, 0.999] {
            assert!(
                (norm_cdf(norm_ppf(p)) - p).abs() < 1e-13 * p.max(1e-3),
                "p={p}"
            );
        }
    }
}
