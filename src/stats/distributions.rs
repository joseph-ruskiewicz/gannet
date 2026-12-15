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
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        lower_tail_from_log(p.ln())
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        -lower_tail_from_log((1.0 - p).ln())
    }
}

fn lower_tail_from_log(log_p: f64) -> f64 {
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
    let q = (-2.0 * log_p).sqrt();
    (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
        / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
}

pub(crate) fn valid_alpha(alpha: f64) -> bool {
    alpha > 0.0 && alpha < 1.0
}

/// Two-sided normal critical value. The lower tail avoids rounding
/// 1 - alpha/2 to one. Halving a subnormal can also lose precision.
pub(crate) fn interval_z(alpha: f64) -> f64 {
    if !valid_alpha(alpha) {
        f64::NAN
    } else if alpha < 2.0 * f64::MIN_POSITIVE {
        -lower_tail_from_log(alpha.ln() - std::f64::consts::LN_2)
    } else {
        -inv_phi(alpha / 2.0)
    }
}

/// Complementary error function, `1 − erf(x)`, by W. J. Cody's
/// rational approximations (*Math. Comp.* 23, 1969). Relative error is
/// near machine precision over the whole range, including the far tail
/// where `1 − erf(x)` computed directly would lose every digit.
// The constants are Cody's, kept to the digits he published.
#[allow(clippy::excessive_precision)]
pub(crate) fn erfc(x: f64) -> f64 {
    #[rustfmt::skip]
    const A: [f64; 5] = [
        3.161_123_743_870_565_6e0, 1.138_641_541_510_501_56e2, 3.774_852_376_853_020_21e2,
        3.209_377_589_138_469_47e3, 1.857_777_061_846_031_53e-1,
    ];
    #[rustfmt::skip]
    const B: [f64; 4] = [
        2.360_129_095_234_412_09e1, 2.440_246_379_344_441_73e2, 1.282_616_526_077_372_28e3,
        2.844_236_833_439_170_62e3,
    ];
    #[rustfmt::skip]
    const C: [f64; 9] = [
        5.641_884_969_886_700_89e-1, 8.883_149_794_388_375_94e0, 6.611_919_063_714_162_95e1,
        2.986_351_381_974_001_31e2, 8.819_522_212_417_690_9e2, 1.712_047_612_634_070_58e3,
        2.051_078_377_826_071_47e3, 1.230_339_354_797_997_25e3, 2.153_115_354_744_038_46e-8,
    ];
    #[rustfmt::skip]
    const D: [f64; 8] = [
        1.574_492_611_070_983_47e1, 1.176_939_508_913_124_99e2, 5.371_811_018_620_098_58e2,
        1.621_389_574_566_690_19e3, 3.290_799_235_733_459_63e3, 4.362_619_090_143_247_16e3,
        3.439_367_674_143_721_64e3, 1.230_339_354_803_749_42e3,
    ];
    #[rustfmt::skip]
    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1, 3.603_448_999_498_044_39e-1, 1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2, 6.587_491_615_298_378_03e-4, 1.631_538_713_730_209_78e-2,
    ];
    #[rustfmt::skip]
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e0, 1.872_952_849_923_460_47e0, 5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2, 2.335_204_976_268_691_85e-3,
    ];
    const INV_SQRT_PI: f64 = 5.641_895_835_477_562_87e-1;

    if x.is_nan() {
        return f64::NAN;
    }
    let y = x.abs();
    if y <= 0.46875 {
        // erf directly; no cancellation this close to zero.
        let ysq = y * y;
        let mut num = A[4] * ysq;
        let mut den = ysq;
        for i in 0..3 {
            num = (num + A[i]) * ysq;
            den = (den + B[i]) * ysq;
        }
        return 1.0 - x * (num + A[3]) / (den + B[3]);
    }
    let tail = if y <= 4.0 {
        let mut num = C[8] * y;
        let mut den = y;
        for i in 0..7 {
            num = (num + C[i]) * y;
            den = (den + D[i]) * y;
        }
        (num + C[7]) / (den + D[7])
    } else if y < 27.3 {
        let ysq = 1.0 / (y * y);
        let mut num = P[5] * ysq;
        let mut den = ysq;
        for i in 0..4 {
            num = (num + P[i]) * ysq;
            den = (den + Q[i]) * ysq;
        }
        (INV_SQRT_PI - ysq * (num + P[4]) / (den + Q[4])) / y
    } else {
        return if x > 0.0 { 0.0 } else { 2.0 };
    };
    // exp(−y²) in two factors, so the rounding of y² doesn't reach the
    // result.
    let cut = (y * 16.0).trunc() / 16.0;
    let scaled = (-cut * cut).exp() * (-(y - cut) * (y + cut)).exp() * tail;
    if x > 0.0 {
        scaled
    } else {
        2.0 - scaled
    }
}

/// Upper tail of the standard normal, `P[Z > z]`, to full precision.
pub(crate) fn norm_sf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    0.5 * erfc(z * std::f64::consts::FRAC_1_SQRT_2)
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
    fn erfc_matches_scipy() {
        // scipy.special.erfc, SciPy 1.17.1
        let reference = [
            (-6.0, 2.0),
            (-3.3, 1.9999969422902035),
            (-1.0, 1.8427007929497148),
            (-0.46875, 1.4926134732179381),
            (-0.2, 1.2227025892104784),
            (0.0, 1.0),
            (1e-10, 0.999999999887162),
            (0.1, 0.8875370839817152),
            (0.3, 0.6713732405408726),
            (0.46875, 0.507386526782062),
            (0.5, 0.4795001221869535),
            (1.0, 0.15729920705028516),
            (1.7, 0.016209541409225436),
            (2.5, 0.0004069520174449589),
            (3.999, 1.5544749490995e-08),
            (4.0, 1.541725790028002e-08),
            (4.5, 1.9661604415428876e-10),
            (6.0, 2.151973671249891e-17),
            (9.0, 4.137031746513812e-37),
            (15.0, 7.212994172451209e-100),
            (26.0, 5.663192408856145e-296),
            (27.5, 0.0),
        ];
        for (x, want) in reference {
            let got = erfc(x);
            assert!(
                (got - want).abs() <= 4e-15 * want.abs(),
                "erfc({x}) = {got}, want {want}"
            );
        }
        assert!(erfc(f64::NAN).is_nan());
        assert_eq!(erfc(f64::INFINITY), 0.0);
        assert_eq!(erfc(f64::NEG_INFINITY), 2.0);
    }

    #[test]
    fn normal_tail_agrees_with_the_chi_squared_tail() {
        // P[Z > z] = ½·P[χ²₁ > z²], an independent route to the same value.
        for i in 1..=120 {
            let z = i as f64 * 0.07;
            let want = 0.5 * crate::diagnostics::dist::chi2_sf(z * z, 1.0);
            assert!(
                (norm_sf(z) - want).abs() <= 1e-12 * want,
                "z={z}: {} vs {want}",
                norm_sf(z)
            );
        }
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
