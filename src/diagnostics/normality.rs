//! Normality tests, mainly for model residuals.
//!
//! Prediction intervals and many significance tests assume normal
//! errors. These tests check that assumption. The null hypothesis of all
//! four is that the data **are** normal, so a small p-value is evidence
//! against normality.
//!
//! - [`jarque_bera`] checks skewness and kurtosis. Cheap, and tells you
//!   what kind of departure it found, but only trustworthy on large
//!   samples.
//! - [`shapiro_wilk`] compares the ordered data with what a normal
//!   sample should look like. The strongest general-purpose choice for
//!   small and medium samples.
//! - [`lilliefors`] is the Kolmogorov-Smirnov test with the mean and
//!   standard deviation estimated from the data. This is the right form
//!   of KS for residuals.
//! - [`kolmogorov_smirnov`] compares the data with a normal
//!   distribution whose mean and standard deviation you supply. Use it
//!   only when those are known in advance, not estimated.
//!
//! With a large sample every test rejects for departures too small to
//! matter. Look at the statistic and a histogram as well as the p-value.

use super::dist::chi2_sf;
use crate::stats::distributions::{norm_cdf, norm_ppf, norm_sf};
use crate::validation::has_non_finite;

/// Result of a normality test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalityTest {
    /// The test statistic. Its scale depends on the test.
    pub statistic: f64,
    /// p-value under the null hypothesis that the data are normal.
    pub p_value: f64,
    /// True when normality is rejected at the 5% level
    /// (`p_value < 0.05`).
    pub reject_normality: bool,
}

impl NormalityTest {
    fn new(statistic: f64, p_value: f64) -> Self {
        NormalityTest {
            statistic,
            p_value,
            reject_normality: p_value < 0.05,
        }
    }

    fn undefined() -> Self {
        NormalityTest {
            statistic: f64::NAN,
            p_value: f64::NAN,
            reject_normality: false,
        }
    }
}

/// Jarque-Bera test of normality.
///
/// Combines the sample skewness `S` and excess kurtosis `K` (see
/// [`skewness`](crate::stats::skewness) and
/// [`kurtosis`](crate::stats::kurtosis)) into
///
/// ```text
/// JB = n / 6 · (S² + K² / 4)
/// ```
///
/// A normal distribution has `S = 0` and `K = 0`, so a large `JB` means
/// the data are lopsided, heavy-tailed, or both. The p-value comes from
/// a chi-squared distribution with 2 degrees of freedom.
///
/// That distribution is only reached for large samples. Below a few
/// hundred points the test rejects too rarely in the tails that matter,
/// so prefer [`shapiro_wilk`] there. Matches `scipy.stats.jarque_bera`.
///
/// The result is `NaN` for fewer than 2 points, a constant series, or a
/// `NaN` in the data.
///
/// ```
/// use gannet::diagnostics::jarque_bera;
///
/// // One huge outlier: heavy right tail.
/// let mut x: Vec<f64> = (0..200).map(|t| ((t * 37 % 101) as f64 - 50.0) / 30.0).collect();
/// x[10] = 40.0;
/// assert!(jarque_bera(&x).reject_normality);
/// ```
pub fn jarque_bera(x: &[f64]) -> NormalityTest {
    if x.len() < 2 {
        return NormalityTest::undefined();
    }
    let s = crate::stats::skewness(x);
    let k = crate::stats::kurtosis(x);
    let statistic = x.len() as f64 / 6.0 * (s * s + k * k / 4.0);
    if !statistic.is_finite() {
        return NormalityTest::undefined();
    }
    NormalityTest::new(statistic, chi2_sf(statistic, 2.0))
}

/// Shapiro-Wilk test of normality.
///
/// The statistic `W` is the squared correlation between the sorted data
/// and the values a normal sample of that size is expected to take. It
/// lies in `(0, 1]`, and values close to 1 are consistent with
/// normality. **Small** `W` rejects.
///
/// This is Royston's (1995) algorithm AS R94, the one behind R's
/// `shapiro.test` and `scipy.stats.shapiro`, and it gives the same
/// answers. It is calibrated for 3 to 5000 observations. Larger samples
/// still return a result, but the p-value is an extrapolation.
///
/// The mean and standard deviation are estimated as part of the test,
/// so it can be applied directly to residuals.
///
/// The result is `NaN` for fewer than 3 points, a constant series, or a
/// non-finite value in the data.
///
/// ```
/// use gannet::diagnostics::shapiro_wilk;
///
/// // A strongly skewed sample.
/// let x: Vec<f64> = (1..=40).map(|t| (t as f64 / 6.0).exp()).collect();
/// let r = shapiro_wilk(&x);
/// assert!(r.statistic < 0.8);
/// assert!(r.reject_normality);
/// ```
pub fn shapiro_wilk(x: &[f64]) -> NormalityTest {
    let n = x.len();
    if n < 3 || has_non_finite(x) {
        return NormalityTest::undefined();
    }
    let mut sorted = x.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let nf = n as f64;
    let mean = sorted.iter().sum::<f64>() / nf;
    let ss: f64 = sorted.iter().map(|v| (v - mean) * (v - mean)).sum();
    if ss <= 0.0 || ss.is_nan() {
        return NormalityTest::undefined();
    }

    // Weights for the upper half of the sample; the lower half mirrors
    // them with the sign flipped.
    let half = n / 2;
    let mut a = vec![0.0; half];
    if n == 3 {
        a[0] = std::f64::consts::FRAC_1_SQRT_2;
    } else {
        // m[i] is the expected normal score of the (i + 1)-th largest.
        let m: Vec<f64> = (0..half)
            .map(|i| -norm_ppf((i as f64 + 1.0 - 0.375) / (nf + 0.25)))
            .collect();
        let summ2 = 2.0 * m.iter().map(|v| v * v).sum::<f64>();
        let ssumm2 = summ2.sqrt();
        let u = 1.0 / nf.sqrt();
        let a1 = m[0] / ssumm2
            + poly(
                &[0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056],
                u,
            );
        let (start, phi) = if n > 5 {
            let a2 = m[1] / ssumm2
                + poly(
                    &[0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
                    u,
                );
            a[1] = a2;
            let phi = (summ2 - 2.0 * m[0] * m[0] - 2.0 * m[1] * m[1])
                / (1.0 - 2.0 * a1 * a1 - 2.0 * a2 * a2);
            (2, phi)
        } else {
            (1, (summ2 - 2.0 * m[0] * m[0]) / (1.0 - 2.0 * a1 * a1))
        };
        a[0] = a1;
        let root = phi.sqrt();
        for i in start..half {
            a[i] = m[i] / root;
        }
    }

    let b: f64 = (0..half)
        .map(|i| a[i] * (sorted[n - 1 - i] - sorted[i]))
        .sum();
    let w = (b * b / ss).min(1.0);

    let p_value = if n == 3 {
        // Exact for three points.
        let p = 6.0 / std::f64::consts::PI * (w.sqrt().asin() - 0.75f64.sqrt().asin());
        p.clamp(0.0, 1.0)
    } else {
        let y = (1.0 - w).ln();
        if n <= 11 {
            let gamma = -2.273 + 0.459 * nf;
            if y >= gamma {
                0.0
            } else {
                let z = -(gamma - y).ln();
                let mu = poly(&[0.5440, -0.39978, 0.025054, -6.714e-4], nf);
                let sigma = poly(&[1.3822, -0.77857, 0.062767, -0.0020322], nf).exp();
                norm_sf((z - mu) / sigma)
            }
        } else {
            let ln_n = nf.ln();
            let mu = poly(&[-1.5861, -0.31082, -0.083751, 0.0038915], ln_n);
            let sigma = poly(&[-0.4803, -0.082676, 0.0030302], ln_n).exp();
            norm_sf((y - mu) / sigma)
        }
    };
    NormalityTest::new(w, p_value)
}

/// One-sample Kolmogorov-Smirnov test against a normal distribution
/// with a **known** mean and standard deviation.
///
/// The statistic `D` is the largest vertical gap between the empirical
/// distribution of the data and the normal CDF. The p-value is
/// two-sided, from the exact distribution of `D` for up to 1000
/// observations and its large-sample limit beyond that. Matches
/// `scipy.stats.kstest(x, "norm", args=(mean, std_dev))`.
///
/// `mean` and `std_dev` must come from outside the data. If you compute
/// them from the same sample (as with raw residuals), the fit is
/// flattered and the p-value comes out far too large: use
/// [`lilliefors`]. A fair use is standardized residuals from a model
/// whose error variance is fixed in advance, tested against
/// `(0.0, 1.0)`.
///
/// The result is `NaN` for an empty series, a `NaN` in the data, or a
/// `std_dev` that isn't positive and finite.
///
/// ```
/// use gannet::diagnostics::kolmogorov_smirnov;
///
/// // Evenly spread over (-3, 3): much flatter than a standard normal.
/// let x: Vec<f64> = (0..300).map(|t| -3.0 + t as f64 / 50.0).collect();
/// assert!(kolmogorov_smirnov(&x, 0.0, 1.0).reject_normality);
/// ```
pub fn kolmogorov_smirnov(x: &[f64], mean: f64, std_dev: f64) -> NormalityTest {
    let n = x.len();
    if n == 0 || std_dev <= 0.0 || !std_dev.is_finite() || !mean.is_finite() {
        return NormalityTest::undefined();
    }
    let Some(d) = ks_distance(x, mean, std_dev) else {
        return NormalityTest::undefined();
    };
    NormalityTest::new(d, ks_sf(n, d))
}

/// Lilliefors test of normality: Kolmogorov-Smirnov with the mean and
/// standard deviation estimated from the data.
///
/// The statistic is the same `D` as in [`kolmogorov_smirnov`], measured
/// against a normal distribution with the sample mean and the sample
/// standard deviation (the `n − 1` form). Estimating the parameters
/// pulls the fitted curve toward the data, so `D` runs smaller than in
/// the plain KS test and needs its own distribution.
///
/// The p-value uses Dallal and Wilkinson's (1986) formula. It is
/// accurate below about 0.1, which covers any decision at the usual
/// levels. Above that it is only a rough guide, and is capped at 1.
/// The statistic matches statsmodels' `lilliefors`, and so does the
/// p-value up to 0.1 with `pvalmethod="approx"`. Past 0.1 statsmodels
/// switches to a simulated table, which this doesn't carry.
///
/// This is the form of the KS test to use on residuals.
/// [`shapiro_wilk`] is usually more powerful.
///
/// The result is `NaN` for fewer than 4 points, a constant series, or a
/// `NaN` in the data.
///
/// ```
/// use gannet::diagnostics::lilliefors;
///
/// let x: Vec<f64> = (1..=60).map(|t| (t as f64 / 9.0).exp()).collect();
/// assert!(lilliefors(&x).reject_normality);
/// ```
pub fn lilliefors(x: &[f64]) -> NormalityTest {
    let n = x.len();
    if n < 4 {
        return NormalityTest::undefined();
    }
    let mean = crate::stats::mean(x);
    let sd = crate::stats::std_dev(x, 1);
    if sd <= 0.0 || !sd.is_finite() {
        return NormalityTest::undefined();
    }
    let Some(d) = ks_distance(x, mean, sd) else {
        return NormalityTest::undefined();
    };

    // Dallal-Wilkinson. Samples above 100 are mapped onto n = 100.
    let (mut d_adj, mut nf) = (d, n as f64);
    if n > 100 {
        d_adj *= (nf / 100.0).powf(0.49);
        nf = 100.0;
    }
    let p = (-7.01256 * d_adj * d_adj * (nf + 2.78019) + 2.99587 * d_adj * (nf + 2.78019).sqrt()
        - 0.122119
        + 0.974598 / nf.sqrt()
        + 1.67997 / nf)
        .exp();
    NormalityTest::new(d, p.min(1.0))
}

/// The KS distance between the sample and `N(mean, sd²)`. `None` if the
/// sample holds a `NaN`.
fn ks_distance(x: &[f64], mean: f64, sd: f64) -> Option<f64> {
    if x.iter().any(|v| v.is_nan()) {
        return None;
    }
    let mut sorted = x.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let n = sorted.len() as f64;
    let mut d: f64 = 0.0;
    for (i, v) in sorted.iter().enumerate() {
        let cdf = norm_cdf((v - mean) / sd);
        d = d.max((i as f64 + 1.0) / n - cdf).max(cdf - i as f64 / n);
    }
    Some(d)
}

/// `P[D_n > d]` for the two-sided one-sample KS statistic.
fn ks_sf(n: usize, d: f64) -> f64 {
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let nf = n as f64;
    let s = d * d * nf;
    // Far right tail: the leading term is accurate to 7 digits here
    // (Marsaglia, Tsang & Wang 2003).
    if s > 7.24 || (s > 3.76 && n > 99) {
        return (2.0 * (-(2.000071 + 0.331 / nf.sqrt() + 1.409 / nf) * s).exp()).clamp(0.0, 1.0);
    }
    if n > 1000 {
        return kolmogorov_limit_sf((nf.sqrt() + 0.12 + 0.11 / nf.sqrt()) * d);
    }
    (1.0 - ks_cdf_exact(n, d)).clamp(0.0, 1.0)
}

/// Large-sample tail of the Kolmogorov distribution:
/// `2 · Σ_{j≥1} (−1)^{j−1} · exp(−2 j² λ²)`.
fn kolmogorov_limit_sf(lambda: f64) -> f64 {
    if lambda < 0.2 {
        return 1.0;
    }
    let mut sum = 0.0;
    let mut sign = 1.0;
    for j in 1..=100 {
        let term = (-2.0 * (j * j) as f64 * lambda * lambda).exp();
        sum += sign * term;
        if term < 1e-17 {
            break;
        }
        sign = -sign;
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// Exact `P[D_n < d]` from the matrix of Marsaglia, Tsang & Wang (2003),
/// "Evaluating Kolmogorov's Distribution".
///
/// The answer is `n! / nⁿ` times the centre entry of `Hⁿ`, where `H` is
/// their `m × m` matrix with `m = 2k − 1`. The paper raises `H` to the
/// power `n` by repeated squaring. This reads the one entry off two
/// vectors instead, which costs `n / 2` matrix-vector products:
///
/// - `H` is unchanged by a flip about its anti-diagonal, and the centre
///   unit vector `e` is unchanged by reversal. So the centre row of `Hᵃ`
///   is the centre column of `Hᵃ` reversed, and the centre entry of
///   `Hᵃ⁺ᵇ` is `reverse(Hᵃ e) · Hᵇ e`.
/// - `H` is zero above its first superdiagonal, so row `i` of a product
///   is a dot product of `i + 2` terms.
///
/// Every entry of `H` is non-negative, so nothing cancels.
fn ks_cdf_exact(n: usize, d: f64) -> f64 {
    let (hm, m) = ks_matrix(n, d);
    let centre = m / 2;

    // v = H^(n / 2) e and, for odd n, the next step too. Both carry a
    // power-of-ten exponent to avoid overflow.
    let half = n / 2;
    let mut v = vec![0.0; m];
    v[centre] = 1.0;
    let mut next = vec![0.0; m];
    let mut exp10 = 0i32;
    for _ in 0..half {
        ks_step(&hm, m, &v, &mut next);
        std::mem::swap(&mut v, &mut next);
        if v[centre] > 1e140 {
            for x in &mut v {
                *x *= 1e-140;
            }
            exp10 += 140;
        }
    }
    exp10 *= 2;
    let mut s = if n.is_multiple_of(2) {
        v.iter().rev().zip(&v).map(|(a, b)| a * b).sum::<f64>()
    } else {
        ks_step(&hm, m, &v, &mut next);
        v.iter().rev().zip(&next).map(|(a, b)| a * b).sum::<f64>()
    };
    if s > 1e140 {
        s *= 1e-140;
        exp10 += 140;
    }

    for i in 1..=n {
        s = s * i as f64 / n as f64;
        if s < 1e-140 {
            s *= 1e140;
            exp10 -= 140;
        }
    }
    s * 10f64.powi(exp10)
}

/// The Marsaglia-Tsang-Wang matrix for `P[D_n < d]`, row-major, and its
/// side `m`.
fn ks_matrix(n: usize, d: f64) -> (Vec<f64>, usize) {
    let nd = n as f64 * d;
    let k = nd as usize + 1;
    let m = 2 * k - 1;
    let h = k as f64 - nd;

    let mut hm = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            if i + 1 >= j {
                hm[i * m + j] = 1.0;
            }
        }
    }
    for i in 0..m {
        hm[i * m] -= h.powi(i as i32 + 1);
        hm[(m - 1) * m + i] -= h.powi((m - i) as i32);
    }
    if 2.0 * h - 1.0 > 0.0 {
        hm[(m - 1) * m] += (2.0 * h - 1.0).powi(m as i32);
    }
    for i in 0..m {
        for j in 0..m {
            if i + 1 > j {
                for g in 1..=(i + 1 - j) {
                    hm[i * m + j] /= g as f64;
                }
            }
        }
    }
    (hm, m)
}

/// `out = H · v`, skipping the zeros above the first superdiagonal.
fn ks_step(hm: &[f64], m: usize, v: &[f64], out: &mut [f64]) {
    for (i, o) in out.iter_mut().enumerate() {
        let len = (i + 2).min(m);
        *o = crate::linalg::dot(&hm[i * m..i * m + len], &v[..len]);
    }
}

/// `c[0] + c[1]·x + c[2]·x² + …`
fn poly(c: &[f64], x: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &b| acc * x + b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform noise in [-0.5, 0.5) from a linear congruential generator
    /// that integer arithmetic reproduces exactly in Python.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    /// Roughly normal: the sum of six uniforms.
    fn bell(n: usize, seed: u64) -> Vec<f64> {
        let u = noise(6 * n, seed);
        u.as_chunks::<6>()
            .0
            .iter()
            .map(|c| c.iter().sum())
            .collect()
    }

    /// Right-skewed: the square of a uniform on [0, 1).
    fn skewed(n: usize, seed: u64) -> Vec<f64> {
        noise(n, seed)
            .iter()
            .map(|v| (v + 0.5) * (v + 0.5))
            .collect()
    }

    fn close(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "got {got}, want {want}"
        );
    }

    fn samples() -> Vec<Vec<f64>> {
        vec![
            bell(50, 3),
            bell(400, 17),
            skewed(60, 5),
            noise(200, 9),
            bell(8, 2),
            skewed(11, 4),
            bell(12, 6),
            vec![1.0, 2.5, 2.0],
            bell(4, 8),
            bell(5, 1),
            bell(6, 1),
            bell(1500, 23),
        ]
    }

    #[test]
    fn normal_helpers_are_accurate() {
        // `scipy.stats.norm.sf` and `norm.ppf`.
        close(norm_sf(0.0), 0.5, 1e-15);
        close(norm_sf(1.959963984540054), 0.025, 1e-13);
        close(norm_sf(-1.0), 0.8413447460685429, 1e-14);
        close(norm_sf(6.0), 9.865876450376946e-10, 1e-12);
        close(norm_ppf(0.975), 1.959963984540054, 1e-13);
        close(norm_ppf(0.001), -3.090232306167813, 1e-13);
        close(norm_ppf(0.5), 0.0, 1e-15);
    }

    #[test]
    fn jarque_bera_matches_scipy() {
        for (x, (stat, p)) in samples().iter().zip(JB_REF) {
            let r = jarque_bera(x);
            close(r.statistic, stat, 1e-10);
            close(r.p_value, p, 1e-10);
            assert_eq!(r.reject_normality, p < 0.05);
        }
    }

    #[test]
    fn shapiro_wilk_matches_scipy() {
        for (i, (x, (w, p))) in samples().iter().zip(SW_REF).enumerate() {
            let r = shapiro_wilk(x);
            assert!(
                (r.statistic - w).abs() < 1e-9,
                "sample {i}: W {} vs {w}",
                r.statistic
            );
            assert!(
                (r.p_value - p).abs() < 1e-6,
                "sample {i}: p {} vs {p}",
                r.p_value
            );
        }
    }

    #[test]
    fn kolmogorov_smirnov_matches_scipy() {
        // `kstest(x, "norm", args=(mean, sd))`, with the parameters
        // listed in KS_REF.
        for (i, (x, (mean, sd, d, p))) in samples().iter().zip(KS_REF).enumerate() {
            let r = kolmogorov_smirnov(x, mean, sd);
            assert!(
                (r.statistic - d).abs() < 1e-13,
                "sample {i}: D {} vs {d}",
                r.statistic
            );
            let tol = if x.len() > 1000 { 2e-3 } else { 1e-7 };
            assert!(
                (r.p_value - p).abs() < tol,
                "sample {i}: p {} vs {p}",
                r.p_value
            );
        }
    }

    /// The matrix-power form of the paper: `Hⁿ` by repeated squaring.
    /// Slow, kept to check `ks_cdf_exact` against.
    fn ks_cdf_by_squaring(n: usize, d: f64) -> f64 {
        fn mat_mul(a: &[f64], b: &[f64], m: usize) -> Vec<f64> {
            let mut c = vec![0.0; m * m];
            for i in 0..m {
                for k in 0..m {
                    let aik = a[i * m + k];
                    for j in 0..m {
                        c[i * m + j] += aik * b[k * m + j];
                    }
                }
            }
            c
        }
        fn mat_power(a: &[f64], m: usize, n: usize) -> (Vec<f64>, i32) {
            if n == 1 {
                return (a.to_vec(), 0);
            }
            let (half, e_half) = mat_power(a, m, n / 2);
            let squared = mat_mul(&half, &half, m);
            let (mut v, mut e) = if n.is_multiple_of(2) {
                (squared, 2 * e_half)
            } else {
                (mat_mul(a, &squared, m), 2 * e_half)
            };
            if v[(m / 2) * m + m / 2] > 1e140 {
                for x in &mut v {
                    *x *= 1e-140;
                }
                e += 140;
            }
            (v, e)
        }
        let (hm, m) = ks_matrix(n, d);
        let (q, mut exp10) = mat_power(&hm, m, n);
        let mut s = q[(m / 2) * m + m / 2];
        for i in 1..=n {
            s = s * i as f64 / n as f64;
            if s < 1e-140 {
                s *= 1e140;
                exp10 -= 140;
            }
        }
        s * 10f64.powi(exp10)
    }

    #[test]
    fn ks_cdf_exact_matches_matrix_power() {
        // Every n the exact path serves, small to its upper limit, odd
        // and even, across the range of d that reaches it.
        for n in [1, 2, 3, 4, 5, 7, 10, 31, 100, 101, 257, 999, 1000] {
            let nf = n as f64;
            for s in [0.001, 0.05, 0.5, 1.0, 2.5, 3.76, 7.24] {
                let d = (s / nf).sqrt();
                if d >= 1.0 {
                    continue;
                }
                let got = ks_cdf_exact(n, d);
                let want = ks_cdf_by_squaring(n, d);
                assert!(
                    (got - want).abs() <= 1e-12 * want.max(1e-300) + 1e-300,
                    "n {n} d {d}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn ks_sf_matches_scipy_exact() {
        // `scipy.stats.kstwo.sf(d, n)`, SciPy 1.17.1, for n up to 140.
        // Above that SciPy uses the Pelz-Good approximation, which is
        // only good to about 6 digits.
        for (n, d, want) in KSTWO_REF {
            close(ks_sf(n, d), want, 1e-12);
        }
    }

    #[test]
    fn lilliefors_matches_statsmodels() {
        for (i, (x, (d, p))) in samples().iter().zip(LF_REF).enumerate() {
            if x.len() < 4 {
                continue;
            }
            let r = lilliefors(x);
            assert!(
                (r.statistic - d).abs() < 1e-13,
                "sample {i}: D {} vs {d}",
                r.statistic
            );
            if r.p_value <= 0.1 {
                assert!(
                    (r.p_value - p).abs() < 1e-10,
                    "sample {i}: p {} vs {p}",
                    r.p_value
                );
            } else {
                // When the formula gives more than 0.1, statsmodels swaps
                // it for a simulated table. Only the decision is
                // comparable there.
                assert!(
                    r.p_value <= 1.0 && p > 0.05,
                    "sample {i}: p {} vs {p}",
                    r.p_value
                );
            }
        }
    }

    #[test]
    fn tests_tell_normal_from_not() {
        let normal = bell(300, 17);
        let lopsided = skewed(300, 5);
        for test in [jarque_bera, shapiro_wilk, lilliefors] {
            assert!(!test(&normal).reject_normality);
            assert!(test(&lopsided).reject_normality);
        }
        // KS against the right and the wrong distribution.
        let sd = (6.0f64 / 12.0).sqrt();
        assert!(!kolmogorov_smirnov(&normal, 0.0, sd).reject_normality);
        assert!(kolmogorov_smirnov(&normal, 0.5, sd).reject_normality);
    }

    #[test]
    fn tests_ignore_level_and_scale() {
        let x = skewed(80, 5);
        let moved: Vec<f64> = x.iter().map(|v| 1000.0 + 37.0 * v).collect();
        for test in [jarque_bera, shapiro_wilk, lilliefors] {
            let (a, b) = (test(&x), test(&moved));
            close(a.statistic, b.statistic, 1e-9);
            close(a.p_value, b.p_value, 1e-8);
        }
    }

    #[test]
    fn undefined_cases_are_nan() {
        let nan =
            |r: NormalityTest| r.statistic.is_nan() && r.p_value.is_nan() && !r.reject_normality;
        let mut holed = bell(30, 3);
        holed[4] = f64::NAN;
        for test in [jarque_bera, shapiro_wilk, lilliefors] {
            assert!(nan(test(&[])));
            assert!(nan(test(&[1.0])));
            assert!(nan(test(&[2.0; 20])));
            assert!(nan(test(&holed)));
        }
        assert!(nan(shapiro_wilk(&[1.0, 2.0])));
        assert!(!nan(shapiro_wilk(&[1.0, 2.0, 4.0])));
        assert!(nan(lilliefors(&[1.0, 2.0, 4.0])));
        assert!(nan(kolmogorov_smirnov(&[], 0.0, 1.0)));
        assert!(nan(kolmogorov_smirnov(&holed, 0.0, 1.0)));
        for sd in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(nan(kolmogorov_smirnov(&[1.0, 2.0], 0.0, sd)));
        }
        assert!(!nan(kolmogorov_smirnov(&[0.3], 0.0, 1.0)));
    }

    const JB_REF: [(f64, f64); 12] = [
        (1.4134046978621024, 0.49326814460815305),
        (2.5721670628981768, 0.2763509863650414),
        (5.325034616880462, 0.06977236193523598),
        (13.121366814021613, 0.0014149184146918152),
        (0.8290826256830789, 0.6606432397883653),
        (1.9942683113121178, 0.3689352385400236),
        (2.238150586593057, 0.32658164727741207),
        (0.3541362973760932, 0.8377226928751892),
        (0.22125101050091162, 0.8952739615554351),
        (0.6992188864919465, 0.7049633641632829),
        (0.1318126418867506, 0.9362185642556238),
        (2.1581182011766638, 0.33991520124293073),
    ];
    const SW_REF: [(f64, f64); 12] = [
        (0.9706168532217488, 0.24516782779667667),
        (0.9927616071690454, 0.05043810756478817),
        (0.8923203466687356, 6.985664386957226e-05),
        (0.9445550066396557, 5.830748532722931e-07),
        (0.9190174193085695, 0.4219413641875641),
        (0.7823042877906593, 0.0055051275513365375),
        (0.8998750281292401, 0.15803136057914777),
        (0.9642857142857142, 0.636886845028969),
        (0.9714811066826865, 0.8506329405721604),
        (0.8141567800560465, 0.10516402082368921),
        (0.9475432069565127, 0.7203493961647407),
        (0.9989608155467639, 0.5530037694249386),
    ];
    // (mean, std_dev, D, p)
    const KS_REF: [(f64, f64, f64, f64); 12] = [
        (0.0, 0.7, 0.1320154096153907, 0.31957507635840643),
        (
            0.05,
            std::f64::consts::FRAC_1_SQRT_2,
            0.06959570909429458,
            0.0395501361807401,
        ),
        (0.3, 0.3, 0.1587343237380674, 0.08691961303443296),
        (0.0, 0.3, 0.13320999842523418, 0.001482006200335612),
        (0.1, 0.6, 0.3567603213978728, 0.20383407684018195),
        (0.2, 0.25, 0.2686075102856317, 0.34223883073238204),
        (0.0, 1.0, 0.26367801942900004, 0.3164659540707375),
        (2.0, 1.0, 0.3085375387259869, 0.8629367731074884),
        (0.0, 0.5, 0.4303955481364877, 0.3457063792934807),
        (0.3, 0.7, 0.3460629196875321, 0.48437529518206346),
        (-0.2, 0.9, 0.43580842260463765, 0.14901528788825047),
        (
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            0.02312848637933329,
            0.39267772847646254,
        ),
    ];
    const KSTWO_REF: [(usize, f64, f64); 15] = [
        (5, 0.1, 1.0),
        (5, 0.2449489742783178, 0.8598890846719871),
        (5, 0.4, 0.3087999999999995),
        (5, 0.5477225575051661, 0.061518030970205084),
        (5, 0.7745966692414834, 0.0011669006397307495),
        (37, 0.036760731104690386, 0.9999999897233176),
        (37, 0.09004503377814964, 0.8988382780856436),
        (37, 0.14704292441876154, 0.3646050550675858),
        (37, 0.2013468165642073, 0.08615276320706766),
        (37, 0.2847473987257497, 0.0037867075698878594),
        (100, 0.022360679774997897, 0.9999999966129525),
        (100, 0.05477225575051661, 0.9088773735543619),
        (100, 0.08944271909999159, 0.37811808320828466),
        (100, 0.1224744871391589, 0.09142504640844518),
        (100, 0.17320508075688773, 0.004294704725893217),
    ];
    const LF_REF: [(f64, f64); 12] = [
        (0.13188534888075604, 0.029657078396535638),
        (0.03926403262375355, 0.15642272377124675),
        (0.17614045504667686, 7.89949858084494e-05),
        (0.08504492485592297, 0.0012779343907640415),
        (0.19138664550872186, 0.5287990748835503),
        (0.2804074871400669, 0.015681287724547046),
        (0.19133872234139704, 0.25854731193714664),
        (f64::NAN, f64::NAN),
        (0.23576561891980263, 0.6518352738891607),
        (0.3192903611100728, 0.09931799048782691),
        (0.22576100104593078, 0.45555157835583576),
        (0.016554710172239084, 0.46287812193471795),
    ];
}
