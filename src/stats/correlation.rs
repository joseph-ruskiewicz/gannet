//! Sample correlation functions: autocovariance, autocorrelation,
//! partial autocorrelation, and cross-correlation.
//!
//! [`acovf`], [`acf`], and [`pacf`] describe how a series relates to its
//! own past, and [`acf_confint`] puts confidence intervals on the ACF.
//! [`ccf`] relates two series. All of them take a lag cutoff `nlags` and
//! return `nlags + 1` values, lag 0 first.

/// Sample autocovariance function at lags `0..=nlags`.
///
/// Returns `nlags + 1` values. Entry `k` is
///
/// ```text
/// γ_k = (1/n) · Σ_{t=k..n-1} (y_t − ȳ)(y_{t−k} − ȳ)
/// ```
///
/// so `γ_0` is the population variance of the series. Every lag divides
/// by `n`, not `n − k`. That is the biased estimator, the default in
/// statsmodels' `acovf` and in R's `acf(type = "covariance")`, and it
/// keeps the sequence positive semi-definite. Lags at or past the series
/// length come back as `0`.
///
/// A constant series gives all zeros. An empty one gives `NaN`.
///
/// [`acf`] is this divided by `γ_0`, and [`pacf`] is built on [`acf`].
///
/// ```
/// use gannet::stats::acovf;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let g = acovf(&y, 1);
/// assert!((g[0] - 2.0).abs() < 1e-12);
/// assert!((g[1] - 0.8).abs() < 1e-12);
/// ```
pub fn acovf(y: &[f64], nlags: usize) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return vec![f64::NAN; nlags + 1];
    }
    let nf = n as f64;
    let mean = y.iter().sum::<f64>() / nf;
    let centered: Vec<f64> = y.iter().map(|v| v - mean).collect();

    let mut out = Vec::with_capacity(nlags + 1);
    for k in 0..=nlags {
        if k >= n {
            out.push(0.0);
            continue;
        }
        let sum = crate::linalg::dot(&centered[k..], &centered[..n - k]);
        out.push(sum / nf);
    }
    out
}

/// Sample autocorrelation function at lags `0..=nlags`.
///
/// Returns `nlags + 1` values. Entry `k` is
///
/// ```text
/// r_k = γ_k / γ_0
/// ```
///
/// with `γ` from [`acovf`], so `r_0 = 1`. This is the usual biased
/// estimator, the one R's `acf` and statsmodels' `acf` return by default. Lags at or past the series length come back as `0`.
///
/// A series with no variance (constant, or shorter than two points) has
/// no defined autocorrelation, and every entry is `NaN`.
///
/// Under the white-noise null each `r_k` for `k ≥ 1` is roughly
/// `N(0, 1/n)`, so `±1.96 / √n` is the usual 95% band.
///
/// ```
/// use gannet::stats::acf;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let r = acf(&y, 2);
/// assert_eq!(r.len(), 3);
/// assert_eq!(r[0], 1.0);
/// assert!((r[1] - 0.4).abs() < 1e-12);
/// ```
pub fn acf(y: &[f64], nlags: usize) -> Vec<f64> {
    let mut out = acovf(y, nlags);
    let gamma0 = out[0];
    if gamma0 <= 0.0 || gamma0.is_nan() {
        out.fill(f64::NAN);
        return out;
    }
    out[0] = 1.0;
    for v in &mut out[1..] {
        *v /= gamma0;
    }
    out
}

/// Confidence intervals for the sample [`acf`] at lags `0..=nlags`.
///
/// Returns `nlags + 1` pairs `(lower, upper)`, each centred on the
/// matching `acf` value, at confidence level `1 − alpha` (pass `0.05`
/// for 95%). The half-width at lag `k` is `z · se_k`, with `z` the
/// normal quantile at `1 − alpha / 2` and Bartlett's standard error
///
/// ```text
/// se_k² = (1 + 2 · Σ_{j=1..k-1} r_j²) / n
/// ```
///
/// That is the variance of `r_k` if the series were an MA(`k − 1`), so
/// the band widens with the lag. Lag 0 is `(1, 1)`, and lag 1 uses
/// `1 / n`. These are the intervals statsmodels' `acf(alpha=...)`
/// returns.
///
/// To test a lag against zero, check whether its interval covers zero.
/// For the flat white-noise band most ACF plots draw, use `±z / √n`
/// around zero at every lag.
///
/// The bounds are `NaN` when `alpha` is outside `(0, 1)` or the series
/// has no variance.
///
/// ```
/// use gannet::stats::{acf, acf_confint};
///
/// let y = [2.0, 4.0, 3.0, 7.0, 5.0, 8.0, 6.0, 9.0];
/// let r = acf(&y, 3);
/// let ci = acf_confint(&y, 3, 0.05);
/// assert_eq!(ci[0], (1.0, 1.0));
/// assert!(ci[1].0 < r[1] && r[1] < ci[1].1);
/// ```
pub fn acf_confint(y: &[f64], nlags: usize, alpha: f64) -> Vec<(f64, f64)> {
    let r = acf(y, nlags);
    let z = super::distributions::interval_z(alpha);
    if z.is_nan() || r[0].is_nan() {
        return vec![(f64::NAN, f64::NAN); nlags + 1];
    }
    let n = y.len() as f64;

    let mut out = Vec::with_capacity(nlags + 1);
    out.push((1.0, 1.0));
    // 1 + 2 · Σ r_j² over the lags below the current one.
    let mut bartlett = 1.0;
    for &rho in &r[1..] {
        let half = z * (bartlett / n).sqrt();
        out.push((rho - half, rho + half));
        bartlett += 2.0 * rho * rho;
    }
    out
}

/// Sample partial autocorrelation function at lags `0..=nlags`.
///
/// Returns `nlags + 1` values with entry `0` equal to `1`. Entry `k` is
/// the correlation between `y_t` and `y_{t−k}` once the lags in between
/// are accounted for: the last coefficient of the AR(`k`) model that the
/// Durbin-Levinson recursion fits to the sample [`acf`].
///
/// This matches R's `pacf` and statsmodels'
/// `pacf(method="ldbiased")`. statsmodels' default (`"ywadjusted"`) uses
/// a different autocovariance estimator and gives slightly different
/// numbers.
///
/// Keep `nlags` well under the series length; high lags rest on few
/// pairs and say little. A series with no variance gives all `NaN`, as
/// in [`acf`]. So does every lag from the point where the recursion
/// breaks down, which takes a series that a lower-order AR model
/// predicts exactly.
///
/// For an AR(`p`) process the PACF cuts off after lag `p`, which is how
/// you read `p` off the plot. The same `±1.96 / √n` band applies.
///
/// ```
/// use gannet::stats::pacf;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let p = pacf(&y, 2);
/// assert_eq!(p[0], 1.0);
/// assert!((p[1] - 0.4).abs() < 1e-12); // lag 1 equals the ACF
/// ```
pub fn pacf(y: &[f64], nlags: usize) -> Vec<f64> {
    let r = acf(y, nlags);
    let mut out = vec![f64::NAN; nlags + 1];
    if r[0].is_nan() {
        return out;
    }
    out[0] = 1.0;

    // phi[j - 1] holds the AR(k) coefficient on lag j.
    let mut phi: Vec<f64> = Vec::with_capacity(nlags);
    let mut prev: Vec<f64> = Vec::with_capacity(nlags);
    for k in 1..=nlags {
        let mut num = r[k];
        let mut den = 1.0;
        for j in 1..k {
            num -= phi[j - 1] * r[k - j];
            den -= phi[j - 1] * r[j];
        }
        if den <= 0.0 || den.is_nan() {
            break;
        }
        let phi_kk = num / den;
        prev.clear();
        prev.extend_from_slice(&phi);
        for j in 1..k {
            phi[j - 1] = prev[j - 1] - phi_kk * prev[k - j - 1];
        }
        phi.push(phi_kk);
        out[k] = phi_kk;
    }
    out
}

/// Sample cross-correlation function of `x` and `y` at lags `0..=nlags`.
///
/// Returns `nlags + 1` values. Entry `k` is the correlation between
/// `x_{t+k}` and `y_t`:
///
/// ```text
/// c_k = Σ_{t=0..n-k-1} (x_{t+k} − x̄)(y_t − ȳ) / (n · s_x · s_y)
/// ```
///
/// with `s_x`, `s_y` the population standard deviations, so entry `0` is
/// the ordinary Pearson correlation. A peak at lag `k` says `y` leads
/// `x` by `k` steps. For the other direction (`x` leading `y`, the
/// negative lags) call `ccf(y, x, nlags)`.
///
/// Like [`acf`], every lag divides by `n`. That matches R's `ccf(x, y)`
/// at non-negative lags and statsmodels' `ccf(x, y, adjusted=False)`.
/// statsmodels' default (`adjusted=True`) divides by `n − k` instead.
/// Lags at or past the series length come back as `0`. If either series
/// has no variance, every entry is `NaN`.
///
/// # Panics
///
/// Panics if `x` and `y` differ in length.
///
/// ```
/// use gannet::stats::ccf;
///
/// // x is y delayed by one step, so the peak sits at lag 1.
/// let y = [0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0];
/// let x = [-1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0];
/// let c = ccf(&x, &y, 2);
/// assert!(c[1] > c[0] && c[1] > c[2]);
/// ```
pub fn ccf(x: &[f64], y: &[f64], nlags: usize) -> Vec<f64> {
    assert_eq!(x.len(), y.len(), "ccf needs series of equal length");
    let n = x.len();
    let (xc, sxx) = centered(x);
    let (yc, syy) = centered(y);
    let denom = (sxx * syy).sqrt();
    if denom <= 0.0 || denom.is_nan() {
        return vec![f64::NAN; nlags + 1];
    }

    let mut out = Vec::with_capacity(nlags + 1);
    for k in 0..=nlags {
        if k >= n {
            out.push(0.0);
            continue;
        }
        let sum = crate::linalg::dot(&xc[k..], &yc[..n - k]);
        out.push(sum / denom);
    }
    out
}

/// The series minus its mean, and the sum of squares of the result.
fn centered(y: &[f64]) -> (Vec<f64>, f64) {
    let n = y.len();
    let mean = if n == 0 {
        0.0
    } else {
        y.iter().sum::<f64>() / n as f64
    };
    let c: Vec<f64> = y.iter().map(|v| v - mean).collect();
    let ss = crate::linalg::dot(&c, &c);
    (c, ss)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| ((t * t * 7 + 3 * t) % 23) as f64 + 0.1 * t as f64)
            .collect()
    }

    const ACF_REF: [f64; 9] = [
        1.0,
        0.16170061987002324,
        -0.05036787847712901,
        0.3458274451934019,
        -0.07486879348365284,
        -0.24871086210705784,
        -0.10474969673473984,
        -0.24143332958159813,
        -0.0074192647432771005,
    ];
    const PACF_REF: [f64; 9] = [
        1.0,
        0.1617006198700232,
        -0.07856932827783976,
        0.37952154584018233,
        -0.2585052358021592,
        -0.1287028745783432,
        -0.23537891037992517,
        -0.14192411942636862,
        0.24186318165480664,
    ];

    fn assert_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < tol, "lag {k}: got {g}, want {w}");
        }
    }

    // References: statsmodels 0.14.6, `acf(y, nlags=8)` and
    // `pacf(y, nlags=8, method="ldbiased")` on `series(60)`.
    #[test]
    fn acf_extreme_interval_is_finite() {
        let ci = acf_confint(&[1.0, 3.0, 2.0, 4.0], 1, 1e-18);
        assert!(ci[1].0.is_finite() && ci[1].1.is_finite());
    }

    #[test]
    fn acovf_matches_statsmodels() {
        // `acovf(series(60), nlag=4)`.
        let want = [
            44.4238888888889,
            7.183370370370373,
            -2.2375370370370375,
            15.363000000000001,
            -3.3259629629629632,
        ];
        assert_close(&acovf(&series(60), 4), &want, 1e-11);
    }

    #[test]
    fn acovf_edge_cases() {
        assert_eq!(acovf(&[2.0; 10], 2), vec![0.0; 3]);
        assert!(acovf(&[], 1).iter().all(|v| v.is_nan()));
        assert_eq!(&acovf(&[1.0, 2.0, 4.0], 4)[3..], &[0.0, 0.0]);
    }

    #[test]
    fn acf_matches_statsmodels() {
        assert_close(&acf(&series(60), 8), &ACF_REF, 1e-12);
    }

    #[test]
    fn pacf_matches_statsmodels() {
        assert_close(&pacf(&series(60), 8), &PACF_REF, 1e-10);
    }

    #[test]
    fn acf_edge_cases() {
        // Lags past the end are zero, not a panic.
        let r = acf(&[1.0, 2.0, 4.0], 5);
        assert_eq!(r.len(), 6);
        assert_eq!(&r[3..], &[0.0, 0.0, 0.0]);
        // No variance means no autocorrelation to report.
        assert!(acf(&[2.0; 10], 3).iter().all(|v| v.is_nan()));
        assert!(acf(&[], 2).iter().all(|v| v.is_nan()));
        assert!(pacf(&[2.0; 10], 3).iter().all(|v| v.is_nan()));
        assert_eq!(acf(&[1.0, 2.0], 0), vec![1.0]);
        assert_eq!(pacf(&[1.0, 2.0], 0), vec![1.0]);
    }

    #[test]
    fn pacf_of_ar2_solves_yule_walker() {
        // Lag 2 has a closed form in the first two autocorrelations.
        let y = series(200);
        let r = acf(&y, 2);
        let p = pacf(&y, 2);
        assert_eq!(p[1], r[1]);
        let want = (r[2] - r[1] * r[1]) / (1.0 - r[1] * r[1]);
        assert!((p[2] - want).abs() < 1e-14);
    }

    #[test]
    fn pacf_stays_in_unit_interval() {
        // The biased ACF is positive semi-definite, so every partial
        // autocorrelation is a valid correlation, even at silly lags.
        for y in [series(30), vec![1.0, -1.0, 1.0, -1.0, 1.0, -1.0]] {
            let p = pacf(&y, y.len() + 3);
            assert_eq!(p.len(), y.len() + 4);
            assert!(p.iter().all(|v| v.abs() <= 1.0 + 1e-12), "{p:?}");
        }
    }

    // References: statsmodels 0.14.6, `acf(series(60), nlags=5, alpha=a)`.
    #[test]
    fn acf_confint_matches_statsmodels() {
        let want95 = [
            (1.0, 1.0),
            (-0.09132964250630873, 0.41473088224635524),
            (-0.30992984164164383, 0.20919408468738585),
            (0.08564046962964006, 0.6060144207571638),
            (-0.3629858626018368, 0.21324827563453114),
            (-0.5380708474684777, 0.04064912325436193),
        ];
        let want80 = [
            (1.0, 1.0),
            (-0.0037469758186527424, 0.3271482155586992),
            (-0.22008632375120135, 0.11935056679694334),
            (0.17570032627784543, 0.5159545641089585),
            (-0.263258418956888, 0.11352083198958234),
            (-0.43791318682881186, -0.059508537385303845),
        ];
        for (alpha, want) in [(0.05, want95), (0.2, want80)] {
            let got = acf_confint(&series(60), 5, alpha);
            assert_eq!(got.len(), want.len());
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(
                    (g.0 - w.0).abs() < 1e-8,
                    "alpha {alpha} lag {k}: {g:?} vs {w:?}"
                );
                assert!(
                    (g.1 - w.1).abs() < 1e-8,
                    "alpha {alpha} lag {k}: {g:?} vs {w:?}"
                );
            }
        }
    }

    #[test]
    fn acf_confint_is_centred_and_widens() {
        let y = series(60);
        let r = acf(&y, 10);
        let ci = acf_confint(&y, 10, 0.05);
        let mut last = 0.0;
        for k in 1..=10 {
            let (lo, hi) = ci[k];
            assert!(((lo + hi) / 2.0 - r[k]).abs() < 1e-14);
            assert!(hi - lo >= last);
            last = hi - lo;
        }
        // Lag 1 is the plain white-noise band.
        let half = 1.959963984540054 / 60f64.sqrt();
        assert!((ci[1].1 - r[1] - half).abs() < 1e-8);
    }

    #[test]
    fn acf_confint_edge_cases() {
        let nan = |ci: Vec<(f64, f64)>| ci.iter().all(|c| c.0.is_nan() && c.1.is_nan());
        for alpha in [0.0, 1.0, -0.1, 1.5, f64::NAN] {
            assert!(nan(acf_confint(&series(20), 3, alpha)), "alpha {alpha}");
        }
        assert!(nan(acf_confint(&[4.0; 12], 3, 0.05)));
        assert_eq!(acf_confint(&series(20), 0, 0.05), vec![(1.0, 1.0)]);
        assert_eq!(acf_confint(&[1.0, 2.0, 4.0], 6, 0.05).len(), 7);
    }

    fn other(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| ((t * t * 5 + 11 * t) % 17) as f64 - 0.05 * t as f64)
            .collect()
    }

    // References: statsmodels 0.14.6, `ccf(a, b, adjusted=False)[:6]`.
    #[test]
    fn ccf_matches_statsmodels_in_both_directions() {
        let (x, y) = (series(60), other(60));
        let xy = [
            0.2040940124126212,
            -0.16472687249161652,
            -0.17941086414374574,
            0.18069053303597327,
            -0.0602345482203288,
            -0.00895511133872806,
        ];
        let yx = [
            0.20409401241262115,
            -0.1311591842774667,
            -0.042903422314292734,
            -0.02038587744344415,
            -0.13015421678380173,
            -0.09790398979280014,
        ];
        assert_close(&ccf(&x, &y, 5), &xy, 1e-12);
        assert_close(&ccf(&y, &x, 5), &yx, 1e-12);
    }

    #[test]
    fn ccf_of_a_series_with_itself_is_its_acf() {
        let y = series(40);
        assert_close(&ccf(&y, &y, 6), &acf(&y, 6), 1e-14);
    }

    #[test]
    fn ccf_finds_the_lead() {
        // x repeats y three steps later.
        let y = series(80);
        let mut x = vec![y[0]; 3];
        x.extend_from_slice(&y[..77]);
        let c = ccf(&x, &y, 6);
        let peak = (0..c.len()).max_by(|&a, &b| c[a].total_cmp(&c[b])).unwrap();
        assert_eq!(peak, 3);
    }

    #[test]
    fn ccf_edge_cases() {
        assert!(ccf(&[1.0; 5], &series(5), 2).iter().all(|v| v.is_nan()));
        assert!(ccf(&[], &[], 1).iter().all(|v| v.is_nan()));
        assert_eq!(
            &ccf(&[1.0, 2.0, 4.0], &[3.0, 1.0, 2.0], 4)[3..],
            &[0.0, 0.0]
        );
    }

    #[test]
    #[should_panic(expected = "equal length")]
    fn ccf_rejects_unequal_lengths() {
        ccf(&[1.0, 2.0], &[1.0, 2.0, 3.0], 1);
    }
}
