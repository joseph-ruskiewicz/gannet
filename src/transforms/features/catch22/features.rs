//! The catch22 features one at a time, under the names the C library uses.
//!
//! Reference: <https://github.com/DynamicsAndNeuralSystems/catch22>
//!
//! Each function takes the series as given. catch22 computes its features on
//! a z-scored series, so z-score the input first if you want the canonical
//! values, or use [`Catch22`](super::Catch22), which does that and shares
//! work between features. These functions share nothing: each one builds
//! what it needs and drops it.
//!
//! A function here and the matching [`Feature`](super::Feature) return the
//! same value for the same z-scored series.

use super::autocorr::{self, EdgeSums};
use super::fluctuation::{self, Residual};
use super::order::{self, OutlierSweep};
use super::periodicity;
use super::scan;
use super::spectral::{self, Fft};
use super::PARALLEL_FROM;

fn has_nan(x: &[f64]) -> bool {
    x.iter().any(|v| v.is_nan())
}

fn is_flat(x: &[f64]) -> bool {
    x.iter().all(|&v| v == x[0])
}

/// `DN_Mean`: arithmetic mean of `x`. `NaN` for an empty slice.
pub fn dn_mean(x: &[f64]) -> f64 {
    scan::mean(x)
}

/// `DN_Spread_Std`: sample standard deviation of `x` (divisor `n − 1`).
/// `NaN` for fewer than two values.
pub fn dn_spread_std(x: &[f64]) -> f64 {
    scan::sample_std(x)
}

/// `DN_HistogramMode_5` and `_10`: centre of the fullest of `n_bins`
/// equal-width bins between the minimum and maximum, averaged over ties.
///
/// Returns 0 for a constant series, as the reference does, and `NaN` for an
/// empty one or for zero bins.
pub fn dn_histogram_mode(x: &[f64], n_bins: usize) -> f64 {
    if x.is_empty() || n_bins == 0 {
        return f64::NAN;
    }
    match scan::finite_range(x) {
        Some((min, max)) => scan::histogram_mode(x, n_bins, min, max),
        None => f64::NAN,
    }
}

/// `CO_f1ecac`: lag at which the autocorrelation first falls below 1/e,
/// interpolated between whole lags. `acf` is the autocorrelation from
/// [`autocorr_fft`]. Returns its length if it never falls that far.
pub fn co_f1ecac(acf: &[f64]) -> f64 {
    autocorr::decay_time(acf)
}

/// `CO_FirstMin_ac`: lag of the first local minimum of the autocorrelation
/// `acf`, or its length if there is none.
pub fn co_first_min_ac(acf: &[f64]) -> f64 {
    autocorr::first_minimum(acf)
}

/// First lag at which the autocorrelation `acf` is zero or negative, or its
/// length if it stays positive. Several features use this lag as their
/// timescale.
pub fn first_zero_in_acf(acf: &[f64]) -> usize {
    autocorr::first_nonpositive(acf)
}

/// `CO_HistogramAMI_even_2_5`: mutual information between the series and
/// itself two steps later, from a histogram with five equal-width bins that
/// reach 0.1 past the minimum and maximum.
pub fn co_histogram_ami_even_2_5(x: &[f64]) -> f64 {
    if x.len() <= 3 {
        return f64::NAN;
    }
    match scan::finite_range(x) {
        Some((min, max)) => scan::lag2_mutual_information(x, min, max),
        None => f64::NAN,
    }
}

/// `CO_trev_1_num`: mean cubed first difference. It is near zero for a
/// series that looks the same run backwards.
pub fn co_trev_1_num(x: &[f64]) -> f64 {
    scan::difference_stats(x).0
}

/// `MD_hrv_classic_pnn40`: share of first differences larger than 0.04 in
/// size. The threshold assumes a z-scored series.
pub fn md_hrv_classic_pnn40(x: &[f64]) -> f64 {
    scan::difference_stats(x).1
}

/// `SB_BinaryStats_mean_longstretch1`: longest stretch of values above the
/// mean.
///
/// The reference leaves out the last point and measures the gap between the
/// positions that end a stretch, so the result is one less than the run
/// length for every run but the first.
pub fn sb_binary_stats_mean_longstretch1(x: &[f64]) -> f64 {
    scan::longest_stretch_above(x, scan::mean(x))
}

/// `SB_BinaryStats_diff_longstretch0`: longest stretch of consecutive
/// decreases, measured the same way as
/// [`sb_binary_stats_mean_longstretch1`].
pub fn sb_binary_stats_diff_longstretch0(x: &[f64]) -> f64 {
    scan::longest_stretch_decreasing(x)
}

/// `FC_LocalSimple_mean1_tauresrat`: how much shorter the autocorrelation
/// timescale becomes after first differencing.
///
/// Forecasting each point by the one before it leaves the first differences
/// as residuals. The feature is the first zero of their autocorrelation
/// divided by `y_first_zero`, the first zero of the series' own
/// ([`first_zero_in_acf`]).
pub fn fc_local_simple_mean1_tauresrat(x: &[f64], y_first_zero: usize) -> f64 {
    if x.len() < 4 || y_first_zero == 0 {
        return f64::NAN;
    }
    let differences: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let zero = autocorr::first_nonpositive_by_fft(&mut Fft::new(), &differences, &mut Vec::new());
    zero as f64 / y_first_zero as f64
}

/// `FC_LocalSimple_mean3_stderr`: sample standard deviation of the errors
/// made by forecasting each point as the mean of the three before it.
pub fn fc_local_simple_mean3_stderr(x: &[f64]) -> f64 {
    scan::mean3_forecast_error(x)
}

/// `DN_OutlierInclude_p_001_mdrmd` (`sign = 1`) and `_n_001_mdrmd`
/// (`sign = -1`): whether the extreme values sit early or late in the
/// series.
///
/// Take the points at or above a threshold on the chosen side and find the
/// median of their positions, rescaled so the middle of the series is 0 and
/// its ends are ±1. Raise the threshold from 0 in steps of 0.01 until only
/// 2 % of the points on that side are left. The feature is the median of
/// those medians.
///
/// The step is in the units of `x` and the work grows with the largest
/// value divided by the step, so pass a z-scored series.
pub fn dn_outlier_include(x: &[f64], sign: i32) -> f64 {
    if x.len() < 4 || has_nan(x) {
        return f64::NAN;
    }
    let sign = sign as f64;
    let peak = x
        .iter()
        .map(|&v| sign * v)
        .fold(f64::NEG_INFINITY, |peak, v| if v > peak { v } else { peak });
    order::outlier_timing(x, sign, peak, is_flat(x), &mut OutlierSweep::default())
}

/// `IN_AutoMutualInfoStats_40_gaussian_fmmi`: first minimum of the auto
/// mutual information over lags 1 to 40, under a Gaussian assumption where
/// the information at a lag is `−½·ln(1 − ρ²)` for correlation `ρ`.
///
/// Returns the position of the minimum in that list, counting from 0, or
/// the number of lags if there is none. A series of `n` points uses
/// `min(40, ⌈n / 2⌉)` lags.
pub fn in_automutualinfostats_40_gaussian_fmmi(x: &[f64]) -> f64 {
    autocorr::ami_first_minimum_direct(x, &EdgeSums::new(x))
}

/// Same result as [`in_automutualinfostats_40_gaussian_fmmi`], computed from
/// an autocorrelation the caller already has.
///
/// `acf` must be [`autocorr_fft`] of the same `x`. The lagged product sums
/// that dominate the direct version are read back out of `acf`, so each lag
/// costs O(1) instead of O(n).
///
/// FFT round-off perturbs those sums in the last few digits. The feature is
/// the position of a local minimum, so a comparison between two nearly
/// equal values could flip. Every comparison the answer depends on is
/// therefore checked against a bound on that round-off. This falls back to
/// the direct computation when a comparison is inside the bound, when `x`
/// isn't centred (`|mean| > 1e-6 · std`), or when `acf` isn't usable.
pub fn in_automutualinfostats_40_gaussian_fmmi_with_acf(x: &[f64], acf: &[f64]) -> f64 {
    let sums = EdgeSums::new(x);
    let centre = scan::mean(x);
    let scale: f64 = x.iter().map(|v| (v - centre) * (v - centre)).sum();
    autocorr::ami_first_minimum_from_acf(x.len(), acf, scale, &sums)
        .unwrap_or_else(|| autocorr::ami_first_minimum_direct(x, &sums))
}

/// `SB_MotifThree_quantile_hh`: entropy of the pairs of consecutive symbols
/// when the series is coarse-grained into three equally filled groups.
pub fn sb_motifthree_quantile_hh(x: &[f64]) -> f64 {
    order::pair_entropy(x, &mut Vec::new())
}

/// `SB_TransitionMatrix_3ac_sumdiagcov`: how unevenly a three-symbol
/// coarse-graining of the series moves between symbols.
///
/// The series is sampled every `tau` points ([`first_zero_in_acf`] in
/// catch22), split into three equally filled groups, and the transition
/// probabilities between groups are tabulated. The feature is the summed
/// sample variance of each column of that 3 × 3 table.
pub fn sb_transition_matrix_3ac_sumdiagcov(x: &[f64], tau: usize) -> f64 {
    if x.len() < 3 || has_nan(x) || is_flat(x) {
        return f64::NAN;
    }
    order::transition_spread(x, tau, &mut Vec::new())
}

/// The series less a least-squares cubic spline with one interior knot: the
/// detrending step of [`pd_periodicity_wang_th0_01`].
///
/// Returns `None` for fewer than five points or a series that contains NaN.
pub fn pd_compute_residuals(x: &[f64]) -> Option<Vec<f64>> {
    if x.len() < 5 || has_nan(x) {
        return None;
    }
    let mut residuals = Vec::new();
    periodicity::detrend_into(x, &mut residuals).then_some(residuals)
}

/// `PD_PeriodicityWang_th0_01`: Wang's periodicity measure, from the
/// residuals that [`pd_compute_residuals`] returns.
///
/// It looks for the first peak in the autocovariance of the residuals that
/// follows a trough, stands at least 0.01 above it, and is not negative.
/// The reference reports that peak's lag less one, and so does this. Returns
/// 0 if no peak qualifies or `y_sub` is `None`.
pub fn pd_periodicity_wang_th0_01(y_sub: Option<&[f64]>) -> f64 {
    match y_sub {
        Some(residuals) => periodicity::first_peak_lag(residuals, &mut Fft::new(), &mut Vec::new()),
        None => 0.0,
    }
}

/// `SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1`: detrended fluctuation
/// analysis.
///
/// The running sum of every second point is cut into windows at up to 50
/// log-spaced lengths, and the root mean square about a line fitted to each
/// window gives the fluctuation at that length. The feature is where the
/// log-log curve of fluctuation against length bends, as a fraction of the
/// lengths tried.
pub fn sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(x: &[f64]) -> f64 {
    fluctuation_bend(x, 2, Residual::Energy)
}

/// `SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1`: rescaled-range
/// fluctuation analysis. As [`sc_fluctanal_2_dfa_50_1_2_logi_prop_r1`], but
/// on the running sum of every point and with the range of each window's
/// residuals in place of their root mean square.
pub fn sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(x: &[f64]) -> f64 {
    fluctuation_bend(x, 1, Residual::Range)
}

fn fluctuation_bend(x: &[f64], stride: usize, residual: Residual) -> f64 {
    if has_nan(x) {
        return f64::NAN;
    }
    let parallel = x.len() >= PARALLEL_FROM;
    fluctuation::bend_feature(x, stride, residual, &mut Vec::new(), parallel)
}

/// Power spectrum of `x` about its mean at the padded length, or `None` if
/// the series is too short, contains NaN, or cannot be transformed.
fn welch_power(x: &[f64]) -> Option<Vec<f64>> {
    if x.len() < 4 || has_nan(x) {
        return None;
    }
    let mut power = Vec::new();
    Fft::new()
        .power_spectrum(x, scan::mean(x), spectral::padded_len(x.len()), &mut power)
        .then_some(power)
}

/// `SP_Summaries_welch_rect_area_5_1`: power in the lowest fifth of the
/// frequencies of the Welch spectrum (one rectangular segment, zero-padded
/// to a power of two), in units of power per radian.
pub fn sp_summaries_welch_rect_area_5_1(x: &[f64]) -> f64 {
    welch_power(x).map_or(f64::NAN, |power| {
        spectral::welch_low_band_area(&power, x.len())
    })
}

/// `SP_Summaries_welch_rect_centroid`: angular frequency below which half
/// the power of the Welch spectrum lies.
pub fn sp_summaries_welch_rect_centroid(x: &[f64]) -> f64 {
    welch_power(x).map_or(f64::NAN, |power| spectral::welch_centroid(&power, x.len()))
}

/// `CO_Embed2_Dist_tau_d_expfit_meandiff`: how far the step lengths in a
/// two-dimensional embedding are from an exponential distribution.
///
/// The series is embedded as `(x[t], x[t + τ])`, with `τ` the smaller of
/// `first_zero` ([`first_zero_in_acf`]) and a tenth of the length. The
/// distances between consecutive embedded points are binned by Scott's
/// rule. The feature is the mean absolute gap between that histogram and an
/// exponential with the same mean.
pub fn co_embed2_dist_tau_d_expfit_meandiff(x: &[f64], first_zero: usize) -> f64 {
    if x.len() < 4 || has_nan(x) {
        return f64::NAN;
    }
    autocorr::embedding_distance_fit(x, first_zero, &mut Vec::new())
}

/// Autocorrelation of `x` at lags `0..x.len()` by FFT, in O(n log n), with
/// the full-length sum at every lag divided by the one at lag zero.
///
/// Lag zero is exactly 1. A series with no spread, or one whose mean is not
/// finite, gives all zeros.
pub fn autocorr_fft(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if n < 2 {
        return vec![1.0; n.max(1)];
    }
    let centre = scan::mean(x);
    if !centre.is_finite() {
        return vec![0.0; n];
    }
    let (mut fft, mut power, mut acf) = (Fft::new(), Vec::new(), Vec::new());
    let ok = fft.power_spectrum(x, centre, spectral::padded_len(n), &mut power);
    spectral::autocorrelation_from_power(&mut fft, n, &power, ok, &mut acf);
    acf
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64 + Box-Muller, the same generator the benches use.
    fn gauss(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let a = u().max(1e-300);
                let b = u();
                (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
            })
            .collect()
    }

    fn zscore(x: &[f64]) -> Vec<f64> {
        let m = dn_mean(x);
        let sd = dn_spread_std(x);
        x.iter().map(|v| (v - m) / sd).collect()
    }

    fn ar1(n: usize, phi: f64, seed: u64) -> Vec<f64> {
        let e = gauss(n, seed);
        let mut y = vec![0.0; n];
        for i in 1..n {
            y[i] = phi * y[i - 1] + e[i];
        }
        y
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The two public AMI routes agree on `x`.
    #[track_caller]
    fn check(label: &str, x: &[f64]) {
        let acf = autocorr_fft(x);
        let direct = in_automutualinfostats_40_gaussian_fmmi(x);
        let with_acf = in_automutualinfostats_40_gaussian_fmmi_with_acf(x, &acf);
        assert!(
            same(direct, with_acf),
            "{label}: direct = {direct}, with_acf = {with_acf}"
        );
    }

    #[test]
    fn ami_routes_agree_on_white_noise() {
        for &n in &[40usize, 79, 80, 81, 200, 1_000, 5_000, 50_000] {
            for seed in 1..=25u64 {
                check(
                    &format!("noise n={n} seed={seed}"),
                    &zscore(&gauss(n, seed * 31 + n as u64)),
                );
            }
        }
    }

    #[test]
    fn ami_routes_agree_on_short_series() {
        for n in 2..40usize {
            for seed in 1..=10u64 {
                check(
                    &format!("short n={n} seed={seed}"),
                    &zscore(&gauss(n, seed + n as u64)),
                );
            }
        }
    }

    #[test]
    fn ami_routes_agree_on_autocorrelated_series() {
        for &phi in &[0.3, 0.9, 0.99, 0.9999, -0.7] {
            for &n in &[100usize, 1_000, 20_000] {
                for seed in 1..=8u64 {
                    let x = zscore(&ar1(n, phi, seed));
                    check(&format!("ar1 phi={phi} n={n} seed={seed}"), &x);
                }
            }
        }
        // Random walks: correlations sit very close to 1.
        for seed in 1..=8u64 {
            let mut acc = 0.0;
            let walk: Vec<f64> = gauss(5_000, seed)
                .iter()
                .map(|e| {
                    acc += e;
                    acc
                })
                .collect();
            check(&format!("walk seed={seed}"), &zscore(&walk));
        }
    }

    #[test]
    fn ami_routes_agree_on_periodic_and_tied_series() {
        for &period in &[2usize, 3, 4, 7, 10, 12, 25, 50, 100] {
            for &n in &[120usize, 1_000, 4_096] {
                let sine: Vec<f64> = (0..n)
                    .map(|i| (std::f64::consts::TAU * i as f64 / period as f64).sin())
                    .collect();
                check(&format!("sine p={period} n={n}"), &zscore(&sine));

                let square: Vec<f64> = (0..n)
                    .map(|i| if (i / period) % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                check(&format!("square p={period} n={n}"), &zscore(&square));

                let saw: Vec<f64> = (0..n).map(|i| (i % period) as f64).collect();
                check(&format!("saw p={period} n={n}"), &zscore(&saw));

                let noisy: Vec<f64> = sine
                    .iter()
                    .zip(gauss(n, period as u64))
                    .map(|(s, e)| s + 0.05 * e)
                    .collect();
                check(&format!("noisy sine p={period} n={n}"), &zscore(&noisy));
            }
        }
        let ramp: Vec<f64> = (0..500).map(|i| i as f64).collect();
        check("ramp", &zscore(&ramp));
        let quad: Vec<f64> = (0..500).map(|i| (i * i) as f64).collect();
        check("quadratic", &zscore(&quad));
    }

    #[test]
    fn ami_with_an_unusable_acf_takes_the_direct_route() {
        // A large offset breaks the round-off bound; the public function
        // must still agree with the direct one.
        let shifted: Vec<f64> = gauss(2_000, 7).iter().map(|v| v + 1.0e6).collect();
        check("offset 1e6", &shifted);
        let unit_offset: Vec<f64> = gauss(2_000, 8).iter().map(|v| v + 1.0).collect();
        check("offset 1", &unit_offset);
        check("constant", &[3.0; 200]);

        // An autocorrelation that doesn't belong to the series.
        let x = zscore(&gauss(300, 9));
        let direct = in_automutualinfostats_40_gaussian_fmmi(&x);
        let wrong_len = autocorr_fft(&x[..200]);
        assert!(same(
            direct,
            in_automutualinfostats_40_gaussian_fmmi_with_acf(&x, &wrong_len)
        ));
        let zeros = vec![0.0; 300];
        assert!(same(
            direct,
            in_automutualinfostats_40_gaussian_fmmi_with_acf(&x, &zeros)
        ));
    }

    #[test]
    fn autocorr_fft_edge_cases() {
        assert_eq!(autocorr_fft(&[]), vec![1.0]);
        assert_eq!(autocorr_fft(&[5.0]), vec![1.0]);
        assert_eq!(autocorr_fft(&[2.0; 6]), vec![0.0; 6]);
        assert_eq!(autocorr_fft(&[1.0, f64::INFINITY, 2.0]), vec![0.0; 3]);
        let acf = autocorr_fft(&[1.0, -1.0, 1.0, -1.0]);
        assert_eq!(acf[0], 1.0);
        assert!((acf[1] + 0.75).abs() < 1e-12);
    }

    #[test]
    fn short_series_give_nan_or_the_documented_value() {
        let two = [1.0, 2.0];
        let three = [1.0, 3.0, 2.0];
        assert!(dn_mean(&[]).is_nan());
        assert!(dn_spread_std(&[1.0]).is_nan());
        assert!(dn_histogram_mode(&[], 5).is_nan());
        assert!(dn_histogram_mode(&two, 0).is_nan());
        assert!(co_histogram_ami_even_2_5(&three).is_nan());
        assert!(co_trev_1_num(&[1.0]).is_nan());
        assert!(md_hrv_classic_pnn40(&[1.0]).is_nan());
        assert!(sb_binary_stats_mean_longstretch1(&[1.0]).is_nan());
        assert!(sb_binary_stats_diff_longstretch0(&[1.0]).is_nan());
        assert!(fc_local_simple_mean1_tauresrat(&three, 1).is_nan());
        assert!(fc_local_simple_mean1_tauresrat(&[1.0, 3.0, 2.0, 5.0], 0).is_nan());
        assert!(fc_local_simple_mean3_stderr(&[1.0, 3.0, 2.0, 5.0]).is_nan());
        assert!(dn_outlier_include(&three, 1).is_nan());
        assert!(in_automutualinfostats_40_gaussian_fmmi(&three).is_nan());
        assert_eq!(
            in_automutualinfostats_40_gaussian_fmmi(&[1.0, 3.0, 2.0, 5.0]),
            2.0
        );
        assert!(sb_motifthree_quantile_hh(&two).is_nan());
        assert!(sb_transition_matrix_3ac_sumdiagcov(&two, 1).is_nan());
        assert!(pd_compute_residuals(&[1.0, 3.0, 2.0, 5.0]).is_none());
        assert_eq!(pd_periodicity_wang_th0_01(None), 0.0);
        assert!(sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(&three).is_nan());
        assert!(sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(&three).is_nan());
        assert_eq!(
            sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(&[1.0, 3.0, 2.0, 5.0]),
            0.0
        );
        assert!(sp_summaries_welch_rect_area_5_1(&three).is_nan());
        assert!(sp_summaries_welch_rect_centroid(&three).is_nan());
        assert!(co_embed2_dist_tau_d_expfit_meandiff(&three, 1).is_nan());
        assert!(co_f1ecac(&two).is_nan());
        assert!(co_first_min_ac(&two).is_nan());
        assert_eq!(first_zero_in_acf(&[1.0]), 1);
    }

    #[test]
    fn series_with_nan_give_nan_where_the_kernel_checks_for_it() {
        let mut x = zscore(&gauss(64, 2));
        x[20] = f64::NAN;
        assert!(dn_outlier_include(&x, 1).is_nan());
        assert!(dn_outlier_include(&x, -1).is_nan());
        assert!(sb_transition_matrix_3ac_sumdiagcov(&x, 1).is_nan());
        assert!(pd_compute_residuals(&x).is_none());
        assert!(sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(&x).is_nan());
        assert!(sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(&x).is_nan());
        assert!(sp_summaries_welch_rect_area_5_1(&x).is_nan());
        assert!(sp_summaries_welch_rect_centroid(&x).is_nan());
        assert!(co_embed2_dist_tau_d_expfit_meandiff(&x, 1).is_nan());
        assert!(co_trev_1_num(&x).is_nan());
        assert!(fc_local_simple_mean3_stderr(&x).is_nan());
    }

    #[test]
    fn flat_series_follow_the_reference() {
        let flat = [3.0; 40];
        assert_eq!(dn_histogram_mode(&flat, 5), 0.0);
        assert_eq!(dn_histogram_mode(&flat, 10), 0.0);
        assert_eq!(co_histogram_ami_even_2_5(&flat), 0.0);
        assert_eq!(co_trev_1_num(&flat), 0.0);
        assert_eq!(md_hrv_classic_pnn40(&flat), 0.0);
        assert_eq!(dn_outlier_include(&flat, 1), 0.0);
        assert_eq!(dn_outlier_include(&flat, -1), 0.0);
        assert!(sb_transition_matrix_3ac_sumdiagcov(&flat, 1).is_nan());
        assert_eq!(co_embed2_dist_tau_d_expfit_meandiff(&flat, 1), 0.0);
        assert_eq!(fc_local_simple_mean3_stderr(&flat), 0.0);
    }
}
