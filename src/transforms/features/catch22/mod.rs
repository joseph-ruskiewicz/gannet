//! catch22 / catch24 feature extraction.
//!
//! Computes the canonical 22-feature catch22 set (Lubba et al. 2019) and
//! the two catch24 extras (`DN_Mean`, `DN_Spread_Std`) on a slice of
//! `f64` values. The 22 features are bit-for-bit comparable to the
//! canonical C implementation
//! ([pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22))
//! to ~`1e-6` relative tolerance on multiple seeded inputs.
//!
//! ```ignore
//! use gannet::transforms::features::catch22::catch22_named;
//!
//! let y: Vec<f64> = (0..200).map(|i| (i as f64).sin()).collect();
//! for (name, v) in catch22_named(&y) {
//!     println!("{name} = {v}");
//! }
//! ```
//!
//! ## Input requirements
//!
//! Inputs must be finite. NaN or ±∞ entries are not silently filtered;
//! they propagate through the kernels and corrupt every feature. Strip
//! them upstream. In debug builds this is checked with `debug_assert!`.
//!
//! ## Many series, or a few features
//!
//! [`catch22`] and [`catch24`] take one series and return the whole panel.
//! Three more entry points cover the other common shapes:
//!
//! - [`catch22_batch`], [`catch24_batch`], and [`features_batch`] take many
//!   series and give each one its own thread.
//! - [`Catch22`] holds one series and computes features on request, so a
//!   handful of features costs only the work behind that handful.
//! - [`Workspace`] keeps buffers and FFT plans between series.
//!
//! [`Feature`] names each feature and replaces positions in the result
//! arrays: `panel[Feature::Trev.index()]`.
//!
//! ```
//! use gannet::transforms::features::catch22::{catch22_batch, Catch22, Feature};
//!
//! let series: Vec<Vec<f64>> = (1..=40)
//!     .map(|k| (0..256).map(|i| (i as f64 * 0.03 * k as f64).sin()).collect())
//!     .collect();
//!
//! // The full panel for every series.
//! let rows = catch22_batch(&series);
//! assert_eq!(rows.len(), 40);
//!
//! // Two features of one series. Both read the same autocorrelation.
//! let mut c = Catch22::new(&series[0]);
//! let timescale = c.feature(Feature::AcfTimescale);
//! assert_eq!(timescale, rows[0][Feature::AcfTimescale.index()]);
//! ```
//!
//! Every route returns the same values for the same series.
//!
//! ## Algorithm shape
//!
//! - Input is z-scored internally (sample std, ddof = 1) before the 22
//!   features are computed. The catch24 extras (`DN_Mean` /
//!   `DN_Spread_Std`) are computed on the **raw** series — that's the
//!   canonical pycatch22 convention.
//! - Intermediate results are shared. One FFT-based autocorrelation
//!   serves six features (`CO_f1ecac`, `CO_FirstMin_ac`,
//!   `SB_TransitionMatrix*`, `FC_LocalSimple_mean1*`, `CO_Embed2_Dist*`,
//!   `IN_AutoMutualInfoStats*`). On the [`Catch22`] route one sort also
//!   serves three features, one spectrum two, one set of prefix sums two,
//!   and a single scan of the series produces seven.
//! - One long series has its 22 features spread across `rayon` workers.
//!   A short one is evaluated on the calling thread, where handing out 22
//!   small tasks would cost more than it saves. The batch functions put
//!   the threads across series instead.
//!
//! Individual feature functions are public under [`features`] for
//! advanced callers that want to call a kernel directly, on data that is
//! already z-scored.

use crate::validation::all_finite;
use rayon::prelude::*;
use std::cell::RefCell;

mod context;
pub mod features;

pub use context::{catch22_batch, catch24_batch, features_batch, Catch22, Feature, Workspace};

/// Names of the 22 catch22 features in the canonical pycatch22 order.
/// Reference: <https://github.com/DynamicsAndNeuralSystems/catch22>
///
/// Same strings as [`Feature::name`] over [`Feature::CATCH22`].
pub const CATCH22_NAMES: [&str; 22] = {
    let mut names = [""; 22];
    let mut i = 0;
    while i < 22 {
        names[i] = Feature::CATCH22[i].name();
        i += 1;
    }
    names
};

/// Short feature names used by `pycatch22.catch22_all(short_names=True)`.
/// Order matches [`CATCH22_NAMES`] index-for-index. Note pycatch22's
/// mapping has `centroid_freq` and `low_freq_power` swapped relative to
/// what the long names suggest — we mirror that verbatim.
///
/// Same strings as [`Feature::short_name`] over [`Feature::CATCH22`].
pub const CATCH22_SHORT_NAMES: [&str; 22] = {
    let mut names = [""; 22];
    let mut i = 0;
    while i < 22 {
        names[i] = Feature::CATCH22[i].short_name();
        i += 1;
    }
    names
};

/// Two extra features added by catch24 (computed on the raw,
/// non-z-scored series): `DN_Mean` and `DN_Spread_Std`.
pub const CATCH24_EXTRA_NAMES: [&str; 2] = [Feature::Mean.name(), Feature::SpreadStd.name()];

/// Short names for the catch24 extras: `DN_Mean → "mean"`,
/// `DN_Spread_Std → "SD"`.
pub const CATCH24_EXTRA_SHORT_NAMES: [&str; 2] =
    [Feature::Mean.short_name(), Feature::SpreadStd.short_name()];

/// Series shorter than this are evaluated on the calling thread. Below it,
/// handing 22 small tasks to the thread pool costs more than it saves.
const PARALLEL_FROM: usize = 256;

thread_local! {
    /// Workspace behind the single-threaded route of [`catch22`] and
    /// [`catch24`]. It only ever holds series shorter than `PARALLEL_FROM`.
    static WORKSPACE: RefCell<Workspace> = RefCell::new(Workspace::new());
}

/// Compute the canonical 22 catch22 features.
///
/// Returns the values in the order given by [`CATCH22_NAMES`]. The
/// input is z-scored internally (sample std, ddof = 1) before feature
/// computation; constant inputs are handled via the same fallbacks as
/// the reference C implementation.
///
/// `y` must contain only finite values. NaN or ±∞ entries propagate
/// through the kernels and corrupt every feature; strip them upstream.
/// In debug builds this is checked with `debug_assert!`.
pub fn catch22(y: &[f64]) -> [f64; 22] {
    debug_assert!(
        all_finite(y),
        "catch22: input contains non-finite values; strip them upstream"
    );
    if y.len() < PARALLEL_FROM {
        return WORKSPACE.with(|ws| Catch22::with_workspace(y, &mut ws.borrow_mut()).catch22());
    }
    let (raw_mean, raw_std) = (features::dn_mean(y), features::dn_spread_std(y));
    compute(y, raw_mean, raw_std)
}

/// Compute the catch22 panel plus the two catch24 extras
/// (`DN_Mean`, `DN_Spread_Std`).
///
/// Returns the values in the order given by [`CATCH22_NAMES`] followed
/// by [`CATCH24_EXTRA_NAMES`]. The extras are computed on the **raw**
/// (non-z-scored) series — this matches `pycatch22.catch22_all(..,
/// catch24=True)`. See [`catch22`] for input requirements.
pub fn catch24(y: &[f64]) -> [f64; 24] {
    debug_assert!(
        all_finite(y),
        "catch24: input contains non-finite values; strip them upstream"
    );
    if y.len() < PARALLEL_FROM {
        return WORKSPACE.with(|ws| Catch22::with_workspace(y, &mut ws.borrow_mut()).catch24());
    }
    let raw_mean = features::dn_mean(y);
    let raw_std = features::dn_spread_std(y);
    let core = compute(y, raw_mean, raw_std);
    let mut out = [0.0f64; 24];
    out[..22].copy_from_slice(&core);
    out[22] = raw_mean;
    out[23] = raw_std;
    out
}

/// Convenience wrapper around [`catch22`] that pairs each value with its
/// canonical long name. Order matches [`CATCH22_NAMES`].
pub fn catch22_named(y: &[f64]) -> [(&'static str, f64); 22] {
    let values = catch22(y);
    Feature::CATCH22.map(|feature| (feature.name(), values[feature.index()]))
}

/// Convenience wrapper around [`catch24`] that pairs each value with its
/// canonical long name. Order matches [`CATCH22_NAMES`] followed by
/// [`CATCH24_EXTRA_NAMES`].
pub fn catch24_named(y: &[f64]) -> [(&'static str, f64); 24] {
    let values = catch24(y);
    Feature::CATCH24.map(|feature| (feature.name(), values[feature.index()]))
}

/// The route for one long series: build the shared autocorrelation, then
/// spread the 22 features across rayon's workers.
fn compute(raw: &[f64], raw_mean: f64, raw_std: f64) -> [f64; 22] {
    // Constant input (std == 0) carries no information. pycatch22's
    // contract here is NaN for 19 of the 22 features; the three lag-
    // based ones (CO_f1ecac, CO_FirstMin_ac, PD_PeriodicityWang_th0_01)
    // canonicalise to 0. Match that exactly rather than running the
    // kernels on a degenerate series — the C kernels short-circuit
    // similarly, but doing it here avoids 22 redundant std checks.
    if !raw_std.is_finite() || raw_std == 0.0 {
        return Feature::CATCH22.map(|feature| match feature {
            Feature::AcfTimescale | Feature::AcfFirstMin | Feature::Periodicity => 0.0,
            _ => f64::NAN,
        });
    }
    // catch22 z-scores its input internally (sample std, ddof = 1)
    // before running any per-feature kernel.
    let data: Vec<f64> = raw.iter().map(|v| (v - raw_mean) / raw_std).collect();

    // Shared state: one FFT-based ACF pass, reused by 6 features.
    let acf = features::autocorr_fft(&data);
    let first_zero = features::first_zero_in_acf(&acf);

    // Compute the 22 features in parallel; rayon's work-stealing handles
    // the uneven costs.
    let mut values = [0.0f64; 22];
    values
        .par_iter_mut()
        .zip(Feature::CATCH22)
        .for_each(|(slot, feature)| {
            *slot = compute_feature(feature, &data, &acf, first_zero);
        });
    values
}

fn compute_feature(feature: Feature, data: &[f64], acf: &[f64], first_zero: usize) -> f64 {
    match feature {
        Feature::Mode5 => features::dn_histogram_mode(data, 5),
        Feature::Mode10 => features::dn_histogram_mode(data, 10),
        Feature::AcfTimescale => features::co_f1ecac(acf),
        Feature::AcfFirstMin => features::co_first_min_ac(acf),
        Feature::Ami2 => features::co_histogram_ami_even_2_5(data),
        Feature::Trev => features::co_trev_1_num(data),
        Feature::HighFluctuation => features::md_hrv_classic_pnn40(data),
        Feature::StretchHigh => features::sb_binary_stats_mean_longstretch1(data),
        Feature::TransitionMatrix => {
            features::sb_transition_matrix_3ac_sumdiagcov(data, first_zero)
        }
        Feature::Periodicity => {
            let residuals = features::pd_compute_residuals(data);
            features::pd_periodicity_wang_th0_01(residuals.as_deref())
        }
        Feature::EmbeddingDist => features::co_embed2_dist_tau_d_expfit_meandiff(data, first_zero),
        Feature::AmiTimescale => {
            features::in_automutualinfostats_40_gaussian_fmmi_with_acf(data, acf)
        }
        Feature::WhitenTimescale => features::fc_local_simple_mean1_tauresrat(data, first_zero),
        Feature::OutlierTimingPos => features::dn_outlier_include(data, 1),
        Feature::OutlierTimingNeg => features::dn_outlier_include(data, -1),
        Feature::WelchLowBandArea => features::sp_summaries_welch_rect_area_5_1(data),
        Feature::StretchDecreasing => features::sb_binary_stats_diff_longstretch0(data),
        Feature::EntropyPairs => features::sb_motifthree_quantile_hh(data),
        Feature::RsRange => features::sc_fluctanal_2_rsrangefit_50_1_logi_prop_r1(data),
        Feature::Dfa => features::sc_fluctanal_2_dfa_50_1_2_logi_prop_r1(data),
        Feature::WelchCentroid => features::sp_summaries_welch_rect_centroid(data),
        Feature::ForecastError => features::fc_local_simple_mean3_stderr(data),
        // The catch24 extras are read off the raw series by the callers.
        Feature::Mean | Feature::SpreadStd => f64::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn dn_mean_matches_python_mean() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_relative_eq!(features::dn_mean(&x), 3.0);
    }

    #[test]
    fn dn_spread_std_matches_sample_std() {
        // Sample std (ddof=1) of 1..5 is sqrt(2.5).
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let expected = (2.5_f64).sqrt();
        assert_relative_eq!(features::dn_spread_std(&x), expected, max_relative = 1e-12);
    }

    #[test]
    fn dn_histogram_mode_constant_input_returns_zero() {
        let x = [3.0_f64; 10];
        // catch22 returns 0 (not the constant value) for constant input.
        assert_eq!(features::dn_histogram_mode(&x, 5), 0.0);
        assert_eq!(features::dn_histogram_mode(&x, 10), 0.0);
    }

    #[test]
    fn catch24_extras_match_raw_aggregates() {
        let x: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let out = catch24(&x);
        assert_relative_eq!(out[22], features::dn_mean(&x), max_relative = 1e-12);
        assert_relative_eq!(out[23], features::dn_spread_std(&x), max_relative = 1e-12);
    }

    #[test]
    fn catch22_has_expected_shape() {
        let x: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let out = catch22(&x);
        assert_eq!(out.len(), 22);
        // All implemented features should produce finite values on this
        // monotonic input (no NaN stubs left in the panel).
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_finite(),
                "feature {} ({}) returned non-finite: {v}",
                i,
                CATCH22_NAMES[i]
            );
        }
    }

    #[test]
    fn no_panic_on_random_input() {
        // Box-Muller from a small LCG to avoid pulling in a dep.
        let mut state: u64 = 42;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 32) as f64 / u32::MAX as f64
        };
        let x: Vec<f64> = (0..500)
            .map(|_| {
                let u1 = next().max(1e-12);
                let u2 = next();
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            })
            .collect();
        let out = catch24(&x);
        for (i, v) in out.iter().enumerate() {
            assert!(v.is_finite(), "feature {} returned non-finite: {v}", i);
        }
    }

    #[test]
    fn name_arrays_have_matching_length() {
        assert_eq!(CATCH22_NAMES.len(), 22);
        assert_eq!(CATCH22_SHORT_NAMES.len(), 22);
        assert_eq!(CATCH24_EXTRA_NAMES.len(), 2);
        assert_eq!(CATCH24_EXTRA_SHORT_NAMES.len(), 2);
    }

    #[test]
    fn catch22_named_returns_canonical_long_names() {
        let x: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let named = catch22_named(&x);
        let raw = catch22(&x);
        for (i, (name, value)) in named.iter().enumerate() {
            assert_eq!(*name, CATCH22_NAMES[i]);
            assert_eq!(*value, raw[i]);
        }
    }

    #[test]
    fn catch24_named_includes_dn_extras() {
        let x: Vec<f64> = (1..=20).map(|i| i as f64).collect();
        let named = catch24_named(&x);
        assert_eq!(named[22].0, "DN_Mean");
        assert_eq!(named[23].0, "DN_Spread_Std");
        assert_relative_eq!(named[22].1, features::dn_mean(&x), max_relative = 1e-12);
        assert_relative_eq!(
            named[23].1,
            features::dn_spread_std(&x),
            max_relative = 1e-12
        );
    }

    /// In release builds (debug_assert disabled) NaN inputs propagate
    /// silently — that's the documented behavior. Pin it so the policy
    /// can't change without an explicit code review.
    #[test]
    #[cfg(not(debug_assertions))]
    fn nan_inputs_propagate_in_release() {
        let mut x: Vec<f64> = (1..=50).map(|i| i as f64).collect();
        x[10] = f64::NAN;
        let out = catch22(&x);
        assert!(
            out.iter().any(|v| v.is_nan()),
            "expected NaN to leak into the catch22 panel; instead got {:?}",
            out
        );
    }

    /// In debug builds the contract is enforced via debug_assert, so a
    /// NaN-containing input panics rather than silently producing
    /// garbage. Pin that too.
    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "non-finite")]
    fn nan_inputs_panic_in_debug() {
        let mut x: Vec<f64> = (1..=50).map(|i| i as f64).collect();
        x[10] = f64::NAN;
        let _ = catch22(&x);
    }
}
