//! catch22 / catch24 feature extraction.
//!
//! Computes the canonical 22-feature catch22 set (Lubba et al. 2019) and
//! the two catch24 extras (`DN_Mean`, `DN_Spread_Std`) on a slice of
//! `f64` values. The values agree with the canonical C implementation
//! ([pycatch22](https://github.com/DynamicsAndNeuralSystems/pycatch22))
//! to about `1e-6` relative tolerance on the committed reference inputs.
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
//! Inputs must be finite. NaN or ±∞ entries are not filtered out. In a
//! release build a series that contains one is treated like a constant
//! series: three features are 0 and the rest are NaN. In debug builds the
//! input is checked with `debug_assert!`. Strip non-finite values upstream.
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
//! Every route returns the same values for the same series, on every
//! machine: no code path depends on the thread count or the instruction set.
//!
//! ## How it is put together
//!
//! The series is z-scored (sample standard deviation, divisor `n − 1`) and
//! every feature but the two catch24 extras reads that. The extras describe
//! the raw series, as in pycatch22.
//!
//! The features are grouped by the intermediate result they read, and each
//! intermediate is built once:
//!
//! - **Values.** One pass over the series gives both histogram modes, the
//!   lag-2 mutual information, the two first-difference statistics, and the
//!   two longest-stretch features. The forecast error is a pass of its own.
//! - **Ranks.** The motif entropy needs the terciles, which selection finds
//!   without a sort. The two outlier timings sweep a threshold upward in
//!   steps of 0.01, so a counting pass groups the points by the step they
//!   drop out at, and a linked list of the survivors keeps their median
//!   position up to date in constant time per point.
//! - **Spectrum.** One forward FFT gives the power spectrum. Every second
//!   bin of it is the Welch spectrum behind two features. Its inverse is the
//!   autocorrelation behind six more. Two of those six, the auto mutual
//!   information and the timescale of the first differences, need lagged
//!   products, and read them back out of the autocorrelation instead of
//!   summing them again.
//! - **Fluctuation.** Both scaling features fit a line to every window of a
//!   running sum, at up to 50 window lengths. Those fits run through the
//!   vector kernels.
//! - **Periodicity.** A spline fit and one more FFT pair.
//!
//! A series of 1 024 points or more runs its groups on rayon's workers. A
//! shorter one stays on the calling thread, where the hand-off would cost
//! more than it saves. The batch functions put the threads across series
//! instead. [`Catch22::par_catch22`] and [`Catch22::par_catch24`] spread the
//! groups for a workspace you keep yourself.
//!
//! The functions in [`features`] run one feature at a time, under the names
//! the C library uses, on data that is already z-scored.

use crate::validation::all_finite;
use std::cell::Cell;

mod autocorr;
mod feature;
pub mod features;
mod fluctuation;
mod order;
mod periodicity;
mod scan;
mod simd;
mod spectral;
mod workspace;

pub use feature::Feature;
pub use workspace::{catch22_batch, catch24_batch, features_batch, Catch22, Workspace};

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

/// Series with at least this many points have their feature groups spread
/// across rayon's workers by [`catch22`] and [`catch24`]. Shorter ones are
/// evaluated on the calling thread, where the hand-off costs more than it
/// saves.
const PARALLEL_FROM: usize = 1_024;

/// The calling thread keeps its workspace's buffers between calls for series
/// up to this long. Past it, only the FFT plans are kept.
const KEEP_BUFFERS_UP_TO: usize = 1 << 17;

thread_local! {
    /// Workspace behind [`catch22`] and [`catch24`]. A call takes it out of
    /// the cell and puts it back when done. A nested call on the same
    /// thread, which rayon can cause while this one waits on its workers,
    /// finds the cell empty and builds its own.
    static WORKSPACE: Cell<Option<Box<Workspace>>> = const { Cell::new(None) };
}

/// The catch24 panel of `y`, through the calling thread's workspace.
fn panel(y: &[f64]) -> [f64; 24] {
    let mut ws = WORKSPACE.with(Cell::take).unwrap_or_default();
    ws.load(y);
    let values = ws.panel(y.len() >= PARALLEL_FROM);
    if y.len() > KEEP_BUFFERS_UP_TO {
        ws.release_buffers();
    }
    WORKSPACE.with(|cell| cell.set(Some(ws)));
    values
}

/// Compute the canonical 22 catch22 features.
///
/// Returns the values in the order given by [`CATCH22_NAMES`]. The input is
/// z-scored internally (sample standard deviation, divisor `n − 1`) before
/// the features are computed. A constant series gives 0 for the three lag
/// features and NaN for the rest, as in pycatch22.
///
/// `y` must contain only finite values. In a release build a series with a
/// NaN or ±∞ entry gets the constant-series result. In debug builds the
/// input is checked with `debug_assert!`.
pub fn catch22(y: &[f64]) -> [f64; 22] {
    debug_assert!(
        all_finite(y),
        "catch22: input contains non-finite values; strip them upstream"
    );
    let all = panel(y);
    Feature::CATCH22.map(|feature| all[feature.index()])
}

/// Compute the catch22 panel plus the two catch24 extras
/// (`DN_Mean`, `DN_Spread_Std`).
///
/// Returns the values in the order given by [`CATCH22_NAMES`] followed
/// by [`CATCH24_EXTRA_NAMES`]. The extras are computed on the raw series,
/// not the z-scored one. This matches `pycatch22.catch22_all(..,
/// catch24=True)`. See [`catch22`] for input requirements.
pub fn catch24(y: &[f64]) -> [f64; 24] {
    debug_assert!(
        all_finite(y),
        "catch24: input contains non-finite values; strip them upstream"
    );
    panel(y)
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
