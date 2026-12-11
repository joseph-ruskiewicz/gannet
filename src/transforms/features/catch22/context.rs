//! Evaluating catch22 with shared work: [`Feature`], [`Catch22`],
//! [`Workspace`], and the batch entry points.
//!
//! Several features need the same intermediate results. Six read the
//! autocorrelation, three need the series in sorted order, two need its
//! spectrum, two need its prefix sums, and seven can be read off one scan.
//! A [`Catch22`] computes each of those at most once, the first time a
//! feature asks for it, and only if some requested feature does.
//!
//! The buffers behind that live in a [`Workspace`]. Reusing one workspace
//! for many series keeps its allocations and FFT plans, which is what
//! [`catch22_batch`] does on each worker thread.

use super::features::{self as f, FftScratch, FluctMode};
use crate::validation::all_finite;
use rayon::prelude::*;
use std::fmt;

/// One catch22 or catch24 feature.
///
/// Variants are named after pycatch22's short names. [`Feature::name`] gives
/// the canonical long name and [`Feature::short_name`] the pycatch22 short
/// one. The discriminant is the feature's position in the canonical order,
/// so `Feature::CATCH24[i] as usize == i`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// `DN_HistogramMode_5`: mode of a 5-bin histogram.
    Mode5,
    /// `DN_HistogramMode_10`: mode of a 10-bin histogram.
    Mode10,
    /// `CO_f1ecac`: lag at which the autocorrelation first falls below 1/e.
    AcfTimescale,
    /// `CO_FirstMin_ac`: first local minimum of the autocorrelation.
    AcfFirstMin,
    /// `CO_HistogramAMI_even_2_5`: histogram mutual information at lag 2.
    Ami2,
    /// `CO_trev_1_num`: time-reversal asymmetry, the mean cubed first
    /// difference.
    Trev,
    /// `MD_hrv_classic_pnn40`: share of first differences larger than 0.04.
    HighFluctuation,
    /// `SB_BinaryStats_mean_longstretch1`: longest run above the mean.
    StretchHigh,
    /// `SB_TransitionMatrix_3ac_sumdiagcov`: transition-matrix statistic of
    /// the series coarse-grained into three symbols.
    TransitionMatrix,
    /// `PD_PeriodicityWang_th0_01`: Wang's periodicity measure.
    Periodicity,
    /// `CO_Embed2_Dist_tau_d_expfit_meandiff`: fit of an exponential to
    /// distances in a two-dimensional embedding.
    EmbeddingDist,
    /// `IN_AutoMutualInfoStats_40_gaussian_fmmi`: first minimum of the
    /// Gaussian auto mutual information.
    AmiTimescale,
    /// `FC_LocalSimple_mean1_tauresrat`: change in autocorrelation timescale
    /// after first differencing.
    WhitenTimescale,
    /// `DN_OutlierInclude_p_001_mdrmd`: timing of positive outliers.
    OutlierTimingPos,
    /// `DN_OutlierInclude_n_001_mdrmd`: timing of negative outliers.
    OutlierTimingNeg,
    /// `SP_Summaries_welch_rect_area_5_1`: power in the lowest fifth of the
    /// spectrum.
    ///
    /// pycatch22's short name for this feature is `centroid_freq`, which
    /// reads as if it belonged to [`Feature::WelchCentroid`]. The two short
    /// names are swapped upstream and [`Feature::short_name`] reproduces
    /// them as they are.
    WelchLowBandArea,
    /// `SB_BinaryStats_diff_longstretch0`: longest run of decreases.
    StretchDecreasing,
    /// `SB_MotifThree_quantile_hh`: entropy of successive pairs in a
    /// three-symbol coarse-graining.
    EntropyPairs,
    /// `SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1`: rescaled-range
    /// fluctuation analysis.
    RsRange,
    /// `SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1`: detrended fluctuation
    /// analysis.
    Dfa,
    /// `SP_Summaries_welch_rect_centroid`: frequency that splits the
    /// spectrum's power in half.
    ///
    /// pycatch22's short name for this feature is `low_freq_power`. See
    /// [`Feature::WelchLowBandArea`].
    WelchCentroid,
    /// `FC_LocalSimple_mean3_stderr`: error of a mean-of-three forecast.
    ForecastError,
    /// `DN_Mean`: mean of the raw series. A catch24 extra.
    Mean,
    /// `DN_Spread_Std`: sample standard deviation of the raw series. A
    /// catch24 extra.
    SpreadStd,
}

// What a feature needs built before it can be read off.
const ACF: u8 = 1 << 0;
const SCAN: u8 = 1 << 1;
const SORT: u8 = 1 << 2;
const PSUM: u8 = 1 << 3;
const SPECTRUM: u8 = 1 << 4;

impl Feature {
    /// The 22 catch22 features in canonical (pycatch22) order.
    pub const CATCH22: [Feature; 22] = [
        Feature::Mode5,
        Feature::Mode10,
        Feature::AcfTimescale,
        Feature::AcfFirstMin,
        Feature::Ami2,
        Feature::Trev,
        Feature::HighFluctuation,
        Feature::StretchHigh,
        Feature::TransitionMatrix,
        Feature::Periodicity,
        Feature::EmbeddingDist,
        Feature::AmiTimescale,
        Feature::WhitenTimescale,
        Feature::OutlierTimingPos,
        Feature::OutlierTimingNeg,
        Feature::WelchLowBandArea,
        Feature::StretchDecreasing,
        Feature::EntropyPairs,
        Feature::RsRange,
        Feature::Dfa,
        Feature::WelchCentroid,
        Feature::ForecastError,
    ];

    /// The catch22 features followed by the two catch24 extras.
    pub const CATCH24: [Feature; 24] = {
        let mut all = [Feature::Mean; 24];
        let mut i = 0;
        while i < 22 {
            all[i] = Feature::CATCH22[i];
            i += 1;
        }
        all[23] = Feature::SpreadStd;
        all
    };

    /// Canonical long name, as catch22 and pycatch22 report it.
    pub const fn name(self) -> &'static str {
        match self {
            Feature::Mode5 => "DN_HistogramMode_5",
            Feature::Mode10 => "DN_HistogramMode_10",
            Feature::AcfTimescale => "CO_f1ecac",
            Feature::AcfFirstMin => "CO_FirstMin_ac",
            Feature::Ami2 => "CO_HistogramAMI_even_2_5",
            Feature::Trev => "CO_trev_1_num",
            Feature::HighFluctuation => "MD_hrv_classic_pnn40",
            Feature::StretchHigh => "SB_BinaryStats_mean_longstretch1",
            Feature::TransitionMatrix => "SB_TransitionMatrix_3ac_sumdiagcov",
            Feature::Periodicity => "PD_PeriodicityWang_th0_01",
            Feature::EmbeddingDist => "CO_Embed2_Dist_tau_d_expfit_meandiff",
            Feature::AmiTimescale => "IN_AutoMutualInfoStats_40_gaussian_fmmi",
            Feature::WhitenTimescale => "FC_LocalSimple_mean1_tauresrat",
            Feature::OutlierTimingPos => "DN_OutlierInclude_p_001_mdrmd",
            Feature::OutlierTimingNeg => "DN_OutlierInclude_n_001_mdrmd",
            Feature::WelchLowBandArea => "SP_Summaries_welch_rect_area_5_1",
            Feature::StretchDecreasing => "SB_BinaryStats_diff_longstretch0",
            Feature::EntropyPairs => "SB_MotifThree_quantile_hh",
            Feature::RsRange => "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
            Feature::Dfa => "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
            Feature::WelchCentroid => "SP_Summaries_welch_rect_centroid",
            Feature::ForecastError => "FC_LocalSimple_mean3_stderr",
            Feature::Mean => "DN_Mean",
            Feature::SpreadStd => "DN_Spread_Std",
        }
    }

    /// Short name, as `pycatch22.catch22_all(short_names=True)` reports it.
    ///
    /// pycatch22 has `centroid_freq` and `low_freq_power` the other way
    /// round from what the long names suggest. This mirrors it verbatim.
    pub const fn short_name(self) -> &'static str {
        match self {
            Feature::Mode5 => "mode_5",
            Feature::Mode10 => "mode_10",
            Feature::AcfTimescale => "acf_timescale",
            Feature::AcfFirstMin => "acf_first_min",
            Feature::Ami2 => "ami2",
            Feature::Trev => "trev",
            Feature::HighFluctuation => "high_fluctuation",
            Feature::StretchHigh => "stretch_high",
            Feature::TransitionMatrix => "transition_matrix",
            Feature::Periodicity => "periodicity",
            Feature::EmbeddingDist => "embedding_dist",
            Feature::AmiTimescale => "ami_timescale",
            Feature::WhitenTimescale => "whiten_timescale",
            Feature::OutlierTimingPos => "outlier_timing_pos",
            Feature::OutlierTimingNeg => "outlier_timing_neg",
            Feature::WelchLowBandArea => "centroid_freq",
            Feature::StretchDecreasing => "stretch_decreasing",
            Feature::EntropyPairs => "entropy_pairs",
            Feature::RsRange => "rs_range",
            Feature::Dfa => "dfa",
            Feature::WelchCentroid => "low_freq_power",
            Feature::ForecastError => "forecast_error",
            Feature::Mean => "mean",
            Feature::SpreadStd => "SD",
        }
    }

    /// Looks a feature up by its long or short name.
    pub fn from_name(name: &str) -> Option<Feature> {
        Feature::CATCH24
            .into_iter()
            .find(|f| f.name() == name || f.short_name() == name)
    }

    /// Position in [`Feature::CATCH24`].
    pub const fn index(self) -> usize {
        self as usize
    }

    const fn needs(self) -> u8 {
        match self {
            Feature::Mode5
            | Feature::Mode10
            | Feature::Ami2
            | Feature::Trev
            | Feature::HighFluctuation
            | Feature::StretchHigh
            | Feature::StretchDecreasing => SCAN,
            Feature::AcfTimescale
            | Feature::AcfFirstMin
            | Feature::TransitionMatrix
            | Feature::EmbeddingDist
            | Feature::WhitenTimescale => ACF,
            Feature::AmiTimescale => ACF | PSUM,
            Feature::OutlierTimingPos | Feature::OutlierTimingNeg | Feature::EntropyPairs => SORT,
            Feature::RsRange => PSUM,
            Feature::WelchLowBandArea | Feature::WelchCentroid => SPECTRUM,
            Feature::Periodicity
            | Feature::Dfa
            | Feature::ForecastError
            | Feature::Mean
            | Feature::SpreadStd => 0,
        }
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(self.name())
    }
}

/// The seven features that fall out of one pass over the series.
#[derive(Copy, Clone, Default)]
struct Scan {
    mode5: f64,
    mode10: f64,
    ami2: f64,
    trev: f64,
    high_fluctuation: f64,
    stretch_high: f64,
    stretch_decreasing: f64,
}

/// Tracks catch22's "longest stretch" over a stream of positions, where a
/// stretch ends at each terminator and at the last position.
#[derive(Default)]
struct Stretch {
    last: usize,
    longest: usize,
}

impl Stretch {
    fn step(&mut self, i: usize, ends_here: bool) {
        if ends_here {
            self.longest = self.longest.max(i - self.last);
            self.last = i;
        }
    }
}

/// Buffers and FFT plans for evaluating catch22, reusable across series.
///
/// A workspace holds no results you can read directly. Load a series into it
/// with [`Catch22::with_workspace`] and read features from that. Loading the
/// next series reuses every allocation, so a loop over many series allocates
/// only when one is longer than any before it.
///
/// ```
/// use gannet::transforms::features::catch22::{Catch22, Workspace};
///
/// let series: Vec<Vec<f64>> = (1..=3)
///     .map(|k| (0..200).map(|i| (i as f64 * 0.1 * k as f64).sin()).collect())
///     .collect();
///
/// let mut ws = Workspace::new();
/// for y in &series {
///     let panel = Catch22::with_workspace(y, &mut ws).catch22();
///     assert_eq!(panel.len(), 22);
/// }
/// ```
pub struct Workspace {
    fft: FftScratch,
    /// The z-scored series.
    data: Vec<f64>,
    acf: Vec<f64>,
    psum: Vec<f64>,
    psumsq: Vec<f64>,
    /// `(value, position)` for the z-scored series, ascending by value.
    sorted: Vec<(f64, usize)>,
    spectrum: Vec<f64>,
    scratch: Vec<f64>,
    tree: Vec<i32>,

    raw_mean: f64,
    raw_std: f64,
    /// Constant, empty, or non-finite input: no feature runs its kernel.
    degenerate: bool,
    /// Mean, minimum, and maximum of the z-scored series.
    z_mean: f64,
    z_min: f64,
    z_max: f64,
    first_zero: usize,
    spectrum_ok: bool,
    scan: Scan,
    /// Which shared intermediates are built for the loaded series.
    have: u8,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Workspace {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("Workspace")
            .field("len", &self.data.len())
            .field("capacity", &self.data.capacity())
            .finish_non_exhaustive()
    }
}

impl Workspace {
    /// An empty workspace. It allocates on first use.
    pub fn new() -> Self {
        Self {
            fft: FftScratch::new(),
            data: Vec::new(),
            acf: Vec::new(),
            psum: Vec::new(),
            psumsq: Vec::new(),
            sorted: Vec::new(),
            spectrum: Vec::new(),
            scratch: Vec::new(),
            tree: Vec::new(),
            raw_mean: f64::NAN,
            raw_std: f64::NAN,
            degenerate: true,
            z_mean: f64::NAN,
            z_min: f64::NAN,
            z_max: f64::NAN,
            first_zero: 0,
            spectrum_ok: false,
            scan: Scan::default(),
            have: 0,
        }
    }

    fn load(&mut self, y: &[f64]) {
        debug_assert!(
            all_finite(y),
            "catch22: input contains non-finite values; strip them upstream"
        );
        self.raw_mean = f::dn_mean(y);
        self.raw_std = f::dn_spread_std(y);
        self.have = 0;
        self.data.clear();
        // Constant input (std == 0) carries no information, and an empty or
        // non-finite one has no usable std at all.
        self.degenerate = !self.raw_std.is_finite() || self.raw_std == 0.0;
        if self.degenerate {
            return;
        }

        // catch22 z-scores its input (sample std, ddof = 1) before running
        // any kernel. Collect the z-scored mean and range in the same pass.
        let (raw_mean, raw_std) = (self.raw_mean, self.raw_std);
        let (mut sum, mut min, mut max) = (0.0f64, f64::INFINITY, f64::NEG_INFINITY);
        self.data.extend(y.iter().map(|v| {
            let z = (v - raw_mean) / raw_std;
            sum += z;
            if z < min {
                min = z;
            }
            if z > max {
                max = z;
            }
            z
        }));
        self.z_mean = sum / y.len() as f64;
        self.z_min = min;
        self.z_max = max;
    }

    fn ensure(&mut self, needs: u8) {
        let missing = needs & !self.have;
        if missing & ACF != 0 {
            self.build_acf();
        }
        if missing & SCAN != 0 {
            self.scan = scan(&self.data, self.z_mean, self.z_min, self.z_max);
        }
        if missing & SORT != 0 {
            self.sorted.clear();
            self.sorted
                .extend(self.data.iter().enumerate().map(|(i, &v)| (v, i)));
            self.sorted.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        }
        if missing & PSUM != 0 {
            f::prefix_sums_into(&self.data, &mut self.psum, &mut self.psumsq);
        }
        if missing & SPECTRUM != 0 {
            self.spectrum_ok = f::welch_rect_angular_into(
                &mut self.fft,
                &self.data,
                self.z_mean,
                &mut self.spectrum,
            );
        }
        self.have |= needs;
    }

    /// Same values as [`f::autocorr_fft`] of the z-scored series.
    fn build_acf(&mut self) {
        let n = self.data.len();
        self.acf.clear();
        match self.fft.squared_magnitude_inverse(&self.data, self.z_mean) {
            Some(out) if out[0] != 0.0 && out[0].is_finite() => {
                let denom = out[0];
                self.acf.extend(out[..n].iter().map(|&v| v / denom));
            }
            _ => self.acf.resize(n, 0.0),
        }
        self.first_zero = f::first_zero_in_acf(&self.acf);
    }

    fn feature(&mut self, feature: Feature) -> f64 {
        if self.degenerate {
            // pycatch22's contract for a constant series: NaN everywhere
            // except the three lag-based features, which canonicalise to 0.
            return match feature {
                Feature::AcfTimescale | Feature::AcfFirstMin | Feature::Periodicity => 0.0,
                Feature::Mean => self.raw_mean,
                Feature::SpreadStd => self.raw_std,
                _ => f64::NAN,
            };
        }
        self.ensure(feature.needs());

        let Self {
            fft,
            data,
            acf,
            psum,
            psumsq,
            sorted,
            spectrum,
            scratch,
            tree,
            ..
        } = self;
        let data = data.as_slice();
        let n = data.len();

        match feature {
            Feature::Mode5 => self.scan.mode5,
            Feature::Mode10 => self.scan.mode10,
            Feature::Ami2 => self.scan.ami2,
            Feature::Trev => self.scan.trev,
            Feature::HighFluctuation => self.scan.high_fluctuation,
            Feature::StretchHigh => self.scan.stretch_high,
            Feature::StretchDecreasing => self.scan.stretch_decreasing,

            Feature::AcfTimescale => f::co_f1ecac(acf),
            Feature::AcfFirstMin => f::co_first_min_ac(acf),
            Feature::TransitionMatrix => {
                f::sb_transition_matrix_3ac_sumdiagcov(data, self.first_zero)
            }
            Feature::EmbeddingDist => f::embed2_dist_with(data, self.first_zero, scratch),
            Feature::AmiTimescale => f::ami_fmmi_shared(data, acf, psum, psumsq),
            Feature::WhitenTimescale => {
                if n < 4 || self.first_zero == 0 {
                    return f64::NAN;
                }
                // A mean-of-one forecast predicts the previous value, so its
                // residuals are the first differences.
                scratch.clear();
                scratch.extend(data.windows(2).map(|w| w[1] - w[0]));
                first_zero_of_autocorr(fft, scratch) as f64 / self.first_zero as f64
            }

            Feature::Periodicity => {
                if !f::spline_residuals_into(data, scratch) {
                    return 0.0;
                }
                match fft.squared_magnitude_inverse(scratch, 0.0) {
                    Some(out) => {
                        // realfft leaves the round trip scaled by its length.
                        let scale = 1.0 / out.len() as f64;
                        f::periodicity_wang_from_autocov(n, |tau| {
                            if tau < n {
                                out[tau] * scale
                            } else {
                                0.0
                            }
                        })
                    }
                    None => f::periodicity_wang_from_autocov(n, |_| 0.0),
                }
            }

            Feature::OutlierTimingPos => {
                if n < 4 {
                    return f64::NAN;
                }
                // Non-negative values are the tail of the sorted order.
                let start = sorted.partition_point(|&(v, _)| v < 0.0);
                let order = sorted[start..].iter().copied();
                f::outlier_sweep(
                    n,
                    self.z_min == self.z_max,
                    self.z_max,
                    n - start,
                    order,
                    tree,
                )
            }
            Feature::OutlierTimingNeg => {
                if n < 4 {
                    return f64::NAN;
                }
                // Negate and walk the non-positive head backwards: the same
                // sweep, mirrored.
                let end = sorted.partition_point(|&(v, _)| v <= 0.0);
                let order = sorted[..end].iter().rev().map(|&(v, i)| (-v, i));
                f::outlier_sweep(n, self.z_min == self.z_max, -self.z_min, end, order, tree)
            }
            Feature::EntropyPairs => {
                let th = f::coarsegrain_thresholds(n, |i| sorted[i].0, 3);
                f::motif_three_from_thresholds(data, &th)
            }

            Feature::RsRange => {
                if n < 4 {
                    return f64::NAN;
                }
                match f::fluct_taus(n) {
                    // The stride-1 cumulative sum is the prefix sum, less its
                    // leading zero.
                    Ok(tau) => f::fluct_from_cumsum(&tau, &psum[1..], FluctMode::RsRange, false),
                    Err(early) => early,
                }
            }
            Feature::Dfa => {
                if n < 4 {
                    return f64::NAN;
                }
                match f::fluct_taus(n) {
                    Ok(tau) if f::strided_cumsum_into(data, 2, scratch) => {
                        f::fluct_from_cumsum(&tau, scratch, FluctMode::Dfa, false)
                    }
                    Ok(_) => 0.0,
                    Err(early) => early,
                }
            }

            Feature::WelchLowBandArea => {
                if n < 4 || !self.spectrum_ok {
                    return f64::NAN;
                }
                f::welch_area_from(spectrum, n)
            }
            Feature::WelchCentroid => {
                if n < 4 || !self.spectrum_ok {
                    return f64::NAN;
                }
                f::welch_centroid_from(spectrum, n)
            }

            Feature::ForecastError => f::local_mean3_stderr_with(data, scratch),
            Feature::Mean => self.raw_mean,
            Feature::SpreadStd => self.raw_std,
        }
    }
}

/// First lag at which the autocorrelation of `x` is not positive. Same value
/// as `first_zero_in_acf(&autocorr_fft(x))`, without building the vector.
fn first_zero_of_autocorr(fft: &mut FftScratch, x: &[f64]) -> usize {
    let n = x.len();
    if n < 2 {
        return n.max(1);
    }
    let mean = f::dn_mean(x);
    if !mean.is_finite() {
        return 1;
    }
    match fft.squared_magnitude_inverse(x, mean) {
        Some(out) if out[0] != 0.0 && out[0].is_finite() => {
            let denom = out[0];
            (1..n).find(|&lag| out[lag] / denom <= 0.0).unwrap_or(n)
        }
        _ => 1,
    }
}

/// One pass over the z-scored series for the seven features that need
/// nothing but its values, its mean, and its range.
fn scan(x: &[f64], mean: f64, min: f64, max: f64) -> Scan {
    let size = x.len();
    let span = max - min;

    // Histogram modes: equal-width bins over [min, max].
    let (width5, width10) = (span / 5.0, span / 10.0);
    let (mut counts5, mut counts10) = ([0usize; 5], [0usize; 10]);

    // Histogram AMI at lag 2: five bins over [min - 0.1, max + 0.1].
    const AMI_LAG: usize = 2;
    const AMI_BINS: usize = 5;
    let ami_lo = min - 0.1;
    let ami_width = (max + 0.1 - ami_lo) / AMI_BINS as f64;
    let mut joint = [[0usize; AMI_BINS]; AMI_BINS];
    let (mut p_x, mut p_y) = ([0usize; AMI_BINS], [0usize; AMI_BINS]);
    let mut recent = [0usize; AMI_LAG];

    let mut trev_sum = 0.0f64;
    let mut big_steps = 0usize;
    let (mut high, mut decreasing) = (Stretch::default(), Stretch::default());

    for (i, &a) in x.iter().enumerate() {
        if span != 0.0 {
            counts5[f::bin_index(a, min, width5, 5)] += 1;
            counts10[f::bin_index(a, min, width10, 10)] += 1;
        }

        let bin = f::bin_index(a, ami_lo, ami_width, AMI_BINS);
        if i >= AMI_LAG {
            let lagged = recent[i % AMI_LAG];
            joint[lagged][bin] += 1;
            p_x[lagged] += 1;
            p_y[bin] += 1;
        }
        recent[i % AMI_LAG] = bin;

        if let Some(&b) = x.get(i + 1) {
            let d = b - a;
            trev_sum += d.powi(3);
            if d.abs() > 0.04 {
                big_steps += 1;
            }
            // Both stretch features look at `size - 1` positions and close a
            // stretch at the last of them.
            let last = i == size - 2;
            high.step(i, a - mean <= 0.0 || last);
            decreasing.step(i, d >= 0.0 || last);
        }
    }

    let mode = |counts: &[usize], width: f64| -> f64 {
        if size == 0 {
            return f64::NAN;
        }
        if span == 0.0 {
            return 0.0;
        }
        let max_count = counts.iter().copied().max().unwrap_or(0);
        let (sum, tied) = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c == max_count)
            .fold((0.0, 0usize), |(sum, tied), (i, _)| {
                (sum + (min + width * (i as f64 + 0.5)), tied + 1)
            });
        sum / tied as f64
    };

    let ami2 = if size <= AMI_LAG + 1 {
        f64::NAN
    } else if span == 0.0 {
        0.0
    } else {
        let pairs = (size - AMI_LAG) as f64;
        let mut ami = 0.0;
        for (row, &count_i) in joint.iter().zip(&p_x) {
            for (&count_ij, &count_j) in row.iter().zip(&p_y) {
                let p_ij = count_ij as f64 / pairs;
                if p_ij > 0.0 {
                    let p_i = count_i as f64 / pairs;
                    let p_j = count_j as f64 / pairs;
                    ami += p_ij * (p_ij / (p_i * p_j)).ln();
                }
            }
        }
        ami
    };

    let steps = size.saturating_sub(1) as f64;
    let per_step = |v: f64| if size < 2 { f64::NAN } else { v };
    Scan {
        mode5: mode(&counts5, width5),
        mode10: mode(&counts10, width10),
        ami2,
        trev: per_step(trev_sum / steps),
        high_fluctuation: per_step(big_steps as f64 / steps),
        stretch_high: per_step(high.longest as f64),
        stretch_decreasing: per_step(decreasing.longest as f64),
    }
}

enum WorkspaceRef<'w> {
    Owned(Box<Workspace>),
    Borrowed(&'w mut Workspace),
}

/// One series, ready to have catch22 features read from it.
///
/// Building a `Catch22` z-scores the series. Everything else waits until a
/// feature needs it, and anything two features share is computed once. Ask
/// for a few features and only the work behind those few is done.
///
/// ```
/// use gannet::transforms::features::catch22::{Catch22, Feature};
///
/// let y: Vec<f64> = (0..500).map(|i| (i as f64 * 0.2).sin()).collect();
/// let mut c = Catch22::new(&y);
///
/// // Both read the same autocorrelation, which is computed for the first.
/// let timescale = c.feature(Feature::AcfTimescale);
/// let first_min = c.feature(Feature::AcfFirstMin);
/// assert!(timescale > 0.0 && first_min > timescale);
///
/// // The full panel reuses what is already built.
/// let panel = c.catch22();
/// assert_eq!(panel[Feature::AcfTimescale.index()], timescale);
/// ```
///
/// Features are evaluated one after another on the calling thread. That
/// suits short series and runs over many series, where [`catch22_batch`]
/// gives each series its own thread. For one long series, the free function
/// [`catch22`](super::catch22) spreads the features across threads.
///
/// `series` must contain only finite values, as for
/// [`catch22`](super::catch22).
pub struct Catch22<'w> {
    ws: WorkspaceRef<'w>,
}

impl fmt::Debug for Catch22<'_> {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("Catch22")
            .field("len", &self.len())
            .field("mean", &self.mean())
            .field("std", &self.std())
            .finish_non_exhaustive()
    }
}

impl Catch22<'static> {
    /// Loads `series` into a workspace of its own.
    pub fn new(series: &[f64]) -> Self {
        let mut ws = Box::new(Workspace::new());
        ws.load(series);
        Self {
            ws: WorkspaceRef::Owned(ws),
        }
    }
}

impl<'w> Catch22<'w> {
    /// Loads `series` into `workspace`, reusing its buffers and FFT plans.
    pub fn with_workspace(series: &[f64], workspace: &'w mut Workspace) -> Self {
        workspace.load(series);
        Self {
            ws: WorkspaceRef::Borrowed(workspace),
        }
    }

    fn ws(&self) -> &Workspace {
        match &self.ws {
            WorkspaceRef::Owned(ws) => ws,
            WorkspaceRef::Borrowed(ws) => ws,
        }
    }

    fn ws_mut(&mut self) -> &mut Workspace {
        match &mut self.ws {
            WorkspaceRef::Owned(ws) => ws,
            WorkspaceRef::Borrowed(ws) => ws,
        }
    }

    /// Number of points in the series. Zero for a series that was empty,
    /// constant, or not finite, since none of those can be z-scored.
    pub fn len(&self) -> usize {
        self.ws().data.len()
    }

    /// Whether [`Catch22::len`] is zero.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Mean of the raw series. Same as [`Feature::Mean`].
    pub fn mean(&self) -> f64 {
        self.ws().raw_mean
    }

    /// Sample standard deviation of the raw series. Same as
    /// [`Feature::SpreadStd`].
    pub fn std(&self) -> f64 {
        self.ws().raw_std
    }

    /// The z-scored series the kernels run on. Empty when the series could
    /// not be z-scored.
    pub fn zscored(&self) -> &[f64] {
        &self.ws().data
    }

    /// Computes one feature, building whatever it needs that isn't built yet.
    pub fn feature(&mut self, feature: Feature) -> f64 {
        self.ws_mut().feature(feature)
    }

    /// Computes `features` in the order given.
    pub fn features(&mut self, features: &[Feature]) -> Vec<f64> {
        let ws = self.ws_mut();
        features
            .iter()
            .map(|&feature| ws.feature(feature))
            .collect()
    }

    /// The 22 catch22 features, in [`Feature::CATCH22`] order.
    pub fn catch22(&mut self) -> [f64; 22] {
        let ws = self.ws_mut();
        Feature::CATCH22.map(|feature| ws.feature(feature))
    }

    /// The catch22 features followed by the mean and standard deviation of
    /// the raw series, in [`Feature::CATCH24`] order.
    pub fn catch24(&mut self) -> [f64; 24] {
        let ws = self.ws_mut();
        Feature::CATCH24.map(|feature| ws.feature(feature))
    }
}

/// Runs `per_series` over every series. With at least as many series as
/// worker threads, each series gets one thread and a workspace that thread
/// keeps. With fewer, `fallback` handles each series in turn and is free to
/// use the idle threads itself.
fn batch<S, T>(
    series: &[S],
    per_series: impl Fn(&mut Catch22<'_>) -> T + Sync,
    fallback: impl Fn(&[f64]) -> T,
) -> Vec<T>
where
    S: AsRef<[f64]> + Sync,
    T: Send,
{
    if series.len() < rayon::current_num_threads() {
        return series.iter().map(|y| fallback(y.as_ref())).collect();
    }
    series
        .par_iter()
        .map_init(Workspace::new, |ws, y| {
            per_series(&mut Catch22::with_workspace(y.as_ref(), ws))
        })
        .collect()
}

/// [`catch22`](super::catch22) for many series at once.
///
/// Returns one row per series, in order, with the features in
/// [`Feature::CATCH22`] order. Each row equals what `catch22` returns for
/// that series.
///
/// Series are spread across rayon's worker threads, one series per thread at
/// a time, and each thread reuses one [`Workspace`]. That scales with the
/// number of cores, where calling `catch22` in a loop spreads only the 22
/// features of one series at a time. The series may have different lengths.
///
/// ```
/// use gannet::transforms::features::catch22::{catch22, catch22_batch};
///
/// let series: Vec<Vec<f64>> = (1..=64)
///     .map(|k| (0..300).map(|i| (i as f64 * 0.05 * k as f64).sin()).collect())
///     .collect();
///
/// let rows = catch22_batch(&series);
/// assert_eq!(rows.len(), 64);
/// assert_eq!(rows[5], catch22(&series[5]));
/// ```
pub fn catch22_batch<S: AsRef<[f64]> + Sync>(series: &[S]) -> Vec<[f64; 22]> {
    batch(series, |c| c.catch22(), super::catch22)
}

/// [`catch24`](super::catch24) for many series at once. See
/// [`catch22_batch`]; rows are in [`Feature::CATCH24`] order.
pub fn catch24_batch<S: AsRef<[f64]> + Sync>(series: &[S]) -> Vec<[f64; 24]> {
    batch(series, |c| c.catch24(), super::catch24)
}

/// A chosen set of features for many series at once.
///
/// Returns one row per series with one value per entry of `features`, in the
/// order given. Only the intermediate results those features need are
/// computed, so a small set costs far less than the full panel.
///
/// ```
/// use gannet::transforms::features::catch22::{features_batch, Feature};
///
/// let series: Vec<Vec<f64>> = (1..=32)
///     .map(|k| (0..300).map(|i| (i as f64 * 0.05 * k as f64).sin()).collect())
///     .collect();
///
/// let rows = features_batch(&series, &[Feature::Trev, Feature::AcfTimescale]);
/// assert_eq!(rows.len(), 32);
/// assert_eq!(rows[0].len(), 2);
/// ```
pub fn features_batch<S: AsRef<[f64]> + Sync>(series: &[S], features: &[Feature]) -> Vec<Vec<f64>> {
    batch(
        series,
        |c| c.features(features),
        |y| Catch22::new(y).features(features),
    )
}
