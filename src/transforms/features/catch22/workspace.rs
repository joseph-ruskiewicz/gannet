//! Evaluating catch22 with shared work: [`Workspace`], [`Catch22`], and the
//! batch entry points.
//!
//! The features fall into five groups by what they read:
//!
//! | group | shared work | features |
//! | --- | --- | --- |
//! | values | one pass over the series | modes, lag-2 mutual information, difference statistics, stretches, forecast error |
//! | ranks | selection and a counting pass | motif entropy, both outlier timings |
//! | spectrum | one forward FFT, one inverse | both Welch summaries, and through the autocorrelation: decay time, first minimum, transition matrix, embedding distance, auto mutual information, difference timescale |
//! | fluctuation | a running sum each | rescaled range, detrended fluctuation |
//! | periodicity | a spline fit and one FFT pair | Wang's periodicity |
//!
//! Each group keeps its own buffers. That gives two things. A [`Catch22`]
//! builds a group's shared work the first time one of its features is asked
//! for, and never if none is. And no group touches another's state, so a
//! long series can run its groups on separate threads.

use super::autocorr;
use super::feature::Feature;
use super::fluctuation::{self, Residual};
use super::order::{self, OutlierSweep};
use super::periodicity;
use super::scan::{self, Scan, Summary};
use super::spectral::{self, Fft};
use crate::transforms::simd_impl::finite_extrema;
use crate::validation::all_finite;
use rayon::prelude::*;
use std::fmt;

/// The z-scored series and what is known about it up front.
struct Series {
    z: Vec<f64>,
    raw_mean: f64,
    raw_std: f64,
    /// Mean, minimum, and maximum of `z`.
    summary: Summary,
}

/// Buffers for the features that read ranks.
#[derive(Default)]
struct Ranks {
    scratch: Vec<f64>,
    /// One sweep per side, so the two outlier timings can run together.
    high: OutlierSweep,
    low: OutlierSweep,
}

/// Timing of the high outliers (`sign = 1.0`) or the low ones (`-1.0`).
fn outlier_timing(x: &[f64], summary: Summary, sign: f64, sweep: &mut OutlierSweep) -> f64 {
    let peak = if sign > 0.0 {
        summary.max
    } else {
        -summary.min
    };
    order::outlier_timing(x, sign, peak, summary.min == summary.max, sweep)
}

/// How much of the spectral group is built for the loaded series.
#[derive(Copy, Clone, PartialEq, PartialOrd)]
enum Built {
    Nothing,
    Power,
    Autocorrelation,
}

/// The power spectrum, the autocorrelation, and the features read from
/// either.
pub(super) struct Correlation {
    fft: Fft,
    /// `|FFT|²` of the centred series at [`spectral::padded_len`].
    power: Vec<f64>,
    power_ok: bool,
    acf: Vec<f64>,
    /// Autocovariance at lag zero: `acf[lag] · scale` is the lagged product
    /// sum of the centred series.
    scale: f64,
    /// First lag at which `acf` is zero or negative.
    first_zero: usize,
    built: Built,
    /// Samples for the transition matrix, and first differences on the rare
    /// path that transforms them.
    scratch: Vec<f64>,
    /// Embedding distances.
    distances: Vec<f64>,
    /// Spectrum of the first differences, on that same rare path.
    spare_power: Vec<f64>,
}

impl Correlation {
    pub(super) fn new() -> Self {
        Self {
            fft: Fft::new(),
            power: Vec::new(),
            power_ok: false,
            acf: Vec::new(),
            scale: 0.0,
            first_zero: 0,
            built: Built::Nothing,
            scratch: Vec::new(),
            distances: Vec::new(),
            spare_power: Vec::new(),
        }
    }

    fn power(&mut self, x: &[f64], summary: Summary) {
        if self.built >= Built::Power {
            return;
        }
        let len = spectral::padded_len(x.len());
        self.power_ok = self
            .fft
            .power_spectrum(x, summary.mean, len, &mut self.power);
        self.built = Built::Power;
    }

    fn autocorrelation(&mut self, x: &[f64], summary: Summary) {
        if self.built >= Built::Autocorrelation {
            return;
        }
        self.power(x, summary);
        self.scale = spectral::autocorrelation_from_power(
            &mut self.fft,
            x.len(),
            &self.power,
            self.power_ok,
            &mut self.acf,
        );
        spectral::resolve_ties(x, summary.mean, &mut self.acf);
        self.first_zero = autocorr::first_nonpositive(&self.acf);
        self.built = Built::Autocorrelation;
    }

    fn welch_low_band_area(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.power(x, summary);
        if x.len() < 3 || !self.power_ok {
            return f64::NAN;
        }
        spectral::welch_low_band_area(&self.power, x.len())
    }

    fn welch_centroid(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.power(x, summary);
        if x.len() < 3 || !self.power_ok {
            return f64::NAN;
        }
        spectral::welch_centroid(&self.power, x)
    }

    fn decay_time(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.autocorrelation(x, summary);
        autocorr::decay_time(&self.acf)
    }

    fn first_minimum(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.autocorrelation(x, summary);
        autocorr::first_minimum(&self.acf)
    }

    fn transition_spread(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.autocorrelation(x, summary);
        order::transition_spread(x, autocorr::first_negative(&self.acf), &mut self.scratch)
    }

    fn embedding_distance(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.autocorrelation(x, summary);
        autocorr::embedding_distance_fit(x, self.first_zero, &mut self.distances)
    }

    /// [`Correlation::transition_spread`] and
    /// [`Correlation::embedding_distance`] side by side.
    fn transition_and_embedding(&mut self, x: &[f64], summary: Summary) -> (f64, f64) {
        self.autocorrelation(x, summary);
        let first_zero = self.first_zero;
        let stride = autocorr::first_negative(&self.acf);
        let (scratch, distances) = (&mut self.scratch, &mut self.distances);
        rayon::join(
            || order::transition_spread(x, stride, scratch),
            || autocorr::embedding_distance_fit(x, first_zero, distances),
        )
    }

    fn ami_first_minimum(&mut self, x: &[f64], summary: Summary) -> f64 {
        self.autocorrelation(x, summary);
        let sums = autocorr::EdgeSums::new(x);
        autocorr::ami_first_minimum_from_acf(x.len(), &self.acf, self.scale, &sums)
            .unwrap_or_else(|| autocorr::ami_first_minimum_direct(x, &sums))
    }

    /// Ratio of the first zero of the differences' autocorrelation to that
    /// of the series. A mean-of-one forecast predicts the previous value, so
    /// its residuals are the first differences.
    pub(super) fn difference_timescale(&mut self, x: &[f64], summary: Summary) -> f64 {
        if x.len() < 3 {
            return f64::NAN;
        }
        self.autocorrelation(x, summary);
        if self.first_zero == 0 {
            return f64::NAN;
        }
        let zero = autocorr::difference_first_nonpositive(x, &self.acf, self.scale, summary.mean)
            .unwrap_or_else(|| {
                self.scratch.clear();
                self.scratch.extend(x.windows(2).map(|w| w[1] - w[0]));
                autocorr::first_nonpositive_by_fft(
                    &mut self.fft,
                    &self.scratch,
                    &mut self.spare_power,
                )
            });
        zero / autocorr::crossing(&self.acf, 0.0)
    }

    fn release(&mut self) {
        self.fft.release();
        self.power = Vec::new();
        self.acf = Vec::new();
        self.scratch = Vec::new();
        self.distances = Vec::new();
        self.spare_power = Vec::new();
    }
}

/// Buffers for Wang's periodicity.
struct Periodicity {
    fft: Fft,
    residuals: Vec<f64>,
    power: Vec<f64>,
}

impl Periodicity {
    fn new() -> Self {
        Self {
            fft: Fft::new(),
            residuals: Vec::new(),
            power: Vec::new(),
        }
    }

    fn first_peak_lag(&mut self, x: &[f64]) -> f64 {
        if !periodicity::detrend_into(x, &mut self.residuals) {
            return 0.0;
        }
        periodicity::first_peak_lag(&self.residuals, &mut self.fft, &mut self.power)
    }

    fn release(&mut self) {
        self.fft.release();
        self.residuals = Vec::new();
        self.power = Vec::new();
    }
}

const ALL_KNOWN: u32 = (1 << 24) - 1;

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
    series: Series,
    ranks: Ranks,
    correlation: Correlation,
    periodicity: Periodicity,
    /// Running sum of the series, for the rescaled-range feature.
    profile: Vec<f64>,
    /// Running sum of every second point, for detrended fluctuation.
    half_profile: Vec<f64>,
    /// Feature values found so far for the loaded series, in
    /// [`Feature::CATCH24`] order, and a bit per feature saying which.
    values: [f64; 24],
    known: u32,
}

impl Default for Workspace {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for Workspace {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.debug_struct("Workspace")
            .field("len", &self.series.z.len())
            .field("capacity", &self.series.z.capacity())
            .finish_non_exhaustive()
    }
}

impl Workspace {
    /// An empty workspace. It allocates on first use.
    pub fn new() -> Self {
        Self {
            series: Series {
                z: Vec::new(),
                raw_mean: f64::NAN,
                raw_std: f64::NAN,
                summary: Summary {
                    mean: f64::NAN,
                    min: f64::NAN,
                    max: f64::NAN,
                },
            },
            ranks: Ranks::default(),
            correlation: Correlation::new(),
            periodicity: Periodicity::new(),
            profile: Vec::new(),
            half_profile: Vec::new(),
            values: [f64::NAN; 24],
            known: 0,
        }
    }

    /// Frees the buffers and keeps the FFT plans.
    pub(super) fn release_buffers(&mut self) {
        self.series.z = Vec::new();
        self.ranks = Ranks::default();
        self.correlation.release();
        self.periodicity.release();
        self.profile = Vec::new();
        self.half_profile = Vec::new();
        self.known = 0;
    }

    pub(super) fn load(&mut self, y: &[f64]) {
        let series = &mut self.series;
        series.raw_mean = scan::mean(y);
        series.raw_std = scan::sample_std_about(y.iter().copied(), series.raw_mean);
        series.z.clear();
        self.correlation.built = Built::Nothing;
        self.values = [f64::NAN; 24];
        self.values[Feature::Mean.index()] = series.raw_mean;
        self.values[Feature::SpreadStd.index()] = series.raw_std;

        if y.is_empty() || !all_finite(y) {
            self.values.fill(f64::NAN);
            series.raw_mean = f64::NAN;
            series.raw_std = f64::NAN;
            self.known = ALL_KNOWN;
            return;
        }
        let (lo, hi) = finite_extrema(y);
        if lo == hi || !series.raw_std.is_finite() || series.raw_std == 0.0 {
            for feature in Feature::CATCH22 {
                self.values[feature.index()] = feature.masked(f64::NAN, y.len());
            }
            self.known = ALL_KNOWN;
            return;
        }
        self.known = (1 << Feature::Mean.index()) | (1 << Feature::SpreadStd.index());

        // Every feature but the two above reads the z-scored series (sample
        // standard deviation, divisor n − 1).
        let (centre, spread) = (series.raw_mean, series.raw_std);
        series.z.extend(y.iter().map(|v| (v - centre) / spread));
        // Subtracting and dividing by a positive number both preserve order,
        // rounding included, so the extremes of `z` are the z-scores of the
        // extremes of `y`.
        series.summary = Summary {
            mean: scan::mean(&series.z),
            min: (lo - centre) / spread,
            max: (hi - centre) / spread,
        };
    }

    #[inline]
    fn set(&mut self, feature: Feature, value: f64) {
        self.values[feature.index()] = feature.masked(value, self.series.z.len());
        self.known |= 1 << feature.index();
    }

    fn set_scan(&mut self, scan: Scan) {
        self.set(Feature::Mode5, scan.mode5);
        self.set(Feature::Mode10, scan.mode10);
        self.set(Feature::Ami2, scan.ami2);
        self.set(Feature::Trev, scan.trev);
        self.set(Feature::HighFluctuation, scan.high_fluctuation);
        self.set(Feature::StretchHigh, scan.stretch_high);
        self.set(Feature::StretchDecreasing, scan.stretch_decreasing);
    }

    /// One feature of the loaded series, computed at most once.
    pub(super) fn feature(&mut self, feature: Feature) -> f64 {
        if self.known & (1 << feature.index()) == 0 {
            self.compute(feature);
        }
        self.values[feature.index()]
    }

    fn compute(&mut self, feature: Feature) {
        let x = self.series.z.as_slice();
        let summary = self.series.summary;
        let (ranks, correlation) = (&mut self.ranks, &mut self.correlation);
        let value = match feature {
            Feature::Mode5
            | Feature::Mode10
            | Feature::Ami2
            | Feature::Trev
            | Feature::HighFluctuation
            | Feature::StretchHigh
            | Feature::StretchDecreasing => {
                let scan = scan::scan(x, summary);
                return self.set_scan(scan);
            }
            Feature::ForecastError => scan::mean3_forecast_error(x),
            Feature::OutlierTimingPos => outlier_timing(x, summary, 1.0, &mut ranks.high),
            Feature::OutlierTimingNeg => outlier_timing(x, summary, -1.0, &mut ranks.low),
            Feature::EntropyPairs => order::pair_entropy(x, &mut ranks.scratch),

            Feature::WelchLowBandArea => correlation.welch_low_band_area(x, summary),
            Feature::WelchCentroid => correlation.welch_centroid(x, summary),
            Feature::AcfTimescale => correlation.decay_time(x, summary),
            Feature::AcfFirstMin => correlation.first_minimum(x, summary),
            Feature::TransitionMatrix => correlation.transition_spread(x, summary),
            Feature::EmbeddingDist => correlation.embedding_distance(x, summary),
            Feature::AmiTimescale => correlation.ami_first_minimum(x, summary),
            Feature::WhitenTimescale => correlation.difference_timescale(x, summary),

            Feature::Periodicity => self.periodicity.first_peak_lag(x),
            Feature::RsRange => {
                fluctuation::bend_feature(x, 1, Residual::Range, &mut self.profile, false)
            }
            Feature::Dfa => {
                fluctuation::bend_feature(x, 2, Residual::Energy, &mut self.half_profile, false)
            }
            // Set when the series was loaded.
            Feature::Mean | Feature::SpreadStd => return,
        };
        self.set(feature, value);
    }

    /// Every feature still missing, with the groups on separate threads.
    /// Same values as asking for them one at a time.
    fn compute_all_in_parallel(&mut self) {
        if self.known == ALL_KNOWN {
            return;
        }
        let x = self.series.z.as_slice();
        let summary = self.series.summary;
        let (correlation, periodic) = (&mut self.correlation, &mut self.periodicity);
        let (profile, half_profile) = (&mut self.profile, &mut self.half_profile);
        let Ranks { scratch, high, low } = &mut self.ranks;

        // Seven tasks of roughly even size. The spectrum task is the longest
        // chain, since nothing that reads the autocorrelation can start
        // before both transforms are done.
        let values = move || {
            (
                scan::scan(x, summary),
                scan::mean3_forecast_error(x),
                order::pair_entropy(x, scratch),
            )
        };
        let outliers = move || {
            rayon::join(
                || outlier_timing(x, summary, 1.0, high),
                || outlier_timing(x, summary, -1.0, low),
            )
        };
        let spectrum = move || {
            let (transition, embedding) = correlation.transition_and_embedding(x, summary);
            [
                (Feature::TransitionMatrix, transition),
                (Feature::EmbeddingDist, embedding),
                (
                    Feature::WelchLowBandArea,
                    correlation.welch_low_band_area(x, summary),
                ),
                (
                    Feature::WelchCentroid,
                    correlation.welch_centroid(x, summary),
                ),
                (Feature::AcfTimescale, correlation.decay_time(x, summary)),
                (Feature::AcfFirstMin, correlation.first_minimum(x, summary)),
                (
                    Feature::AmiTimescale,
                    correlation.ami_first_minimum(x, summary),
                ),
                (
                    Feature::WhitenTimescale,
                    correlation.difference_timescale(x, summary),
                ),
            ]
        };
        let period = move || periodic.first_peak_lag(x);
        let rescaled = move || fluctuation::bend_feature(x, 1, Residual::Range, profile, true);
        let detrended =
            move || fluctuation::bend_feature(x, 2, Residual::Energy, half_profile, true);

        let ((spectrum, period), (((scan, forecast, entropy), (late_high, late_low)), (rs, dfa))) =
            rayon::join(
                || rayon::join(spectrum, period),
                || {
                    rayon::join(
                        || rayon::join(values, outliers),
                        || rayon::join(rescaled, detrended),
                    )
                },
            );

        self.set_scan(scan);
        self.set(Feature::ForecastError, forecast);
        self.set(Feature::EntropyPairs, entropy);
        self.set(Feature::OutlierTimingPos, late_high);
        self.set(Feature::OutlierTimingNeg, late_low);
        for (feature, value) in spectrum {
            self.set(feature, value);
        }
        self.set(Feature::Periodicity, period);
        self.set(Feature::RsRange, rs);
        self.set(Feature::Dfa, dfa);
    }

    /// The full catch24 panel of the loaded series. `parallel` runs the
    /// feature groups on rayon's workers.
    pub(super) fn panel(&mut self, parallel: bool) -> [f64; 24] {
        if parallel {
            self.compute_all_in_parallel();
        }
        Feature::CATCH24.map(|feature| self.feature(feature))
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
/// [`catch22`](super::catch22) spreads the work across threads.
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
        self.ws().series.z.len()
    }

    /// Whether [`Catch22::len`] is zero.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Mean of the raw series. Same as [`Feature::Mean`].
    pub fn mean(&self) -> f64 {
        self.ws().series.raw_mean
    }

    /// Sample standard deviation of the raw series. Same as
    /// [`Feature::SpreadStd`].
    pub fn std(&self) -> f64 {
        self.ws().series.raw_std
    }

    /// The z-scored series the features are computed from. Empty when the
    /// series could not be z-scored.
    pub fn zscored(&self) -> &[f64] {
        &self.ws().series.z
    }

    /// Computes one feature, building whatever it needs that isn't built
    /// yet. Asking again returns the stored value.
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
        self.ws_mut().panel(false)
    }

    /// [`Catch22::catch22`] with the feature groups spread across rayon's
    /// workers. The values are the same.
    ///
    /// This pays from about a thousand points. It is what the free function
    /// [`catch22`](super::catch22) does for a long series, with a workspace
    /// you keep.
    ///
    /// ```
    /// use gannet::transforms::features::catch22::{Catch22, Workspace};
    ///
    /// let y: Vec<f64> = (0..20_000).map(|i| (i as f64 * 0.01).sin()).collect();
    /// let mut ws = Workspace::new();
    /// let panel = Catch22::with_workspace(&y, &mut ws).par_catch22();
    /// assert_eq!(panel, Catch22::new(&y).catch22());
    /// ```
    pub fn par_catch22(&mut self) -> [f64; 22] {
        let all = self.ws_mut().panel(true);
        Feature::CATCH22.map(|feature| all[feature.index()])
    }

    /// [`Catch22::catch24`] with the feature groups spread across rayon's
    /// workers. See [`Catch22::par_catch22`].
    pub fn par_catch24(&mut self) -> [f64; 24] {
        self.ws_mut().panel(true)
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
/// number of cores, where calling `catch22` in a loop spreads only the
/// feature groups of one series at a time. The series may have different
/// lengths.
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
/// order given. Only the shared work those features need is done, so a small
/// set costs far less than the full panel.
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
