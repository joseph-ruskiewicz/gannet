//! Fluctuation analysis: how the roughness of the integrated series grows
//! with the length of the window it is measured over.
//!
//! The series is summed into a profile. For each of up to 50 window lengths
//! the profile is cut into whole windows, a straight line is fitted to each,
//! and what is left over is pooled into one fluctuation value. On log-log
//! axes fluctuation against window length is close to a line, or to two
//! lines with a bend between them. Both features report where the bend is,
//! as a fraction of the window lengths. They differ in what "left over"
//! means and in whether the profile uses every point or every second one.
//!
//! v1.0 chooses the earliest split within a relative 1e-9 of the least
//! squared error. Each side needs at least eight points and at least a
//! quarter of the scales, rounded to the nearest integer. Degenerate
//! profiles can still be sensitive to floating-point rounding.

use super::simd;
use rayon::prelude::*;

/// Most window lengths ever tried.
const MAX_SCALES: usize = 50;
/// Shortest window, in points.
const MIN_WINDOW: f64 = 5.0;
/// Fewest window lengths on each side of the bend.
const MIN_SIDE: usize = 8;

/// How the residual of each window's line fit is summarised.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum Residual {
    /// Root mean square of the residuals: detrended fluctuation analysis.
    Energy,
    /// Range of the residuals: rescaled-range analysis.
    Range,
}

/// Window lengths for a series: up to 50 values spaced evenly in the
/// logarithm from 5 to half the length, with repeats removed.
#[derive(Clone, Debug)]
pub(crate) struct Scales {
    windows: [usize; MAX_SCALES],
    len: usize,
}

impl Scales {
    /// `Err` carries the value the feature takes when the series is too
    /// short to give at least sixteen distinct window lengths.
    pub(crate) fn new(size: usize) -> Result<Self, f64> {
        // Half the length is taken as a whole number. Rounding it up instead
        // would let the longest window exceed half the series.
        let (low, high) = (MIN_WINDOW.ln(), ((size / 2) as f64).ln());
        if !high.is_finite() || high <= low {
            return Err(f64::NAN);
        }
        let step = (high - low) / (MAX_SCALES - 1) as f64;
        let mut scales = Self {
            windows: [0; MAX_SCALES],
            len: 0,
        };
        for i in 0..MAX_SCALES {
            let window = (low + i as f64 * step).exp().round() as usize;
            if scales.len == 0 || scales.windows[scales.len - 1] != window {
                scales.windows[scales.len] = window;
                scales.len += 1;
            }
        }
        if scales.len < 2 * MIN_SIDE {
            return Err(f64::NAN);
        }
        Ok(scales)
    }

    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.windows[..self.len]
    }
}

/// Writes the running sum of every `stride`-th point of `x` into `profile`.
/// Returns `false` if fewer than two points take part.
pub(crate) fn profile_into(x: &[f64], stride: usize, profile: &mut Vec<f64>) -> bool {
    let points = x.len().div_ceil(stride);
    if points < 2 {
        return false;
    }
    profile.clear();
    let mut total = 0.0f64;
    profile.extend(
        x.iter()
            .step_by(stride)
            .take(points)
            .enumerate()
            .map(|(i, &v)| {
                // The first value starts the sum, so a leading −0.0 stays −0.0.
                total = if i == 0 { v } else { total + v };
                total
            }),
    );
    true
}

/// Fluctuation of `profile` at one window length.
fn fluctuation(profile: &[f64], window: usize, residual: Residual) -> f64 {
    let windows = profile.len() / window;
    if windows == 0 {
        return 0.0;
    }
    // Least squares of the window against positions 1, 2, …, `window`.
    let w = window as f64;
    let sum_t = w * (w + 1.0) / 2.0;
    let sum_tt = w * (w + 1.0) * (2.0 * w + 1.0) / 6.0;
    let determinant = w * sum_tt - sum_t * sum_t;

    let mut pooled = 0.0;
    for chunk in profile.chunks_exact(window) {
        let (sum_y, sum_ty) = simd::ramp_sums(chunk);
        let (slope, intercept) = if determinant != 0.0 {
            (
                (w * sum_ty - sum_t * sum_y) / determinant,
                (sum_y * sum_tt - sum_t * sum_ty) / determinant,
            )
        } else {
            (0.0, 0.0)
        };
        // A nearly linear integrated window has residuals at round-off
        // scale. Reordering the fit can move the log fluctuation by units.
        if matches!(residual, Residual::Energy)
            && (chunk[window / 2] - (slope * (window / 2 + 1) as f64 + intercept)).abs()
                <= 1e-11 * chunk[window / 2].abs().max(1.0)
            && (chunk[0] - (slope + intercept)).abs() <= 1e-11 * chunk[0].abs().max(1.0)
        {
            let mut sy = 0.0;
            let mut sty = 0.0;
            for (i, &y) in chunk.iter().enumerate() {
                let t = (i + 1) as f64;
                sy += y;
                sty = if i + 1 == window && window % 2 == 1 {
                    t.mul_add(y, sty)
                } else {
                    sty + t * y
                };
            }
            let m = w.mul_add(sty, -sum_t * sy) / determinant;
            let b = sy.mul_add(sum_tt, -sum_t * sty) / determinant;
            for (i, &y) in chunk.iter().enumerate() {
                let r = y - m.mul_add((i + 1) as f64, b);
                pooled += r * r;
            }
            continue;
        }
        pooled += match residual {
            Residual::Energy => simd::detrended_energy(chunk, slope, intercept),
            Residual::Range => {
                let (lo, hi) = simd::detrended_range(chunk, slope, intercept);
                (hi - lo) * (hi - lo)
            }
        };
    }
    match residual {
        Residual::Energy => (pooled / (windows as f64 * w)).sqrt(),
        Residual::Range => (pooled / windows as f64).sqrt(),
    }
}

/// The sums a least-squares line needs, over some run of points.
#[derive(Copy, Clone, Default)]
struct LineSums {
    n: f64,
    x: f64,
    xx: f64,
    xy: f64,
    y: f64,
}

impl LineSums {
    #[inline(always)]
    fn with(self, x: f64, y: f64) -> Self {
        Self {
            n: self.n + 1.0,
            x: self.x + x,
            xx: self.xx + x * x,
            xy: self.xy + x * y,
            y: self.y + y,
        }
    }

    /// Slope and intercept of the least-squares line. Points with no spread
    /// in `x` get the zero line.
    #[inline(always)]
    fn line(self) -> (f64, f64) {
        let determinant = self.n * self.xx - self.x * self.x;
        if determinant == 0.0 {
            (0.0, 0.0)
        } else {
            (
                (self.n * self.xy - self.x * self.y) / determinant,
                (self.y * self.xx - self.x * self.xy) / determinant,
            )
        }
    }
}

/// Sum of squared distances of the points `(xs, ys)` from a
/// line, with the sum split across four lanes like the kernels in
/// [`simd`].
#[inline(always)]
fn distance_from_line(xs: &[f64], ys: &[f64], (slope, intercept): (f64, f64)) -> f64 {
    let mut lanes = [0.0f64; simd::LANES];
    let (bx, x_rest) = xs.as_chunks::<{ simd::LANES }>();
    let (by, y_rest) = ys.as_chunks::<{ simd::LANES }>();
    for (bx, by) in bx.iter().zip(by) {
        for lane in 0..simd::LANES {
            let miss = bx[lane] * slope + intercept - by[lane];
            lanes[lane] += miss * miss;
        }
    }
    let mut total = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    for (x, y) in x_rest.iter().zip(y_rest) {
        let miss = x * slope + intercept - y;
        total += miss * miss;
    }
    total
}

/// The split of a log-log curve into two straight lines with the smallest
/// combined error, with at least [`MIN_SIDE`] points on each side. The two
/// lines share the point at the split, and the first split with the
/// smallest error wins. `None` if no split has a finite error.
///
/// Every split needs the sums for a line through the points before it and
/// another through the points after. Those are running sums from the two
/// ends, so all the fits together cost one pass each way.
fn best_split(xs: &[f64], ys: &[f64]) -> Option<usize> {
    let count = xs.len();
    debug_assert!((2 * MIN_SIDE..=MAX_SCALES).contains(&count));
    // `upto[i]` covers points `..i` and `from[i]` covers points `i..`.
    let mut upto = [LineSums::default(); MAX_SCALES + 1];
    let mut from = [LineSums::default(); MAX_SCALES + 1];
    for i in 0..count {
        upto[i + 1] = upto[i].with(xs[i], ys[i]);
        let j = count - 1 - i;
        from[j] = from[j + 1].with(xs[j], ys[j]);
    }
    let mut errors = [f64::INFINITY; MAX_SCALES];
    let side = MIN_SIDE.max((count + 2) / 4);
    let mut smallest = f64::INFINITY;
    for split in side..=count - side {
        let error = distance_from_line(&xs[..split], &ys[..split], upto[split].line())
            + distance_from_line(&xs[split - 1..], &ys[split - 1..], from[split - 1].line());
        errors[split] = error;
        smallest = smallest.min(error);
    }
    (side..=count - side).find(|&i| errors[i] <= smallest * (1.0 + 1e-9))
}

/// Where the log-log fluctuation curve bends, as a fraction of the window
/// lengths: the split into two straight lines with the smallest combined
/// error, with at least eight lengths on each side.
///
/// `parallel` spreads the window lengths across rayon's workers.
pub(crate) fn bend_position(
    scales: &Scales,
    profile: &[f64],
    residual: Residual,
    parallel: bool,
) -> f64 {
    let windows = scales.as_slice();
    let count = windows.len();
    if count < 2 * MIN_SIDE {
        return 0.0;
    }
    let mut log_window = [0.0f64; MAX_SCALES];
    let mut log_fluct = [0.0f64; MAX_SCALES];
    for (slot, &window) in log_window.iter_mut().zip(windows) {
        *slot = (window as f64).ln();
    }
    if parallel {
        log_fluct[..count]
            .par_iter_mut()
            .zip(windows)
            .for_each(|(slot, &window)| *slot = fluctuation(profile, window, residual).ln());
    } else {
        for (slot, &window) in log_fluct.iter_mut().zip(windows) {
            *slot = fluctuation(profile, window, residual).ln();
        }
    }
    let (log_window, log_fluct) = (&log_window[..count], &log_fluct[..count]);

    // A fluctuation of zero has no logarithm and leaves every error NaN.
    // There is then no split to choose, and the reference reports the first
    // length.
    let bend = best_split(log_window, log_fluct).unwrap_or(MIN_SIDE.max((count + 2) / 4));
    bend as f64 / count as f64
}

/// One fluctuation feature for `x`: profile over every `stride`-th point,
/// then [`bend_position`].
///
/// `NaN` if the profile is too short for sixteen window lengths. `profile` is scratch.
pub(crate) fn bend_feature(
    x: &[f64],
    stride: usize,
    residual: Residual,
    profile: &mut Vec<f64>,
    parallel: bool,
) -> f64 {
    if x.len() < 4 {
        return f64::NAN;
    }
    let scales = match Scales::new(x.len().div_ceil(stride)) {
        Ok(scales) => scales,
        Err(early) => return early,
    };
    if !profile_into(x, stride, profile) {
        return 0.0;
    }
    bend_position(&scales, profile, residual, parallel)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut uniform = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let (a, b) = (uniform().max(1e-300), uniform());
                (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
            })
            .collect()
    }

    #[test]
    fn scales_run_from_five_to_half_the_length_without_repeats() {
        let scales = Scales::new(1_000).unwrap();
        let windows = scales.as_slice();
        assert_eq!(windows.first(), Some(&5));
        assert_eq!(windows.last(), Some(&500));
        assert!(windows.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(windows.len() <= MAX_SCALES);
        // An odd length must not round its half up.
        assert_eq!(Scales::new(5_001).unwrap().as_slice().last(), Some(&2_500));
        // Long series use all fifty.
        assert_eq!(Scales::new(100_000).unwrap().as_slice().len(), 50);
    }

    #[test]
    fn short_series_have_too_few_scales() {
        for size in [0usize, 1, 4, 10, 11, 20, 30] {
            assert!(Scales::new(size).unwrap_err().is_nan());
        }
        // The shortest length with sixteen distinct windows between 5 and n/2.
        let first_ok = (0..200).find(|&n| Scales::new(n).is_ok()).unwrap();
        assert_eq!(Scales::new(first_ok).unwrap().as_slice().len(), 16);
        assert!(Scales::new(first_ok - 1).is_err());
    }

    #[test]
    fn profile_is_a_strided_running_sum() {
        let x = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0];
        let mut profile = Vec::new();
        assert!(profile_into(&x, 1, &mut profile));
        assert_eq!(profile, [1.0, 11.0, 13.0, 33.0, 36.0, 66.0, 70.0]);
        // The final even-indexed sample is included.
        assert!(profile_into(&x, 2, &mut profile));
        assert_eq!(profile, [1.0, 3.0, 6.0, 10.0]);
        assert!(!profile_into(&x[..2], 2, &mut profile));
        assert!(!profile_into(&x[..1], 1, &mut profile));
    }

    /// The fluctuation written out with plain loops.
    fn fluctuation_by_definition(profile: &[f64], window: usize, residual: Residual) -> f64 {
        let windows = profile.len() / window;
        let mut pooled = 0.0;
        for chunk in profile.chunks_exact(window) {
            let n = window as f64;
            let t = |k: usize| (k + 1) as f64;
            let st: f64 = (0..window).map(t).sum();
            let stt: f64 = (0..window).map(|k| t(k) * t(k)).sum();
            let sy: f64 = chunk.iter().sum();
            let sty: f64 = chunk.iter().enumerate().map(|(k, y)| t(k) * y).sum();
            let slope = (n * sty - st * sy) / (n * stt - st * st);
            let intercept = (sy - slope * st) / n;
            let left: Vec<f64> = chunk
                .iter()
                .enumerate()
                .map(|(k, y)| y - (slope * t(k) + intercept))
                .collect();
            pooled += match residual {
                Residual::Energy => left.iter().map(|r| r * r).sum::<f64>(),
                Residual::Range => {
                    let hi = left.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let lo = left.iter().cloned().fold(f64::INFINITY, f64::min);
                    (hi - lo) * (hi - lo)
                }
            };
        }
        match residual {
            Residual::Energy => (pooled / (windows * window) as f64).sqrt(),
            Residual::Range => (pooled / windows as f64).sqrt(),
        }
    }

    #[test]
    fn fluctuation_matches_plain_loops() {
        let mut profile = Vec::new();
        assert!(profile_into(&noise(700, 3), 1, &mut profile));
        for window in [3usize, 5, 6, 7, 8, 9, 13, 50, 349, 350, 700] {
            for residual in [Residual::Energy, Residual::Range] {
                let got = fluctuation(&profile, window, residual);
                let want = fluctuation_by_definition(&profile, window, residual);
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs(),
                    "window {window}, {residual:?}: {got} vs {want}"
                );
            }
        }
        // A window longer than the profile holds nothing.
        assert_eq!(fluctuation(&profile, 701, Residual::Energy), 0.0);
    }

    /// The split search with every line fitted from scratch, front to back.
    fn best_split_by_refitting(xs: &[f64], ys: &[f64]) -> (Option<usize>, Vec<f64>) {
        let fit_error = |xs: &[f64], ys: &[f64]| -> f64 {
            let sums = xs
                .iter()
                .zip(ys)
                .fold(LineSums::default(), |sums, (&x, &y)| sums.with(x, y));
            let (slope, intercept) = sums.line();
            xs.iter()
                .zip(ys)
                .map(|(x, y)| (x * slope + intercept - y).powi(2))
                .sum::<f64>()
        };
        let side = 8.max((xs.len() as f64 * 0.25).round() as usize);
        let errors: Vec<f64> = (side..=xs.len() - side)
            .map(|i| fit_error(&xs[..i], &ys[..i]) + fit_error(&xs[i - 1..], &ys[i - 1..]))
            .collect();
        let smallest = errors.iter().cloned().fold(f64::INFINITY, f64::min);
        let best = errors
            .iter()
            .position(|&e| e <= smallest * (1.0 + 1e-9))
            .map(|i| i + side);
        (best, errors)
    }

    #[test]
    fn a_line_fits_exactly() {
        let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
        let ys = xs.map(|x| 3.0 * x - 2.0);
        let sums = xs
            .iter()
            .zip(&ys)
            .fold(LineSums::default(), |sums, (&x, &y)| sums.with(x, y));
        let (slope, intercept) = sums.line();
        assert!((slope - 3.0).abs() < 1e-12 && (intercept + 2.0).abs() < 1e-12);
        assert!(distance_from_line(&xs, &ys, (slope, intercept)) < 1e-12);
        // One unit off at one point is a distance of one.
        let mut bent = ys;
        bent[2] += 1.0;
        assert!((distance_from_line(&xs, &bent, (3.0, -2.0)) - 1.0).abs() < 1e-12);
        // No spread in x: the zero line.
        let flat = LineSums::default().with(2.0, 1.0).with(2.0, 3.0);
        assert_eq!(flat.line(), (0.0, 0.0));
    }

    #[test]
    fn the_split_search_matches_refitting_every_line() {
        for count in [16usize, 17, 20, 37, 50] {
            for seed in 0..20u64 {
                // Two lines with a bend at a random place, plus noise.
                let bend = 3 + (seed as usize * 7) % (count - 6);
                let wobble = noise(count, seed * 50 + count as u64);
                let xs: Vec<f64> = (0..count).map(|i| 1.6 + 0.18 * i as f64).collect();
                let ys: Vec<f64> = (0..count)
                    .map(|i| {
                        let past = i.saturating_sub(bend) as f64;
                        0.5 * i as f64 - 0.35 * past + 0.05 * wobble[i]
                    })
                    .collect();
                let (want, _) = best_split_by_refitting(&xs, &ys);
                assert_eq!(best_split(&xs, &ys), want, "count {count}, seed {seed}");
            }
        }
    }

    #[test]
    fn a_curve_with_no_logarithm_has_no_split() {
        let xs: Vec<f64> = (0..20).map(|i| i as f64).collect();
        let mut ys = xs.clone();
        ys[7] = f64::NEG_INFINITY;
        assert_eq!(best_split(&xs, &ys), None);
        assert_eq!(best_split_by_refitting(&xs, &ys).0, None);
        ys[7] = f64::NAN;
        assert_eq!(best_split(&xs, &ys), None);
    }

    #[test]
    fn serial_and_parallel_agree_exactly() {
        let x = noise(5_000, 8);
        let mut profile = Vec::new();
        for (stride, residual) in [(1, Residual::Range), (2, Residual::Energy)] {
            let serial = bend_feature(&x, stride, residual, &mut profile, false);
            let parallel = bend_feature(&x, stride, residual, &mut profile, true);
            assert_eq!(serial.to_bits(), parallel.to_bits());
            assert!(serial > 0.0 && serial <= 1.0);
        }
    }

    #[test]
    fn short_inputs_take_the_early_exits() {
        let mut profile = Vec::new();
        assert!(bend_feature(&[1.0, 2.0, 3.0], 1, Residual::Range, &mut profile, false).is_nan());
        let x = noise(20, 1);
        assert!(bend_feature(&x, 1, Residual::Range, &mut profile, false).is_nan());
        assert!(bend_feature(&x, 2, Residual::Energy, &mut profile, false).is_nan());
    }

    #[test]
    fn a_bend_is_found_where_the_scaling_changes() {
        // White noise at short scales riding on a slow wave: the profile is
        // rough over short windows and smooth over long ones.
        let n = 20_000;
        let x: Vec<f64> = noise(n, 5)
            .iter()
            .enumerate()
            .map(|(i, e)| e + 3.0 * (i as f64 * std::f64::consts::TAU / 400.0).sin())
            .collect();
        let mut profile = Vec::new();
        let bend = bend_feature(&x, 1, Residual::Range, &mut profile, false);
        assert!(bend > 0.15 && bend < 0.85, "{bend}");
    }
}
