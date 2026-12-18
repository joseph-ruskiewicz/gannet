//! Features that need only the values of the series, read in order: the
//! moments, the histogram modes, the lag-2 mutual information, the first
//! difference statistics, the two longest-stretch features, and the error of
//! a mean-of-three forecast.
//!
//! Sums that decide where a value falls, such as the mean and standard
//! deviation behind the z-score, are taken front to back. A different order
//! would move each z-score by a rounding error, and on regular data (counts,
//! ramps, square waves) that is enough to push a value across a bin edge.

use super::simd;

/// Arithmetic mean, summed front to back. `NaN` for an empty slice.
pub(crate) fn mean(x: &[f64]) -> f64 {
    if x.is_empty() {
        return f64::NAN;
    }
    x.iter().sum::<f64>() / x.len() as f64
}

/// Sample standard deviation (divisor `n − 1`) about `mean`. `NaN` for fewer
/// than two values.
pub(crate) fn sample_std_about(values: impl ExactSizeIterator<Item = f64>, mean: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return f64::NAN;
    }
    let squares: f64 = values.map(|v| (v - mean) * (v - mean)).sum();
    (squares / (n - 1) as f64).sqrt()
}

/// Sample standard deviation (divisor `n − 1`). `NaN` for fewer than two
/// values.
pub(crate) fn sample_std(x: &[f64]) -> f64 {
    sample_std_about(x.iter().copied(), mean(x))
}

/// Smallest and largest finite value, or `None` if there is none.
pub(crate) fn finite_range(x: &[f64]) -> Option<(f64, f64)> {
    let mut finite = x.iter().copied().filter(|v| v.is_finite());
    let first = finite.next()?;
    Some(finite.fold((first, first), |(lo, hi), v| {
        (if v < lo { v } else { lo }, if v > hi { v } else { hi })
    }))
}

/// Mean, minimum, and maximum of a series: what the features below need to
/// know before they look at any value.
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Summary {
    pub(crate) mean: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
}

impl Summary {
    /// Summary of a series with at least one finite value.
    pub(crate) fn of(x: &[f64]) -> Option<Self> {
        let (min, max) = finite_range(x)?;
        Some(Self {
            mean: mean(x),
            min,
            max,
        })
    }
}

/// Bin of `v` among `bins` bins of width `width` starting at `lo`. Values
/// outside the range land in the first or last bin.
#[inline(always)]
pub(crate) fn bin_index(v: f64, lo: f64, width: f64, bins: usize) -> usize {
    // The cast truncates toward zero and saturates, so a negative quotient
    // or a NaN gives bin 0 and an overflow gives the last bin.
    (((v - lo) / width + 1e-6) as usize).min(bins - 1)
}

/// Centre of the fullest bin, averaged over ties.
pub(crate) fn fullest_bin_centre(counts: &[u32], lo: f64, width: f64) -> f64 {
    let top = counts.iter().copied().max().unwrap_or(0);
    let (sum, tied) = counts.iter().enumerate().filter(|&(_, &c)| c == top).fold(
        (0.0, 0u32),
        |(sum, tied), (i, _)| {
            let adjustment = if i + 1 == counts.len() { 0.0 } else { 1e-6 };
            (sum + (lo + width * (i as f64 + 0.5 - adjustment)), tied + 1)
        },
    );
    sum / tied as f64
}

/// Mode of a histogram with `bins` equal-width bins between `min` and `max`.
/// A series with no spread gives 0.
pub(crate) fn histogram_mode(x: &[f64], bins: usize, min: f64, max: f64) -> f64 {
    if max - min == 0.0 {
        return 0.0;
    }
    let width = (max - min) / bins as f64;
    let mut counts = vec![0u32; bins];
    for &v in x {
        counts[bin_index(v, min, width, bins)] += 1;
    }
    fullest_bin_centre(&counts, min, width)
}

const AMI_LAG: usize = 2;
const AMI_BINS: usize = 5;

/// Counts of `(bin of x[t], bin of x[t + 2])` over five equal-width bins
/// spanning a little more than the range of the series.
type JointCounts = [[u32; AMI_BINS]; AMI_BINS];

/// Mutual information, in nats, between two variables with the joint
/// histogram `joint`.
fn mutual_information(joint: &JointCounts) -> f64 {
    let mut rows = [0u32; AMI_BINS];
    let mut cols = [0u32; AMI_BINS];
    for (i, row) in joint.iter().enumerate() {
        for (j, &count) in row.iter().enumerate() {
            rows[i] += count;
            cols[j] += count;
        }
    }
    let pairs = rows.iter().sum::<u32>() as f64;
    let mut information = 0.0;
    for (row, &row_count) in joint.iter().zip(&rows) {
        for (&count, &col_count) in row.iter().zip(&cols) {
            let p_joint = count as f64 / pairs;
            if p_joint > 0.0 {
                let p_row = row_count as f64 / pairs;
                let p_col = col_count as f64 / pairs;
                information += p_joint * (p_joint / (p_row * p_col)).ln();
            }
        }
    }
    let occupied = |v: &[u32]| v.iter().filter(|&&n| n > 0).count() as f64;
    let cells = joint.iter().map(|row| occupied(row)).sum::<f64>();
    information - (cells - occupied(&rows) - occupied(&cols) + 1.0) / (2.0 * pairs)
}

/// Histogram mutual information between the series and itself two steps
/// later.
pub(crate) fn lag2_mutual_information(x: &[f64], min: f64, max: f64) -> f64 {
    if x.len() <= AMI_LAG {
        return f64::NAN;
    }
    if max - min == 0.0 {
        return 0.0;
    }
    let lo = min;
    let width = (max - lo) / AMI_BINS as f64;
    let mut joint = JointCounts::default();
    let mut recent = [0usize; AMI_LAG];
    for (i, &v) in x.iter().enumerate() {
        let bin = bin_index(v, lo, width, AMI_BINS);
        if i >= AMI_LAG {
            joint[recent[i % AMI_LAG]][bin] += 1;
        }
        recent[i % AMI_LAG] = bin;
    }
    mutual_information(&joint)
}

/// First differences larger than this count as a jump. The series is
/// z-scored, so this is in standard deviations.
const JUMP: f64 = 0.04;

/// Mean cubed first difference, and the share of first differences larger
/// than [`JUMP`]. Both `NaN` for fewer than two points.
pub(crate) fn difference_stats(x: &[f64]) -> (f64, f64) {
    if x.len() < 2 {
        return (f64::NAN, f64::NAN);
    }
    let steps = (x.len() - 1) as f64;
    let (cubes, jumps) = simd::diff_cubes_and_jumps(x, JUMP);
    (cubes / steps, jumps as f64 / steps)
}

fn longest_stretch(inside: impl Iterator<Item = bool>) -> usize {
    let mut current = 0;
    inside
        .map(|yes| {
            current = if yes { current + 1 } else { 0 };
            current
        })
        .max()
        .unwrap_or(0)
}

pub(crate) fn longest_stretch_above(x: &[f64], mean: f64) -> f64 {
    longest_stretch(x.iter().map(|&v| v > mean)) as f64
}

pub(crate) fn longest_stretch_decreasing(x: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    longest_stretch(x.windows(2).map(|w| w[1] <= w[0])) as f64
}

pub(crate) fn mean3_forecast_error(x: &[f64]) -> f64 {
    const WINDOW: usize = 3;
    if x.len() <= WINDOW + 1 {
        return f64::NAN;
    }
    // The errors are recomputed for the second pass. That is cheaper than
    // storing them and gives the same numbers.
    let errors = || {
        x.windows(WINDOW + 1)
            .map(|w| w[3] - (w[0] + w[1] + w[2]) / 3.0)
    };
    let centre = errors().sum::<f64>() / errors().len() as f64;
    sample_std_about(errors(), centre)
}

/// The seven features that fall out of the values alone.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Scan {
    pub(crate) mode5: f64,
    pub(crate) mode10: f64,
    pub(crate) ami2: f64,
    pub(crate) trev: f64,
    pub(crate) high_fluctuation: f64,
    pub(crate) stretch_high: f64,
    pub(crate) stretch_decreasing: f64,
}

/// Computes [`Scan`] for a non-empty series with the given summary.
///
/// The three histograms share one pass. Each feature equals what its own
/// function above returns.
pub(crate) fn scan(x: &[f64], summary: Summary) -> Scan {
    let Summary { mean, min, max } = summary;
    let span = max - min;
    let (trev, high_fluctuation) = difference_stats(x);

    let (mode5, mode10, ami2) = if span == 0.0 {
        let ami2 = if x.len() <= AMI_LAG { f64::NAN } else { 0.0 };
        (0.0, 0.0, ami2)
    } else {
        let (width5, width10) = (span / 5.0, span / 10.0);
        let (mut counts5, mut counts10) = ([0u32; 5], [0u32; 10]);
        let mut joint = JointCounts::default();
        let mut recent = [0usize; AMI_LAG];
        for (i, &v) in x.iter().enumerate() {
            let bin = bin_index(v, min, width5, 5);
            counts5[bin] += 1;
            counts10[bin_index(v, min, width10, 10)] += 1;

            if i >= AMI_LAG {
                joint[recent[i % AMI_LAG]][bin] += 1;
            }
            recent[i % AMI_LAG] = bin;
        }
        let ami2 = if x.len() <= AMI_LAG {
            f64::NAN
        } else {
            mutual_information(&joint)
        };
        (
            fullest_bin_centre(&counts5, min, width5),
            fullest_bin_centre(&counts10, min, width10),
            ami2,
        )
    };

    Scan {
        mode5,
        mode10,
        ami2,
        trev,
        high_fluctuation,
        stretch_high: longest_stretch_above(x, mean),
        stretch_decreasing: longest_stretch_decreasing(x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (i as f64 * 0.7).sin() + 0.4 * (i as f64 * 2.3).cos())
            .collect()
    }

    fn same(a: f64, b: f64) -> bool {
        a == b || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn scan_equals_the_separate_functions() {
        for n in [1usize, 2, 3, 4, 5, 9, 50, 333] {
            let x = wave(n);
            let summary = Summary::of(&x).unwrap();
            let got = scan(&x, summary);
            let (trev, jumps) = difference_stats(&x);
            let want = [
                histogram_mode(&x, 5, summary.min, summary.max),
                histogram_mode(&x, 10, summary.min, summary.max),
                lag2_mutual_information(&x, summary.min, summary.max),
                trev,
                jumps,
                longest_stretch_above(&x, summary.mean),
                longest_stretch_decreasing(&x),
            ];
            let got = [
                got.mode5,
                got.mode10,
                got.ami2,
                got.trev,
                got.high_fluctuation,
                got.stretch_high,
                got.stretch_decreasing,
            ];
            for (k, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(same(*g, *w), "n = {n}, feature {k}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn bin_index_clamps_and_truncates() {
        assert_eq!(bin_index(0.0, 0.0, 1.0, 5), 0);
        assert_eq!(bin_index(0.999, 0.0, 1.0, 5), 0);
        assert_eq!(bin_index(1.0, 0.0, 1.0, 5), 1);
        assert_eq!(bin_index(4.999, 0.0, 1.0, 5), 4);
        assert_eq!(bin_index(5.0, 0.0, 1.0, 5), 4);
        assert_eq!(bin_index(1e300, 0.0, 1.0, 5), 4);
        assert_eq!(bin_index(-0.5, 0.0, 1.0, 5), 0);
        assert_eq!(bin_index(-7.0, 0.0, 1.0, 5), 0);
        assert_eq!(bin_index(f64::NAN, 0.0, 1.0, 5), 0);
        assert_eq!(bin_index(f64::INFINITY, 0.0, 1.0, 5), 4);
    }

    #[test]
    fn mode_averages_tied_bins() {
        // Two values in the first bin and two in the last of five.
        let x = [0.0, 0.1, 9.9, 10.0, 5.0];
        assert!((histogram_mode(&x, 5, 0.0, 10.0) - 4.999999).abs() < 1e-12);
        // A flat series has no mode to speak of.
        assert_eq!(histogram_mode(&[2.0; 6], 5, 2.0, 2.0), 0.0);
    }

    #[test]
    fn stretches_follow_the_reference_definition() {
        // Above the mean at positions 1..=4.
        let x = [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        let m = mean(&x);
        assert_eq!(longest_stretch_above(&x, m), 4.0);
        // Decreases at steps 2, 3, 4; steps 1 and 5 end stretches.
        let y = [0.0, 5.0, 4.0, 3.0, 2.0, 6.0, 7.0];
        assert_eq!(longest_stretch_decreasing(&y), 3.0);
        // The final position ends a stretch even when nothing else does.
        let rising_then_flat = [3.0, 2.0, 1.0, 0.0];
        assert_eq!(longest_stretch_decreasing(&rising_then_flat), 3.0);
        assert_eq!(longest_stretch_above(&[1.0], 1.0), 0.0);
        assert!(longest_stretch_decreasing(&[1.0],).is_nan());
        assert_eq!(longest_stretch_decreasing(&[1.0, 2.0]), 0.0);
    }

    #[test]
    fn lag_two_information_includes_finite_sample_correction() {
        // Period two: x[t + 2] == x[t].
        let alternating: Vec<f64> = (0..200).map(|i| (i % 2) as f64).collect();
        let ami = lag2_mutual_information(&alternating, 0.0, 1.0);
        assert!((ami - 2f64.ln() - 0.5 / 198.0).abs() < 1e-12, "{ami}");
        // Blocks of two: x[t + 2] is always the other value.
        let blocks: Vec<f64> = (0..202).map(|i| ((i / 2) % 2) as f64).collect();
        let ami = lag2_mutual_information(&blocks, 0.0, 1.0);
        assert!((ami - 2f64.ln() - 0.5 / 200.0).abs() < 1e-12, "{ami}");
        assert_eq!(lag2_mutual_information(&[1.0, 2.0, 3.0], 1.0, 3.0), 0.0);
        assert_eq!(lag2_mutual_information(&[1.0; 8], 1.0, 1.0), 0.0);
    }

    #[test]
    fn forecast_error_of_a_line_is_zero_and_short_series_have_none() {
        let line: Vec<f64> = (0..20).map(|i| 3.0 + 0.5 * i as f64).collect();
        // Every error is the same (two steps of slope), so their spread is 0.
        assert!(mean3_forecast_error(&line).abs() < 1e-12);
        assert!(mean3_forecast_error(&[1.0, 2.0, 3.0, 4.0]).is_nan());
        let x = wave(40);
        let errors: Vec<f64> = x
            .windows(4)
            .map(|w| w[3] - (w[0] + w[1] + w[2]) / 3.0)
            .collect();
        assert_eq!(mean3_forecast_error(&x), sample_std(&errors));
    }

    #[test]
    fn moments_of_small_inputs() {
        assert!(mean(&[]).is_nan());
        assert_eq!(mean(&[1.0, 2.0, 3.0, 4.0, 5.0]), 3.0);
        assert!(sample_std(&[1.0]).is_nan());
        assert!((sample_std(&[1.0, 2.0, 3.0, 4.0, 5.0]) - 2.5f64.sqrt()).abs() < 1e-15);
        assert_eq!(
            finite_range(&[f64::NAN, 2.0, -1.0, f64::INFINITY]),
            Some((-1.0, 2.0))
        );
        assert_eq!(finite_range(&[f64::NAN]), None);
    }
}
