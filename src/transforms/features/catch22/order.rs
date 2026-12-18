//! Features that depend on the rank of each value: the tercile
//! coarse-graining behind the motif entropy and the transition matrix, and
//! the timing of outliers.
//!
//! None of them needs the series fully sorted. The terciles need a handful
//! of order statistics, which selection finds in linear time. The outlier
//! features sweep a threshold upward in fixed steps, so all that matters
//! about a value is the step at which it drops out, and a counting pass
//! groups the values by that step.

/// Where a quantile falls among `size` sorted values.
#[derive(Copy, Clone, Debug, PartialEq)]
enum QuantilePosition {
    /// Exactly on one order statistic.
    At(usize),
    /// `weight` of the way from one order statistic to the next.
    Between(usize, f64),
}

impl QuantilePosition {
    /// The catch22 quantile rule: value `i` of `size` sits at quantile
    /// `(i + 0.5) / size`, with linear interpolation between neighbours and
    /// the extremes standing in for anything beyond the first and last.
    fn new(size: usize, quantile: f64) -> Self {
        let half_step = 0.5 / size as f64;
        if quantile < half_step {
            return Self::At(0);
        }
        if quantile > 1.0 - half_step {
            return Self::At(size - 1);
        }
        let position = size as f64 * quantile - 0.5;
        let (left, right) = (position.floor() as usize, position.ceil() as usize);
        if left == right {
            Self::At(left)
        } else {
            Self::Between(left, position - left as f64)
        }
    }
}

impl QuantilePosition {
    /// The one or two ranks this position reads.
    fn ranks(self) -> [usize; 2] {
        match self {
            Self::At(rank) => [rank, rank],
            Self::Between(left, _) => [left, left + 1],
        }
    }

    /// The quantile, given a way to look up the value at a rank.
    fn value(self, at: impl Fn(usize) -> f64) -> f64 {
        match self {
            Self::At(rank) => at(rank),
            Self::Between(left, weight) => {
                let (lo, hi) = (at(left), at(left + 1));
                // The neighbours are one rank apart, so the slope is the gap.
                lo + weight * (hi - lo)
            }
        }
    }
}

/// Number of symbols in the coarse-graining.
const GROUPS: usize = 3;

/// The four edges that split a series into three equally filled groups: the
/// minimum less one, the two tercile points, and the maximum. A value `v`
/// belongs to group `g` when `edges[g − 1] < v ≤ edges[g]`.
///
/// `values` is scratch: it holds the series on entry and is reordered.
/// An empty slice gives NaN edges.
pub(crate) fn tercile_edges(values: &mut [f64]) -> [f64; GROUPS + 1] {
    let size = values.len();
    if size == 0 {
        return [f64::NAN; GROUPS + 1];
    }
    let mut positions = [QuantilePosition::At(0); GROUPS + 1];
    let mut ranks = [0usize; 2 * (GROUPS + 1)];
    for (i, position) in positions.iter_mut().enumerate() {
        *position = QuantilePosition::new(size, i as f64 / GROUPS as f64);
        ranks[2 * i..2 * i + 2].copy_from_slice(&position.ranks());
    }
    ranks.sort_unstable();

    // Select the ranks in ascending order. Each selection leaves everything
    // before its rank in place, so the next one only looks at what follows.
    let mut found = [0.0f64; 2 * (GROUPS + 1)];
    let mut settled = 0;
    for (k, &rank) in ranks.iter().enumerate() {
        found[k] = if k > 0 && rank == ranks[k - 1] {
            found[k - 1]
        } else {
            let (_, value, _) =
                values[settled..].select_nth_unstable_by(rank - settled, f64::total_cmp);
            settled = rank;
            *value
        };
    }
    let at = |rank: usize| found[ranks.partition_point(|&r| r < rank)];

    let mut edges = positions.map(|position| position.value(at));
    // Pull the lowest edge down so the minimum lands in the first group.
    edges[0] -= 1.0;
    edges
}

/// Group of `v`: `1..=3`, or `0` if it lies outside every group, which only
/// a NaN does. The edges ascend, so the group is the number of lower edges
/// that `v` clears.
#[inline(always)]
fn group(v: f64, edges: &[f64; GROUPS + 1]) -> usize {
    let cleared = usize::from(v > edges[0]) + usize::from(v > edges[1]) + usize::from(v > edges[2]);
    if v > edges[3] { 0 } else { cleared }
}

/// How often each group is followed by each group, over consecutive values.
fn transition_counts(
    values: impl Iterator<Item = f64>,
    edges: &[f64; GROUPS + 1],
) -> [[u32; GROUPS]; GROUPS] {
    // Row and column 0 collect the pairs that involve a value outside every
    // group. Counting them costs less than a branch to skip them.
    let mut counts = [[0u32; GROUPS + 1]; GROUPS + 1];
    let mut groups = values.map(|v| group(v, edges));
    if let Some(mut from) = groups.next() {
        for to in groups {
            counts[from][to] += 1;
            from = to;
        }
    }
    [1, 2, 3].map(|from| [1, 2, 3].map(|to| counts[from][to]))
}

/// Entropy, in nats, of the distribution of consecutive pairs of symbols
/// when the series is coarse-grained into three equally filled groups.
/// `NaN` for fewer than two points.
///
/// `scratch` is reused for a copy of the series.
pub(crate) fn pair_entropy(x: &[f64], scratch: &mut Vec<f64>) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    scratch.clear();
    scratch.extend_from_slice(x);
    let edges = tercile_edges(scratch);
    let pairs = (x.len() - 1) as f64;
    let counts = transition_counts(x.iter().copied(), &edges);
    let occupied = counts.iter().flatten().filter(|&&n| n > 0).count();
    // Miller–Madow with two fixed three-symbol marginals.
    let correction = occupied.saturating_sub(5) as f64 / (2.0 * pairs);
    correction
        + counts
            .iter()
            .flatten()
            .map(|&count| count as f64 / pairs)
            .filter(|&p| p > 0.0)
            .fold(0.0, |entropy, p| entropy + -p * p.ln())
}

/// Relative bandwidth 1/q, ten lobes per side and a Kaiser window (β=5).
/// Normalize once, then convolve only at retained sample positions.
fn resample(x: &[f64], q: usize) -> Vec<f64> {
    fn i0(t: f64) -> f64 {
        let (mut term, mut sum) = (1.0, 1.0);
        for k in 1..=32 {
            term *= (t / 2.0).powi(2) / (k * k) as f64;
            sum += term;
            if term < sum * 1e-17 {
                break;
            }
        }
        sum
    }
    let radius = 10 * q;
    let peak = i0(5.0);
    let mut weights: Vec<_> = (0..=radius)
        .map(|j| {
            let u = std::f64::consts::PI * (j as f64 / q as f64);
            let sinc = if j == 0 { 1.0 } else { u.sin() / u };
            let r = j as f64 / radius as f64;
            let window = i0(5.0 * (-r).mul_add(r, 1.0).sqrt()) / peak;
            sinc / q as f64 * window
        })
        .collect();
    // Keep the full filter's summation order. Rounding can break a tie
    // at a tercile boundary on periodic data.
    let norm = weights[1..].iter().rev().chain(&weights).sum::<f64>();
    for tap in &mut weights {
        *tap /= norm;
    }
    (0..x.len())
        .step_by(q)
        .map(|center| {
            let start = center.saturating_sub(radius);
            let end = (center + radius + 1).min(x.len());
            let tail = end - (end - start) % 8;
            let mut sum = (start..tail)
                .map(|j| x[j] * weights[center.abs_diff(j)])
                .sum::<f64>();
            for j in tail..end {
                sum = x[j].mul_add(weights[center.abs_diff(j)], sum);
            }
            sum
        })
        .collect()
}

/// Interquartile range with the same centered order statistics as terciles.
pub(crate) fn iqr(values: &mut [f64]) -> f64 {
    let mut quantile = |p| {
        let pos = QuantilePosition::new(values.len(), p);
        let [lo, hi] = pos.ranks();
        let (left, v, _) = values.select_nth_unstable_by(hi, f64::total_cmp);
        pos.value(|i| {
            if i == hi {
                *v
            } else {
                debug_assert_eq!(i, lo);
                left.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            }
        })
    };
    quantile(0.75) - quantile(0.25)
}

/// Spread of the transition probabilities between three equally filled
/// groups, for the series sampled every `stride` points: the summed sample
/// variance of each column of the 3 × 3 transition matrix.
///
/// The stride is capped at N/50. A stride above one uses a low-pass filter.
/// Returns `NaN` for fewer than two points or zero input stride. `scratch` is reused for the samples.
pub(crate) fn transition_spread(x: &[f64], stride: usize, scratch: &mut Vec<f64>) -> f64 {
    let size = x.len();
    if size < 2 || stride == 0 {
        return f64::NAN;
    }
    let q = stride.min(size / 50);
    let filtered;
    let values = if q > 1 {
        filtered = resample(x, q);
        filtered.as_slice()
    } else {
        x
    };
    let samples = values.len();
    scratch.clear();
    scratch.extend_from_slice(values);
    let edges = tercile_edges(scratch);

    let steps = (samples - 1) as f64;
    let probability = transition_counts(values.iter().copied(), &edges)
        .map(|row| row.map(|count| count as f64 / steps));
    (0..GROUPS)
        .map(|col| {
            let column = [
                probability[0][col],
                probability[1][col],
                probability[2][col],
            ];
            let centre = column.iter().sum::<f64>() / GROUPS as f64;
            column
                .iter()
                .map(|p| (p - centre) * (p - centre))
                .sum::<f64>()
                / (GROUPS - 1) as f64
        })
        .fold(0.0, |total, variance| total + variance)
}

/// The two middle values of `values` in sorted order, which are the same
/// value when there is an odd number. `values` is reordered and must not be
/// empty.
fn middle_pair(values: &mut [u32]) -> (u32, u32) {
    let n = values.len();
    let (below, &mut upper, _) = values.select_nth_unstable(n / 2);
    if n % 2 == 1 {
        (upper, upper)
    } else {
        (below.iter().copied().max().unwrap_or(upper), upper)
    }
}

/// Buffers for [`outlier_timing`].
#[derive(Default)]
pub(crate) struct OutlierSweep {
    /// Positions of the points that start above zero, in time order. The
    /// index of a point in this list is its rank.
    members: Vec<u32>,
    /// For each rank, the threshold step at which the point drops out.
    drops_at: Vec<u32>,
    /// `offsets[s]..offsets[s + 1]` indexes the ranks in `by_step` that drop
    /// out at step `s`.
    offsets: Vec<u32>,
    by_step: Vec<u32>,
    /// Surviving ranks as a doubly linked list in time order.
    next: Vec<u32>,
    prev: Vec<u32>,
    /// Twice the median position of the survivors, one entry per threshold.
    medians: Vec<u32>,
}

/// Marks the end of the list.
const NONE: u32 = u32::MAX;

/// Thresholds rise in steps of this many standard deviations.
const THRESHOLD_STEP: f64 = 0.01;

/// The sweep stops once this percentage of the points or fewer is left.
const MIN_PERCENT_LEFT: f64 = 2.0;

/// First threshold index `s` with `s · THRESHOLD_STEP > value`, for a
/// non-negative finite `value`. The division gives a candidate and the
/// products decide, so this agrees with comparing against each threshold in
/// turn.
#[inline(always)]
fn dropout_step(value: f64) -> usize {
    let mut step = ((value / THRESHOLD_STEP) as usize).saturating_add(1);
    while step > 0 && (step - 1) as f64 * THRESHOLD_STEP > value {
        step -= 1;
    }
    while step < usize::MAX && step as f64 * THRESHOLD_STEP <= value {
        step += 1;
    }
    step
}

impl OutlierSweep {
    /// Takes `rank` out of the list. `lower` is the lower median of the
    /// `left` ranks in the list before the removal, and is moved to the
    /// lower median of those that remain.
    #[inline(always)]
    fn remove(&mut self, rank: u32, left: usize, lower: &mut u32) {
        let (before, after) = (self.prev[rank as usize], self.next[rank as usize]);
        if before != NONE {
            self.next[before as usize] = after;
        }
        if after != NONE {
            self.prev[after as usize] = before;
        }
        // The lower median has rank ⌈left / 2⌉ among the survivors. Losing a
        // point from an even count keeps that rank, and from an odd count
        // lowers it by one. Losing a point before the median lowers the
        // median's own rank. Written as selects: which case applies is a
        // coin toss, and a branch would mispredict half the time.
        let median = *lower;
        let (earlier, same) = (rank < median, rank == median);
        *lower = if left.is_multiple_of(2) {
            let moved = if earlier {
                self.next[median as usize]
            } else {
                median
            };
            if same { after } else { moved }
        } else {
            let moved = if earlier {
                median
            } else {
                self.prev[median as usize]
            };
            if same { before } else { moved }
        };
    }
}

/// Timing of the outliers on one side of the series.
///
/// Take the points at or above a threshold, measured in the direction of
/// `sign` (`1.0` for high outliers, `-1.0` for low ones). Find the median of
/// their positions in time and rescale it to `[-1, 1]`, so that 0 is the
/// middle of the series. Raise the threshold from zero in steps of 0.01
/// until only 2 % of the points that started above zero are left. The
/// feature is the median of those rescaled medians. A positive value means
/// the extreme points sit late in the series.
///
/// `peak` is the largest value of `sign · x` and `flat` says whether the
/// series is constant. Returns `NaN` for fewer than two points, or for a
/// series too long or too far from z-scored for the sweep's 32-bit indices,
/// and 0 for a flat series or one whose `peak` is below the first step.
pub(crate) fn outlier_timing(
    x: &[f64],
    sign: f64,
    peak: f64,
    flat: bool,
    sweep: &mut OutlierSweep,
) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    if flat || !peak.is_finite() || peak < THRESHOLD_STEP {
        return 0.0;
    }
    let steps = ((peak / THRESHOLD_STEP) as usize).saturating_add(1);
    // The sweep indexes points and steps with 32 bits. A z-scored series
    // can't get near either limit, so anything past them isn't one.
    if n >= (NONE / 2) as usize || steps >= NONE as usize - 1 {
        return f64::NAN;
    }

    // One pass keeps the points that start above zero and counts how many
    // drop out at each step. Whether a point starts above zero is a coin
    // toss, so nothing here branches on it: every point is written to the
    // next free slot and the slot only advances for the ones that count.
    // A point that outlasts every threshold gets step `steps`, and the count
    // for it, like the count for a point that never started, lands in a
    // spare slot at the end.
    sweep.members.clear();
    sweep.members.resize(n, 0);
    sweep.drops_at.clear();
    sweep.drops_at.resize(n, 0);
    sweep.offsets.clear();
    sweep.offsets.resize(steps + 2, 0);
    let mut started = 0usize;
    for (position, &v) in x.iter().enumerate() {
        let value = sign * v;
        let starts = value >= 0.0;
        let step = dropout_step(value.abs()).min(steps);
        sweep.members[started] = position as u32;
        sweep.drops_at[started] = step as u32;
        sweep.offsets[if starts { step } else { steps } + 1] += 1;
        started += usize::from(starts);
    }
    sweep.offsets[steps + 1] = 0;
    for step in 0..steps {
        sweep.offsets[step + 1] += sweep.offsets[step];
    }

    // Scatter the ranks by step. `offsets[s]` doubles as the write cursor
    // for step `s` and is put back afterwards.
    sweep.by_step.clear();
    sweep.by_step.resize(sweep.offsets[steps] as usize, 0);
    for rank in 0..started {
        let step = sweep.drops_at[rank] as usize;
        if step < steps {
            let cursor = &mut sweep.offsets[step];
            sweep.by_step[*cursor as usize] = rank as u32;
            *cursor += 1;
        }
    }
    sweep.offsets.copy_within(0..steps, 1);
    sweep.offsets[0] = 0;

    // Link the ranks in time order.
    sweep.next.clear();
    sweep.next.extend((1..=started as u32).map(
        |rank| {
            if rank as usize == started { NONE } else { rank }
        },
    ));
    sweep.prev.clear();
    sweep
        .prev
        .extend((0..started as u32).map(|rank| rank.wrapping_sub(1)));

    let percent_each = if started > 0 {
        100.0 / started as f64
    } else {
        0.0
    };
    sweep.medians.clear();
    let mut left = started;
    // Rank ⌈started / 2⌉, counting from one.
    let mut lower = if started > 0 {
        (started.div_ceil(2) - 1) as u32
    } else {
        NONE
    };
    // What the current survivors contribute. Both only change at a step
    // where a point drops out.
    let (mut twice_median, mut enough_left) = (0u32, false);
    for step in 0..steps {
        let (from, to) = (
            sweep.offsets[step] as usize,
            sweep.offsets[step + 1] as usize,
        );
        for i in from..to {
            let rank = sweep.by_step[i];
            sweep.remove(rank, left, &mut lower);
            left -= 1;
        }
        if step == 0 || from != to {
            twice_median = if left == 0 {
                0
            } else {
                // Positions count from one here, as in the reference.
                let low = sweep.members[lower as usize] + 1;
                if left % 2 == 1 {
                    2 * low
                } else {
                    low + sweep.members[sweep.next[lower as usize] as usize] + 1
                }
            };
            enough_left = (left as f64 - 1.0) * percent_each > MIN_PERCENT_LEFT;
        }
        // The share left only falls, so the first step at or under the limit
        // ends the sweep. That step is left out, unless it is the very first.
        if enough_left || step == 0 {
            sweep.medians.push(twice_median);
        }
        if !enough_left {
            break;
        }
    }

    // Rescale a median position to [-1, 1]. With nobody left the reference
    // records 0, which can only be the lone entry of a sweep that stopped at
    // its first step.
    let half = n as f64 / 2.0;
    let centred = |twice_median: u32| {
        if twice_median == 0 {
            0.0
        } else {
            twice_median as f64 / 2.0 / half - 1.0
        }
    };
    // Rescaling preserves order, so the median of the rescaled values comes
    // from the middle of the unscaled ones.
    let (low, high) = middle_pair(&mut sweep.medians);
    if low == high {
        centred(low)
    } else {
        (centred(low) + centred(high)) / 2.0
    }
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

    fn sorted(x: &[f64]) -> Vec<f64> {
        let mut s = x.to_vec();
        s.sort_by(f64::total_cmp);
        s
    }

    /// The quantile rule applied to a fully sorted copy.
    fn quantile_by_sorting(sorted: &[f64], quantile: f64) -> f64 {
        let size = sorted.len();
        let q = 0.5 / size as f64;
        if quantile < q {
            return sorted[0];
        }
        if quantile > 1.0 - q {
            return sorted[size - 1];
        }
        let idx = size as f64 * quantile - 0.5;
        let (left, right) = (idx.floor() as usize, idx.ceil() as usize);
        if left == right {
            return sorted[left];
        }
        sorted[left]
            + (idx - left as f64) * (sorted[right] - sorted[left]) / (right as f64 - left as f64)
    }

    #[test]
    fn tercile_edges_match_a_full_sort() {
        for n in 1..=40usize {
            for seed in 0..6u64 {
                let mut x = noise(n, seed * 100 + n as u64);
                if seed % 2 == 1 {
                    // Heavy ties.
                    x.iter_mut().for_each(|v| *v = (*v * 2.0).round());
                }
                let s = sorted(&x);
                let mut want = [0.0; 4];
                for (i, w) in want.iter_mut().enumerate() {
                    *w = quantile_by_sorting(&s, i as f64 / 3.0);
                }
                want[0] -= 1.0;
                let mut scratch = x.clone();
                assert_eq!(tercile_edges(&mut scratch), want, "n = {n}, seed {seed}");
            }
        }
        assert!(tercile_edges(&mut []).iter().all(|e| e.is_nan()));
    }

    #[test]
    fn every_finite_value_gets_a_group() {
        let x = noise(300, 4);
        let mut scratch = x.clone();
        let edges = tercile_edges(&mut scratch);
        let mut sizes = [0usize; 4];
        for &v in &x {
            sizes[group(v, &edges)] += 1;
        }
        assert_eq!(sizes, [0, 100, 100, 100]);
        assert_eq!(group(f64::NAN, &edges), 0);
    }

    #[test]
    fn pair_entropy_of_simple_patterns() {
        let mut scratch = Vec::new();
        // 0, 1, 2 repeating: only three of the nine pairs ever occur.
        let cycle: Vec<f64> = (0..301).map(|i| (i % 3) as f64).collect();
        let h = pair_entropy(&cycle, &mut scratch);
        assert!((h - 3f64.ln()).abs() < 1e-12, "{h}");
        assert_eq!(pair_entropy(&[1.0, 2.0], &mut scratch), 0.0);
        // Independent draws approach the full ln 9.
        let h = pair_entropy(&noise(20_000, 9), &mut scratch);
        assert!((h - 9f64.ln()).abs() < 0.01, "{h}");
    }

    #[test]
    fn transition_spread_guards_and_a_known_value() {
        let mut scratch = Vec::new();
        let x = noise(50, 2);
        assert!((transition_spread(&x[..2], 1, &mut scratch) - 1.0 / 3.0).abs() < 1e-15);
        assert!(transition_spread(&x, 0, &mut scratch).is_nan());
        assert_eq!(
            transition_spread(&x, 50, &mut scratch),
            transition_spread(&x, 1, &mut scratch)
        );
        // 0, 1, 2 repeating: every group moves to the next with certainty,
        // so each column holds one 1/3 and two zeros.
        let cycle: Vec<f64> = (0..301).map(|i| (i % 3) as f64).collect();
        let got = transition_spread(&cycle, 1, &mut scratch);
        let column_variance = {
            let (p, m) = (1.0f64 / 3.0, 1.0 / 9.0);
            ((p - m) * (p - m) + 2.0 * m * m) / 2.0
        };
        assert!((got - 3.0 * column_variance).abs() < 1e-12, "{got}");
        // A stride of two over a period of two sees a constant.
        let alternating: Vec<f64> = (0..100).map(|i| (i % 2) as f64).collect();
        let _ = transition_spread(&alternating, 2, &mut scratch);
    }

    #[test]
    fn dropout_step_agrees_with_comparing_each_threshold() {
        let mut values = vec![
            0.0, 0.01, 0.02, 0.03, 0.07, 0.29, 0.58, 1.0, 1.15, 2.3, 4.35,
        ];
        values.extend((0..2_000).map(|i| i as f64 * 0.0025));
        values.extend(noise(2_000, 3).iter().map(|v| v.abs()));
        for v in values {
            let want = (0usize..).find(|&s| s as f64 * THRESHOLD_STEP > v).unwrap();
            assert_eq!(dropout_step(v), want, "value {v}");
        }
    }

    /// The feature as the reference defines it: every threshold, a fresh
    /// scan of the series each time.
    fn outlier_timing_by_definition(x: &[f64], sign: f64) -> f64 {
        let n = x.len();
        if n < 2 {
            return f64::NAN;
        }
        let signed: Vec<f64> = x.iter().map(|v| sign * v).collect();
        let peak = signed.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if x.iter().all(|&v| v == x[0]) || peak < THRESHOLD_STEP {
            return 0.0;
        }
        let started = signed.iter().filter(|&&v| v >= 0.0).count();
        let steps = (peak / THRESHOLD_STEP) as usize + 1;
        let (mut gaps, mut percent, mut medians) = (vec![], vec![], vec![]);
        for step in 0..steps {
            let threshold = step as f64 * THRESHOLD_STEP;
            let above: Vec<f64> = (0..n)
                .filter(|&i| signed[i] >= threshold)
                .map(|i| (i + 1) as f64)
                .collect();
            let k = above.len();
            gaps.push(match k {
                0 => 0.0,
                1 => f64::NAN,
                _ => (above[k - 1] - above[0]) / (k - 1) as f64,
            });
            percent.push((k as f64 - 1.0) * 100.0 / started as f64);
            medians.push(match k {
                0 => 0.0,
                _ if k % 2 == 1 => above[k / 2] / (n as f64 / 2.0) - 1.0,
                _ => (above[k / 2 - 1] + above[k / 2]) / 2.0 / (n as f64 / 2.0) - 1.0,
            });
        }
        let last_dense = percent.iter().rposition(|&p| p > 2.0).unwrap_or(0);
        let first_lonely = gaps.iter().position(|g| g.is_nan()).unwrap_or(steps - 1);
        let kept = sorted(&medians[..=last_dense.min(first_lonely)]);
        let k = kept.len();
        if k % 2 == 1 {
            kept[k / 2]
        } else {
            (kept[k / 2 - 1] + kept[k / 2]) / 2.0
        }
    }

    fn timing(x: &[f64], sign: f64, sweep: &mut OutlierSweep) -> f64 {
        let peak = x.iter().map(|v| sign * v).fold(f64::NEG_INFINITY, f64::max);
        let flat = x.iter().all(|&v| v == x[0]);
        outlier_timing(x, sign, peak, flat, sweep)
    }

    #[test]
    fn outlier_timing_matches_the_definition() {
        let mut sweep = OutlierSweep::default();
        let mut cases: Vec<Vec<f64>> = Vec::new();
        for n in [4usize, 5, 6, 7, 8, 9, 10, 13, 25, 64, 200, 1_001] {
            for seed in 0..8u64 {
                let x = noise(n, seed * 1_000 + n as u64);
                // Values that land exactly on thresholds, and many ties.
                cases.push(x.iter().map(|v| (v * 100.0).round() / 100.0).collect());
                cases.push(x.iter().map(|v| (v * 2.0).round()).collect());
                // Late and early outliers.
                cases.push(
                    x.iter()
                        .enumerate()
                        .map(|(i, v)| v * (1.0 + 3.0 * i as f64 / n as f64))
                        .collect(),
                );
                cases.push(
                    x.iter()
                        .enumerate()
                        .map(|(i, v)| v * (n - i) as f64 / n as f64)
                        .collect(),
                );
                cases.push(x);
            }
        }
        cases.push(vec![0.0, 0.0, 0.0, 1.0]);
        cases.push(vec![0.005, 0.0, -0.005, 0.0]);
        cases.push(vec![3.0; 9]);
        cases.push(vec![-1.0, -2.0, -3.0, -4.0]);
        cases.push((0..50).map(|i| i as f64 * 0.01).collect());
        for (k, x) in cases.iter().enumerate() {
            for sign in [1.0, -1.0] {
                let got = timing(x, sign, &mut sweep);
                let want = outlier_timing_by_definition(x, sign);
                assert!(
                    got == want || (got.is_nan() && want.is_nan()),
                    "case {k} (n = {}), sign {sign}: sweep {got}, definition {want}",
                    x.len()
                );
            }
        }
    }

    #[test]
    fn a_peak_past_the_sweep_limit_gives_nan_instead_of_a_panic() {
        let mut sweep = OutlierSweep::default();
        let x = [0.0, 1.0, -1.0, 1e9];
        assert!(timing(&x, 1.0, &mut sweep).is_nan());
    }

    #[test]
    fn outliers_late_in_the_series_give_a_positive_timing() {
        let mut sweep = OutlierSweep::default();
        let mut x = noise(400, 12);
        for v in &mut x[300..] {
            *v *= 4.0;
        }
        assert!(timing(&x, 1.0, &mut sweep) > 0.3);
        assert!(timing(&x, -1.0, &mut sweep) > 0.3);
        x.reverse();
        assert!(timing(&x, 1.0, &mut sweep) < -0.3);
    }

    #[test]
    fn middle_pair_handles_both_parities() {
        assert_eq!(middle_pair(&mut [3]), (3, 3));
        assert_eq!(middle_pair(&mut [3, 1]), (1, 3));
        assert_eq!(middle_pair(&mut [3, 1, 2]), (2, 2));
        assert_eq!(middle_pair(&mut [4, 1, 3, 2]), (2, 3));
        assert_eq!(middle_pair(&mut [5, 5, 5, 5]), (5, 5));
    }
}
