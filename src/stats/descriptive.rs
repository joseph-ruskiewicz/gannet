//! Descriptive statistics: moments, quantiles, and rolling-window
//! versions of the common summaries.
//!
//! The whole-series functions return `NaN` when the answer is undefined
//! (an empty series, too few points, no variance) and let `NaN` in the
//! input flow through to the output. Their `try_*` counterparts return a
//! [`DescriptiveError`] that identifies empty or non-finite input and
//! other undefined cases. The rolling functions return one value per
//! input point, with `NaN` until the first full window.

use crate::error::DescriptiveError;

/// Arithmetic mean. `NaN` for an empty series.
///
/// Use [`try_mean`] to receive an error for empty or non-finite input.
///
/// ```
/// use gannet::stats::mean;
///
/// assert_eq!(mean(&[1.0, 2.0, 6.0]), 3.0);
/// ```
pub fn mean(y: &[f64]) -> f64 {
    if y.is_empty() {
        return f64::NAN;
    }
    crate::linalg::sum_map(y, |v| v) / y.len() as f64
}

/// Checked arithmetic mean. Rejects empty or non-finite input and non-finite results.
pub fn try_mean(y: &[f64]) -> Result<f64, DescriptiveError> {
    check_finite_nonempty(y)?;
    finite_result(y.iter().sum::<f64>() / y.len() as f64)
}

/// Variance with `ddof` delta degrees of freedom: the sum of squared
/// deviations from the mean, divided by `n − ddof`.
///
/// Pass `1` for the usual sample variance (R's `var`, pandas' default)
/// and `0` for the population variance (NumPy's default). `NaN` when the
/// series has `ddof` points or fewer.
///
/// ```
/// use gannet::stats::variance;
///
/// let y = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
/// assert_eq!(variance(&y, 0), 4.0);
/// assert!((variance(&y, 1) - 32.0 / 7.0).abs() < 1e-12);
/// ```
pub fn variance(y: &[f64], ddof: usize) -> f64 {
    let n = y.len();
    if n <= ddof {
        return f64::NAN;
    }
    let m = mean(y);
    let ss: f64 = y.iter().map(|v| (v - m) * (v - m)).sum();
    ss / (n - ddof) as f64
}

/// Checked variance. Returns an error for insufficient or non-finite input.
pub fn try_variance(y: &[f64], ddof: usize) -> Result<f64, DescriptiveError> {
    check_finite_nonempty(y)?;
    if y.len() <= ddof {
        return Err(DescriptiveError::InsufficientObservations {
            n: y.len(),
            min: ddof.saturating_add(1),
        });
    }
    let m = mean(y);
    let ss: f64 = y.iter().map(|v| (v - m) * (v - m)).sum();
    finite_result(ss / (y.len() - ddof) as f64)
}

/// Standard deviation: the square root of [`variance`] with the same
/// `ddof`.
///
/// ```
/// use gannet::stats::std_dev;
///
/// assert_eq!(std_dev(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0], 0), 2.0);
/// ```
pub fn std_dev(y: &[f64], ddof: usize) -> f64 {
    variance(y, ddof).sqrt()
}

/// Checked standard deviation, the square root of [`try_variance`].
pub fn try_std_dev(y: &[f64], ddof: usize) -> Result<f64, DescriptiveError> {
    finite_result(try_variance(y, ddof)?.sqrt())
}

/// Central moments 2, 3, and 4 about the mean, each divided by `n`.
fn central_moments(y: &[f64]) -> (f64, f64, f64) {
    let n = y.len() as f64;
    let m = mean(y);
    // Four lanes per moment, so the sums vectorise.
    let (mut m2, mut m3, mut m4) = ([0.0f64; 4], [0.0f64; 4], [0.0f64; 4]);
    let (chunks, rest) = y.as_chunks::<4>();
    for c in chunks {
        for i in 0..4 {
            let d = c[i] - m;
            let d2 = d * d;
            m2[i] += d2;
            m3[i] += d2 * d;
            m4[i] += d2 * d2;
        }
    }
    let fold = |a: [f64; 4]| (a[0] + a[2]) + (a[1] + a[3]);
    let (mut m2, mut m3, mut m4) = (fold(m2), fold(m3), fold(m4));
    for v in rest {
        let d = v - m;
        let d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    (m2 / n, m3 / n, m4 / n)
}

/// Skewness: the third standardized moment, `m₃ / m₂^1.5`.
///
/// Zero for a symmetric series, positive when the long tail is on the
/// right. This is the plain moment estimator with no small-sample
/// correction, the one `scipy.stats.skew` returns by default. `NaN` for
/// an empty or constant series.
///
/// ```
/// use gannet::stats::skewness;
///
/// assert_eq!(skewness(&[1.0, 2.0, 3.0, 4.0, 5.0]), 0.0);
/// assert!(skewness(&[1.0, 1.0, 1.0, 10.0]) > 0.0);
/// ```
pub fn skewness(y: &[f64]) -> f64 {
    if y.is_empty() {
        return f64::NAN;
    }
    let (m2, m3, _) = central_moments(y);
    if m2 <= 0.0 || m2.is_nan() {
        return f64::NAN;
    }
    m3 / (m2 * m2.sqrt())
}

/// Checked skewness. Returns an error for empty, non-finite, or constant input.
pub fn try_skewness(y: &[f64]) -> Result<f64, DescriptiveError> {
    check_finite_nonempty(y)?;
    let (m2, m3, _) = central_moments(y);
    if !m2.is_finite() || !m3.is_finite() {
        return Err(DescriptiveError::NonFiniteResult);
    }
    if m2 == 0.0 {
        return Err(DescriptiveError::ZeroVariance);
    }
    finite_result(m3 / (m2 * m2.sqrt()))
}

/// Excess kurtosis: the fourth standardized moment minus three,
/// `m₄ / m₂² − 3`.
///
/// Zero for a normal distribution, positive for heavier tails. This is
/// the plain moment estimator with no small-sample correction, the one
/// `scipy.stats.kurtosis` returns by default. Add `3` for the raw
/// (Pearson) kurtosis. `NaN` for an empty or constant series.
///
/// ```
/// use gannet::stats::kurtosis;
///
/// // A two-point distribution has the lowest kurtosis there is.
/// assert_eq!(kurtosis(&[-1.0, 1.0, -1.0, 1.0]), -2.0);
/// ```
pub fn kurtosis(y: &[f64]) -> f64 {
    if y.is_empty() {
        return f64::NAN;
    }
    let (m2, _, m4) = central_moments(y);
    if m2 <= 0.0 || m2.is_nan() {
        return f64::NAN;
    }
    m4 / (m2 * m2) - 3.0
}

/// Checked excess kurtosis. Returns an error for empty, non-finite, or constant input.
pub fn try_kurtosis(y: &[f64]) -> Result<f64, DescriptiveError> {
    check_finite_nonempty(y)?;
    let (m2, _, m4) = central_moments(y);
    if !m2.is_finite() || !m4.is_finite() {
        return Err(DescriptiveError::NonFiniteResult);
    }
    if m2 == 0.0 {
        return Err(DescriptiveError::ZeroVariance);
    }
    finite_result(m4 / (m2 * m2) - 3.0)
}

/// The `q`-quantile of a series, with `q` in `[0, 1]`.
///
/// Uses linear interpolation between the two nearest order statistics:
/// NumPy's default and R's `type = 7`. `quantile(y, 0.5)` is the median.
///
/// `NaN` if the series is empty, holds a `NaN`, or `q` is outside
/// `[0, 1]`. This sorts a copy of the series on every call. For several
/// quantiles of one series, [`quantiles`] sorts once.
///
/// ```
/// use gannet::stats::quantile;
///
/// let y = [3.0, 1.0, 4.0, 2.0];
/// assert_eq!(quantile(&y, 0.5), 2.5);
/// assert_eq!(quantile(&y, 1.0), 4.0);
/// ```
pub fn quantile(y: &[f64], q: f64) -> f64 {
    quantiles(y, &[q])[0]
}

/// Checked `q`-quantile. Rejects empty/non-finite input and invalid `q`.
pub fn try_quantile(y: &[f64], q: f64) -> Result<f64, DescriptiveError> {
    Ok(try_quantiles(y, &[q])?[0])
}

/// Several quantiles of one series: `quantile(y, q)` for each `q` in
/// `qs`, in the order given, with one sort.
///
/// ```
/// use gannet::stats::quantiles;
///
/// let y = [3.0, 1.0, 4.0, 2.0, 5.0];
/// assert_eq!(quantiles(&y, &[0.0, 0.25, 0.5, 1.0]), vec![1.0, 2.0, 3.0, 5.0]);
/// ```
pub fn quantiles(y: &[f64], qs: &[f64]) -> Vec<f64> {
    if y.is_empty() || y.iter().any(|v| v.is_nan()) {
        return vec![f64::NAN; qs.len()];
    }
    let sorted = order_for_quantiles(y, qs);
    qs.iter().map(|&q| quantile_sorted(&sorted, q)).collect()
}

/// Checked quantiles with one sort. Rejects empty/non-finite input and invalid levels.
pub fn try_quantiles(y: &[f64], qs: &[f64]) -> Result<Vec<f64>, DescriptiveError> {
    check_finite_nonempty(y)?;
    if let Some(&q) = qs.iter().find(|&&q| !(0.0..=1.0).contains(&q)) {
        return Err(DescriptiveError::InvalidQuantile(q));
    }
    let sorted = order_for_quantiles(y, qs);
    let values: Vec<f64> = qs.iter().map(|&q| quantile_sorted(&sorted, q)).collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(DescriptiveError::NonFiniteResult);
    }
    Ok(values)
}

/// Median: the 0.5 [`quantile`].
///
/// ```
/// use gannet::stats::median;
///
/// assert_eq!(median(&[5.0, 1.0, 3.0]), 3.0);
/// ```
pub fn median(y: &[f64]) -> f64 {
    quantile(y, 0.5)
}

/// Checked median, the checked 0.5-quantile.
pub fn try_median(y: &[f64]) -> Result<f64, DescriptiveError> {
    try_quantile(y, 0.5)
}

fn check_finite_nonempty(y: &[f64]) -> Result<(), DescriptiveError> {
    if y.is_empty() {
        return Err(DescriptiveError::EmptyInput);
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(DescriptiveError::NonFiniteInput);
    }
    Ok(())
}

fn finite_result(value: f64) -> Result<f64, DescriptiveError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DescriptiveError::NonFiniteResult)
    }
}

/// A copy of `y` ordered well enough for [`quantile_sorted`] to read
/// the quantiles `qs` from it.
///
/// A few quantiles need only a few order statistics, and selecting
/// those is `O(n)` each where a sort is `O(n log n)`. So for a handful
/// of levels this places just the needed positions, each within the
/// part of the slice the previous selection left unsorted. For many
/// levels it sorts.
fn order_for_quantiles(y: &[f64], qs: &[f64]) -> Vec<f64> {
    let mut data = y.to_vec();
    let n = data.len();
    let mut wanted: Vec<usize> = qs
        .iter()
        .filter(|q| (0.0..=1.0).contains(*q))
        .flat_map(|&q| {
            let pos = q * (n - 1) as f64;
            [pos.floor() as usize, pos.ceil() as usize]
        })
        .collect();
    wanted.sort_unstable();
    wanted.dedup();
    if n < 64 || wanted.len() > 16 {
        data.sort_unstable_by(f64::total_cmp);
        return data;
    }
    let mut from = 0;
    for k in wanted {
        data[from..].select_nth_unstable_by(k - from, f64::total_cmp);
        from = k + 1;
    }
    data
}

fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if !(0.0..=1.0).contains(&q) {
        return f64::NAN;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    let (a, b) = (sorted[lo], sorted[hi]);
    let width = b - a;
    if width.is_infinite() && a.is_finite() && b.is_finite() {
        (1.0 - frac) * a + frac * b
    } else {
        a + width * frac
    }
}

// ----------------------------------------------------------------------
// Rolling windows
// ----------------------------------------------------------------------

/// A running sum that values can be added to and removed from. It keeps
/// a Neumaier compensation term so that sliding a window across a long
/// series doesn't pile up rounding error, and it counts non-finite
/// values instead of adding them, so one `NaN` spoils only the windows
/// that hold it.
#[derive(Default)]
struct Running {
    sum: f64,
    comp: f64,
    bad: usize,
}

impl Running {
    fn accumulate(&mut self, v: f64) {
        let t = self.sum + v;
        self.comp += if self.sum.abs() >= v.abs() {
            (self.sum - t) + v
        } else {
            (v - t) + self.sum
        };
        self.sum = t;
    }

    fn add(&mut self, v: f64) {
        if v.is_finite() {
            self.accumulate(v);
        } else {
            self.bad += 1;
        }
    }

    fn remove(&mut self, v: f64) {
        if v.is_finite() {
            self.accumulate(-v);
        } else {
            self.bad -= 1;
        }
    }

    fn value(&self) -> f64 {
        if self.bad > 0 {
            f64::NAN
        } else {
            self.sum + self.comp
        }
    }
}

fn rolling_sum_scaled(y: &[f64], window: usize, divisor: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; y.len()];
    if window == 0 || window > y.len() {
        return out;
    }
    let mut sum = Running::default();
    for (i, &v) in y.iter().enumerate() {
        sum.add(v);
        if i >= window {
            sum.remove(y[i - window]);
        }
        if i + 1 >= window {
            out[i] = sum.value() / divisor;
        }
    }
    out
}

fn into_optional_values(values: Vec<f64>) -> Vec<Option<f64>> {
    values
        .into_iter()
        .map(|value| value.is_finite().then_some(value))
        .collect()
}

/// Rolling sum with `None` for warm-up positions and windows whose result
/// is non-finite. Unlike [`rolling_sum`], this does not use `NaN` as a sentinel.
pub fn rolling_sum_optional(y: &[f64], window: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_sum(y, window))
}

/// Rolling mean with `None` for warm-up positions and windows whose result
/// is non-finite. Unlike [`rolling_mean`], this does not use `NaN` as a sentinel.
pub fn rolling_mean_optional(y: &[f64], window: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_mean(y, window))
}

/// Rolling variance with `None` for warm-up positions and windows whose result
/// is non-finite. Unlike [`rolling_var`], this does not use `NaN` as a sentinel.
pub fn rolling_var_optional(y: &[f64], window: usize, ddof: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_var(y, window, ddof))
}

/// Rolling standard deviation with `None` for warm-up positions and windows
/// whose result is non-finite. Unlike [`rolling_std`], this does not use `NaN` as a sentinel.
pub fn rolling_std_optional(y: &[f64], window: usize, ddof: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_std(y, window, ddof))
}

/// Rolling minimum with `None` for warm-up positions and windows whose result
/// is non-finite. Unlike [`rolling_min`], this does not use `NaN` as a sentinel.
pub fn rolling_min_optional(y: &[f64], window: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_min(y, window))
}

/// Rolling maximum with `None` for warm-up positions and windows whose result
/// is non-finite. Unlike [`rolling_max`], this does not use `NaN` as a sentinel.
pub fn rolling_max_optional(y: &[f64], window: usize) -> Vec<Option<f64>> {
    into_optional_values(rolling_max(y, window))
}

/// Rolling sum over a trailing window.
///
/// Entry `i` is the sum of `y[i + 1 − window ..= i]`. The output has the
/// same length as `y`, and the first `window − 1` entries are `NaN`
/// because their window isn't full yet. That is pandas'
/// `rolling(window).sum()`.
///
/// A window that holds a `NaN` or infinite value gives `NaN`; windows on
/// either side of it are unaffected. A `window` of zero, or one longer
/// than the series, gives all `NaN`. The other `rolling_*` functions
/// follow the same rules.
///
/// ```
/// use gannet::stats::rolling_sum;
///
/// let s = rolling_sum(&[1.0, 2.0, 3.0, 4.0], 2);
/// assert!(s[0].is_nan());
/// assert_eq!(&s[1..], &[3.0, 5.0, 7.0]);
/// ```
pub fn rolling_sum(y: &[f64], window: usize) -> Vec<f64> {
    rolling_sum_scaled(y, window, 1.0)
}

/// Rolling mean over a trailing window: a simple moving average.
///
/// Same shape and edge rules as [`rolling_sum`]. For a centred moving
/// average, shift the result back by `(window − 1) / 2` places.
///
/// ```
/// use gannet::stats::rolling_mean;
///
/// let m = rolling_mean(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
/// assert!(m[0].is_nan() && m[1].is_nan());
/// assert_eq!(&m[2..], &[2.0, 3.0, 4.0]);
/// ```
pub fn rolling_mean(y: &[f64], window: usize) -> Vec<f64> {
    rolling_sum_scaled(y, window, window as f64)
}

// Welford moments relative to the first observation preserve small deviations
// on a large baseline. A non-finite observation poisons only its own segment.
#[derive(Clone, Copy, Default)]
struct Moments {
    n: usize,
    origin: f64,
    mean_offset: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, value: f64) {
        if self.n == 0 {
            self.origin = value;
        }
        self.n += 1;
        let delta = (value - self.origin) - self.mean_offset;
        let count = self.n as f64;
        self.mean_offset += delta / count;
        self.m2 += delta * (delta * ((count - 1.0) / count));
    }

    fn combined_m2(&self, other: &Self) -> f64 {
        let delta = (other.origin - self.origin) + (other.mean_offset - self.mean_offset);
        let weight = self.n as f64 * (other.n as f64 / (self.n + other.n) as f64);
        self.m2 + other.m2 + delta * (delta * weight)
    }
}

/// Rolling variance over a trailing window, with `ddof` delta degrees of
/// freedom as in [`variance`].
///
/// Same shape and edge rules as [`rolling_sum`]. Pass `ddof = 1` to
/// match pandas' `rolling(window).var()`. All `NaN` when
/// `window <= ddof`.
///
/// ```
/// use gannet::stats::rolling_var;
///
/// let v = rolling_var(&[1.0, 2.0, 4.0, 7.0], 2, 1);
/// assert_eq!(&v[1..], &[0.5, 2.0, 4.5]);
/// ```
pub fn rolling_var(y: &[f64], window: usize, ddof: usize) -> Vec<f64> {
    let mut out = vec![f64::NAN; y.len()];
    if window <= ddof || window > y.len() {
        return out;
    }
    // Each window spans at most two blocks. Combine a suffix of the previous
    // block with a prefix of this one. No subtraction of large expired moments.
    let mut suffixes: Vec<Moments> = Vec::new();
    let denominator = (window - ddof) as f64;
    for (block, values) in y.chunks(window).enumerate() {
        let mut prefix = Moments::default();
        for (i, &value) in values.iter().enumerate() {
            prefix.add(value);
            if i + 1 == window {
                out[block * window + i] = prefix.m2 / denominator;
            } else if let Some(suffix) = suffixes.pop() {
                out[block * window + i] = suffix.combined_m2(&prefix) / denominator;
            }
        }
        if (block + 1) * window < y.len() {
            let mut suffix = Moments::default();
            for &value in values[1..].iter().rev() {
                suffix.add(value);
                suffixes.push(suffix);
            }
        }
    }
    out
}

/// Rolling standard deviation: the square root of [`rolling_var`].
///
/// ```
/// use gannet::stats::rolling_std;
///
/// let s = rolling_std(&[1.0, 3.0, 3.0, 7.0], 2, 0);
/// assert_eq!(&s[1..], &[1.0, 0.0, 2.0]);
/// ```
pub fn rolling_std(y: &[f64], window: usize, ddof: usize) -> Vec<f64> {
    let mut out = rolling_var(y, window, ddof);
    for v in &mut out {
        *v = v.sqrt();
    }
    out
}

/// Type-7 quantile over each full trailing window. Non-finite inputs, invalid
/// windows, and quantile levels outside `[0, 1]` yield NaN. Uses O(window)
/// working memory and up to O(window) moves per observation.
pub fn rolling_quantile(y: &[f64], window: usize, q: f64) -> Vec<f64> {
    let mut out = vec![f64::NAN; y.len()];
    if window == 0 || window > y.len() || !(0.0..=1.0).contains(&q) {
        return out;
    }
    let mut sorted = Vec::with_capacity(window);
    for (i, &value) in y.iter().enumerate() {
        if i >= window && y[i - window].is_finite() {
            let old = y[i - window];
            let pos = sorted.partition_point(|v: &f64| v.total_cmp(&old).is_lt());
            sorted.remove(pos);
        }
        if value.is_finite() {
            let pos = sorted.partition_point(|v| v.total_cmp(&value).is_lt());
            sorted.insert(pos, value);
        }
        if sorted.len() == window {
            out[i] = quantile_sorted(&sorted, q);
        }
    }
    out
}

/// Median of each full trailing window. Even windows average the two middle values.
pub fn rolling_median(y: &[f64], window: usize) -> Vec<f64> {
    rolling_quantile(y, window, 0.5)
}

/// Trailing quantiles with undefined positions represented by `None`.
pub fn rolling_quantile_optional(y: &[f64], window: usize, q: f64) -> Vec<Option<f64>> {
    into_optional_values(rolling_quantile(y, window, q))
}

/// Trailing medians with undefined positions represented by `None`.
pub fn rolling_median_optional(y: &[f64], window: usize) -> Vec<Option<f64>> {
    rolling_quantile_optional(y, window, 0.5)
}

/// Rolling minimum over a trailing window.
///
/// Same shape and edge rules as [`rolling_sum`]. Runs in time linear in
/// the series length, whatever the window.
///
/// ```
/// use gannet::stats::rolling_min;
///
/// let m = rolling_min(&[3.0, 1.0, 4.0, 1.5, 5.0], 2);
/// assert_eq!(&m[1..], &[1.0, 1.0, 1.5, 1.5]);
/// ```
pub fn rolling_min(y: &[f64], window: usize) -> Vec<f64> {
    rolling_extreme(y, window, |a, b| a <= b)
}

/// Rolling maximum over a trailing window.
///
/// Same shape and edge rules as [`rolling_sum`]. Runs in time linear in
/// the series length, whatever the window.
///
/// ```
/// use gannet::stats::rolling_max;
///
/// let m = rolling_max(&[3.0, 1.0, 4.0, 1.5, 5.0], 2);
/// assert_eq!(&m[1..], &[3.0, 4.0, 4.0, 5.0]);
/// ```
pub fn rolling_max(y: &[f64], window: usize) -> Vec<f64> {
    rolling_extreme(y, window, |a, b| a >= b)
}

/// Rolling extreme of a NaN-free series by the van Herk / Gil-Werman
/// method.
///
/// Cut the series into blocks of `window`. Within each block keep the
/// running extreme from the block's start (`prefix`) and from its end
/// (`suffix`). Any window spans at most two blocks, so its extreme is
/// the better of one suffix value and one prefix value. That is three
/// comparisons per element whatever the window, with no queue and no
/// data-dependent branches.
fn rolling_extreme_blocks(y: &[f64], window: usize, wins: impl Fn(f64, f64) -> bool) -> Vec<f64> {
    let n = y.len();
    let pick = |a: f64, b: f64| if wins(a, b) { a } else { b };
    let mut prefix = y.to_vec();
    let mut suffix = y.to_vec();
    for block in prefix.chunks_mut(window) {
        for i in 1..block.len() {
            block[i] = pick(block[i], block[i - 1]);
        }
    }
    for block in suffix.chunks_mut(window) {
        for i in (0..block.len() - 1).rev() {
            block[i] = pick(block[i], block[i + 1]);
        }
    }
    let mut out = vec![f64::NAN; n];
    for i in window - 1..n {
        out[i] = pick(suffix[i + 1 - window], prefix[i]);
    }
    out
}

/// Monotonic-queue rolling extreme. `wins(a, b)` says the newer value
/// `a` makes the older value `b` irrelevant.
fn rolling_extreme(y: &[f64], window: usize, wins: impl Fn(f64, f64) -> bool) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || window > n {
        return out;
    }
    if !y.iter().any(|v| v.is_nan()) {
        return rolling_extreme_blocks(y, window, wins);
    }
    // Indices of candidate extremes, best at the front.
    let mut queue = std::collections::VecDeque::<usize>::new();
    let mut nans = 0usize;
    for i in 0..n {
        if y[i].is_nan() {
            nans += 1;
        } else {
            while queue.back().is_some_and(|&j| wins(y[i], y[j])) {
                queue.pop_back();
            }
            queue.push_back(i);
        }
        if i >= window {
            let gone = i - window;
            if y[gone].is_nan() {
                nans -= 1;
            }
            if queue.front() == Some(&gone) {
                queue.pop_front();
            }
        }
        if i + 1 >= window && nans == 0 {
            out[i] = y[queue[0]];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn series(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| ((t * t * 7 + 3 * t) % 23) as f64 + 0.1 * t as f64)
            .collect()
    }

    fn assert_close(got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "index {i}: got {g}, want NaN");
            } else {
                assert!((g - w).abs() < tol, "index {i}: got {g}, want {w}");
            }
        }
    }

    // References: NumPy 2.4.4 and SciPy 1.17.1 on `series(60)`.
    #[test]
    fn moments_match_numpy_and_scipy() {
        let y = series(60);
        assert!((mean(&y) - 12.966666666666667).abs() < 1e-12);
        assert!((variance(&y, 0) - 44.4238888888889).abs() < 1e-11);
        assert!((variance(&y, 1) - 45.176836158192096).abs() < 1e-11);
        assert!((std_dev(&y, 1) - 6.721371597984454).abs() < 1e-12);
        assert!((skewness(&y) - 0.2816605669232026).abs() < 1e-12);
        assert!((kurtosis(&y) - -0.7547357425253938).abs() < 1e-12);
    }

    #[test]
    fn quantiles_match_numpy() {
        let y = series(60);
        let got = quantiles(&y, &[0.0, 0.1, 0.25, 0.5, 0.9, 1.0]);
        let want = [0.0, 4.57, 8.375, 12.25, 22.720000000000002, 26.4];
        assert_close(&got, &want, 1e-12);
        assert_eq!(median(&y), 12.25);
        assert_eq!(quantile(&y, 0.25), got[2]);
    }

    #[test]
    fn undefined_cases_are_nan() {
        assert!(mean(&[]).is_nan());
        assert!(variance(&[], 0).is_nan());
        assert!(variance(&[1.0], 1).is_nan());
        assert_eq!(variance(&[1.0], 0), 0.0);
        assert!(skewness(&[]).is_nan());
        assert!(skewness(&[2.0; 5]).is_nan());
        assert!(kurtosis(&[2.0; 5]).is_nan());
        assert!(quantile(&[], 0.5).is_nan());
        assert!(quantile(&[1.0, f64::NAN], 0.5).is_nan());
        assert!(quantile(&[1.0, 2.0], 1.1).is_nan());
        assert!(quantile(&[1.0, 2.0], -0.1).is_nan());
        assert!(quantile(&[1.0, 2.0], f64::NAN).is_nan());
        assert_eq!(quantile(&[7.0], 0.3), 7.0);
        assert!(mean(&[1.0, f64::NAN]).is_nan());
    }

    // References: pandas 3.0.3, `Series(series(12)).rolling(5).<stat>()`.
    #[test]
    fn rolling_matches_pandas() {
        let y = series(12);
        let nan = f64::NAN;
        let pad = [nan, nan, nan, nan];
        let check = |got: Vec<f64>, tail: [f64; 8]| {
            let want: Vec<f64> = pad.iter().chain(&tail).copied().collect();
            assert_close(&got, &want, 1e-12);
        };
        check(
            rolling_mean(&y, 5),
            [6.8, 8.1, 9.6, 11.3, 13.2, 15.3, 17.6, 15.5],
        );
        check(
            rolling_sum(&y, 5),
            [34.0, 40.5, 48.0, 56.5, 66.0, 76.5, 88.0, 77.5],
        );
        check(
            rolling_var(&y, 5, 1),
            [
                23.874999999999996,
                10.224999999999998,
                28.975000000000005,
                50.22500000000001,
                30.275000000000013,
                32.375000000000014,
                8.225000000000016,
                30.27500000000002,
            ],
        );
        check(
            rolling_std(&y, 5, 1),
            [
                4.886205071423015,
                3.197655391063896,
                5.382843114934709,
                7.0869598559608065,
                5.502272257894916,
                5.689903338370522,
                2.86792607994,
                5.502272257894917,
            ],
        );
        check(
            rolling_min(&y, 5),
            [0.0, 3.3, 3.3, 3.3, 6.5, 6.5, 12.8, 7.1],
        );
        check(
            rolling_max(&y, 5),
            [11.2, 11.2, 17.6, 19.7, 19.7, 19.9, 19.9, 19.9],
        );
    }

    #[test]
    fn rolling_agrees_with_direct_windows() {
        // Long series far from zero: the sliding sums must not drift.
        let y: Vec<f64> = series(5000).iter().map(|v| v + 1e6).collect();
        let w = 37;
        let (m, v) = (rolling_mean(&y, w), rolling_var(&y, w, 1));
        let (lo, hi) = (rolling_min(&y, w), rolling_max(&y, w));
        for i in (w - 1..y.len()).step_by(97) {
            let win = &y[i + 1 - w..=i];
            assert!((m[i] - mean(win)).abs() < 1e-8, "mean at {i}");
            assert!((v[i] - variance(win, 1)).abs() < 1e-7, "var at {i}");
            assert_eq!(lo[i], win.iter().copied().fold(f64::INFINITY, f64::min));
            assert_eq!(hi[i], win.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        }
    }

    #[test]
    fn rolling_variance_is_local_across_level_changes() {
        let y = [
            1.,
            2.,
            1e12,
            1e12,
            1e12 + 1.,
            f64::NAN,
            0.1,
            0.1,
            0.1,
            2.,
            3.,
        ];
        for (w, ddof) in [(2, 1), (3, 0), (4, 1)] {
            let v = rolling_var(&y, w, ddof);
            let sd = rolling_std(&y, w, ddof);
            for end in w..=y.len() {
                let slice = &y[end - w..end];
                let shifted: Vec<_> = slice.iter().map(|x| x - slice[0]).collect();
                let expected = variance(&shifted, ddof);
                if expected.is_nan() {
                    assert!(v[end - 1].is_nan() && sd[end - 1].is_nan());
                } else {
                    assert!((v[end - 1] - expected).abs() <= 1e-14 * expected.max(1.0));
                    assert_eq!(sd[end - 1], v[end - 1].sqrt());
                    assert_eq!(v[end - 1], rolling_var(&y[..end], w, ddof)[end - 1]);
                }
            }
        }
        assert_eq!(rolling_var(&y, 2, 1)[1], 0.5);
        assert_eq!(rolling_var(&[1e16, 1e16 + 2.0], 2, 1)[1], 2.0);
    }

    #[test]
    fn rolling_quantiles_match_finite_window_quantiles() {
        let y = [3., 1., 1., -0., 0., f64::INFINITY, 9., 4., 4., -7.];
        for w in 1..=y.len() {
            for q in [0., 0.25, 0.5, 0.75, 1.] {
                let got = rolling_quantile_optional(&y, w, q);
                for (i, result) in got.into_iter().enumerate() {
                    let expected = (i + 1 >= w)
                        .then(|| &y[i + 1 - w..=i])
                        .filter(|win| win.iter().all(|v| v.is_finite()))
                        .map(|win| quantile(win, q));
                    assert_eq!(result, expected);
                }
            }
        }
        assert_eq!(rolling_median(&[-f64::MAX, f64::MAX], 2)[1], 0.);
        assert_eq!(
            rolling_median_optional(&[4., 1., 3.], 2),
            [None, Some(2.5), Some(2.)]
        );
        for (w, q) in [(0, 0.5), (y.len() + 1, 0.5), (2, -1.), (2, f64::NAN)] {
            assert!(rolling_quantile(&y, w, q).iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn rolling_window_edge_cases() {
        let y = series(6);
        for w in [0, 7] {
            assert!(rolling_mean(&y, w).iter().all(|v| v.is_nan()));
            assert!(rolling_min(&y, w).iter().all(|v| v.is_nan()));
        }
        assert_eq!(rolling_mean(&y, 1), y);
        assert_eq!(rolling_max(&y, 1), y);
        assert_eq!(rolling_sum(&y, 6)[5], y.iter().sum::<f64>());
        assert!(rolling_var(&y, 1, 1).iter().all(|v| v.is_nan()));
        assert!(rolling_mean(&[], 3).is_empty());
        // A constant window has exactly zero variance, never negative.
        assert!(rolling_var(&[0.1; 50], 7, 1)[6..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn a_nan_spoils_only_the_windows_that_hold_it() {
        let mut y = series(10);
        y[4] = f64::NAN;
        type Roll = fn(&[f64], usize) -> Vec<f64>;
        let var1: Roll = |y, w| rolling_var(y, w, 1);
        for f in [rolling_sum, rolling_mean, rolling_min, rolling_max, var1] {
            let out = f(&y, 3);
            for (i, v) in out.iter().enumerate() {
                let expect_nan = i < 2 || (4..=6).contains(&i);
                assert_eq!(v.is_nan(), expect_nan, "index {i}: {v}");
            }
        }
        // Windows past the NaN match a series that never had one.
        let clean = series(10);
        assert_eq!(rolling_mean(&y, 3)[7..], rolling_mean(&clean[5..], 3)[2..]);
    }

    #[test]
    fn selected_quantiles_match_sorted_quantiles() {
        let mut s = 7u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 40.0).floor() / 4.0
        };
        for n in [1, 2, 63, 64, 65, 500, 4097] {
            // Rounded values, so there are many ties.
            let y: Vec<f64> = (0..n).map(|_| next()).collect();
            let mut sorted = y.clone();
            sorted.sort_unstable_by(f64::total_cmp);
            let qs = [0.0, 0.1, 0.25, 0.5, 0.5, 0.75, 0.999, 1.0, 0.25];
            let got = quantiles(&y, &qs);
            for (g, &q) in got.iter().zip(&qs) {
                assert_eq!(*g, quantile_sorted(&sorted, q), "n={n} q={q}");
            }
            assert_eq!(median(&y), quantile_sorted(&sorted, 0.5));
            // Out-of-range levels still give NaN beside valid ones.
            let mixed = quantiles(&y, &[0.5, 1.5]);
            assert!(mixed[0] == got[3] && mixed[1].is_nan());
            // More levels than the selection path takes.
            let many: Vec<f64> = (0..=40).map(|i| i as f64 / 40.0).collect();
            for (g, &q) in quantiles(&y, &many).iter().zip(&many) {
                assert_eq!(*g, quantile_sorted(&sorted, q));
            }
        }
    }

    #[test]
    fn rolling_extremes_match_a_direct_scan() {
        let y: Vec<f64> = (0..300)
            .map(|i| ((i * 37 % 101) as f64 * 0.7).sin() * 9.0)
            .collect();
        for window in [1, 2, 3, 7, 50, 299, 300] {
            let (lo, hi) = (rolling_min(&y, window), rolling_max(&y, window));
            for i in 0..y.len() {
                if i + 1 < window {
                    assert!(lo[i].is_nan() && hi[i].is_nan());
                    continue;
                }
                let w = &y[i + 1 - window..=i];
                assert_eq!(lo[i], w.iter().copied().fold(f64::INFINITY, f64::min));
                assert_eq!(hi[i], w.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            }
        }
        // A NaN takes the other path and blanks every window it sits in.
        let mut gappy = y.clone();
        gappy[100] = f64::NAN;
        let hi = rolling_max(&gappy, 7);
        assert!(hi[100..107].iter().all(|v| v.is_nan()) && hi[107] == rolling_max(&y, 7)[107]);
        assert!(rolling_max(&y, 0).iter().all(|v| v.is_nan()));
        assert!(rolling_max(&y, 301).iter().all(|v| v.is_nan()));
    }
}
