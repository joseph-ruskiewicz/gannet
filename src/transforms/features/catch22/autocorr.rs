//! Features read from the autocorrelation: where it first drops below 1/e,
//! its first minimum, its first zero, the Gaussian auto mutual information,
//! the timescale of the first differences, and the embedding distance fit.
//!
//! Two of them need lagged products of the series, which is what the
//! autocorrelation already holds. They take those from it in O(1) per lag,
//! and fall back to summing the products directly when a comparison is too
//! close for the round-off of the transform to be trusted.

use super::scan::mean;
use super::spectral::{Fft, padded_len};

/// First interpolated crossing below 1/e.
pub(crate) fn decay_time(acf: &[f64]) -> f64 {
    crossing(acf, 1.0 / std::f64::consts::E)
}

pub(crate) fn crossing(acf: &[f64], level: f64) -> f64 {
    if acf.len() < 2 || acf[0] <= 0.0 {
        return f64::NAN;
    }
    let crossing = acf
        .windows(2)
        .position(|pair| pair[0] >= level && pair[1] < level);
    match crossing {
        Some(before) => {
            let drop = acf[before] - acf[before + 1];
            if drop == 0.0 {
                (before + 1) as f64
            } else {
                before as f64 + (acf[before] - level) / drop
            }
        }
        None => (acf.len() - 1) as f64,
    }
}

/// Lag of the first local minimum of the autocorrelation. The length of
/// `acf` if there is none, and `NaN` for fewer than three lags.
pub(crate) fn first_minimum(acf: &[f64]) -> f64 {
    if acf.len() < 3 {
        return f64::NAN;
    }
    acf.windows(3)
        .position(|w| w[1] < w[0] && w[1] < w[2])
        .map_or(acf.len() as f64, |before| (before + 1) as f64)
}

/// v1.0 uses a strict sign change for the transition matrix only.
pub(crate) fn first_negative(acf: &[f64]) -> usize {
    acf.iter()
        .position(|&r| r < 0.0)
        .unwrap_or(acf.len().saturating_sub(1))
}

/// First lag at which the autocorrelation is zero or negative. The length
/// of `acf` if it stays positive.
pub(crate) fn first_nonpositive(acf: &[f64]) -> usize {
    if acf.len() < 2 {
        return acf.len();
    }
    acf[1..]
        .iter()
        .position(|&v| v <= 0.0)
        .map_or(acf.len(), |i| i + 1)
}

// ---------------------------------------------------------------------------
// Gaussian auto mutual information
// ---------------------------------------------------------------------------

/// Longest lag the auto mutual information looks at.
const AMI_MAX_LAG: usize = 40;

/// Largest lag examined for a series of `size` points, or the value to
/// return at once when the series is too short to have one.
fn ami_max_lag(size: usize) -> Result<usize, f64> {
    if size < 2 {
        return Err(f64::NAN);
    }
    let lag = AMI_MAX_LAG.min(size.div_ceil(2));
    if lag < 3 {
        return Err(lag as f64);
    }
    Ok(lag)
}

/// Sums over the head and tail of a series, for every way of cutting up to
/// [`AMI_MAX_LAG`] points off one end.
///
/// The correlation at lag `k` pairs the first `n − k` points with the last
/// `n − k`. Each group's sum and sum of squares comes from here, so only the
/// cross products are left to find.
pub(crate) struct EdgeSums {
    /// `head[k]`: sum of the first `k` values.
    head: [f64; AMI_MAX_LAG + 1],
    /// `short[k]`: sum of all but the last `k` values.
    short: [f64; AMI_MAX_LAG + 1],
    head_sq: [f64; AMI_MAX_LAG + 1],
    short_sq: [f64; AMI_MAX_LAG + 1],
}

impl EdgeSums {
    /// Running sums of `x` and `x²`, front to back, recorded at both ends.
    pub(crate) fn new(x: &[f64]) -> Self {
        let size = x.len();
        let reach = AMI_MAX_LAG.min(size);
        let mut sums = Self {
            head: [0.0; AMI_MAX_LAG + 1],
            short: [0.0; AMI_MAX_LAG + 1],
            head_sq: [0.0; AMI_MAX_LAG + 1],
            short_sq: [0.0; AMI_MAX_LAG + 1],
        };
        let (mut sum, mut sum_sq) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            // `sum` covers the first `i` values here.
            if i <= reach {
                sums.head[i] = sum;
                sums.head_sq[i] = sum_sq;
            }
            if size - i <= reach {
                sums.short[size - i] = sum;
                sums.short_sq[size - i] = sum_sq;
            }
            sum += v;
            sum_sq += v * v;
        }
        if size <= reach {
            sums.head[size] = sum;
            sums.head_sq[size] = sum_sq;
        }
        sums.short[0] = sum;
        sums.short_sq[0] = sum_sq;
        sums
    }

    fn total(&self) -> f64 {
        self.short[0]
    }
}

/// Gaussian mutual information `−½·ln(1 − ρ²)` at lags `1..=max_lag`, with
/// `ρ` the correlation between the series and itself `lag` steps later.
/// `lagged_product(lag)` supplies `Σ x[i]·x[i + lag]`.
fn gaussian_ami(
    size: usize,
    max_lag: usize,
    sums: &EdgeSums,
    lagged_product: impl Fn(usize) -> f64,
) -> [f64; AMI_MAX_LAG] {
    let mut ami = [0.0; AMI_MAX_LAG];
    for (slot, lag) in ami[..max_lag].iter_mut().zip(1..) {
        let pairs = (size - lag) as f64;
        let mean_early = sums.short[lag] / pairs;
        let mean_late = (sums.total() - sums.head[lag]) / pairs;
        let spread_early = sums.short_sq[lag] - pairs * mean_early * mean_early;
        let spread_late = (sums.short_sq[0] - sums.head_sq[lag]) - pairs * mean_late * mean_late;
        let covariance = lagged_product(lag) - pairs * mean_early * mean_late;
        let rho = if spread_early > 0.0 && spread_late > 0.0 {
            covariance / (spread_early * spread_late).sqrt()
        } else {
            0.0
        };
        *slot = -0.5 * (1.0 - rho * rho).max(1e-12).ln();
    }
    ami
}

/// Index of the first interior local minimum of `ami`, or its length.
fn first_interior_minimum(ami: &[f64]) -> usize {
    ami.windows(3)
        .position(|w| w[1] < w[0] && w[1] < w[2])
        .map_or(ami.len(), |before| before + 2)
}

/// First minimum of the Gaussian auto mutual information over lags 1 to 40,
/// with every lagged product summed directly. O(40·n).
pub(crate) fn ami_first_minimum_direct(x: &[f64], sums: &EdgeSums) -> f64 {
    let size = x.len();
    let max_lag = match ami_max_lag(size) {
        Ok(lag) => lag,
        Err(early) => return early,
    };
    let ami = gaussian_ami(size, max_lag, sums, |lag| {
        x[..size - lag]
            .iter()
            .zip(&x[lag..])
            .fold(0.0, |sum, (a, b)| sum + a * b)
    });
    first_interior_minimum(&ami[..max_lag]) as f64
}

/// A series counts as centred when `|mean| ≤ CENTRED · std`.
const CENTRED: f64 = 1e-6;

/// Bound on the error that FFT round-off can put on a correlation. The
/// expected error is near `1e-14` even at `n = 10⁹`, so this leaves about
/// two orders of magnitude of slack.
const RHO_ERROR: f64 = 1e-12;

/// [`first_interior_minimum`] for values that carry FFT round-off. Walks the
/// same comparisons in the same order, and gives up with `None` as soon as
/// one it depends on is too close to call or involves a non-finite value.
fn first_interior_minimum_checked(ami: &[f64]) -> Option<usize> {
    // AMI = −½·ln(1 − ρ²), so an error `e` on ρ moves AMI by
    // `e·|ρ| / (1 − ρ²)`. Recover both factors from AMI itself.
    let error = |a: f64| -> f64 {
        let one_minus_rho2 = (-2.0 * a).exp();
        let rho = (1.0 - one_minus_rho2).max(0.0).sqrt();
        RHO_ERROR * rho / one_minus_rho2
    };
    let less = |a: f64, b: f64| -> Option<bool> {
        if !a.is_finite() || !b.is_finite() || (a - b).abs() <= error(a) + error(b) {
            return None;
        }
        Some(a < b)
    };
    for (before, w) in ami.windows(3).enumerate() {
        if less(w[1], w[0])? && less(w[1], w[2])? {
            return Some(before + 2);
        }
    }
    Some(ami.len())
}

/// [`ami_first_minimum_direct`] with the lagged products read from the
/// autocorrelation of `x`, where `acf[lag]·scale` is the centred product sum
/// at `lag`. O(n) for the edge sums and O(1) per lag after that.
///
/// `None` means the answer cannot be trusted: a comparison fell inside the
/// round-off bound, `x` is not centred, or the autocorrelation does not
/// belong to `x`. The caller then uses the direct sum.
pub(crate) fn ami_first_minimum_from_acf(
    size: usize,
    acf: &[f64],
    scale: f64,
    sums: &EdgeSums,
) -> Option<f64> {
    let max_lag = match ami_max_lag(size) {
        Ok(lag) => lag,
        Err(early) => return Some(early),
    };
    if acf.len() != size || acf[0] != 1.0 || !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let n = size as f64;
    let mean = sums.total() / n;
    // Undoing the centring loses digits when the mean is large next to the
    // spread, and the round-off bound does not cover that.
    if mean * mean * n > CENTRED * CENTRED * scale {
        return None;
    }
    let ami = gaussian_ami(size, max_lag, sums, |lag| {
        let pairs = (size - lag) as f64;
        let early = sums.short[lag];
        let late = sums.total() - sums.head[lag];
        acf[lag] * scale + mean * (early + late) - pairs * mean * mean
    });
    first_interior_minimum_checked(&ami[..max_lag]).map(|index| index as f64)
}

// ---------------------------------------------------------------------------
// Timescale of the first differences
// ---------------------------------------------------------------------------

/// Interpolated first zero crossing, also used for ill-conditioned differences.
pub(crate) fn first_nonpositive_by_fft(fft: &mut Fft, x: &[f64], power: &mut Vec<f64>) -> f64 {
    let n = x.len();
    if n < 2 {
        return f64::NAN;
    }
    let centre = mean(x);
    let Some(a) = fft.autocovariance(x, centre, padded_len(n), power) else {
        return f64::NAN;
    };
    if a[0] <= 0.0 {
        return f64::NAN;
    }
    let mut acf: Vec<_> = a[..n].iter().map(|v| v / a[0]).collect();
    super::spectral::resolve_ties(x, centre, &mut acf);
    crossing(&acf, 0.0)
}

/// An autocovariance of the differences smaller than this fraction of the
/// series' own is not told apart from zero.
const DIFFERENCE_NOISE: f64 = 1e-11;

/// First lag at which the autocorrelation of the first differences of `x`
/// is zero or negative, worked out from the autocorrelation of `x` itself.
///
/// The product of two differences expands into four products of the series,
/// so the autocovariance of the differences at lag `k` is
/// `2·C(k) − C(k − 1) − C(k + 1)` plus a few terms from the ends, with `C`
/// the autocovariance of `x`. `acf[lag]·scale` is `C(lag)` and `centre` is
/// the mean that was removed before it was computed.
///
/// `None` means a value was too close to zero to call, and the caller
/// should transform the differences instead.
pub(crate) fn difference_first_nonpositive(
    x: &[f64],
    acf: &[f64],
    scale: f64,
    centre: f64,
) -> Option<f64> {
    let n = x.len();
    if n < 3 || acf.len() != n || acf[0] != 1.0 || !(scale.is_finite() && scale > 0.0) {
        return None;
    }
    let count = n - 1;
    let z = |i: usize| x[i] - centre;
    let c = |lag: usize| if lag < n { acf[lag] * scale } else { 0.0 };
    let (first, last) = (z(0), z(n - 1));
    let drift = (last - first) / count as f64;
    let noise = DIFFERENCE_NOISE * scale;

    // Autocovariance of the centred differences at `lag`.
    let covariance = |lag: usize| -> f64 {
        let products = if lag == 0 {
            2.0 * c(0) - first * first - last * last - 2.0 * c(1)
        } else {
            (c(lag) - first * z(lag)) + (c(lag) - z(n - 1 - lag) * last)
                - c(lag + 1)
                - (c(lag - 1) - first * z(lag - 1) - z(n - lag) * last)
        };
        let ends = (z(count - lag) - first) + (last - z(lag));
        products - drift * ends + (count - lag) as f64 * drift * drift
    };

    if covariance(0) <= noise {
        return None;
    }
    let mut prev = covariance(0);
    for lag in 1..count {
        let value = covariance(lag);
        if value.abs() <= noise {
            return None;
        }
        if value < 0.0 {
            return Some((lag - 1) as f64 + prev / (prev - value));
        }
        prev = value;
    }
    Some((count - 1) as f64)
}

// ---------------------------------------------------------------------------
// Embedding distance
// ---------------------------------------------------------------------------

/// How far the distances between successive points of a two-dimensional
/// embedding are from an exponential distribution.
///
/// The series is embedded as `(x[t], x[t + τ])` with `τ` the first zero of
/// the autocorrelation, capped at a tenth of the length. The distances
/// between consecutive embedded points are binned, and the feature is the
/// mean absolute gap between that histogram and an exponential with the
/// same mean.
///
/// `NaN` for fewer than three points or when no usable `τ` exists. `distances`
/// is scratch.
pub(crate) fn embedding_distance_fit(
    x: &[f64],
    first_zero: usize,
    distances: &mut Vec<f64>,
) -> f64 {
    let size = x.len();
    if size < 3 || first_zero == 0 {
        return f64::NAN;
    }
    let tau = if first_zero as f64 > size as f64 / 10.0 {
        size / 10
    } else {
        first_zero
    };
    if size <= tau + 1 {
        return f64::NAN;
    }
    let count = size - tau - 1;
    if count < 2 {
        return f64::NAN;
    }
    distances.clear();
    distances.extend(x.windows(2).zip(x[tau..].windows(2)).map(|(now, later)| {
        let (dx, dy) = (now[1] - now[0], later[0] - later[1]);
        (dx * dx + dy * dy).sqrt()
    }));
    debug_assert_eq!(distances.len(), count);

    // Distances are never negative, so their range can start from zero and
    // infinity. A NaN compares false and is caught by the flag instead.
    let (mut min, mut max, mut any_nan) = (f64::INFINITY, 0.0f64, false);
    for &d in distances.iter() {
        any_nan |= d.is_nan();
        min = if d < min { d } else { min };
        max = if d > max && d.is_finite() { d } else { max };
    }
    if any_nan {
        return f64::NAN;
    }
    if !min.is_finite() {
        // No finite distance at all.
        (min, max) = (0.0, 0.0);
    }

    let rate = mean(distances);
    let range = max - min;
    if range <= 1e-12 * max {
        return f64::NAN;
    }
    let iqr = super::order::iqr(distances);
    let n = count as f64;
    let sturges = n.log2().ceil() as usize + 1;
    let fd = if iqr > 1e-12 * max {
        (range / (2.0 * iqr * n.powf(-1.0 / 3.0))).ceil() as usize
    } else {
        0
    };
    let bins = sturges.max(fd).min(count);
    let width = range / bins as f64;
    let mut counts = vec![0u32; bins];
    for &d in distances.iter() {
        counts[super::scan::bin_index(d, min, width, bins)] += 1;
    }
    let edge = |i: usize| {
        if i == bins {
            max + 1e-6 * width
        } else {
            min + i as f64 * width - 1e-6 * width
        }
    };
    let gap: f64 = counts
        .iter()
        .enumerate()
        .map(|(i, &in_bin)| {
            let centre = (edge(i) + edge(i + 1)) * 0.5;
            let expected = (-centre / rate).exp() / rate;
            let expected = if expected < 0.0 { 0.0 } else { expected };
            (in_bin as f64 / (n * (edge(i + 1) - edge(i))) - expected).abs()
        })
        .sum();
    gap / bins as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::features::catch22::spectral::autocorrelation_from_power;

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
        let m = mean(x);
        let sd = super::super::scan::sample_std_about(x.iter().copied(), m);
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

    fn walk(n: usize, seed: u64) -> Vec<f64> {
        let mut acc = 0.0;
        gauss(n, seed)
            .iter()
            .map(|e| {
                acc += e;
                acc
            })
            .collect()
    }

    /// Autocorrelation of `x` and its lag-zero scale.
    fn acf_of(x: &[f64]) -> (Vec<f64>, f64) {
        let (mut fft, mut power, mut acf) = (Fft::new(), Vec::new(), Vec::new());
        let ok = fft.power_spectrum(x, mean(x), padded_len(x.len()), &mut power);
        let scale = autocorrelation_from_power(&mut fft, x.len(), &power, ok, &mut acf);
        (acf, scale)
    }

    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    #[test]
    fn decay_time_interpolates_the_crossing() {
        let level = 1.0 / std::f64::consts::E;
        let acf = [1.0, 0.5, 0.25, 0.1];
        // Crosses between lag 1 (0.5) and lag 2 (0.25).
        let want = 1.0 + (0.5 - level) / 0.25;
        assert!((decay_time(&acf) - want).abs() < 1e-15);
        assert_eq!(decay_time(&[1.0, 0.9, 0.8, 0.7]), 3.0);
        assert_eq!(decay_time(&[1.0, 0.1]), (1.0 - level) / 0.9);
    }

    #[test]
    fn first_minimum_and_first_zero() {
        assert_eq!(first_minimum(&[1.0, 0.5, 0.2, 0.3, 0.1]), 2.0);
        assert_eq!(first_minimum(&[1.0, 0.5, 0.2, 0.1]), 4.0);
        assert!(first_minimum(&[1.0, 0.5]).is_nan());
        assert_eq!(first_nonpositive(&[1.0, 0.5, 0.0, -0.3]), 2);
        assert_eq!(first_nonpositive(&[1.0, 0.5, 0.2]), 3);
        assert_eq!(first_nonpositive(&[0.0, 0.0, 0.0]), 1);
        assert_eq!(first_nonpositive(&[1.0]), 1);
        assert_eq!(first_nonpositive(&[]), 0);
    }

    #[test]
    fn edge_sums_are_running_sums_at_both_ends() {
        for n in [1usize, 2, 5, 39, 40, 41, 80, 81, 200] {
            let x = gauss(n, n as u64);
            let sums = EdgeSums::new(&x);
            let mut running = vec![0.0];
            let mut running_sq = vec![0.0];
            for &v in &x {
                running.push(running.last().unwrap() + v);
                running_sq.push(running_sq.last().unwrap() + v * v);
            }
            for k in 0..=AMI_MAX_LAG.min(n) {
                assert_eq!(sums.head[k], running[k], "n = {n}, head {k}");
                assert_eq!(sums.short[k], running[n - k], "n = {n}, short {k}");
                assert_eq!(sums.head_sq[k], running_sq[k]);
                assert_eq!(sums.short_sq[k], running_sq[n - k]);
            }
        }
    }

    /// Runs both AMI routes on `x`. Asserts they agree and reports whether
    /// the fast route produced the answer.
    fn check_ami(label: &str, x: &[f64]) -> bool {
        let sums = EdgeSums::new(x);
        let direct = ami_first_minimum_direct(x, &sums);
        let (acf, scale) = acf_of(x);
        match ami_first_minimum_from_acf(x.len(), &acf, scale, &sums) {
            Some(fast) => {
                assert!(
                    same(direct, fast),
                    "{label}: direct = {direct}, fast = {fast}"
                );
                true
            }
            None => false,
        }
    }

    #[test]
    fn ami_matches_direct_on_white_noise_and_uses_the_fast_route() {
        for &n in &[40usize, 79, 80, 81, 200, 1_000, 5_000, 50_000] {
            for seed in 1..=25u64 {
                let x = zscore(&gauss(n, seed * 31 + n as u64));
                assert!(
                    check_ami(&format!("noise n={n} seed={seed}"), &x),
                    "fast route declined ordinary noise at n={n} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn ami_matches_direct_on_short_series() {
        for n in 2..40usize {
            for seed in 1..=10u64 {
                check_ami(
                    &format!("short n={n} seed={seed}"),
                    &zscore(&gauss(n, seed + n as u64)),
                );
            }
        }
    }

    #[test]
    fn ami_matches_direct_on_autocorrelated_series() {
        for &phi in &[0.3, 0.9, 0.99, 0.9999, -0.7] {
            for &n in &[100usize, 1_000, 20_000] {
                for seed in 1..=8u64 {
                    let x = zscore(&ar1(n, phi, seed));
                    check_ami(&format!("ar1 phi={phi} n={n} seed={seed}"), &x);
                }
            }
        }
        // Random walks: correlations sit very close to 1.
        for seed in 1..=8u64 {
            check_ami(&format!("walk seed={seed}"), &zscore(&walk(5_000, seed)));
        }
    }

    fn periodic_cases() -> Vec<(String, Vec<f64>)> {
        let mut cases = Vec::new();
        for &period in &[2usize, 3, 4, 7, 10, 12, 25, 50, 100] {
            for &n in &[120usize, 1_000, 4_096] {
                let sine: Vec<f64> = (0..n)
                    .map(|i| (std::f64::consts::TAU * i as f64 / period as f64).sin())
                    .collect();
                let square: Vec<f64> = (0..n)
                    .map(|i| if (i / period) % 2 == 0 { 1.0 } else { -1.0 })
                    .collect();
                let saw: Vec<f64> = (0..n).map(|i| (i % period) as f64).collect();
                let noisy: Vec<f64> = sine
                    .iter()
                    .zip(gauss(n, period as u64))
                    .map(|(s, e)| s + 0.05 * e)
                    .collect();
                cases.push((format!("sine p={period} n={n}"), zscore(&sine)));
                cases.push((format!("square p={period} n={n}"), zscore(&square)));
                cases.push((format!("saw p={period} n={n}"), zscore(&saw)));
                cases.push((format!("noisy sine p={period} n={n}"), zscore(&noisy)));
            }
        }
        let ramp: Vec<f64> = (0..500).map(|i| i as f64).collect();
        cases.push(("ramp".into(), zscore(&ramp)));
        let quad: Vec<f64> = (0..500).map(|i| (i * i) as f64).collect();
        cases.push(("quadratic".into(), zscore(&quad)));
        cases
    }

    #[test]
    fn ami_matches_direct_on_periodic_and_tied_series() {
        for (label, x) in periodic_cases() {
            check_ami(&label, &x);
        }
    }

    #[test]
    fn ami_declines_uncentred_and_mismatched_inputs() {
        // A large offset breaks the round-off bound.
        let shifted: Vec<f64> = gauss(2_000, 7).iter().map(|v| v + 1.0e6).collect();
        assert!(!check_ami("offset 1e6", &shifted));
        let unit_offset: Vec<f64> = gauss(2_000, 8).iter().map(|v| v + 1.0).collect();
        assert!(!check_ami("offset 1", &unit_offset));

        let x = zscore(&gauss(300, 9));
        let sums = EdgeSums::new(&x);
        let (acf, scale) = acf_of(&x);
        // An autocorrelation of the wrong length, or one that is all zeros.
        assert_eq!(
            ami_first_minimum_from_acf(300, &acf[..200], scale, &sums),
            None
        );
        assert_eq!(
            ami_first_minimum_from_acf(300, &vec![0.0; 300], scale, &sums),
            None
        );
        assert_eq!(ami_first_minimum_from_acf(300, &acf, 0.0, &sums), None);
        assert!(ami_first_minimum_from_acf(300, &acf, scale, &sums).is_some());
    }

    #[test]
    fn near_ties_are_not_decided() {
        // Flat stretch: every comparison is an exact tie.
        assert_eq!(first_interior_minimum_checked(&[0.5, 0.5, 0.5, 0.5]), None);
        // A gap far below the round-off bound.
        assert_eq!(
            first_interior_minimum_checked(&[0.5, 0.5 - 1e-15, 0.6, 0.7]),
            None
        );
        // Non-finite values.
        assert_eq!(first_interior_minimum_checked(&[0.5, f64::NAN, 0.6]), None);
        assert_eq!(
            first_interior_minimum_checked(&[0.5, f64::INFINITY, 0.6]),
            None
        );
        // A clear minimum and a clear absence of one.
        assert_eq!(
            first_interior_minimum_checked(&[0.5, 0.2, 0.6, 0.7]),
            Some(2)
        );
        assert_eq!(
            first_interior_minimum_checked(&[0.1, 0.2, 0.3, 0.4]),
            Some(4)
        );
        assert_eq!(first_interior_minimum(&[0.5, 0.2, 0.6, 0.7]), 2);
        assert_eq!(first_interior_minimum(&[0.1, 0.2, 0.3, 0.4]), 4);
    }

    /// First lag at which the autocovariance of the first differences of
    /// `x` is zero or negative, by direct summation.
    fn difference_first_nonpositive_by_summing(x: &[f64]) -> f64 {
        let d: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let m = mean(&d);
        let covariance = |lag: usize| -> f64 {
            (0..d.len() - lag)
                .map(|t| (d[t] - m) * (d[t + lag] - m))
                .sum()
        };
        let mut prev: f64 = covariance(0);
        for lag in 1..d.len() {
            let current: f64 = covariance(lag);
            if current < 0.0 {
                return lag as f64 - 1.0 + prev / (prev - current);
            }
            prev = current;
        }
        (d.len() - 1) as f64
    }

    /// Runs both routes to the first zero of the differences' ACF. Asserts
    /// they agree, checks the fast one against direct sums, and reports
    /// whether the fast route answered.
    fn check_differences(label: &str, x: &[f64]) -> bool {
        let (acf, scale) = acf_of(x);
        let diffs: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let by_fft = first_nonpositive_by_fft(&mut Fft::new(), &diffs, &mut Vec::new());
        match difference_first_nonpositive(x, &acf, scale, mean(x)) {
            Some(fast) => {
                assert!((fast - by_fft).abs() < 1e-6, "{label}: {fast} vs {by_fft}");
                assert!(
                    (fast - difference_first_nonpositive_by_summing(x)).abs() < 1e-6,
                    "{label}: direct sums"
                );
                true
            }
            None => false,
        }
    }

    #[test]
    fn difference_timescale_matches_the_transform_on_noise_and_uses_the_fast_route() {
        for &n in &[4usize, 5, 8, 16, 79, 200, 1_000, 5_000, 50_000] {
            for seed in 1..=20u64 {
                let x = zscore(&gauss(n, seed * 17 + n as u64));
                let fast = check_differences(&format!("noise n={n} seed={seed}"), &x);
                assert!(
                    fast || n < 16,
                    "fast route declined noise at n={n} seed={seed}"
                );
            }
        }
    }

    #[test]
    fn difference_timescale_matches_the_transform_on_structured_series() {
        for &phi in &[0.3, 0.9, 0.99, 0.9999, -0.7] {
            for &n in &[100usize, 1_000, 20_000] {
                for seed in 1..=8u64 {
                    let x = zscore(&ar1(n, phi, seed));
                    check_differences(&format!("ar1 phi={phi} n={n} seed={seed}"), &x);
                }
            }
        }
        for seed in 1..=8u64 {
            // Second-order walks have smooth, slowly decorrelating increments.
            let smooth = walk(3_000, seed);
            check_differences(&format!("walk seed={seed}"), &zscore(&smooth));
            let mut acc = 0.0;
            let smoother: Vec<f64> = smooth
                .iter()
                .map(|v| {
                    acc += v;
                    acc
                })
                .collect();
            check_differences(&format!("double walk seed={seed}"), &zscore(&smoother));
        }
        for (label, x) in periodic_cases() {
            check_differences(&label, &x);
        }
        let offset: Vec<f64> = gauss(2_000, 5).iter().map(|v| v + 1.0e6).collect();
        check_differences("offset 1e6", &offset);
    }

    #[test]
    fn difference_timescale_declines_what_it_cannot_decide() {
        // Inputs the fast route must refuse.
        let x = zscore(&gauss(50, 1));
        let (acf, scale) = acf_of(&x);
        assert_eq!(
            difference_first_nonpositive(&x, &acf[..40], scale, 0.0),
            None
        );
        assert_eq!(
            difference_first_nonpositive(&x, &vec![0.0; 50], scale, 0.0),
            None
        );
        assert_eq!(
            difference_first_nonpositive(&x[..2], &acf[..2], scale, 0.0),
            None
        );
        // A straight line has constant differences: nothing to correlate.
        let line: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let line = zscore(&line);
        let (acf, scale) = acf_of(&line);
        assert_eq!(
            difference_first_nonpositive(&line, &acf, scale, mean(&line)),
            None
        );
    }

    #[test]
    fn embedding_fit_guards() {
        let mut scratch = Vec::new();
        let x = zscore(&gauss(100, 3));
        assert!(embedding_distance_fit(&x[..3], 1, &mut scratch).is_finite());
        assert!(embedding_distance_fit(&x, 0, &mut scratch).is_nan());
        // A first zero beyond a tenth of the length is capped, so these agree.
        assert!(same(
            embedding_distance_fit(&x, 10, &mut scratch),
            embedding_distance_fit(&x, 57, &mut scratch)
        ));
        let value = embedding_distance_fit(&x, 1, &mut scratch);
        assert!(value.is_finite() && value > 0.0);
        // Too short for the cap to leave a lag.
        assert!(embedding_distance_fit(&x[..9], 5, &mut scratch).is_finite());
        // Evenly spaced points are all the same distance apart.
        let line: Vec<f64> = (0..40).map(|i| i as f64).collect();
        assert!(embedding_distance_fit(&line, 2, &mut scratch).is_nan());
    }
}
