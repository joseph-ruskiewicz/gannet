//! Period detection: finding the seasonal period of a series when it
//! isn't known in advance.
//!
//! [`find_periods`] looks for peaks in the autocorrelation function and
//! returns every period it finds, strongest first. [`detect_period`]
//! returns the strongest one.
//!
//! This is a heuristic, not a test. It finds the period a series
//! repeats at, when the repetition is strong enough to show in the
//! autocorrelation. To check that a period is real, follow it with a
//! seasonality test such as [`qs_test`](super::qs_test).

use crate::stats::acf;
use crate::stats::distributions::norm_ppf;
use crate::validation::has_non_finite;

/// One seasonal period found by [`find_periods`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodCandidate {
    /// The period, in observations.
    pub period: usize,
    /// Autocorrelation of the detrended series at that lag. Closer to 1
    /// means the series repeats more exactly.
    pub acf: f64,
}

/// Find the seasonal periods of a series from peaks in its
/// autocorrelation, strongest first.
///
/// A series that repeats every `m` observations is correlated with
/// itself `m` steps back, so its autocorrelation peaks at lag `m`. The
/// function:
///
/// 1. removes a straight-line trend, which would otherwise swamp the
///    autocorrelation;
/// 2. computes the autocorrelation up to `max_period`, or half the
///    series length when that is `None`;
/// 3. keeps each lag of 2 or more that is a local peak, lies above the
///    white-noise band, and rises above the lowest point before it by
///    at least that band. The band is set so that white noise clears
///    it at *any* searched lag about 5% of the time;
/// 4. drops a peak at a multiple of a shorter period, since a 12-month
///    cycle also peaks at 24 and 36. A multiple is kept when it stands
///    clear of the multiples either side of it, which marks a longer
///    cycle of its own.
///
/// What is left is sorted by autocorrelation. A series with two cycles
/// where one is a multiple of the other, such as hourly data with daily
/// and weekly patterns, gives both.
///
/// Two overlapping cycles that don't line up, such as weekly and yearly
/// patterns in daily data, pull each other's peaks off by a lag or two
/// and can add spurious ones. Use `max_period` to search for the short
/// cycle on its own, remove it, and search again for the long one.
///
/// A period longer than half the series can't be found: it needs two
/// full cycles to show. Trends that aren't close to a straight line can
/// leave slow swings in the autocorrelation that look like long
/// periods, so difference or detrend such a series first.
///
/// Returns an empty list for a series with fewer than 8 points, a
/// non-finite value, or no variance, and when no peak qualifies.
///
/// ```
/// use gannet::diagnostics::find_periods;
///
/// // A monthly pattern on a rising trend.
/// let y: Vec<f64> = (0..240)
///     .map(|t| 0.05 * t as f64 + (2.0 * std::f64::consts::PI * t as f64 / 12.0).sin())
///     .collect();
/// let found = find_periods(&y, None);
/// assert_eq!(found[0].period, 12);
/// ```
pub fn find_periods(y: &[f64], max_period: Option<usize>) -> Vec<PeriodCandidate> {
    let n = y.len();
    if n < 8 || has_non_finite(y) {
        return Vec::new();
    }
    let longest = max_period.unwrap_or(n / 2).min(n / 2);
    if longest < 2 {
        return Vec::new();
    }
    let r = acf(&detrend(y), (longest + 1).min(n - 1));
    if r.iter().any(|v| v.is_nan()) {
        return Vec::new();
    }
    // Many lags are searched, so the 5% level is shared among them.
    // Otherwise white noise would clear a per-lag band at some lag in
    // most series.
    let lags = (longest - 1) as f64;
    let band = norm_ppf(1.0 - 0.025 / lags) / (n as f64).sqrt();
    // For one comparison at a known lag the usual 95% band is enough.
    let single = 1.96 / (n as f64).sqrt();

    // Local peaks that stand clear of the noise band and of the lowest
    // autocorrelation before them.
    let mut peaks: Vec<PeriodCandidate> = Vec::new();
    let mut lowest = r[1];
    for k in 2..=longest {
        lowest = lowest.min(r[k - 1]);
        let next = r.get(k + 1).copied().unwrap_or(f64::NEG_INFINITY);
        if r[k] > r[k - 1] && r[k] >= next && r[k] > band && r[k] - lowest >= band {
            peaks.push(PeriodCandidate {
                period: k,
                acf: r[k],
            });
        }
    }

    // Shortest first, so a base period is kept before its multiples.
    let mut kept: Vec<PeriodCandidate> = Vec::new();
    for p in peaks {
        // A multiple of a shorter period is its echo, unless it stands
        // above the echoes on either side of it: a weekly cycle in
        // hourly data peaks at 168 above the daily echoes at 144 and 192.
        let echo = kept.iter().any(|q| {
            if p.period % q.period != 0 {
                return false;
            }
            let before = r[p.period - q.period];
            let after = r.get(p.period + q.period).copied().unwrap_or(before);
            p.acf - before.max(after) < single
        });
        if !echo {
            kept.push(p);
        }
    }
    kept.sort_by(|a, b| b.acf.total_cmp(&a.acf));
    kept
}

/// The strongest seasonal period of a series, or `None` when it shows
/// no repeating pattern.
///
/// This is the first entry of [`find_periods`]; see there for the
/// method and its limits. Pass the result to anything that takes a
/// period, such as `stl` or `auto_arima`.
///
/// ```
/// use gannet::diagnostics::detect_period;
///
/// // A weekly pattern.
/// let y: Vec<f64> = (0..140).map(|t| [5.0, 3.0, 2.0, 2.5, 4.0, 8.0, 9.0][t % 7]).collect();
/// assert_eq!(detect_period(&y, None), Some(7));
///
/// // A straight line repeats at no period.
/// let line: Vec<f64> = (0..140).map(|t| t as f64).collect();
/// assert_eq!(detect_period(&line, None), None);
/// ```
pub fn detect_period(y: &[f64], max_period: Option<usize>) -> Option<usize> {
    find_periods(y, max_period).first().map(|c| c.period)
}

/// Subtract the least-squares line through the series.
fn detrend(y: &[f64]) -> Vec<f64> {
    let n = y.len() as f64;
    let t_mean = (n - 1.0) / 2.0;
    let y_mean = y.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, &v) in y.iter().enumerate() {
        let dt = i as f64 - t_mean;
        sxy += dt * (v - y_mean);
        sxx += dt * dt;
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    y.iter()
        .enumerate()
        .map(|(i, &v)| v - y_mean - slope * (i as f64 - t_mean))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    fn wave(t: usize, m: usize) -> f64 {
        (2.0 * std::f64::consts::PI * t as f64 / m as f64).sin()
    }

    #[test]
    fn finds_common_periods_under_noise_and_trend() {
        for (m, n) in [(4, 80), (7, 140), (12, 240), (24, 480), (52, 520)] {
            for seed in 1..=10 {
                let e = noise(n, seed);
                let y: Vec<f64> = (0..n)
                    .map(|t| 0.02 * t as f64 + 2.0 * wave(t, m) + e[t])
                    .collect();
                assert_eq!(detect_period(&y, None), Some(m), "m={m} seed={seed}");
            }
        }
    }

    #[test]
    fn finds_a_non_sinusoidal_pattern() {
        let e = noise(210, 3);
        let shape = [5.0, 3.0, 2.0, 2.5, 4.0, 8.0, 9.0];
        let y: Vec<f64> = (0..210).map(|t| shape[t % 7] + e[t]).collect();
        let found = find_periods(&y, None);
        assert_eq!(found[0].period, 7);
        // The echoes at 14, 21, ... are folded into the base period.
        assert!(found.iter().all(|c| c.period % 7 != 0 || c.period == 7));
    }

    #[test]
    fn finds_two_nested_periods() {
        let n = 24 * 7 * 8;
        let e = noise(n, 5);
        // A daily shape whose height depends on the day of the week.
        let weekday = [1.0, 1.1, 1.2, 1.1, 1.3, 0.4, 0.3];
        let y: Vec<f64> = (0..n)
            .map(|t| 3.0 * wave(t, 24) * weekday[(t / 24) % 7] + weekday[(t / 24) % 7] + e[t])
            .collect();
        let periods: Vec<usize> = find_periods(&y, None).iter().map(|c| c.period).collect();
        assert!(periods.contains(&24), "{periods:?}");
        assert!(periods.contains(&168), "{periods:?}");
    }

    #[test]
    fn max_period_limits_the_search() {
        let y: Vec<f64> = (0..480).map(|t| wave(t, 24)).collect();
        assert_eq!(detect_period(&y, Some(30)), Some(24));
        assert_eq!(detect_period(&y, Some(20)), None);
    }

    #[test]
    fn white_noise_has_no_period() {
        let hits = (1..=40)
            .filter(|&seed| detect_period(&noise(200, seed), None).is_some())
            .count();
        // The band targets about 5% false alarms per series.
        assert!(hits <= 4, "{hits} of 40 noise series reported a period");
    }

    #[test]
    fn degenerate_inputs_give_nothing() {
        assert!(find_periods(&[1.0, 2.0, 3.0], None).is_empty());
        assert!(find_periods(&[4.0; 50], None).is_empty());
        let line: Vec<f64> = (0..50).map(|t| 3.0 * t as f64).collect();
        assert!(find_periods(&line, None).is_empty());
        let mut y: Vec<f64> = (0..50).map(|t| wave(t, 5)).collect();
        y[9] = f64::NAN;
        assert!(find_periods(&y, None).is_empty());
        assert_eq!(detect_period(&[], None), None);
    }
}
