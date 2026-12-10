//! Differencing-order selection: how many times to difference a series
//! before fitting an ARIMA model.
//!
//! These functions run a test repeatedly and return a decision, where
//! the tests themselves return a statistic and a p-value:
//!
//! - [`ndiffs`] picks the ordinary differencing order `d` by differencing
//!   until [`kpss`] stops rejecting stationarity.
//! - `nsdiffs` picks the seasonal differencing order `D` by seasonally
//!   differencing while `seasonal_strength` stays above 0.64. It
//!   decomposes the series, so it needs the `models` Cargo feature.
//!
//! - [`nsdiffs_with`] does the same with a seasonal unit-root test in
//!   place of the strength measure: [`ocsb`] or [`canova_hansen`].
//!
//! `auto_arima` uses `ndiffs` and `nsdiffs` to fix `d` and `D` before it
//! searches over the other orders.

#[cfg(feature = "models")]
use super::seasonality::seasonal_strength;
use super::seasonality::{canova_hansen, ocsb, OcsbOpts};
use super::stationarity::{kpss, KpssRegression};

/// Choose ordinary differencing order `d` by iterating KPSS until the
/// series is judged stationary, capped at `max_d`. Matches the
/// `auto_arima` / `forecast::ndiffs(test="kpss")` default.
pub fn ndiffs(y: &[f64], max_d: u32) -> u32 {
    let mut cur: Vec<f64> = y.to_vec();
    let mut d = 0u32;
    while d < max_d {
        if cur.len() < 8 {
            return d;
        }
        let r = kpss(&cur, KpssRegression::Constant);
        if !r.reject_stationarity {
            return d;
        }
        cur = (1..cur.len()).map(|i| cur[i] - cur[i - 1]).collect();
        d += 1;
    }
    d
}

#[cfg(feature = "models")]
/// Choose seasonal differencing order `D` from the seasonal-strength
/// heuristic, capped at `max_big_d`. Matches
/// `forecast::nsdiffs(test="seas")`.
pub fn nsdiffs(y: &[f64], period: u32, max_big_d: u32) -> u32 {
    if period < 2 || max_big_d == 0 {
        return 0;
    }
    let mut cur: Vec<f64> = y.to_vec();
    let mut big_d = 0u32;
    while big_d < max_big_d {
        if cur.len() < 2 * period as usize {
            return big_d;
        }
        let strength = seasonal_strength(&cur, period);
        if strength <= 0.64 {
            return big_d;
        }
        let m = period as usize;
        cur = (m..cur.len()).map(|i| cur[i] - cur[i - m]).collect();
        big_d += 1;
    }
    big_d
}

/// The test [`nsdiffs_with`] uses to decide on a seasonal difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeasonalDiffTest {
    /// Difference while `seasonal_strength` is above 0.64. This is what
    /// `nsdiffs` does, and R's `nsdiffs(test = "seas")`.
    #[cfg(feature = "models")]
    #[cfg_attr(docsrs, doc(cfg(feature = "models")))]
    Strength,
    /// Difference while [`ocsb`] does not reject a seasonal unit root,
    /// with up to 3 lags chosen by AIC. R's `nsdiffs(test = "ocsb")`.
    Ocsb,
    /// Difference while [`canova_hansen`] rejects a stable seasonal
    /// pattern. R's `nsdiffs(test = "ch")`.
    CanovaHansen,
}

/// Choose seasonal differencing order `D` with the given test, capped
/// at `max_big_d`.
///
/// The loop is that of R's `forecast::nsdiffs`: test the series, and
/// while the test says to difference, take a seasonal difference and
/// test again. It stops early when the differenced series is constant
/// or shorter than two periods.
///
/// The tests can disagree. `Ocsb` and `CanovaHansen` are formal tests
/// with opposite null hypotheses, and both lose power on short series
/// with long periods. `Strength` is a rule of thumb that asks how much
/// of the variance the seasonal component explains.
///
/// Returns 0 when `period` is less than 2, `max_big_d` is 0, the series
/// is constant, or it is no longer than one period. A test that can't
/// run on the series counts as "don't difference".
///
/// ```
/// use gannet::diagnostics::{nsdiffs_with, SeasonalDiffTest};
///
/// // Each quarter adds a shock to the same quarter a year before.
/// let mut y = vec![0.0; 120];
/// let mut x: u64 = 1;
/// for t in 0..120 {
///     x = (x * 1103515245 + 12345) % 2147483648;
///     let shock = x as f64 / 2147483648.0 - 0.5;
///     y[t] = if t >= 4 { y[t - 4] } else { 0.0 } + shock;
/// }
/// assert_eq!(nsdiffs_with(&y, 4, 1, SeasonalDiffTest::Ocsb), 1);
/// ```
pub fn nsdiffs_with(y: &[f64], period: u32, max_big_d: u32, test: SeasonalDiffTest) -> u32 {
    let m = period as usize;
    let constant = |v: &[f64]| v.windows(2).all(|w| w[0] == w[1]);
    if period < 2 || max_big_d == 0 || y.len() <= m || constant(y) {
        return 0;
    }
    let needs_diff = |v: &[f64]| match test {
        #[cfg(feature = "models")]
        SeasonalDiffTest::Strength => seasonal_strength(v, period) > 0.64,
        SeasonalDiffTest::Ocsb => ocsb(v, m, OcsbOpts::new()).seasonal_unit_root,
        SeasonalDiffTest::CanovaHansen => canova_hansen(v, m).reject_stable_seasonality,
    };
    let mut cur: Vec<f64> = y.to_vec();
    let mut big_d = 0u32;
    let mut go = needs_diff(&cur);
    while go && big_d < max_big_d {
        big_d += 1;
        cur = (m..cur.len()).map(|i| cur[i] - cur[i - m]).collect();
        if constant(&cur) {
            return big_d;
        }
        go = cur.len() >= 2 * m && big_d < max_big_d && needs_diff(&cur);
    }
    big_d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seasonal_walk(m: usize, n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        let mut y = vec![0.0; n];
        for t in 0..n {
            x = (x * 1103515245 + 12345) % 2147483648;
            let shock = x as f64 / 2147483648.0 - 0.5;
            y[t] = if t >= m { y[t - m] } else { 0.0 } + shock;
        }
        y
    }

    #[test]
    fn nsdiffs_with_ocsb_follows_the_test() {
        let walk = seasonal_walk(4, 120, 1);
        assert_eq!(nsdiffs_with(&walk, 4, 1, SeasonalDiffTest::Ocsb), 1);
        assert_eq!(nsdiffs_with(&walk, 4, 0, SeasonalDiffTest::Ocsb), 0);
        // White noise has no seasonal unit root.
        let noise: Vec<f64> = seasonal_walk(1, 121, 9)
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect();
        assert_eq!(nsdiffs_with(&noise, 4, 2, SeasonalDiffTest::Ocsb), 0);
    }

    #[test]
    fn nsdiffs_with_canova_hansen_follows_the_test() {
        let walk = seasonal_walk(4, 400, 3);
        let expect = canova_hansen(&walk, 4).reject_stable_seasonality as u32;
        assert_eq!(
            nsdiffs_with(&walk, 4, 1, SeasonalDiffTest::CanovaHansen),
            expect
        );
    }

    #[test]
    fn nsdiffs_with_degenerate_inputs_give_zero() {
        let walk = seasonal_walk(4, 120, 1);
        for test in [SeasonalDiffTest::Ocsb, SeasonalDiffTest::CanovaHansen] {
            assert_eq!(nsdiffs_with(&walk, 1, 1, test), 0);
            assert_eq!(nsdiffs_with(&walk[..4], 4, 1, test), 0);
            assert_eq!(nsdiffs_with(&[2.0; 60], 4, 1, test), 0);
        }
    }

    #[cfg(feature = "models")]
    #[test]
    fn nsdiffs_with_strength_agrees_with_nsdiffs() {
        let walk = seasonal_walk(12, 240, 5);
        assert_eq!(
            nsdiffs_with(&walk, 12, 1, SeasonalDiffTest::Strength),
            nsdiffs(&walk, 12, 1)
        );
    }

    #[test]
    fn ndiffs_random_walk_returns_one() {
        let mut s = 1u64;
        let n = 500usize;
        let mut y = vec![0.0f64; n];
        for t in 1..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u1 = (s as f64 / u64::MAX as f64).max(1e-300);
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u2 = s as f64 / u64::MAX as f64;
            let eps = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            y[t] = y[t - 1] + eps;
        }
        assert_eq!(ndiffs(&y, 2), 1);
    }
}
