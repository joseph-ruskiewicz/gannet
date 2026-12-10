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
//! `auto_arima` uses both to fix `d` and `D` before it searches over the
//! other orders.

#[cfg(feature = "models")]
use super::seasonality::seasonal_strength;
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

#[cfg(test)]
mod tests {
    use super::*;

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
