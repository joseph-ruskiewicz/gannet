//! Differencing: [`Differencer`] / [`difference`] and
//! [`SeasonalDifferencer`] / [`seasonal_difference`].
//!
//! Differencing removes trend (regular, lag 1) or a repeating seasonal
//! level (seasonal, lag `period`) so a series is closer to stationary.
//! Use [`ndiffs`](crate::diagnostics::ndiffs) and
//! [`nsdiffs`](crate::diagnostics::nsdiffs) to choose the orders.
//!
//! The functions are stateless and shorten the series: each order of
//! differencing drops `lag` leading values. The fitted types also
//! remember the values that differencing discards, so they can undo it
//! two ways:
//!
//! - `inverse_transform` rebuilds the fitted series from its differences.
//! - `inverse_forecast` integrates forecasts made on the differenced
//!   scale, continuing from the end of the fitted series.
//!
//! To apply both kinds, chain them: seasonal first, then regular, and
//! invert in the reverse order.
//!
//! `NaN` inputs propagate into every difference they touch.

use crate::error::DifferenceError;

/// Regular differencing of order `d`: apply `y[t] − y[t−1]` `d` times.
/// Matches R `diff(y, differences = d)` and `numpy.diff(y, n = d)`.
///
/// The output has `y.len() − d` values, or none when `y` has `d` or
/// fewer. `d = 0` returns a copy.
pub fn difference(y: &[f64], d: usize) -> Vec<f64> {
    lag_difference(y, 1, d)
}

/// Seasonal differencing of order `d`: apply `y[t] − y[t−period]` `d`
/// times. Matches R `diff(y, lag = period, differences = d)`.
///
/// The output has `y.len() − d·period` values, or none when `y` is that
/// short. Returns [`DifferenceError::InvalidPeriod`] when `period` is 0.
pub fn seasonal_difference(
    y: &[f64],
    period: usize,
    d: usize,
) -> Result<Vec<f64>, DifferenceError> {
    if period == 0 {
        return Err(DifferenceError::InvalidPeriod);
    }
    Ok(lag_difference(y, period, d))
}

/// Apply `y[t] − y[t−lag]` `order` times. `lag` must be at least 1.
fn lag_difference(y: &[f64], lag: usize, order: usize) -> Vec<f64> {
    // Two slices offset by the lag, so the subtraction vectorises.
    let step = |v: &[f64]| -> Vec<f64> {
        v[lag..]
            .iter()
            .zip(v)
            .map(|(now, then)| now - then)
            .collect()
    };
    if order == 0 {
        return y.to_vec();
    }
    if y.len() <= lag {
        return Vec::new();
    }
    let mut cur = step(y);
    for _ in 1..order {
        if cur.len() <= lag {
            return Vec::new();
        }
        cur = step(&cur);
    }
    cur
}

/// What differencing throws away, kept so it can be undone.
///
/// Level `k` is the series after `k` rounds of differencing. For each
/// level below `order`, `heads[k]` holds its first `lag` values and
/// `tails[k]` its last `lag` values.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct LagState {
    lag: usize,
    heads: Vec<Vec<f64>>,
    tails: Vec<Vec<f64>>,
}

impl LagState {
    fn fit(y: &[f64], lag: usize, order: usize) -> Result<Self, DifferenceError> {
        if lag == 0 {
            return Err(DifferenceError::InvalidPeriod);
        }
        let min = lag.saturating_mul(order);
        if y.len() < min {
            return Err(DifferenceError::TooShort { n: y.len(), min });
        }
        let mut heads = Vec::with_capacity(order);
        let mut tails = Vec::with_capacity(order);
        let mut cur = y.to_vec();
        for _ in 0..order {
            heads.push(cur[..lag].to_vec());
            tails.push(cur[cur.len() - lag..].to_vec());
            cur = (lag..cur.len()).map(|t| cur[t] - cur[t - lag]).collect();
        }
        Ok(Self { lag, heads, tails })
    }

    fn order(&self) -> usize {
        self.heads.len()
    }

    fn transform(&self, y: &[f64]) -> Vec<f64> {
        lag_difference(y, self.lag, self.order())
    }

    /// Rebuild the fitted series from its differences.
    fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        let lag = self.lag;
        let mut cur = z.to_vec();
        for head in self.heads.iter().rev() {
            let mut out = Vec::with_capacity(cur.len() + lag);
            out.extend_from_slice(head);
            for (i, &w) in cur.iter().enumerate() {
                out.push(out[i] + w);
            }
            cur = out;
        }
        cur
    }

    /// Integrate values that follow the end of the fitted series.
    fn inverse_forecast(&self, z: &[f64]) -> Vec<f64> {
        let lag = self.lag;
        let mut cur = z.to_vec();
        for tail in self.tails.iter().rev() {
            for i in 0..cur.len() {
                let prev = if i < lag { tail[i] } else { cur[i - lag] };
                cur[i] += prev;
            }
        }
        cur
    }
}

/// Regular differencing of a fixed order, with the state needed to
/// undo it.
///
/// ```ignore
/// let diff = Differencer::fit(&y_train, 1)?;
/// let w_train = diff.transform(&y_train);
/// // …model on w_train, forecast w_hat…
/// let y_hat = diff.inverse_forecast(&w_hat);
/// ```
///
/// For a one-shot call that needs no inverse, the free [`difference`]
/// function is shorter.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Differencer {
    state: LagState,
}

impl Differencer {
    /// Remember the first and last `d` values of `y` at each level of
    /// differencing. Returns [`DifferenceError::TooShort`] when `y` has
    /// fewer than `d` values.
    pub fn fit(y: &[f64], d: usize) -> Result<Self, DifferenceError> {
        Ok(Self {
            state: LagState::fit(y, 1, d)?,
        })
    }

    /// The differencing order `d`.
    #[inline]
    pub fn order(&self) -> usize {
        self.state.order()
    }

    /// Difference `y` `d` times. Same as [`difference`]; the output has
    /// `y.len() − d` values.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        self.state.transform(y)
    }

    /// Rebuild a series from its differences, starting from the fitted
    /// series' leading values. `inverse_transform(&transform(&y))`
    /// returns the fitted `y`. The output has `z.len() + d` values.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        self.state.inverse_transform(z)
    }

    /// Integrate forecasts made on the differenced scale. `z[0]` is
    /// taken as the first step after the end of the fitted series. The
    /// output has `z.len()` values in original units.
    pub fn inverse_forecast(&self, z: &[f64]) -> Vec<f64> {
        self.state.inverse_forecast(z)
    }
}

/// Seasonal differencing at lag `period`, with the state needed to
/// undo it. Parallels [`Differencer`].
///
/// ```ignore
/// let sdiff = SeasonalDifferencer::fit(&y_train, 12, 1)?;
/// let w_train = sdiff.transform(&y_train);
/// // …model on w_train, forecast w_hat…
/// let y_hat = sdiff.inverse_forecast(&w_hat);
/// ```
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SeasonalDifferencer {
    state: LagState,
}

impl SeasonalDifferencer {
    /// Remember the first and last `period` values of `y` at each level
    /// of differencing. Returns [`DifferenceError::InvalidPeriod`] when
    /// `period` is 0 and [`DifferenceError::TooShort`] when `y` has
    /// fewer than `d·period` values.
    pub fn fit(y: &[f64], period: usize, d: usize) -> Result<Self, DifferenceError> {
        Ok(Self {
            state: LagState::fit(y, period, d)?,
        })
    }

    /// The seasonal period (the differencing lag).
    #[inline]
    pub fn period(&self) -> usize {
        self.state.lag
    }

    /// The seasonal differencing order `d`.
    #[inline]
    pub fn order(&self) -> usize {
        self.state.order()
    }

    /// Seasonally difference `y` `d` times. Same as [`seasonal_difference`];
    /// the output has `y.len() − d·period` values.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        self.state.transform(y)
    }

    /// Rebuild a series from its seasonal differences, starting from
    /// the fitted series' leading values. The output has
    /// `z.len() + d·period` values.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        self.state.inverse_transform(z)
    }

    /// Integrate forecasts made on the seasonally differenced scale.
    /// `z[0]` is taken as the first step after the end of the fitted
    /// series. The output has `z.len()` values in original units.
    pub fn inverse_forecast(&self, z: &[f64]) -> Vec<f64> {
        self.state.inverse_forecast(z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn fixture(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                0.05 * t * t + 3.0 * (t * 0.9).sin() + 10.0 * (t / 6.0).cos()
            })
            .collect()
    }

    fn assert_close(a: &[f64], b: &[f64]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_relative_eq!(x, y, max_relative = 1e-10, epsilon = 1e-9);
        }
    }

    #[test]
    fn difference_matches_r_diff() {
        // R: diff(c(1, 4, 9, 16, 25)) and diff(..., differences = 2)
        let y = [1.0, 4.0, 9.0, 16.0, 25.0];
        assert_eq!(difference(&y, 1), vec![3.0, 5.0, 7.0, 9.0]);
        assert_eq!(difference(&y, 2), vec![2.0, 2.0, 2.0]);
        assert_eq!(difference(&y, 0), y.to_vec());
    }

    #[test]
    fn difference_short_input_is_empty() {
        assert!(difference(&[], 1).is_empty());
        assert!(difference(&[1.0], 1).is_empty());
        assert!(difference(&[1.0, 2.0], 2).is_empty());
        assert!(difference(&[1.0, 2.0], 5).is_empty());
    }

    #[test]
    fn difference_propagates_nan() {
        let out = difference(&[1.0, f64::NAN, 4.0, 6.0], 1);
        assert!(out[0].is_nan() && out[1].is_nan());
        assert_eq!(out[2], 2.0);
    }

    #[test]
    fn seasonal_difference_matches_r_diff_lag() {
        // R: diff(c(1, 2, 3, 5, 7, 9, 12, 15, 18), lag = 3)
        let y = [1.0, 2.0, 3.0, 5.0, 7.0, 9.0, 12.0, 15.0, 18.0];
        assert_eq!(
            seasonal_difference(&y, 3, 1).unwrap(),
            vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        // differences = 2
        assert_eq!(seasonal_difference(&y, 3, 2).unwrap(), vec![3.0, 3.0, 3.0]);
        assert_eq!(seasonal_difference(&y, 3, 0).unwrap(), y.to_vec());
        assert!(seasonal_difference(&y, 3, 3).unwrap().is_empty());
    }

    #[test]
    fn seasonal_difference_period_one_is_regular_difference() {
        let y = fixture(30);
        assert_eq!(seasonal_difference(&y, 1, 2).unwrap(), difference(&y, 2));
    }

    #[test]
    fn seasonal_difference_rejects_zero_period() {
        assert_eq!(
            seasonal_difference(&[1.0, 2.0], 0, 1).unwrap_err(),
            DifferenceError::InvalidPeriod
        );
        assert_eq!(
            SeasonalDifferencer::fit(&[1.0, 2.0], 0, 1).unwrap_err(),
            DifferenceError::InvalidPeriod
        );
    }

    #[test]
    fn differencer_transform_matches_free_function() {
        let y = fixture(40);
        for d in 0..=3 {
            let diff = Differencer::fit(&y, d).unwrap();
            assert_eq!(diff.order(), d);
            assert_eq!(diff.transform(&y), difference(&y, d));
        }
    }

    #[test]
    fn differencer_inverse_transform_roundtrips() {
        let y = fixture(40);
        for d in 0..=3 {
            let diff = Differencer::fit(&y, d).unwrap();
            assert_close(&diff.inverse_transform(&diff.transform(&y)), &y);
        }
    }

    #[test]
    fn differencer_inverse_forecast_continues_the_series() {
        // Fit on the first 30 points. The differences of the full series
        // past that point, integrated, must give back the held-out tail.
        let y = fixture(40);
        let (train, test) = y.split_at(30);
        for d in 0..=3 {
            let diff = Differencer::fit(train, d).unwrap();
            let w_full = difference(&y, d);
            let w_future = &w_full[w_full.len() - test.len()..];
            assert_close(&diff.inverse_forecast(w_future), test);
        }
    }

    #[test]
    fn differencer_inverse_forecast_d1_is_cumsum_from_last() {
        let diff = Differencer::fit(&[2.0, 5.0, 10.0], 1).unwrap();
        assert_eq!(
            diff.inverse_forecast(&[1.0, 2.0, 3.0]),
            vec![11.0, 13.0, 16.0]
        );
        assert!(diff.inverse_forecast(&[]).is_empty());
    }

    #[test]
    fn differencer_fit_rejects_short_input() {
        assert_eq!(
            Differencer::fit(&[1.0], 2).unwrap_err(),
            DifferenceError::TooShort { n: 1, min: 2 }
        );
        // Exactly d values is enough to store the state.
        let diff = Differencer::fit(&[1.0, 3.0], 2).unwrap();
        assert!(diff.transform(&[1.0, 3.0]).is_empty());
        assert_eq!(diff.inverse_transform(&[]), vec![1.0, 3.0]);
    }

    #[test]
    fn seasonal_differencer_roundtrips() {
        let y = fixture(60);
        for (period, d) in [(4, 1), (12, 1), (7, 2), (1, 1)] {
            let sdiff = SeasonalDifferencer::fit(&y, period, d).unwrap();
            assert_eq!(sdiff.period(), period);
            assert_eq!(sdiff.order(), d);
            let w = sdiff.transform(&y);
            assert_eq!(w, seasonal_difference(&y, period, d).unwrap());
            assert_close(&sdiff.inverse_transform(&w), &y);
        }
    }

    #[test]
    fn seasonal_differencer_inverse_forecast_continues_the_series() {
        // Horizon 20 is longer than the period, so the integration has
        // to feed on its own output.
        let y = fixture(80);
        let (train, test) = y.split_at(60);
        for (period, d) in [(4, 1), (12, 1), (7, 2)] {
            let sdiff = SeasonalDifferencer::fit(train, period, d).unwrap();
            let w_full = seasonal_difference(&y, period, d).unwrap();
            let w_future = &w_full[w_full.len() - test.len()..];
            assert_close(&sdiff.inverse_forecast(w_future), test);
        }
    }

    #[test]
    fn seasonal_differencer_fit_rejects_short_input() {
        assert_eq!(
            SeasonalDifferencer::fit(&fixture(20), 12, 2).unwrap_err(),
            DifferenceError::TooShort { n: 20, min: 24 }
        );
    }

    #[test]
    fn seasonal_then_regular_chain_roundtrips() {
        // The SARIMA-style (d = 1, D = 1) pipeline: seasonal first, then
        // regular; invert in reverse order.
        let y = fixture(80);
        let (train, test) = y.split_at(60);
        let sdiff = SeasonalDifferencer::fit(train, 12, 1).unwrap();
        let s_train = sdiff.transform(train);
        let diff = Differencer::fit(&s_train, 1).unwrap();
        let w_train = diff.transform(&s_train);

        let back = sdiff.inverse_transform(&diff.inverse_transform(&w_train));
        assert_close(&back, train);

        let w_full = difference(&seasonal_difference(&y, 12, 1).unwrap(), 1);
        let w_future = &w_full[w_full.len() - test.len()..];
        let y_hat = sdiff.inverse_forecast(&diff.inverse_forecast(w_future));
        assert_close(&y_hat, test);
    }
}
