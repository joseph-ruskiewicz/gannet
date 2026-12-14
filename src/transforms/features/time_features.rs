//! Regressor columns built from the time index: a trend, seasonal
//! dummies, and Fourier terms.
//!
//! Each builder takes the number of rows `n` and the time index of the
//! first row, `start`. Build the fitting columns with `start = 0` and
//! the forecast columns with `start = n`, and the two line up.
//!
//! Use them as regressors in
//! [`linear_regression`](crate::models::regressors::linear_regression)
//! or as `predictors` in `arima_with_predictors`.
//! [`lag_regression`](crate::models::regressors::lag_regression)
//! builds them itself when asked.

use std::f64::consts::PI;

/// A straight-line trend: `start + 1, start + 2, …` for `n` rows.
///
/// ```
/// use gannet::transforms::features::linear_trend;
///
/// assert_eq!(linear_trend(3, 0), [1.0, 2.0, 3.0]);
/// // The next two rows, for forecasting.
/// assert_eq!(linear_trend(2, 3), [4.0, 5.0]);
/// ```
pub fn linear_trend(n: usize, start: usize) -> Vec<f64> {
    (start..start + n).map(|t| (t + 1) as f64).collect()
}

/// Seasonal dummy columns: one 0/1 column per season, leaving out the
/// first.
///
/// Returns `period − 1` columns of `n` rows. Column `i` is 1 where the
/// time index falls in season `i + 1`, counting seasons from 0 at time
/// 0. The first season is left out so the columns can sit beside an
/// intercept: its level is the intercept, and each coefficient is a
/// season's difference from it.
///
/// ```
/// use gannet::transforms::features::seasonal_dummies;
///
/// let d = seasonal_dummies(5, 3, 0);
/// assert_eq!(d.len(), 2);
/// assert_eq!(d[0], [0.0, 1.0, 0.0, 0.0, 1.0]); // season 1
/// assert_eq!(d[1], [0.0, 0.0, 1.0, 0.0, 0.0]); // season 2
/// ```
///
/// # Panics
///
/// Panics if `period < 2`.
pub fn seasonal_dummies(n: usize, period: usize, start: usize) -> Vec<Vec<f64>> {
    assert!(period >= 2, "period must be at least 2");
    (1..period)
        .map(|season| {
            (start..start + n)
                .map(|t| if t % period == season { 1.0 } else { 0.0 })
                .collect()
        })
        .collect()
}

/// Fourier terms: sine and cosine pairs that trace a smooth seasonal
/// pattern.
///
/// Returns the columns `sin(2πjt / period)`, `cos(2πjt / period)` for
/// `j = 1..=k`, in that order, over times `t = start..start + n`. A few
/// pairs describe a long season with far fewer columns than dummies
/// need, and `period` need not be whole: 365.25 for daily data, or
/// 52.18 for weekly.
///
/// `k` sets how wiggly the pattern can be. `k = period / 2` is as
/// flexible as a full set of dummies. When `2j` equals `period` the
/// sine is zero at every row, so that column is left out.
///
/// ```
/// use gannet::transforms::features::fourier_terms;
///
/// let f = fourier_terms(24, 12.0, 2, 0);
/// assert_eq!(f.len(), 4); // sin, cos, sin, cos
/// assert!((f[1][0] - 1.0).abs() < 1e-12); // cos(0)
///
/// // k = period / 2 drops the last sine.
/// assert_eq!(fourier_terms(8, 4.0, 2, 0).len(), 3);
/// ```
///
/// # Panics
///
/// Panics if `period` is not finite and positive, or `2k > period`.
pub fn fourier_terms(n: usize, period: f64, k: usize, start: usize) -> Vec<Vec<f64>> {
    assert!(
        period.is_finite() && period > 0.0,
        "period must be finite and positive"
    );
    assert!(2.0 * k as f64 <= period, "k must be at most period / 2");
    let mut columns = Vec::with_capacity(2 * k);
    for j in 1..=k {
        let angle = |t: usize| 2.0 * PI * j as f64 * t as f64 / period;
        if 2.0 * j as f64 != period {
            columns.push((start..start + n).map(|t| angle(t).sin()).collect());
        }
        columns.push((start..start + n).map(|t| angle(t).cos()).collect());
    }
    columns
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forecast_rows_continue_the_fitting_rows() {
        let all = seasonal_dummies(20, 7, 0);
        let (head, tail) = (seasonal_dummies(14, 7, 0), seasonal_dummies(6, 7, 14));
        for c in 0..6 {
            assert_eq!(all[c], [head[c].clone(), tail[c].clone()].concat());
        }
        let all = fourier_terms(20, 7.0, 3, 0);
        let (head, tail) = (fourier_terms(14, 7.0, 3, 0), fourier_terms(6, 7.0, 3, 14));
        assert_eq!(all.len(), 6);
        for c in 0..6 {
            assert_eq!(all[c], [head[c].clone(), tail[c].clone()].concat());
        }
        assert_eq!(linear_trend(0, 5), Vec::<f64>::new());
    }

    #[test]
    fn dummies_cover_every_season_but_the_first() {
        let d = seasonal_dummies(12, 4, 0);
        for t in 0..12 {
            let hits: f64 = d.iter().map(|c| c[t]).sum();
            assert_eq!(hits, if t % 4 == 0 { 0.0 } else { 1.0 });
        }
    }

    #[test]
    fn fourier_terms_repeat_each_period() {
        let f = fourier_terms(30, 7.5, 2, 0);
        for c in &f {
            // 15 steps is two full periods.
            for t in 0..15 {
                assert!((c[t] - c[t + 15]).abs() < 1e-12);
            }
        }
        // Non-integer period near the limit keeps both terms.
        assert_eq!(fourier_terms(4, 4.5, 2, 0).len(), 4);
    }

    #[test]
    #[should_panic(expected = "k must be at most period / 2")]
    fn fourier_order_is_bounded() {
        fourier_terms(10, 4.0, 3, 0);
    }

    #[test]
    #[should_panic(expected = "period must be at least 2")]
    fn dummies_need_two_seasons() {
        seasonal_dummies(10, 1, 0);
    }
}
