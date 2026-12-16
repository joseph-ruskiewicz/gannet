//! Simple moving average.

/// Centred simple moving average of length `window`.
///
/// The output has the same length as `y`, with each value aligned to
/// the middle of its window:
///
/// - **Odd `window`** `2k + 1`: the plain mean of `y[i−k..=i+k]`.
/// - **Even `window`** `m`: a `2×m` moving average, the mean of two
///   `m`-term averages offset by one step. It weights the two end
///   points by `1/(2m)` and the `m − 1` points between them by `1/m`,
///   which keeps the result centred on `i`.
///
/// The first and last `window / 2` positions are `NaN`, where the
/// window doesn't fit. A `window` of 0, or one longer than `y`, gives
/// all `NaN`. A `NaN` input makes every average that covers it `NaN`.
///
/// Matches R `forecast::ma(y, order = window, centre = TRUE)` and the
/// trend that `statsmodels.tsa.seasonal.seasonal_decompose` computes.
/// For a trailing window, see
/// [`rolling_mean`](crate::stats::rolling_mean).
///
/// ```
/// use gannet::transforms::sma;
///
/// let m = sma(&[1.0, 2.0, 3.0, 4.0, 5.0], 3);
/// assert!(m[0].is_nan() && m[4].is_nan());
/// assert_eq!(&m[1..4], &[2.0, 3.0, 4.0]);
/// ```
pub fn sma(y: &[f64], window: usize) -> Vec<f64> {
    let n = y.len();
    let mut out = vec![f64::NAN; n];
    if window == 0 || n < window {
        return out;
    }
    let half = window / 2;
    let odd = window % 2 == 1;
    // The plain sum of the inner terms of the window centred on `i`:
    // all `window` of them when it is odd, the `window − 1` between the
    // two half-weighted end points when it is even.
    let (lead, trail) = if odd {
        (half, half)
    } else {
        (half - 1, half - 1)
    };
    let inner = |i: usize| -> f64 { y[i - lead..=i + trail].iter().sum() };
    let finish = |i: usize, s: f64| -> f64 {
        if odd {
            s / window as f64
        } else {
            (y[i - half] + y[i + half] + 2.0 * s) / (2 * window) as f64
        }
    };
    // Slide the sum along instead of re-adding the window at each step,
    // and restart it from scratch every `RESYNC` steps so rounding can't
    // build up. A non-finite value would stick in a sliding sum, so such
    // a series takes the direct route.
    const RESYNC: usize = 32;
    if window < 8 || !y.iter().all(|v| v.is_finite()) {
        for (i, value) in out.iter_mut().enumerate().take(n - half).skip(half) {
            *value = finish(i, inner(i));
        }
        return out;
    }
    let mut s = 0.0;
    for i in half..(n - half) {
        if (i - half).is_multiple_of(RESYNC) {
            s = inner(i);
        } else {
            s += y[i + trail] - y[i - lead - 1];
        }
        out[i] = finish(i, s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn odd_window_is_plain_centred_mean() {
        let y = [2.0, 4.0, 9.0, 1.0, 5.0, 7.0, 3.0];
        let m = sma(&y, 5);
        assert!(m[0].is_nan() && m[1].is_nan() && m[5].is_nan() && m[6].is_nan());
        assert_relative_eq!(m[2], 21.0 / 5.0, max_relative = 1e-15);
        assert_relative_eq!(m[3], 26.0 / 5.0, max_relative = 1e-15);
        assert_relative_eq!(m[4], 25.0 / 5.0, max_relative = 1e-15);
    }

    #[test]
    fn even_window_is_two_by_m_average() {
        // R: forecast::ma(c(2, 4, 9, 1, 5, 7, 3), order = 4, centre = TRUE)
        //    NA NA 4.375 5.125 4.750 NA NA
        let y = [2.0, 4.0, 9.0, 1.0, 5.0, 7.0, 3.0];
        let m = sma(&y, 4);
        assert!(m[0].is_nan() && m[1].is_nan() && m[5].is_nan() && m[6].is_nan());
        assert_relative_eq!(m[2], 4.375, max_relative = 1e-15);
        assert_relative_eq!(m[3], 5.125, max_relative = 1e-15);
        assert_relative_eq!(m[4], 4.75, max_relative = 1e-15);
    }

    #[test]
    fn window_one_is_identity() {
        let y = [3.0, 1.0, 4.0];
        assert_eq!(sma(&y, 1), y.to_vec());
    }

    #[test]
    fn linear_series_is_reproduced_away_from_the_edges() {
        let y: Vec<f64> = (0..20).map(|i| 3.0 + 0.5 * i as f64).collect();
        for window in [3, 4, 7, 12] {
            let m = sma(&y, window);
            let half = window / 2;
            for i in half..(y.len() - half) {
                assert_relative_eq!(m[i], y[i], max_relative = 1e-12);
            }
        }
    }

    #[test]
    fn degenerate_windows_give_all_nan() {
        assert!(sma(&[], 3).is_empty());
        assert!(sma(&[1.0, 2.0], 0).iter().all(|v| v.is_nan()));
        assert!(sma(&[1.0, 2.0], 3).iter().all(|v| v.is_nan()));
    }

    #[test]
    fn nan_spreads_to_every_window_that_covers_it() {
        let m = sma(&[1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0, 7.0], 3);
        assert!(m[1].is_nan() && m[2].is_nan() && m[3].is_nan());
        assert_eq!(m[4], 5.0);
    }
}
