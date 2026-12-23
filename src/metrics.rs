//! Forecast accuracy metrics.
//!
//! Every function takes the observed values first and the forecasts
//! second, and returns one number. Lower is better, except for
//! [`r2_score`] (higher is better) and [`coverage`] (closer to the
//! nominal level is better). The slices
//! must be the same length; the functions panic if they aren't. An empty
//! pair gives `NaN`, and so does any `NaN` in the inputs.
//!
//! Which one to use:
//!
//! - [`mae`] and [`rmse`] are in the units of the series. `rmse`
//!   punishes large misses more.
//! - [`mape`] and [`smape`] are percentages, so they compare across
//!   series of different size. Both misbehave near zero.
//! - [`mase`] and [`rmsse`] divide by the error of a naive forecast on
//!   the training data. They compare across series and stay defined
//!   when the series touches zero.
//! - [`pinball_loss`] scores a quantile forecast, not a point forecast.
//! - [`coverage`] and [`winkler_score`] score a prediction interval:
//!   how often it holds the observed value, and how narrow it is while
//!   doing so.
//! - [`r2_score`] is the share of variance a forecast or regression
//!   explains.

fn check_lengths(actual: &[f64], forecast: &[f64]) -> Result<(), crate::error::MetricError> {
    if actual.len() != forecast.len() {
        return Err(crate::error::MetricError::LengthMismatch {
            actual: actual.len(),
            forecast: forecast.len(),
        });
    }
    Ok(())
}

/// Mean of `f(actual, forecast)` over the pairs. `NaN` when empty.
fn mean_of(actual: &[f64], forecast: &[f64], f: impl Fn(f64, f64) -> f64) -> f64 {
    let sum = crate::linalg::sum_map2(actual, forecast, f);
    sum / actual.len() as f64
}

/// Mean absolute error: the average of `|actual − forecast|`.
///
/// In the units of the series. A forecast that minimises it aims at the
/// median.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::mae;
///
/// assert_eq!(mae(&[1.0, 2.0, 3.0], &[1.0, 4.0, 2.0]), 1.0);
/// ```
#[track_caller]
pub fn mae(actual: &[f64], forecast: &[f64]) -> f64 {
    try_mae(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked mean absolute error. Returns a length mismatch instead of panicking.
pub fn try_mae(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    Ok(mean_of(actual, forecast, |a, p| (a - p).abs()))
}

/// Mean squared error: the average of `(actual − forecast)²`.
///
/// In squared units of the series. [`rmse`] is its square root.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::mse;
///
/// assert_eq!(mse(&[1.0, 2.0, 3.0], &[1.0, 4.0, 2.0]), 5.0 / 3.0);
/// ```
#[track_caller]
pub fn mse(actual: &[f64], forecast: &[f64]) -> f64 {
    try_mse(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked mean squared error. Returns a length mismatch instead of panicking.
pub fn try_mse(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    Ok(mean_of(actual, forecast, |a, p| (a - p) * (a - p)))
}

/// Root mean squared error: the square root of [`mse`].
///
/// In the units of the series. Large misses count for more than in
/// [`mae`], and a forecast that minimises it aims at the mean.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::rmse;
///
/// assert_eq!(rmse(&[0.0, 0.0], &[3.0, 4.0]), 12.5f64.sqrt());
/// ```
#[track_caller]
pub fn rmse(actual: &[f64], forecast: &[f64]) -> f64 {
    try_rmse(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked root mean squared error. Returns a length mismatch instead of panicking.
pub fn try_rmse(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    Ok(try_mse(actual, forecast)?.sqrt())
}

/// Mean absolute percentage error, in percent:
/// `100 · mean(|actual − forecast| / |actual|)`.
///
/// A result of `5.0` means the forecasts miss by 5% on average. Divide
/// by 100 for the fraction scikit-learn returns.
///
/// An observed value of zero makes its term infinite (or `NaN` when the
/// forecast is zero too), and so the whole result. Values near zero
/// dominate the average. MAPE also charges over-forecasts more than
/// under-forecasts. For series that reach zero, use [`mase`].
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::mape;
///
/// assert_eq!(mape(&[100.0, 200.0], &[110.0, 180.0]), 10.0);
/// ```
#[track_caller]
pub fn mape(actual: &[f64], forecast: &[f64]) -> f64 {
    try_mape(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked mean absolute percentage error. Returns a length mismatch instead of panicking.
pub fn try_mape(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    Ok(100.0 * mean_of(actual, forecast, |a, p| ((a - p) / a).abs()))
}

/// Symmetric mean absolute percentage error, in percent:
/// `100 · mean(2 · |actual − forecast| / (|actual| + |forecast|))`.
///
/// Runs from 0 to 200. This is the form used in the M3 and M4
/// competitions. A pair where both values are zero is a perfect
/// forecast and counts as zero error.
///
/// Despite the name it isn't symmetric: for the same absolute miss, an
/// under-forecast scores worse than an over-forecast.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::smape;
///
/// assert_eq!(smape(&[100.0], &[100.0]), 0.0);
/// assert_eq!(smape(&[100.0], &[0.0]), 200.0);
/// ```
#[track_caller]
pub fn smape(actual: &[f64], forecast: &[f64]) -> f64 {
    try_smape(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked symmetric mean absolute percentage error.
pub fn try_smape(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    let ratio = mean_of(actual, forecast, |a, p| {
        let denom = a.abs() + p.abs();
        // Clamp only zero, preserving even the smallest positive subnormal.
        // Zero times an infinite denominator flags overflow for the retry.
        (a - p).abs() / denom.max(f64::from_bits(1)) + 0.0 * denom
    });
    if ratio.is_finite() {
        Ok(200.0 * ratio)
    } else {
        Ok(smape_scaled(actual, forecast))
    }
}

#[cold]
fn smape_scaled(actual: &[f64], forecast: &[f64]) -> f64 {
    100.0
        * mean_of(actual, forecast, |a, p| {
            // Scaling both operands by a power of two preserves the ratio
            // and leaves room for twice the difference of opposite signs.
            let (a, p) = if a.abs().max(p.abs()) > f64::MAX / 4.0 {
                (a * 0.25, p * 0.25)
            } else {
                (a, p)
            };
            let denom = a.abs() + p.abs();
            if denom == 0.0 {
                0.0
            } else {
                2.0 * (a - p).abs() / denom
            }
        })
}

/// Mean of `f(train[t] − train[t − m])` over the training series: the
/// in-sample error of the seasonal naive forecast. `NaN` when `m` is
/// zero or the series has `m` points or fewer.
fn naive_scale(train: &[f64], m: usize, f: impl Fn(f64) -> f64) -> f64 {
    if m == 0 || train.len() <= m {
        return f64::NAN;
    }
    let sum: f64 = train[m..]
        .iter()
        .zip(train)
        .map(|(&now, &before)| f(now - before))
        .sum();
    sum / (train.len() - m) as f64
}

/// Mean absolute scaled error (Hyndman & Koehler, 2006): [`mae`] divided
/// by the in-sample MAE of the seasonal naive forecast on `train`.
///
/// ```text
/// MASE = mean|actual − forecast| / mean|train_t − train_{t−m}|
/// ```
///
/// `train` is the series the model was fitted on, and `m` is the
/// seasonal period. Pass `m = 1` for a non-seasonal series, which scales
/// by the plain naive ("same as last time") forecast.
///
/// Below 1 means the forecast beats the naive method's in-sample error.
/// MASE has no units, so it compares across series, and it stays
/// defined when the series holds zeros.
///
/// `NaN` if `m` is zero or `train` has `m` points or fewer. If `train`
/// never changes at lag `m` the scale is zero, and the result is
/// infinite (or `NaN` for a perfect forecast).
///
/// # Panics
///
/// Panics if `actual` and `forecast` differ in length.
///
/// ```
/// use gannet::metrics::mase;
///
/// let train = [1.0, 3.0, 2.0, 4.0];          // naive misses by 2, 1, 2
/// let m = mase(&[5.0, 6.0], &[4.0, 8.0], &train, 1);
/// assert!((m - 1.5 / (5.0 / 3.0)).abs() < 1e-12);
/// ```
#[track_caller]
pub fn mase(actual: &[f64], forecast: &[f64], train: &[f64], m: usize) -> f64 {
    try_mase(actual, forecast, train, m).expect("actual and forecast must be the same length")
}

/// Checked mean absolute scaled error.
pub fn try_mase(
    actual: &[f64],
    forecast: &[f64],
    train: &[f64],
    m: usize,
) -> Result<f64, crate::error::MetricError> {
    Ok(try_mae(actual, forecast)? / naive_scale(train, m, f64::abs))
}

/// Root mean squared scaled error: the squared-error sibling of
/// [`mase`], and the metric of the M5 competition.
///
/// ```text
/// RMSSE = sqrt( mean (actual − forecast)² / mean (train_t − train_{t−m})² )
/// ```
///
/// `train` is the series the model was fitted on, and `m` is the
/// seasonal period of the naive forecast used as the scale. M5 uses
/// `m = 1`. Below 1 means the forecast beats that naive method's
/// in-sample error. Being squared, it rewards forecasts of the mean,
/// which suits intermittent series where the median is often zero.
///
/// The undefined cases are the same as for [`mase`].
///
/// # Panics
///
/// Panics if `actual` and `forecast` differ in length.
///
/// ```
/// use gannet::metrics::rmsse;
///
/// let train = [1.0, 3.0, 2.0, 4.0];          // naive misses by 2, -1, 2
/// let r = rmsse(&[5.0, 6.0], &[4.0, 8.0], &train, 1);
/// assert!((r - (2.5f64 / 3.0).sqrt()).abs() < 1e-12);
/// ```
#[track_caller]
pub fn rmsse(actual: &[f64], forecast: &[f64], train: &[f64], m: usize) -> f64 {
    try_rmsse(actual, forecast, train, m).expect("actual and forecast must be the same length")
}

/// Checked root mean squared scaled error.
pub fn try_rmsse(
    actual: &[f64],
    forecast: &[f64],
    train: &[f64],
    m: usize,
) -> Result<f64, crate::error::MetricError> {
    Ok((try_mse(actual, forecast)? / naive_scale(train, m, |d| d * d)).sqrt())
}

/// Pinball loss, also called quantile loss, for forecasts of the
/// `q`-quantile.
///
/// Each pair costs `q · (actual − forecast)` when the observed value is
/// above the forecast and `(1 − q) · (forecast − actual)` when it is
/// below. The result is the average. A forecast that minimises it is
/// the true `q`-quantile, which makes this the way to score quantile
/// forecasts and the ends of prediction intervals.
///
/// At `q = 0.5` it is half of [`mae`]. For a high quantile such as
/// `0.9`, observations above the forecast cost nine times as much as
/// those below.
///
/// `NaN` if `q` is outside `[0, 1]`.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::pinball_loss;
///
/// // The observed value is 2 above the forecast, then 2 below it.
/// let loss = pinball_loss(&[10.0, 10.0], &[8.0, 12.0], 0.9);
/// assert!((loss - (0.9 * 2.0 + 0.1 * 2.0) / 2.0).abs() < 1e-12);
/// ```
#[doc(alias = "quantile_loss")]
#[track_caller]
pub fn pinball_loss(actual: &[f64], forecast: &[f64], q: f64) -> f64 {
    try_pinball_loss(actual, forecast, q).expect("actual and forecast must be the same length")
}

/// Checked pinball loss. Returns a length mismatch instead of panicking.
pub fn try_pinball_loss(
    actual: &[f64],
    forecast: &[f64],
    q: f64,
) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    if !(0.0..=1.0).contains(&q) {
        return Ok(f64::NAN);
    }
    Ok(mean_of(actual, forecast, |a, p| {
        let d = a - p;
        if d >= 0.0 { q * d } else { (q - 1.0) * d }
    }))
}

/// Coefficient of determination, R²: `1 − Σ(actual − forecast)² /
/// Σ(actual − mean(actual))²`.
///
/// The share of the variance in `actual` that the forecast explains.
/// Higher is better: 1 is a perfect fit, 0 is no better than
/// predicting the mean of `actual`, and it goes negative for anything
/// worse than that. It has no units.
///
/// On training data from `linear_regression`
/// with an intercept, this equals the fit's `r_squared`. Use this
/// function to score predictions on data the model hasn't seen.
///
/// `NaN` when `actual` is constant, since there is no variance to
/// explain.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::r2_score;
///
/// assert_eq!(r2_score(&[1.0, 2.0, 3.0], &[1.0, 2.0, 3.0]), 1.0);
/// assert_eq!(r2_score(&[1.0, 2.0, 3.0], &[2.0, 2.0, 2.0]), 0.0);
/// ```
#[doc(alias = "r_squared")]
#[track_caller]
pub fn r2_score(actual: &[f64], forecast: &[f64]) -> f64 {
    try_r2_score(actual, forecast).expect("actual and forecast must be the same length")
}

/// Checked R². Returns a length mismatch instead of panicking.
pub fn try_r2_score(actual: &[f64], forecast: &[f64]) -> Result<f64, crate::error::MetricError> {
    check_lengths(actual, forecast)?;
    use crate::linalg::{sum_map, sum_map2};
    // A rounded mean can give a constant series a tiny positive variance.
    if actual.is_empty() || actual.iter().all(|&v| v == actual[0]) {
        return Ok(f64::NAN);
    }
    let mean = sum_map(actual, |a| a) / actual.len() as f64;
    let total = sum_map(actual, |a| (a - mean) * (a - mean));
    let residual = sum_map2(actual, forecast, |a, p| (a - p) * (a - p));
    // Also catches NaN-bearing input.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(total > 0.0) {
        return Ok(f64::NAN);
    }
    Ok(1.0 - residual / total)
}

fn check_interval(
    actual: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<(), crate::error::MetricError> {
    check_lengths(actual, lower)?;
    check_lengths(actual, upper)
}

/// Empirical coverage of a prediction interval: the fraction of
/// observations with `lower ≤ actual ≤ upper`.
///
/// Compare it with the level the interval was built for. A 95%
/// interval (`alpha = 0.05`) should cover about 0.95 of the
/// observations. Well below that, the intervals are too narrow. Well
/// above, they are wider than they need to be. Coverage says nothing
/// about width on its own, so read it next to [`winkler_score`].
///
/// `lower` and `upper` are the fields of that name on a
/// `ForecastResult`.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::coverage;
///
/// let actual = [5.0, 9.0, 3.0, 7.0];
/// let lower = [4.0, 4.0, 4.0, 4.0];
/// let upper = [8.0, 8.0, 8.0, 8.0];
/// assert_eq!(coverage(&actual, &lower, &upper), 0.5);
/// ```
#[track_caller]
pub fn coverage(actual: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
    try_coverage(actual, lower, upper).expect("actual, lower and upper must be the same length")
}

/// Checked coverage. Returns a length mismatch instead of panicking.
pub fn try_coverage(
    actual: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<f64, crate::error::MetricError> {
    check_interval(actual, lower, upper)?;
    Ok(coverage_hits(actual, lower, upper)
        .map_or(f64::NAN, |hits| hits as f64 / actual.len() as f64))
}

#[inline]
pub(crate) fn coverage_hits(actual: &[f64], lower: &[f64], upper: &[f64]) -> Option<usize> {
    assert_eq!(actual.len(), lower.len());
    assert_eq!(actual.len(), upper.len());
    // Two independent counts let the loop vectorize. Comparing magnitudes
    // with MAX rejects NaN and both infinities without adding the inputs.
    let mut hits = 0usize;
    let mut valid = 0usize;
    for ((&a, &l), &u) in actual.iter().zip(lower).zip(upper) {
        hits += usize::from((l <= a) & (a <= u));
        valid += usize::from((a.abs() <= f64::MAX) & (l.abs() <= f64::MAX) & (u.abs() <= f64::MAX));
    }
    (valid == actual.len()).then_some(hits)
}

/// Winkler score of a `(1 − alpha)` prediction interval: its width,
/// plus `2 / alpha` times the distance by which the observation falls
/// outside it, averaged over the observations.
///
/// It rewards narrow intervals and fines the misses, so one number
/// covers both sharpness and coverage. Lower is better, and it is in
/// the units of the series. `alpha` is the same value passed to
/// `forecast_with_intervals`: `0.05` for a 95% interval. The fine per
/// unit of miss grows as `alpha` shrinks, because a wide-level interval
/// has less excuse to miss.
///
/// It equals `2 / alpha` times the sum of the pinball losses of the two
/// bounds, at `q = alpha / 2` and `q = 1 − alpha / 2`. It is also
/// called the interval score.
///
/// `NaN` if `alpha` is outside `(0, 1)`.
///
/// # Panics
///
/// Panics if the slices differ in length.
///
/// ```
/// use gannet::metrics::winkler_score;
///
/// // Inside a width-4 interval, then 1 above it at alpha = 0.1.
/// let score = winkler_score(&[6.0, 9.0], &[4.0, 4.0], &[8.0, 8.0], 0.1);
/// assert_eq!(score, (4.0 + (4.0 + 20.0 * 1.0)) / 2.0);
/// ```
#[doc(alias = "interval_score")]
#[track_caller]
pub fn winkler_score(actual: &[f64], lower: &[f64], upper: &[f64], alpha: f64) -> f64 {
    try_winkler_score(actual, lower, upper, alpha)
        .expect("actual, lower and upper must be the same length")
}

/// Checked Winkler score. Returns a length mismatch instead of panicking.
pub fn try_winkler_score(
    actual: &[f64],
    lower: &[f64],
    upper: &[f64],
    alpha: f64,
) -> Result<f64, crate::error::MetricError> {
    check_interval(actual, lower, upper)?;
    if !(alpha > 0.0 && alpha < 1.0) {
        return Ok(f64::NAN);
    }
    let fine = 2.0 / alpha;
    let sum = crate::linalg::sum_map3(actual, lower, upper, |a, l, u| winkler_loss(a, l, u, fine));
    Ok(sum / actual.len() as f64)
}

#[inline]
pub(crate) fn winkler_loss(a: f64, l: f64, u: f64, fine: f64) -> f64 {
    // max drops a NaN, so propagate a non-finite observation at weight zero.
    (u - l) + fine * ((l - a).max(0.0) + (a - u).max(0.0)) + 0.0 * a
}

#[cfg(test)]
mod tests {
    use super::*;

    // A fixed pair of series, with references worked out in NumPy 2.4.4
    // straight from the textbook formulas.
    const ACTUAL: [f64; 8] = [12.0, 15.0, 11.0, 18.0, 20.0, 17.0, 22.0, 25.0];
    const FORECAST: [f64; 8] = [11.0, 16.5, 12.0, 15.0, 21.0, 19.5, 20.0, 26.0];
    const TRAIN: [f64; 12] = [
        8.0, 11.0, 7.0, 12.0, 10.0, 13.0, 9.0, 15.0, 12.0, 16.0, 11.0, 17.0,
    ];

    fn close(got: f64, want: f64) {
        assert!((got - want).abs() < 1e-12, "got {got}, want {want}");
    }

    #[test]
    fn smape_avoids_overflow_in_both_numerator_and_denominator() {
        close(smape(&[1e308], &[9e307]), 200.0 / 19.0);
        assert_eq!(smape(&[f64::MAX], &[0.0]), 200.0);
        assert_eq!(smape(&[f64::MAX], &[-f64::MAX]), 200.0);
        assert!(smape(&[f64::INFINITY], &[1.0]).is_nan());
    }

    #[test]
    fn smape_fast_path_matches_scaled_arithmetic() {
        // Exercise full chunks and tails near the limits of each exponent.
        for exponent in [0, 1, 128, 1023, 2045, 2046] {
            let values: Vec<_> = (0..35u64)
                .map(|i| f64::from_bits((exponent << 52) | (i << 46)))
                .collect();
            let flipped: Vec<_> = values.iter().rev().map(|v| -v).collect();
            for n in 1..=values.len() {
                for other in [&values[1..], flipped.as_slice()] {
                    let k = n.min(other.len());
                    assert_eq!(
                        smape(&values[..k], &other[..k]),
                        smape_scaled(&values[..k], &other[..k])
                    );
                }
            }
        }
    }

    #[test]
    fn smape_preserves_subnormals_and_retries_mixed_overflow() {
        let tiny = f64::from_bits(1);
        let mut actual = [0.0; 11];
        let mut forecast = [0.0; 11];
        actual[0] = tiny;
        forecast[1] = -tiny;
        actual[8] = 3.0;
        forecast[8] = 1.0;
        close(smape(&actual, &forecast), 500.0 / 11.0);
        actual[7] = f64::MAX;
        forecast[7] = f64::MAX / 2.0;
        close(smape(&actual, &forecast), (500.0 + 200.0 / 3.0) / 11.0);
        forecast[10] = f64::NAN;
        assert!(smape(&actual, &forecast).is_nan());
    }

    #[test]
    fn coverage_rejects_nonfinite_values_in_any_position() {
        let zeros = [0.0; 17];
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for i in 0..zeros.len() {
                let mut values = zeros;
                values[i] = invalid;
                assert!(coverage(&values, &zeros, &zeros).is_nan());
                assert!(coverage(&zeros, &values, &zeros).is_nan());
                assert!(coverage(&zeros, &zeros, &values).is_nan());
            }
        }
    }

    #[test]
    fn r2_is_undefined_for_constants_even_when_the_mean_rounds() {
        assert!(r2_score(&[0.1; 3], &[0.1; 3]).is_nan());
        assert!(r2_score(&[0.1; 3], &[0.2; 3]).is_nan());
        let varying = [0.1, 0.1, 0.1 + f64::EPSILON];
        assert_eq!(r2_score(&varying, &varying), 1.0);
    }

    #[test]
    fn coverage_distinguishes_large_finite_values_from_infinity() {
        assert_eq!(coverage(&[1e308], &[1e308], &[1e308]), 1.0);
        assert_eq!(coverage(&[f64::MAX], &[0.0], &[1e308]), 0.0);
        assert!(coverage(&[1.0], &[0.0], &[f64::INFINITY]).is_nan());
    }

    #[test]
    fn point_metrics_match_reference() {
        close(mae(&ACTUAL, &FORECAST), 1.625);
        close(mse(&ACTUAL, &FORECAST), 3.1875);
        close(rmse(&ACTUAL, &FORECAST), 1.7853571071357126);
        close(mape(&ACTUAL, &FORECAST), 9.61096256684492);
        close(smape(&ACTUAL, &FORECAST), 9.63987364027355);
    }

    #[test]
    fn scaled_metrics_match_reference() {
        close(mase(&ACTUAL, &FORECAST, &TRAIN, 1), 0.39722222222222225);
        close(mase(&ACTUAL, &FORECAST, &TRAIN, 4), 0.7222222222222222);
        close(rmsse(&ACTUAL, &FORECAST, &TRAIN, 1), 0.4176605062816721);
        close(rmsse(&ACTUAL, &FORECAST, &TRAIN, 4), 0.7791937224739796);
    }

    #[test]
    fn pinball_matches_reference() {
        close(pinball_loss(&ACTUAL, &FORECAST, 0.1), 0.8625);
        close(pinball_loss(&ACTUAL, &FORECAST, 0.5), 0.8125);
        close(pinball_loss(&ACTUAL, &FORECAST, 0.9), 0.7625);
        close(
            pinball_loss(&ACTUAL, &FORECAST, 0.5),
            mae(&ACTUAL, &FORECAST) / 2.0,
        );
        // q = 0 charges only over-forecasts, q = 1 only under-forecasts.
        close(pinball_loss(&[1.0, 5.0], &[3.0, 2.0], 0.0), 1.0);
        close(pinball_loss(&[1.0, 5.0], &[3.0, 2.0], 1.0), 1.5);
    }

    #[test]
    fn a_perfect_forecast_scores_zero() {
        let y = ACTUAL;
        assert_eq!(mae(&y, &y), 0.0);
        assert_eq!(rmse(&y, &y), 0.0);
        assert_eq!(mape(&y, &y), 0.0);
        assert_eq!(smape(&y, &y), 0.0);
        assert_eq!(mase(&y, &y, &TRAIN, 1), 0.0);
        assert_eq!(rmsse(&y, &y, &TRAIN, 1), 0.0);
        assert_eq!(pinball_loss(&y, &y, 0.3), 0.0);
    }

    #[test]
    fn the_naive_forecast_has_unit_scaled_error_in_sample() {
        // Score the seasonal naive forecast on the data that sets the
        // scale: both scaled metrics come out at exactly 1.
        for m in [1, 3, 4] {
            let (actual, naive) = (&TRAIN[m..], &TRAIN[..TRAIN.len() - m]);
            close(mase(actual, naive, &TRAIN, m), 1.0);
            close(rmsse(actual, naive, &TRAIN, m), 1.0);
        }
    }

    #[test]
    fn zeros_in_the_series() {
        assert_eq!(mape(&[0.0, 1.0], &[1.0, 1.0]), f64::INFINITY);
        assert!(mape(&[0.0], &[0.0]).is_nan());
        assert_eq!(smape(&[0.0, 0.0], &[0.0, 0.0]), 0.0);
        assert_eq!(smape(&[0.0, 4.0], &[1.0, 4.0]), 100.0);
        assert_eq!(smape(&[-2.0], &[2.0]), 200.0);
        // The scaled metrics don't mind zeros.
        assert!(mase(&[0.0, 2.0], &[1.0, 1.0], &[0.0, 1.0, 0.0], 1).is_finite());
    }

    #[test]
    fn undefined_cases() {
        assert!(mae(&[], &[]).is_nan());
        assert!(rmse(&[], &[]).is_nan());
        assert!(pinball_loss(&[], &[], 0.5).is_nan());
        assert!(mae(&[1.0, f64::NAN], &[1.0, 2.0]).is_nan());
        for q in [-0.1, 1.1, f64::NAN] {
            assert!(pinball_loss(&[1.0], &[2.0], q).is_nan());
        }
        // No usable scale.
        assert!(mase(&ACTUAL, &FORECAST, &TRAIN, 0).is_nan());
        assert!(mase(&ACTUAL, &FORECAST, &TRAIN[..4], 4).is_nan());
        assert!(rmsse(&ACTUAL, &FORECAST, &[], 1).is_nan());
        // A flat training series: zero scale.
        assert_eq!(mase(&ACTUAL, &FORECAST, &[3.0; 6], 1), f64::INFINITY);
        assert_eq!(rmsse(&ACTUAL, &FORECAST, &[3.0; 6], 1), f64::INFINITY);
        assert!(mase(&ACTUAL, &ACTUAL, &[3.0; 6], 1).is_nan());
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn mae_rejects_unequal_lengths() {
        mae(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn mase_rejects_unequal_lengths() {
        mase(&[1.0, 2.0], &[1.0], &TRAIN, 1);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn pinball_rejects_unequal_lengths() {
        pinball_loss(&[1.0], &[1.0, 2.0], 0.5);
    }

    fn interval() -> (Vec<f64>, Vec<f64>) {
        (
            FORECAST.iter().map(|f| f - 2.0).collect(),
            FORECAST.iter().map(|f| f + 1.5).collect(),
        )
    }

    #[test]
    fn r2_score_matches_sklearn() {
        // sklearn.metrics.r2_score, sklearn 1.8.0
        close(r2_score(&ACTUAL, &FORECAST), 0.8425925925925926);
        assert_eq!(r2_score(&ACTUAL, &ACTUAL), 1.0);
        let mean = ACTUAL.iter().sum::<f64>() / 8.0;
        close(r2_score(&ACTUAL, &[mean; 8]), 0.0);
        assert!(r2_score(&ACTUAL, &[100.0; 8]) < 0.0);
        assert!(r2_score(&[3.0; 4], &[3.0; 4]).is_nan());
        assert!(r2_score(&[], &[]).is_nan());
        assert!(r2_score(&[1.0, f64::NAN], &[1.0, 2.0]).is_nan());
    }

    #[cfg(feature = "models")]
    #[test]
    fn r2_score_agrees_with_the_regression_fit() {
        let x: Vec<f64> = (0..8).map(f64::from).collect();
        let opts = crate::RegressionOpts::new();
        let fit = crate::linear_regression(&ACTUAL, &[&x], opts).unwrap();
        let predicted = fit.predict(&[&x]).unwrap();
        close(r2_score(&ACTUAL, &predicted), fit.r_squared);
    }

    #[test]
    fn coverage_counts_the_hits() {
        let (lower, upper) = interval();
        close(coverage(&ACTUAL, &lower, &upper), 0.625);
        // The bounds themselves count as inside.
        assert_eq!(coverage(&[1.0, 2.0], &[1.0, 0.0], &[3.0, 2.0]), 1.0);
        assert_eq!(coverage(&[0.0], &[1.0], &[2.0]), 0.0);
        assert!(coverage(&[], &[], &[]).is_nan());
        assert!(coverage(&[1.0, f64::NAN], &[0.0, 0.0], &[2.0, 2.0]).is_nan());
    }

    #[test]
    fn winkler_score_matches_reference() {
        let (lower, upper) = interval();
        close(winkler_score(&ACTUAL, &lower, &upper, 0.1), 9.75);
        // No misses: the score is the mean width.
        close(winkler_score(&FORECAST, &lower, &upper, 0.1), 3.5);
        for bad in [0.0, 1.0, -0.1, f64::NAN] {
            assert!(winkler_score(&ACTUAL, &lower, &upper, bad).is_nan());
        }
        assert!(winkler_score(&[f64::NAN], &[0.0], &[1.0], 0.1).is_nan());
        assert!(winkler_score(&[], &[], &[], 0.1).is_nan());
    }

    #[test]
    fn winkler_score_is_the_scaled_pinball_loss_of_the_bounds() {
        let (lower, upper) = interval();
        let alpha = 0.2;
        let pinball = pinball_loss(&ACTUAL, &lower, alpha / 2.0)
            + pinball_loss(&ACTUAL, &upper, 1.0 - alpha / 2.0);
        close(
            winkler_score(&ACTUAL, &lower, &upper, alpha),
            2.0 / alpha * pinball,
        );
    }

    #[test]
    fn interval_metrics_check_lengths() {
        use crate::error::MetricError;
        assert!(matches!(
            try_coverage(&[1.0, 2.0], &[0.0], &[3.0, 3.0]),
            Err(MetricError::LengthMismatch {
                actual: 2,
                forecast: 1
            })
        ));
        assert!(try_winkler_score(&[1.0], &[0.0], &[3.0, 3.0], 0.1).is_err());
        assert!(try_r2_score(&[1.0], &[]).is_err());
    }
}
