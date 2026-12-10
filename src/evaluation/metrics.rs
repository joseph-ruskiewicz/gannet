//! Forecast accuracy metrics.
//!
//! Every function takes the observed values first and the forecasts
//! second, and returns one number where lower is better. The two slices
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
    let sum: f64 = actual.iter().zip(forecast).map(|(&a, &p)| f(a, p)).sum();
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
/// use gannet::evaluation::mae;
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
/// use gannet::evaluation::mse;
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
/// use gannet::evaluation::rmse;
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
/// use gannet::evaluation::mape;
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
/// use gannet::evaluation::smape;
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
    Ok(100.0
        * mean_of(actual, forecast, |a, p| {
            let denom = a.abs() + p.abs();
            if denom == 0.0 {
                0.0
            } else {
                2.0 * (a - p).abs() / denom
            }
        }))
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
/// use gannet::evaluation::mase;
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
/// use gannet::evaluation::rmsse;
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
/// use gannet::evaluation::pinball_loss;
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
        if d >= 0.0 {
            q * d
        } else {
            (q - 1.0) * d
        }
    }))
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
}
