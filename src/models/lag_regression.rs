//! Regression on lags: forecasting a series from its own past values.
//!
//! [`lag_regression`] regresses each observation on earlier ones, by
//! least squares or ridge, and forecasts by feeding each prediction
//! back in as the next step's lag. With lags `1..=p` this is an AR(p)
//! model fitted by conditional least squares. Lags can also be picked
//! freely, such as `[1, 2, 12]` for monthly data.
//!
//! The options add rolling means, a trend, seasonal dummies, and
//! Fourier terms, and can fit by ridge or lasso.
//! [`lag_regression_with_exog`] adds outside regressors, known for the
//! forecast period.
//!
//! [`lag_matrix`] is the building block: it turns a series into lag
//! columns and an aligned target, for use with
//! [`linear_regression`] or any
//! other model.

use super::arima::ForecastResult;
use super::regression::{lasso, linear_regression, ridge, RegressionFit, RegressionOpts};
use crate::error::RegressionError;
use crate::features::{fourier_terms, linear_trend, seasonal_dummies};
use crate::transforms::inv_phi;

/// Lag columns and the target they line up with, from [`lag_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct LagMatrix {
    /// One column per lag, in the order the lags were given. Row `r` of
    /// the column for lag `k` holds `y[start + r − k]`.
    pub columns: Vec<Vec<f64>>,
    /// The values being predicted: `y[start..]`.
    pub target: Vec<f64>,
    /// Index into `y` of the first row, which is the largest lag. Rows
    /// before it have no complete set of lags and are dropped.
    pub start: usize,
}

/// Build lag columns from a series.
///
/// Each row pairs one observation with the earlier values named by
/// `lags`. The first `max(lags)` observations have no complete history,
/// so the result has `y.len() − max(lags)` rows.
///
/// ```
/// use gannet::models::lag_regression::lag_matrix;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let m = lag_matrix(&y, &[1, 2]).unwrap();
/// assert_eq!(m.start, 2);
/// assert_eq!(m.target, [3.0, 4.0, 5.0]);
/// assert_eq!(m.columns[0], [2.0, 3.0, 4.0]); // lag 1
/// assert_eq!(m.columns[1], [1.0, 2.0, 3.0]); // lag 2
/// ```
///
/// # Errors
///
/// - [`RegressionError::InvalidLags`] when `lags` is empty, holds a
///   zero, or repeats a lag.
/// - [`RegressionError::TooFewObservations`] when the series is no
///   longer than the largest lag.
pub fn lag_matrix(y: &[f64], lags: &[usize]) -> Result<LagMatrix, RegressionError> {
    let start = check_lags(lags)?;
    if y.len() <= start {
        return Err(RegressionError::TooFewObservations {
            n: y.len(),
            min: start + 1,
        });
    }
    Ok(LagMatrix {
        columns: lags
            .iter()
            .map(|&k| y[start - k..y.len() - k].to_vec())
            .collect(),
        target: y[start..].to_vec(),
        start,
    })
}

/// Validate the lags and return the largest.
fn check_lags(lags: &[usize]) -> Result<usize, RegressionError> {
    let repeated = lags.iter().enumerate().any(|(i, k)| lags[..i].contains(k));
    if lags.is_empty() || lags.contains(&0) || repeated {
        return Err(RegressionError::InvalidLags);
    }
    Ok(*lags.iter().max().expect("lags are not empty"))
}

/// The penalty a lag regression is fitted with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Penalty {
    /// Ordinary least squares.
    None,
    /// [`ridge`] with this `lambda`: shrinks every coefficient.
    Ridge(f64),
    /// [`lasso`] with this `lambda`: sets the weakest coefficients to
    /// zero, which picks lags out of a long list.
    Lasso(f64),
}

/// Options for [`lag_regression`] and [`lag_regression_with_exog`].
#[derive(Debug, Clone, PartialEq)]
pub struct LagRegressionOpts {
    /// The lags to regress on, each at least 1, with no repeats.
    lags: Vec<usize>,
    /// Windows of rolling-mean features, each at least 2, with no
    /// repeats.
    rolling_means: Vec<usize>,
    /// Fit an intercept term.
    fit_intercept: bool,
    /// Add a straight-line time trend.
    trend: bool,
    /// Add seasonal dummies with this period.
    seasonal_dummies: Option<usize>,
    /// Add Fourier terms: `(period, number of sine/cosine pairs)`.
    fourier: Option<(f64, usize)>,
    /// How the regression is penalised.
    penalty: Penalty,
}

impl LagRegressionOpts {
    /// Regress on the given lags, by least squares with an intercept.
    ///
    /// `&[1, 2, 12]` uses the last two values and the one a year back
    /// in monthly data.
    pub fn new(lags: &[usize]) -> Self {
        Self {
            lags: lags.to_vec(),
            rolling_means: Vec::new(),
            fit_intercept: true,
            trend: false,
            seasonal_dummies: None,
            fourier: None,
            penalty: Penalty::None,
        }
    }
    /// Regress on every lag from 1 to `p`: an AR(p) model.
    pub fn ar(p: usize) -> Self {
        Self::new(&(1..=p).collect::<Vec<usize>>())
    }
    /// Set the lags.
    ///
    /// The lags to regress on, each at least 1, with no repeats.
    pub fn with_lags(mut self, value: &[usize]) -> Self {
        self.lags = value.to_vec();
        self
    }
    /// Add rolling-mean features.
    ///
    /// Windows of rolling-mean features, each at least 2, with no
    /// repeats. A window of 7 adds the mean of the 7 values before the
    /// one being predicted: a smoothed recent level. Forecasts update
    /// the means with their own predictions.
    pub fn with_rolling_means(mut self, value: &[usize]) -> Self {
        self.rolling_means = value.to_vec();
        self
    }
    /// Fit an intercept or leave it out.
    ///
    /// Fit an intercept term. Leave it out only for a series already
    /// centred on zero.
    pub fn with_fit_intercept(mut self, value: bool) -> Self {
        self.fit_intercept = value;
        self
    }
    /// Add or drop the time trend.
    ///
    /// Add a straight-line time trend, as
    /// [`linear_trend`] builds it.
    /// Forecasts carry the line forward.
    pub fn with_trend(mut self, value: bool) -> Self {
        self.trend = value;
        self
    }
    /// Add seasonal dummies.
    ///
    /// Add seasonal dummies with this period, as
    /// [`seasonal_dummies`] builds
    /// them: one level per season, the first folded into the intercept.
    /// Time 0 is the first observation. Best for short periods such as
    /// 4, 7, or 12.
    pub fn with_seasonal_dummies(mut self, period: usize) -> Self {
        self.seasonal_dummies = Some(period);
        self
    }
    /// Add Fourier terms.
    ///
    /// Add `k` sine and cosine pairs with this period, as
    /// [`fourier_terms`] builds them: a
    /// smooth seasonal pattern in few columns. Best for long or
    /// fractional periods such as 52.18 or 365.25. `k` is at most
    /// `period / 2`.
    pub fn with_fourier(mut self, period: f64, k: usize) -> Self {
        self.fourier = Some((period, k));
        self
    }
    /// Fit by ridge.
    ///
    /// Use [`ridge`] with this `lambda`, which shrinks every
    /// coefficient. It helps with many lags on a short series. `0` is
    /// least squares.
    pub fn with_ridge(mut self, lambda: f64) -> Self {
        self.penalty = Penalty::Ridge(lambda);
        self
    }
    /// Fit by lasso.
    ///
    /// Use [`lasso`] with this `lambda`, which sets the weakest
    /// coefficients to zero. Give it a long list of lags and it keeps
    /// the ones that matter. `0` is least squares. Note that `lambda`
    /// is on a different scale from ridge's.
    pub fn with_lasso(mut self, lambda: f64) -> Self {
        self.penalty = Penalty::Lasso(lambda);
        self
    }
    /// The lags.
    pub fn lags(&self) -> &[usize] {
        &self.lags
    }
    /// The rolling-mean windows.
    pub fn rolling_means(&self) -> &[usize] {
        &self.rolling_means
    }
    /// Whether an intercept is fitted.
    pub fn fit_intercept(&self) -> bool {
        self.fit_intercept
    }
    /// Whether a time trend is fitted.
    pub fn trend(&self) -> bool {
        self.trend
    }
    /// The seasonal-dummy period, if any.
    pub fn seasonal_dummies(&self) -> Option<usize> {
        self.seasonal_dummies
    }
    /// The Fourier period and number of pairs, if any.
    pub fn fourier(&self) -> Option<(f64, usize)> {
        self.fourier
    }
    /// The penalty.
    pub fn penalty(&self) -> Penalty {
        self.penalty
    }
}

/// The terms a lag regression builds from the time index.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TimeTerms {
    trend: bool,
    seasonal_dummies: Option<usize>,
    fourier: Option<(f64, usize)>,
}

impl TimeTerms {
    fn check(&self) -> Result<(), RegressionError> {
        let dummies_ok = self.seasonal_dummies.is_none_or(|m| m >= 2);
        let fourier_ok = self.fourier.is_none_or(|(period, k)| {
            period.is_finite() && period > 0.0 && k >= 1 && 2.0 * k as f64 <= period
        });
        if dummies_ok && fourier_ok {
            Ok(())
        } else {
            Err(RegressionError::InvalidPeriod)
        }
    }

    /// Columns for times `start..start + n`: trend, dummies, Fourier.
    fn columns(&self, n: usize, start: usize) -> Vec<Vec<f64>> {
        let mut columns = Vec::new();
        if self.trend {
            columns.push(linear_trend(n, start));
        }
        if let Some(period) = self.seasonal_dummies {
            columns.extend(seasonal_dummies(n, period, start));
        }
        if let Some((period, k)) = self.fourier {
            columns.extend(fourier_terms(n, period, k, start));
        }
        columns
    }
}

/// A fitted lag regression, from [`lag_regression`] or
/// [`lag_regression_with_exog`].
#[derive(Debug, Clone)]
pub struct LagRegressionFit {
    /// The underlying regression. Its coefficients come in this order:
    /// the lags as given, the rolling means, the trend, the seasonal
    /// dummies, the Fourier terms, then the outside regressors. Its
    /// `fitted` and `residuals` start at the first observation with a
    /// full history, index `max(lags, rolling windows)`.
    pub regression: RegressionFit,
    /// The lags the model uses.
    pub lags: Vec<usize>,
    /// The rolling-mean windows the model uses.
    pub rolling_means: Vec<usize>,
    /// Number of trend, seasonal-dummy, and Fourier columns.
    pub n_time_terms: usize,
    /// Number of outside regressors.
    pub n_exog: usize,
    time_terms: TimeTerms,
    /// Length of the fitted series: the time index of the first
    /// forecast.
    n_obs: usize,
    /// The last observations, oldest first: the history the first
    /// forecasts draw on.
    tail: Vec<f64>,
}

impl LagRegressionFit {
    /// Forecast `steps` ahead, feeding each prediction back in as a lag
    /// for the steps after it.
    ///
    /// # Errors
    ///
    /// [`RegressionError::ColumnCount`] when the model has outside
    /// regressors, which need future values: use
    /// [`forecast_exog`](Self::forecast_exog).
    pub fn forecast(&self, steps: usize) -> Result<Vec<f64>, RegressionError> {
        if self.n_exog > 0 {
            return Err(RegressionError::ColumnCount {
                expected: self.n_exog,
                got: 0,
            });
        }
        Ok(self.recurse(steps, &[]))
    }

    /// Forecast with future values of the outside regressors.
    ///
    /// `exog_future` holds one column per regressor, in the order used
    /// to fit. Their shared length is the number of steps.
    ///
    /// # Errors
    ///
    /// [`RegressionError::ColumnCount`] for the wrong number of columns,
    /// [`RegressionError::LengthMismatch`] when they differ in length,
    /// and [`RegressionError::NonFinite`] for a `NaN` or infinity.
    pub fn forecast_exog(&self, exog_future: &[&[f64]]) -> Result<Vec<f64>, RegressionError> {
        let steps = self.check_future(exog_future)?;
        Ok(self.recurse(steps, exog_future))
    }

    /// Forecast with `(1 − alpha)` prediction intervals: `alpha = 0.05`
    /// gives 95% intervals.
    ///
    /// The variance at step `h` is `σ² · (1 + ψ₁² + … + ψ²ₕ₋₁)`, where
    /// the `ψ` weights come from the lag and rolling-mean coefficients
    /// and `σ²` is the regression's residual variance. It treats the
    /// coefficients as known and the errors as independent and normal,
    /// so the intervals are a little narrow on short series.
    ///
    /// The variance and bounds are `NaN` when the regression has no
    /// residual degrees of freedom or `alpha` is not strictly between 0
    /// and 1.
    ///
    /// # Errors
    ///
    /// As [`forecast`](Self::forecast).
    pub fn forecast_with_intervals(
        &self,
        steps: usize,
        alpha: f64,
    ) -> Result<ForecastResult, RegressionError> {
        Ok(self.with_intervals(self.forecast(steps)?, alpha))
    }

    /// Forecast with outside regressors and prediction intervals. The
    /// intervals take the future regressor values as known.
    ///
    /// # Errors
    ///
    /// As [`forecast_exog`](Self::forecast_exog).
    pub fn forecast_intervals_exog(
        &self,
        exog_future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, RegressionError> {
        Ok(self.with_intervals(self.forecast_exog(exog_future)?, alpha))
    }

    fn check_future(&self, exog_future: &[&[f64]]) -> Result<usize, RegressionError> {
        if exog_future.len() != self.n_exog {
            return Err(RegressionError::ColumnCount {
                expected: self.n_exog,
                got: exog_future.len(),
            });
        }
        let steps = exog_future.first().map_or(0, |c| c.len());
        for column in exog_future {
            if column.len() != steps {
                return Err(RegressionError::LengthMismatch {
                    expected: steps,
                    got: column.len(),
                });
            }
            if column.iter().any(|v| !v.is_finite()) {
                return Err(RegressionError::NonFinite);
            }
        }
        Ok(steps)
    }

    /// The recursion: history is the stored tail followed by the
    /// forecasts made so far.
    fn recurse(&self, steps: usize, exog_future: &[&[f64]]) -> Vec<f64> {
        let coefficients = &self.regression.coefficients;
        let (lag_b, rest) = coefficients.split_at(self.lags.len());
        let (roll_b, rest) = rest.split_at(self.rolling_means.len());
        let (time_b, exog_b) = rest.split_at(self.n_time_terms);
        let time_columns = self.time_terms.columns(steps, self.n_obs);
        let mut history = self.tail.clone();
        history.reserve(steps);
        for h in 0..steps {
            let len = history.len();
            let mut value = self.regression.intercept;
            for (lag, b) in self.lags.iter().zip(lag_b) {
                value += b * history[len - lag];
            }
            for (&window, b) in self.rolling_means.iter().zip(roll_b) {
                value += b * history[len - window..].iter().sum::<f64>() / window as f64;
            }
            for (column, b) in time_columns.iter().zip(time_b) {
                value += b * column[h];
            }
            for (column, b) in exog_future.iter().zip(exog_b) {
                value += b * column[h];
            }
            history.push(value);
        }
        history.split_off(self.tail.len())
    }

    /// The weight on each past value, index `lag − 1`: the lag
    /// coefficients plus each rolling mean's coefficient spread over
    /// its window.
    fn autoregressive_weights(&self) -> Vec<f64> {
        let coefficients = &self.regression.coefficients;
        let mut weights = vec![0.0; self.tail.len()];
        for (&lag, b) in self.lags.iter().zip(coefficients) {
            weights[lag - 1] += b;
        }
        for (&window, b) in self
            .rolling_means
            .iter()
            .zip(&coefficients[self.lags.len()..])
        {
            for w in &mut weights[..window] {
                *w += b / window as f64;
            }
        }
        weights
    }

    fn with_intervals(&self, mean: Vec<f64>, alpha: f64) -> ForecastResult {
        let steps = mean.len();
        let sigma2 = self.regression.sigma2;
        if !(alpha > 0.0 && alpha < 1.0) || sigma2.is_nan() {
            return ForecastResult {
                mean,
                variance: vec![f64::NAN; steps],
                lower: vec![f64::NAN; steps],
                upper: vec![f64::NAN; steps],
            };
        }
        // psi_0 = 1, psi_h = sum over lags j <= h of weight_j * psi_{h-j}.
        let weights = self.autoregressive_weights();
        let mut psi: Vec<f64> = Vec::with_capacity(steps);
        let z = inv_phi(1.0 - alpha / 2.0);
        let mut variance = Vec::with_capacity(steps);
        let (mut lower, mut upper) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
        let mut sum = 0.0;
        for h in 0..steps {
            let weight: f64 = if h == 0 {
                1.0
            } else {
                weights
                    .iter()
                    .take(h)
                    .enumerate()
                    .map(|(j, w)| w * psi[h - 1 - j])
                    .sum()
            };
            psi.push(weight);
            sum += weight * weight;
            let var = sigma2 * sum;
            let half = z * var.sqrt();
            variance.push(var);
            lower.push(mean[h] - half);
            upper.push(mean[h] + half);
        }
        ForecastResult {
            mean,
            variance,
            lower,
            upper,
        }
    }
}

/// Regress a series on its own lags and return a model that forecasts
/// recursively.
///
/// Each observation with a full history is regressed on the earlier
/// values named in `opts`. With lags `1..=p` this is an AR(p) model
/// fitted by conditional least squares, the estimator statsmodels'
/// `AutoReg` uses. It differs from [`arima`](fn@crate::models::arima)
/// with the same order, which maximises the full likelihood and can
/// difference the series.
///
/// The options can add rolling means of recent values, a time trend,
/// seasonal dummies, and Fourier terms, and switch the fit to ridge or
/// lasso. The forecast carries all of them forward itself.
///
/// The series is used as given. A trending series needs a difference
/// first, or [`with_trend`](LagRegressionOpts::with_trend).
///
/// ```
/// use gannet::models::lag_regression::{lag_regression, LagRegressionOpts};
///
/// // Each value is 0.8 times the last, plus 1.
/// let mut y = vec![2.0];
/// for t in 1..60 {
///     y.push(1.0 + 0.8 * y[t - 1] + [0.1, -0.2, 0.15, -0.05][t % 4]);
/// }
/// let fit = lag_regression(&y, LagRegressionOpts::ar(1)).unwrap();
/// assert!((fit.regression.coefficients[0] - 0.8).abs() < 0.1);
///
/// let f = fit.forecast_with_intervals(6, 0.05).unwrap();
/// assert_eq!(f.mean.len(), 6);
/// // Uncertainty grows with the horizon.
/// assert!(f.variance[5] > f.variance[0]);
/// ```
///
/// # Errors
///
/// - [`RegressionError::InvalidLags`] for an empty lag list, a zero
///   lag, or a repeated lag.
/// - [`RegressionError::InvalidWindow`] for a rolling window under 2 or
///   a repeated window.
/// - [`RegressionError::InvalidPeriod`] for a seasonal-dummy period
///   under 2, or Fourier terms with a bad period, no pairs, or more
///   than `period / 2` pairs.
/// - [`RegressionError::TooFewObservations`] when fewer rows are left
///   after dropping those without a full history than there are terms
///   to fit. With a ridge or lasso penalty one row is enough.
/// - [`RegressionError::NonFinite`], [`RegressionError::Singular`],
///   [`RegressionError::InvalidLambda`], and
///   [`RegressionError::NotConverged`] as the regressions return them.
///   A constant series is `Singular` under least squares.
pub fn lag_regression(
    y: &[f64],
    opts: LagRegressionOpts,
) -> Result<LagRegressionFit, RegressionError> {
    lag_regression_with_exog(y, &[], opts)
}

/// [`lag_regression`] with outside regressors.
///
/// `exog` holds one column per regressor, each as long as `y`. The
/// value in row `t` is the one that goes with `y[t]`, so to forecast,
/// the regressors have to be known for the forecast period: holidays,
/// planned prices, or anything else fixed in advance. Pass those to
/// [`forecast_exog`](LagRegressionFit::forecast_exog).
///
/// ```
/// use gannet::models::lag_regression::{lag_regression_with_exog, LagRegressionOpts};
///
/// // Sales follow last month's sales and this month's promotion flag.
/// let promo: Vec<f64> = (0..48).map(|t| if t % 6 == 0 { 1.0 } else { 0.0 }).collect();
/// let mut sales = vec![10.0];
/// for t in 1..48 {
///     sales.push(4.0 + 0.6 * sales[t - 1] + 3.0 * promo[t] + [0.2, -0.1, 0.05][t % 3]);
/// }
/// let fit = lag_regression_with_exog(&sales, &[&promo], LagRegressionOpts::ar(1)).unwrap();
///
/// // Next quarter, with a promotion in the second month.
/// let forecast = fit.forecast_exog(&[&[0.0, 1.0, 0.0]]).unwrap();
/// assert!(forecast[1] > forecast[0]);
/// ```
///
/// # Errors
///
/// As [`lag_regression`], plus [`RegressionError::LengthMismatch`] when
/// a regressor's length differs from `y`'s.
pub fn lag_regression_with_exog(
    y: &[f64],
    exog: &[&[f64]],
    opts: LagRegressionOpts,
) -> Result<LagRegressionFit, RegressionError> {
    for column in exog {
        if column.len() != y.len() {
            return Err(RegressionError::LengthMismatch {
                expected: y.len(),
                got: column.len(),
            });
        }
    }
    let max_lag = check_lags(&opts.lags)?;
    let windows = &opts.rolling_means;
    let repeated = windows
        .iter()
        .enumerate()
        .any(|(i, w)| windows[..i].contains(w));
    if repeated || windows.iter().any(|&w| w < 2) {
        return Err(RegressionError::InvalidWindow);
    }
    let time_terms = TimeTerms {
        trend: opts.trend,
        seasonal_dummies: opts.seasonal_dummies,
        fourier: opts.fourier,
    };
    time_terms.check()?;
    let start = windows.iter().fold(max_lag, |a, &w| a.max(w));
    let n = y.len();
    let time_columns = time_terms.columns(n, 0);
    // Least squares needs a row per term. The penalised fits don't.
    let terms = match opts.penalty {
        Penalty::None | Penalty::Ridge(0.0) | Penalty::Lasso(0.0) => {
            opts.lags.len()
                + windows.len()
                + time_columns.len()
                + exog.len()
                + opts.fit_intercept as usize
        }
        _ => 1,
    };
    if n < start + terms {
        return Err(RegressionError::TooFewObservations {
            n,
            min: start + terms,
        });
    }
    let target = &y[start..];
    let lag_columns = opts.lags.iter().map(|&k| y[start - k..n - k].to_vec());
    let rolling_columns = windows.iter().map(|&w| {
        (start..n)
            .map(|t| y[t - w..t].iter().sum::<f64>() / w as f64)
            .collect::<Vec<f64>>()
    });
    let built: Vec<Vec<f64>> = lag_columns.chain(rolling_columns).collect();
    let mut columns: Vec<&[f64]> = built.iter().map(|c| c.as_slice()).collect();
    columns.extend(time_columns.iter().map(|c| &c[start..]));
    columns.extend(exog.iter().map(|c| &c[start..]));
    let regression_opts = RegressionOpts::new().with_fit_intercept(opts.fit_intercept);
    let regression = match opts.penalty {
        Penalty::None => linear_regression(target, &columns, regression_opts)?,
        Penalty::Ridge(lambda) => ridge(target, &columns, lambda, regression_opts)?,
        Penalty::Lasso(lambda) => lasso(target, &columns, lambda, regression_opts)?,
    };
    Ok(LagRegressionFit {
        regression,
        lags: opts.lags,
        rolling_means: opts.rolling_means,
        n_time_terms: time_columns.len(),
        n_exog: exog.len(),
        time_terms,
        n_obs: n,
        tail: y[n - start..].to_vec(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference: tests/golden/lag_regression_reference.py (statsmodels
    // AutoReg).
    #[rustfmt::skip]
    mod reference {
        pub const AR2_PARAMS: &[f64] = &[0.729886959728139, 1.0120455258101297, -0.07108427641444726];
        pub const AR2_SSE: &[f64] = &[19.70887336844523];
        pub const AR2_FORECAST: &[f64] = &[12.969478112895194, 12.93118092368839, 12.894904789860108, 12.86091401890898, 12.82909247397335, 12.799303831154711, 12.771418379966292, 12.745314537975986, 12.72087847860346, 12.698003646766583];
        pub const AR2_VAR_RATIO: &[f64] = &[1.0, 2.024236146312302, 2.9327346334020845, 3.7296346426648754, 4.428014761626506, 5.040010147112298, 5.576302805211328, 6.046256800898248, 6.458078119178276, 6.818957692943905];
        pub const SPARSE_PARAMS: &[f64] = &[4.960693766589035, 0.4933584856335871, -0.1473047325632575, 0.2580257881949439];
        pub const SPARSE_SSE: &[f64] = &[8.444737520017894];
        pub const SPARSE_FORECAST: &[f64] = &[12.784356110055688, 12.557937161247722, 12.493986692057712, 12.57589744668315, 12.487140154568024, 12.539405233173447, 12.46450338438462, 12.446689278843733, 12.598636900833343, 12.719612454350779];
        pub const SPARSE_VAR_RATIO: &[f64] = &[1.0, 1.2434025953466654, 1.2526373945782046, 1.2532756311145592, 1.2539842318219532, 1.2540728095328466, 1.2540733309512846, 1.2540743920954553, 1.254074769810729, 1.254074792753766];
        pub const AR3_NC_PARAMS: &[f64] = &[1.0645913279299124, -0.2811838256483402, 0.15273491003388046];
        pub const AR3_NC_SSE: &[f64] = &[19.302597080470342];
        pub const AR3_NC_FORECAST: &[f64] = &[1.3717857107653977, 1.2691484362417615, 1.1852517260971505, 1.114464263518435, 1.0470186477582526, 0.9823069631728155, 0.9215683644815928, 0.8648011580248729, 0.8115622605414616, 0.7615697078482542];
        pub const AR3_NC_VAR_RATIO: &[f64] = &[1.0, 2.133354695503573, 2.859549886933399, 3.4380664540582835, 3.9749372911058747, 4.459811040241993, 4.884196365875135, 5.255858876857396, 5.583266829670701, 5.8718853611011825];
        pub const EXOG_PARAMS: &[f64] = &[4.9615130979347875, 0.35561551597358865, 0.24865934323254058, -0.021109721793773017, -0.015452264591593712];
        pub const EXOG_SSE: &[f64] = &[8.849636224144959];
        pub const EXOG_FORECAST: &[f64] = &[12.778237021566113, 12.581953970176574, 12.53659324438752, 12.603581950858949, 12.50246102306309, 12.569341037587716, 12.488604075121662, 12.482214118014062, 12.629482943460909, 12.720772658058806];
        pub const EXOG_VAR_RATIO: &[f64] = &[1.0, 1.1264623952011588, 1.142455132601178, 1.1444776124786074, 1.1447333801281494, 1.1447657251177281, 1.1447698155425823, 1.1447703328275036, 1.1447703982445965, 1.144770406517396];
        pub const Y_MEAN: &[f64] = &[11.56496922632061];
        pub const TIME_PARAMS: &[f64] = &[0.6167485826419385, 1.0131751706495817, -0.09629857897935656, 0.003435501146936421, 1.1567548053788475, -0.9601247961530399, 1.0430438980172703];
        pub const TIME_SSE: &[f64] = &[18.732300665628422];
        pub const TIME_FORECAST: &[f64] = &[15.496071167813316, 16.38248368888786, 15.185266501491622, 15.893519702495087, 15.686786177290472, 16.569315432323865, 15.369936205215218, 16.076372834265673, 15.868007004814569, 16.749057383012165];
        pub const FOURIER_SSE: &[f64] = &[19.79757664751399];
        pub const FOURIER_FORECAST: &[f64] = &[13.849178908403719, 14.478192099294331, 14.427802866171339, 14.156117695893215, 14.05692513110694, 14.016047493073383, 13.566982331549108, 12.478962072758641, 11.156691196367282, 10.406647815984492];
        pub const LASSO_LAGS: &[f64] = &[5.317881215165341, 0.34546831114496024, -0.010383367975900903, 0.0, 0.0, -0.0, -0.019432218693208672, -0.000699254830922165, -0.011883431375794928, -0.0, -0.029090184146858024, -0.0, 0.3012385636137218];
    }
    use reference::*;

    fn lcg(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    fn series() -> Vec<f64> {
        let n = 120;
        let e = lcg(n, 1);
        let mut y = vec![0.0; n];
        for t in 0..n {
            let back = |k: usize| if t >= k { y[t - k] } else { 0.0 };
            y[t] = 5.0 + 0.5 * back(1) - 0.2 * back(2) + 0.3 * back(12) + e[t];
        }
        y
    }

    /// Two outside regressors over `n` rows.
    fn exog(n: usize) -> [Vec<f64>; 2] {
        [lcg(n, 7), (0..n).map(|t| (t as f64 / 3.0).sin()).collect()]
    }

    /// Check a fit against statsmodels: `[intercept?, lags.., exog..]`.
    fn check(
        fit: &LagRegressionFit,
        params: &[f64],
        sse: f64,
        f: &ForecastResult,
        forecast: &[f64],
        ratio: &[f64],
    ) {
        let offset = fit.regression.fit_intercept as usize;
        if offset == 1 {
            assert!(
                (fit.regression.intercept - params[0]).abs() < 1e-8,
                "intercept"
            );
        }
        for (j, b) in fit.regression.coefficients.iter().enumerate() {
            assert!(
                (b - params[j + offset]).abs() < 1e-9,
                "coefficient {j}: {b}"
            );
        }
        assert!((fit.regression.sse - sse).abs() < 1e-9 * sse, "sse");
        assert_eq!(f.mean.len(), forecast.len());
        for h in 0..forecast.len() {
            assert!((f.mean[h] - forecast[h]).abs() < 1e-8, "forecast {h}");
            let got = f.variance[h] / f.variance[0];
            assert!((got - ratio[h]).abs() < 1e-8, "variance ratio {h}: {got}");
            let half = 1.959963984540054 * f.variance[h].sqrt();
            assert!((f.upper[h] - f.mean[h] - half).abs() < 1e-6 * half);
            assert!((f.mean[h] - f.lower[h] - half).abs() < 1e-6 * half);
        }
        assert!((f.variance[0] - fit.regression.sigma2).abs() < 1e-12);
    }

    #[test]
    fn ar_fit_and_forecast_match_statsmodels() {
        let y = series();
        let fit = lag_regression(&y, LagRegressionOpts::ar(2)).unwrap();
        let f = fit.forecast_with_intervals(10, 0.05).unwrap();
        check(
            &fit,
            AR2_PARAMS,
            AR2_SSE[0],
            &f,
            AR2_FORECAST,
            AR2_VAR_RATIO,
        );
        assert_eq!(fit.forecast(10).unwrap(), f.mean);
        assert_eq!((fit.lags.as_slice(), fit.n_exog), (&[1, 2][..], 0));
        assert_eq!(fit.regression.n, 118);
    }

    #[test]
    fn chosen_lags_match_statsmodels() {
        let y = series();
        let fit = lag_regression(&y, LagRegressionOpts::new(&[1, 2, 12])).unwrap();
        let f = fit.forecast_with_intervals(10, 0.05).unwrap();
        check(
            &fit,
            SPARSE_PARAMS,
            SPARSE_SSE[0],
            &f,
            SPARSE_FORECAST,
            SPARSE_VAR_RATIO,
        );
        // The order the lags are given in only reorders the coefficients.
        let shuffled = lag_regression(&y, LagRegressionOpts::new(&[12, 1, 2])).unwrap();
        assert!(
            (shuffled.regression.coefficients[0] - fit.regression.coefficients[2]).abs() < 1e-10
        );
        for (a, b) in shuffled.forecast(10).unwrap().iter().zip(&f.mean) {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn no_intercept_matches_statsmodels() {
        let y: Vec<f64> = series().iter().map(|v| v - Y_MEAN[0]).collect();
        let fit = lag_regression(&y, LagRegressionOpts::ar(3).with_fit_intercept(false)).unwrap();
        let f = fit.forecast_with_intervals(10, 0.05).unwrap();
        check(
            &fit,
            AR3_NC_PARAMS,
            AR3_NC_SSE[0],
            &f,
            AR3_NC_FORECAST,
            AR3_NC_VAR_RATIO,
        );
        assert_eq!(fit.regression.intercept, 0.0);
    }

    #[test]
    fn exogenous_regressors_match_statsmodels() {
        let y = series();
        let [a, b] = exog(130);
        let fit = lag_regression_with_exog(
            &y,
            &[&a[..120], &b[..120]],
            LagRegressionOpts::new(&[1, 12]),
        )
        .unwrap();
        let future: [&[f64]; 2] = [&a[120..], &b[120..]];
        let f = fit.forecast_intervals_exog(&future, 0.05).unwrap();
        check(
            &fit,
            EXOG_PARAMS,
            EXOG_SSE[0],
            &f,
            EXOG_FORECAST,
            EXOG_VAR_RATIO,
        );
        assert_eq!(fit.forecast_exog(&future).unwrap(), f.mean);
        assert_eq!(fit.n_exog, 2);

        // Without future regressors there is nothing to forecast from.
        assert_eq!(
            fit.forecast(5).unwrap_err(),
            RegressionError::ColumnCount {
                expected: 2,
                got: 0
            }
        );
        assert_eq!(
            fit.forecast_exog(&[&a[120..]]).unwrap_err(),
            RegressionError::ColumnCount {
                expected: 2,
                got: 1
            }
        );
        assert_eq!(
            fit.forecast_exog(&[&a[120..], &b[120..125]]).unwrap_err(),
            RegressionError::LengthMismatch {
                expected: 10,
                got: 5
            }
        );
        assert_eq!(
            fit.forecast_exog(&[&[1.0, f64::NAN], &[0.0, 0.0]])
                .unwrap_err(),
            RegressionError::NonFinite
        );
        // A model without regressors takes an empty list.
        let plain = lag_regression(&y, LagRegressionOpts::ar(1)).unwrap();
        assert!(plain.forecast_exog(&[]).unwrap().is_empty());
    }

    #[test]
    fn first_forecast_is_the_regression_on_the_last_values() {
        let y = series();
        let fit = lag_regression(&y, LagRegressionOpts::new(&[1, 12])).unwrap();
        let r = &fit.regression;
        let by_hand = r.intercept + r.coefficients[0] * y[119] + r.coefficients[1] * y[108];
        assert!((fit.forecast(1).unwrap()[0] - by_hand).abs() < 1e-12);
        assert!(fit.forecast(0).unwrap().is_empty());
        // In-sample values line up with the series from max(lags) on.
        assert_eq!(r.fitted.len(), 108);
        assert!((r.fitted[0] + r.residuals[0] - y[12]).abs() < 1e-12);
    }

    #[test]
    fn ridge_shrinks_the_lag_coefficients() {
        let y = series();
        let size = |lambda: f64| -> f64 {
            let fit = lag_regression(&y, LagRegressionOpts::ar(6).with_ridge(lambda)).unwrap();
            assert_eq!(fit.regression.lambda, lambda);
            fit.regression.coefficients.iter().map(|b| b * b).sum()
        };
        assert!(size(50.0) < size(5.0) && size(5.0) < size(0.0));
        // More lags than a short series supports: least squares fails, ridge fits.
        let short = &y[..14];
        assert_eq!(
            lag_regression(short, LagRegressionOpts::ar(8)).unwrap_err(),
            RegressionError::TooFewObservations { n: 14, min: 17 }
        );
        let fit = lag_regression(short, LagRegressionOpts::ar(8).with_ridge(1.0)).unwrap();
        assert_eq!(fit.regression.n, 6);
        assert!(fit.forecast(4).unwrap().iter().all(|v| v.is_finite()));
        assert!(matches!(
            lag_regression(&y, LagRegressionOpts::ar(2).with_ridge(-1.0)).unwrap_err(),
            RegressionError::InvalidLambda(_)
        ));
    }

    #[test]
    fn lag_matrix_lines_rows_up() {
        let y = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let m = lag_matrix(&y, &[3, 1]).unwrap();
        assert_eq!(m.start, 3);
        assert_eq!(m.target, [8.0, 16.0, 32.0]);
        assert_eq!(m.columns, [vec![1.0, 2.0, 4.0], vec![4.0, 8.0, 16.0]]);
        for bad in [&[][..], &[0, 1], &[2, 2], &[1, 3, 1]] {
            assert_eq!(
                lag_matrix(&y, bad).unwrap_err(),
                RegressionError::InvalidLags
            );
        }
        assert_eq!(
            lag_matrix(&y, &[6]).unwrap_err(),
            RegressionError::TooFewObservations { n: 6, min: 7 }
        );
    }

    #[test]
    fn bad_inputs_are_errors() {
        let y = series();
        assert_eq!(
            lag_regression(&y, LagRegressionOpts::new(&[])).unwrap_err(),
            RegressionError::InvalidLags
        );
        assert_eq!(
            lag_regression(&y[..3], LagRegressionOpts::ar(2)).unwrap_err(),
            RegressionError::TooFewObservations { n: 3, min: 5 }
        );
        let short = vec![0.0; 100];
        assert_eq!(
            lag_regression_with_exog(&y, &[&short], LagRegressionOpts::ar(1)).unwrap_err(),
            RegressionError::LengthMismatch {
                expected: 120,
                got: 100
            }
        );
        let mut with_nan = y.clone();
        with_nan[40] = f64::NAN;
        assert_eq!(
            lag_regression(&with_nan, LagRegressionOpts::ar(2)).unwrap_err(),
            RegressionError::NonFinite
        );
        assert_eq!(
            lag_regression(&[3.0; 30], LagRegressionOpts::ar(1)).unwrap_err(),
            RegressionError::Singular
        );
        // Intervals need a valid level.
        let fit = lag_regression(&y, LagRegressionOpts::ar(1)).unwrap();
        for alpha in [0.0, 1.0, f64::NAN] {
            let f = fit.forecast_with_intervals(3, alpha).unwrap();
            assert!(f.variance.iter().all(|v| v.is_nan()) && f.mean.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn trend_and_seasonal_dummies_match_statsmodels() {
        let season = [0.0, 0.8, -0.5, 0.3];
        let y: Vec<f64> = series()
            .iter()
            .enumerate()
            .map(|(t, v)| v + 0.02 * t as f64 + season[t % 4])
            .collect();
        let opts = LagRegressionOpts::ar(2)
            .with_trend(true)
            .with_seasonal_dummies(4);
        let fit = lag_regression(&y, opts).unwrap();
        // [intercept, lag 1, lag 2, trend, season 1, season 2, season 3].
        assert!((fit.regression.intercept - TIME_PARAMS[0]).abs() < 1e-7);
        assert_eq!(fit.regression.coefficients.len(), 6);
        for (j, b) in fit.regression.coefficients.iter().enumerate() {
            assert!(
                (b - TIME_PARAMS[j + 1]).abs() < 1e-8,
                "coefficient {j}: {b}"
            );
        }
        assert!((fit.regression.sse - TIME_SSE[0]).abs() < 1e-8);
        assert_eq!((fit.n_time_terms, fit.n_exog), (4, 0));
        let forecast = fit.forecast(10).unwrap();
        for h in 0..10 {
            assert!(
                (forecast[h] - TIME_FORECAST[h]).abs() < 1e-7,
                "forecast {h}"
            );
        }
        // Supplying the same columns as outside regressors gives the same model.
        let trend = linear_trend(130, 0);
        let dummies = seasonal_dummies(130, 4, 0);
        let all: Vec<&[f64]> = std::iter::once(&trend)
            .chain(&dummies)
            .map(|c| c.as_slice())
            .collect();
        let past: Vec<&[f64]> = all.iter().map(|c| &c[..120]).collect();
        let future: Vec<&[f64]> = all.iter().map(|c| &c[120..]).collect();
        let by_hand = lag_regression_with_exog(&y, &past, LagRegressionOpts::ar(2)).unwrap();
        for (a, b) in by_hand
            .forecast_exog(&future)
            .unwrap()
            .iter()
            .zip(&forecast)
        {
            assert!((a - b).abs() < 1e-9);
        }
    }

    #[test]
    fn fourier_terms_match_statsmodels() {
        use std::f64::consts::PI;
        let y: Vec<f64> = series()
            .iter()
            .enumerate()
            .map(|(t, v)| {
                let t = t as f64;
                v + 1.5 * (2.0 * PI * t / 12.0).sin() + 0.7 * (4.0 * PI * t / 12.0).cos()
            })
            .collect();
        let fit = lag_regression(&y, LagRegressionOpts::ar(1).with_fourier(12.0, 2)).unwrap();
        assert_eq!(fit.n_time_terms, 4);
        assert!((fit.regression.sse - FOURIER_SSE[0]).abs() < 1e-8);
        let forecast = fit.forecast(10).unwrap();
        for h in 0..10 {
            assert!(
                (forecast[h] - FOURIER_FORECAST[h]).abs() < 1e-8,
                "forecast {h}"
            );
        }
    }

    #[test]
    fn lasso_over_many_lags_matches_scikit_learn() {
        let y = series();
        let fit = lag_regression(&y, LagRegressionOpts::ar(12).with_lasso(0.01)).unwrap();
        assert!((fit.regression.intercept - LASSO_LAGS[0]).abs() < 1e-7);
        for (j, b) in fit.regression.coefficients.iter().enumerate() {
            assert!((b - LASSO_LAGS[j + 1]).abs() < 1e-8, "lag {}: {b}", j + 1);
            assert_eq!(
                *b == 0.0,
                LASSO_LAGS[j + 1] == 0.0,
                "zero pattern at lag {}",
                j + 1
            );
        }
        // It keeps the lags the series was built from.
        assert!(fit.regression.coefficients[0] > 0.3 && fit.regression.coefficients[11] > 0.25);
        assert_eq!(fit.regression.lambda, 0.01);
        assert!(fit.forecast(6).unwrap().iter().all(|v| v.is_finite()));
        assert_eq!(
            LagRegressionOpts::ar(2).with_lasso(0.5).penalty(),
            Penalty::Lasso(0.5)
        );
    }

    #[test]
    fn rolling_means_enter_the_recursion() {
        let y = series();
        // Lags 1 and 2 with a 3-value mean span the same columns as
        // lags 1 to 3, so it is the AR(3) model in other coordinates.
        let rolled = lag_regression(&y, LagRegressionOpts::ar(2).with_rolling_means(&[3])).unwrap();
        let ar3 = lag_regression(&y, LagRegressionOpts::ar(3)).unwrap();
        assert_eq!(
            (rolled.rolling_means.as_slice(), rolled.regression.n),
            (&[3][..], 117)
        );
        assert!((rolled.regression.sse - ar3.regression.sse).abs() < 1e-9);
        assert!(
            (rolled.regression.coefficients[2] / 3.0 - ar3.regression.coefficients[2]).abs() < 1e-9
        );
        let (a, b) = (
            rolled.forecast_with_intervals(12, 0.05).unwrap(),
            ar3.forecast_with_intervals(12, 0.05).unwrap(),
        );
        for h in 0..12 {
            assert!((a.mean[h] - b.mean[h]).abs() < 1e-9, "mean {h}");
            assert!((a.variance[h] - b.variance[h]).abs() < 1e-9, "variance {h}");
        }
        // A window longer than every lag sets how many rows are dropped.
        let wide =
            lag_regression(&y, LagRegressionOpts::ar(1).with_rolling_means(&[6, 4])).unwrap();
        assert_eq!(wide.regression.n, 114);
        let r = &wide.regression;
        let mean = |w: usize| y[120 - w..].iter().sum::<f64>() / w as f64;
        let by_hand = r.intercept
            + r.coefficients[0] * y[119]
            + r.coefficients[1] * mean(6)
            + r.coefficients[2] * mean(4);
        assert!((wide.forecast(1).unwrap()[0] - by_hand).abs() < 1e-12);
    }

    #[test]
    fn bad_feature_options_are_errors() {
        let y = series();
        for windows in [&[1][..], &[0], &[3, 3]] {
            assert_eq!(
                lag_regression(&y, LagRegressionOpts::ar(1).with_rolling_means(windows))
                    .unwrap_err(),
                RegressionError::InvalidWindow
            );
        }
        for opts in [
            LagRegressionOpts::ar(1).with_seasonal_dummies(1),
            LagRegressionOpts::ar(1).with_fourier(12.0, 0),
            LagRegressionOpts::ar(1).with_fourier(12.0, 7),
            LagRegressionOpts::ar(1).with_fourier(f64::NAN, 1),
            LagRegressionOpts::ar(1).with_fourier(-4.0, 1),
        ] {
            assert_eq!(
                lag_regression(&y, opts).unwrap_err(),
                RegressionError::InvalidPeriod
            );
        }
        // Dummies and a full set of Fourier terms describe the same season.
        let both = LagRegressionOpts::ar(1)
            .with_seasonal_dummies(4)
            .with_fourier(4.0, 2);
        assert_eq!(
            lag_regression(&y, both).unwrap_err(),
            RegressionError::Singular
        );
        // Too short for the terms asked for.
        assert_eq!(
            lag_regression(&y[..8], LagRegressionOpts::ar(2).with_seasonal_dummies(7)).unwrap_err(),
            RegressionError::TooFewObservations { n: 8, min: 11 }
        );
    }
}
