//! Baseline forecasts: naive, seasonal naive, drift, and historic
//! average.
//!
//! These are the simplest forecasts there are, and they're the bar any
//! other model has to clear. If ARIMA can't beat "repeat the last
//! value" on held-out data, the extra machinery isn't earning its keep.
//!
//! | Function | Forecast for step `h` |
//! | --- | --- |
//! | [`naive`] | the last value |
//! | [`seasonal_naive`] | the value one season before |
//! | [`drift`] | the last value plus `h` times the average change |
//! | [`historic_average`] | the mean of the whole series |
//!
//! Each returns a [`BaselineFit`] with in-sample fitted values,
//! residuals, point forecasts, and Gaussian prediction intervals. The
//! formulas are those of Hyndman & Athanasopoulos, *Forecasting:
//! Principles and Practice*, section 5.2, and the numbers match
//! statsforecast's `Naive`, `SeasonalNaive`, `RandomWalkWithDrift`, and
//! `HistoricAverage`.

use crate::error::BaselineError;
use crate::models::forecaster::ForecastResult;
use crate::stats::distributions::interval_z;
use crate::validation::check_finite;

/// Which baseline a [`BaselineFit`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Baseline {
    /// Repeat the last value. A random walk.
    Naive,
    /// Repeat the last full season.
    SeasonalNaive {
        /// Length of one seasonal cycle.
        period: u32,
    },
    /// Extend the straight line from the first value to the last. A
    /// random walk with drift.
    Drift,
    /// The mean of every observation.
    HistoricAverage,
}

/// A fitted baseline model.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BaselineFit {
    /// Which baseline this is.
    pub method: Baseline,
    /// In-sample one-step-ahead fitted values, the same length as the
    /// input. `NaN` where the method has nothing to go on yet: the first
    /// point for [`naive`] and [`drift`], the first season for
    /// [`seasonal_naive`].
    pub fitted: Vec<f64>,
    /// `y − fitted`, with `NaN` wherever `fitted` is.
    pub residuals: Vec<f64>,
    /// Residual standard deviation, the scale of the prediction
    /// intervals. The sum of squared residuals is divided by `n − 1`
    /// (by `n − period` for [`seasonal_naive`]).
    pub sigma: f64,
    /// Average change per step, `(y[n−1] − y[0]) / (n − 1)`. Zero for
    /// every method but [`drift`].
    pub slope: f64,
    /// Number of observations the model was fitted to.
    pub n: usize,
    /// What the forecast repeats: the last value, the last season, or
    /// the mean.
    anchor: Vec<f64>,
}

impl BaselineFit {
    /// Point forecasts for the next `steps` periods.
    ///
    /// ```
    /// use gannet::models::baselines::seasonal_naive;
    ///
    /// let y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    /// let fit = seasonal_naive(&y, 3).unwrap();
    /// assert_eq!(fit.forecast(5), [4.0, 5.0, 6.0, 4.0, 5.0]);
    /// ```
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        let m = self.anchor.len();
        (1..=steps)
            .map(|h| self.anchor[(h - 1) % m] + self.slope * h as f64)
            .collect()
    }

    /// Point forecasts with Gaussian prediction intervals.
    ///
    /// `alpha` is the tail mass, so `0.05` gives 95% intervals. The
    /// standard error at step `h` is `sigma` times:
    ///
    /// - naive: `√h`
    /// - seasonal naive: `√(⌊(h − 1) / period⌋ + 1)`
    /// - drift: `√(h · (1 + h / (n − 1)))`
    /// - historic average: `√(1 + 1/n)`
    ///
    /// The intervals assume the residuals are uncorrelated and normal
    /// with constant variance. An `alpha` outside `(0, 1)` gives `NaN`
    /// bounds.
    pub fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let mean = self.forecast(steps);
        let z = interval_z(alpha);
        let n = self.n as f64;
        let variance: Vec<f64> = (1..=steps)
            .map(|h| {
                let hf = h as f64;
                let scale = match self.method {
                    Baseline::Naive => hf,
                    Baseline::SeasonalNaive { period } => ((h - 1) / period as usize + 1) as f64,
                    Baseline::Drift => hf * (1.0 + hf / (n - 1.0)),
                    Baseline::HistoricAverage => 1.0 + 1.0 / n,
                };
                self.sigma * self.sigma * scale
            })
            .collect();
        let lower = mean
            .iter()
            .zip(&variance)
            .map(|(m, v)| m - z * v.sqrt())
            .collect();
        let upper = mean
            .iter()
            .zip(&variance)
            .map(|(m, v)| m + z * v.sqrt())
            .collect();
        ForecastResult {
            mean,
            variance,
            lower,
            upper,
        }
    }
}

/// Incremental point and interval forecasts with the same formulas as the
/// batch baselines. Retains at most one season and no residual history.
#[derive(Debug, Clone)]
pub struct OnlineBaseline {
    method: Baseline,
    n: usize,
    recent: Vec<f64>,
    mean: f64,
    sse: f64,
}

impl OnlineBaseline {
    /// Set up an empty stream. Seasonal models need a nonzero period.
    pub fn new(method: Baseline) -> Result<Self, BaselineError> {
        if matches!(method, Baseline::SeasonalNaive { period: 0 }) {
            return Err(BaselineError::InvalidPeriod);
        }
        Ok(Self {
            method,
            n: 0,
            recent: Vec::new(),
            mean: 0.,
            sse: 0.,
        })
    }

    /// Number of observations accepted so far.
    pub fn count(&self) -> usize {
        self.n
    }

    fn period(&self) -> usize {
        match self.method {
            Baseline::SeasonalNaive { period } => period as usize,
            _ => 1,
        }
    }

    /// Accept one observation in time order. Errors leave the state unchanged.
    pub fn update(&mut self, value: f64) -> Result<(), BaselineError> {
        if !value.is_finite() {
            return Err(BaselineError::NonFinite);
        }
        let period = self.period();
        let slot = self.n % period;
        let mut mean = self.mean;
        let mut sse = self.sse;
        // Welford's recurrence on levels for the mean forecast, or
        // on first differences for a random walk with estimated drift.
        match self.method {
            Baseline::HistoricAverage | Baseline::Drift => {
                let (x, n) = if self.method == Baseline::HistoricAverage {
                    (value, self.n + 1)
                } else if self.n > 0 {
                    (value - self.recent[0], self.n)
                } else {
                    (0., 1)
                };
                let delta = x - mean;
                mean += delta / n as f64;
                sse += delta * (x - mean);
            }
            _ if self.n >= period => sse += (value - self.recent[slot]).powi(2),
            _ => {}
        }
        if !sse.is_finite() || !mean.is_finite() {
            return Err(BaselineError::NonFinite);
        }
        if self.n < period {
            self.recent.push(value)
        } else {
            self.recent[slot] = value
        }
        self.n += 1;
        self.mean = mean;
        self.sse = sse;
        Ok(())
    }

    /// Forecast without consuming observations. As in the batch API, alpha
    /// denotes tail mass. At least one residual is required.
    pub fn forecast(&self, steps: usize, alpha: f64) -> Result<ForecastResult, BaselineError> {
        let period = self.period();
        if self.n <= period {
            return Err(BaselineError::SeriesTooShort {
                n: self.n,
                min: period + 1,
            });
        }
        let mut anchor = self.recent.clone();
        anchor.rotate_left(self.n % period);
        if self.method == Baseline::HistoricAverage {
            anchor[0] = self.mean
        }
        let fit = BaselineFit {
            method: self.method,
            n: self.n,
            anchor,
            sigma: (self.sse / (self.n - period) as f64).sqrt(),
            slope: if self.method == Baseline::Drift {
                self.mean
            } else {
                0.
            },
            fitted: Vec::new(),
            residuals: Vec::new(),
        };
        Ok(fit.forecast_with_intervals(steps, alpha))
    }
}

fn check(y: &[f64], min: usize) -> Result<(), BaselineError> {
    if y.len() < min {
        return Err(BaselineError::SeriesTooShort { n: y.len(), min });
    }
    check_finite(y).map_err(|_| BaselineError::NonFinite)?;
    Ok(())
}

/// Build the fit from one-step fitted values. `dof` divides the sum of
/// squared residuals.
fn finish(
    y: &[f64],
    method: Baseline,
    fitted: Vec<f64>,
    dof: usize,
    slope: f64,
    anchor: Vec<f64>,
) -> BaselineFit {
    let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    let sse: f64 = residuals
        .iter()
        .filter(|r| !r.is_nan())
        .map(|r| r * r)
        .sum();
    BaselineFit {
        method,
        fitted,
        residuals,
        sigma: (sse / dof as f64).sqrt(),
        slope,
        n: y.len(),
        anchor,
    }
}

/// Naive forecast: every future value equals the last observation.
///
/// The best forecast there is for a random walk, and hard to beat on
/// many financial and economic series.
///
/// Errors if `y` has fewer than 2 points or holds a non-finite value.
///
/// ```
/// use gannet::models::baselines::naive;
///
/// let fit = naive(&[3.0, 5.0, 4.0, 7.0]).unwrap();
/// assert_eq!(fit.forecast(3), [7.0, 7.0, 7.0]);
/// ```
pub fn naive(y: &[f64]) -> Result<BaselineFit, BaselineError> {
    check(y, 2)?;
    let n = y.len();
    let mut fitted = vec![f64::NAN; n];
    fitted[1..].copy_from_slice(&y[..n - 1]);
    Ok(finish(
        y,
        Baseline::Naive,
        fitted,
        n - 1,
        0.0,
        vec![y[n - 1]],
    ))
}

/// Seasonal naive forecast: every future value equals the observation
/// one season earlier.
///
/// The baseline to beat on seasonal data. `period` is the length of the
/// cycle: 12 for monthly data with a yearly pattern, 7 for daily data
/// with a weekly one. A period of 1 is the same as [`naive`].
///
/// Errors if `period` is zero, `y` has no more than `period` points, or
/// `y` holds a non-finite value.
///
/// ```
/// use gannet::models::baselines::seasonal_naive;
///
/// let y = [10.0, 20.0, 30.0, 11.0, 21.0, 31.0];
/// let fit = seasonal_naive(&y, 3).unwrap();
/// assert_eq!(fit.forecast(4), [11.0, 21.0, 31.0, 11.0]);
/// ```
pub fn seasonal_naive(y: &[f64], period: u32) -> Result<BaselineFit, BaselineError> {
    if period == 0 {
        return Err(BaselineError::InvalidPeriod);
    }
    let m = period as usize;
    check(y, m + 1)?;
    let n = y.len();
    let mut fitted = vec![f64::NAN; n];
    fitted[m..].copy_from_slice(&y[..n - m]);
    let method = Baseline::SeasonalNaive { period };
    Ok(finish(y, method, fitted, n - m, 0.0, y[n - m..].to_vec()))
}

/// Drift forecast: the last observation plus the average change per
/// step, carried forward.
///
/// The same as drawing a line through the first and last points and
/// extending it. Use it in place of [`naive`] when the series trends.
///
/// Errors if `y` has fewer than 2 points or holds a non-finite value.
///
/// ```
/// use gannet::models::baselines::drift;
///
/// let fit = drift(&[1.0, 4.0, 3.0, 7.0]).unwrap();
/// assert_eq!(fit.slope, 2.0);
/// assert_eq!(fit.forecast(2), [9.0, 11.0]);
/// ```
pub fn drift(y: &[f64]) -> Result<BaselineFit, BaselineError> {
    check(y, 2)?;
    let n = y.len();
    let slope = (y[n - 1] - y[0]) / (n - 1) as f64;
    let mut fitted = vec![f64::NAN; n];
    for t in 1..n {
        fitted[t] = y[t - 1] + slope;
    }
    Ok(finish(
        y,
        Baseline::Drift,
        fitted,
        n - 1,
        slope,
        vec![y[n - 1]],
    ))
}

/// Historic average forecast: every future value equals the mean of the
/// series.
///
/// The right baseline for a stationary series with no trend or season.
///
/// Errors if `y` has fewer than 2 points or holds a non-finite value.
///
/// ```
/// use gannet::models::baselines::historic_average;
///
/// let fit = historic_average(&[2.0, 4.0, 6.0]).unwrap();
/// assert_eq!(fit.forecast(2), [4.0, 4.0]);
/// ```
pub fn historic_average(y: &[f64]) -> Result<BaselineFit, BaselineError> {
    check(y, 2)?;
    let n = y.len();
    let mean = y.iter().sum::<f64>() / n as f64;
    let method = Baseline::HistoricAverage;
    Ok(finish(y, method, vec![mean; n], n - 1, 0.0, vec![mean]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Uniform noise in [-0.5, 0.5) from a linear congruential generator
    /// that integer arithmetic reproduces exactly in Python.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    /// A trending series with a period-6 pattern.
    fn series() -> Vec<f64> {
        let u = noise(60, 21);
        (0..60)
            .map(|t| 10.0 + 0.3 * t as f64 + 4.0 * ((t % 6) as f64 - 2.5) + 3.0 * u[t])
            .collect()
    }

    type Reference = (f64, [f64; 8], [f64; 8], [f64; 8], f64);

    fn check_against(fit: &BaselineFit, want: &Reference) {
        let close = |got: f64, want: f64, tol: f64| {
            assert!(
                (got - want).abs() <= tol * want.abs().max(1.0),
                "got {got}, want {want}"
            );
        };
        close(fit.sigma, want.0, 1e-12);
        let f = fit.forecast_with_intervals(8, 0.05);
        assert_eq!(f.mean, fit.forecast(8));
        for h in 0..8 {
            close(f.mean[h], want.1[h], 1e-12);
            // The normal quantile is good to about 1e-9.
            close(f.lower[h], want.2[h], 1e-7);
            close(f.upper[h], want.3[h], 1e-7);
            close(
                f.variance[h].sqrt() * 2.0 * 1.959963984540054,
                want.3[h] - want.2[h],
                1e-7,
            );
        }
        close(*fit.fitted.last().unwrap(), want.4, 1e-12);
    }

    // References: statsforecast 2.1.1, `fit(y)` then `predict(h=8, level=[95])`.
    #[test]
    fn matches_statsforecast() {
        let y = series();
        check_against(&naive(&y).unwrap(), &NAIVE);
        check_against(&seasonal_naive(&y, 6).unwrap(), &SEASONAL);
        check_against(&drift(&y).unwrap(), &DRIFT);
        check_against(&historic_average(&y).unwrap(), &MEAN);
    }

    #[test]
    fn fitted_values_and_residuals() {
        let y = [2.0, 5.0, 3.0, 8.0, 6.0, 11.0];
        let fit = naive(&y).unwrap();
        assert!(fit.fitted[0].is_nan() && fit.residuals[0].is_nan());
        assert_eq!(fit.fitted[1..], y[..5]);
        assert_eq!(fit.residuals[1..], [3.0, -2.0, 5.0, -2.0, 5.0]);
        assert_eq!(fit.method, Baseline::Naive);
        assert_eq!(fit.n, 6);

        let fit = seasonal_naive(&y, 2).unwrap();
        assert!(fit.fitted[..2].iter().all(|v| v.is_nan()));
        assert_eq!(fit.fitted[2..], y[..4]);
        assert_eq!(fit.forecast(5), [6.0, 11.0, 6.0, 11.0, 6.0]);
        assert_eq!(fit.method, Baseline::SeasonalNaive { period: 2 });

        let fit = drift(&y).unwrap();
        assert_eq!(fit.slope, 1.8);
        assert!(fit.fitted[0].is_nan());
        assert_eq!(fit.fitted[1], 3.8);
        // Drift residuals sum to zero by construction.
        assert!(fit.residuals[1..].iter().sum::<f64>().abs() < 1e-12);

        let fit = historic_average(&y).unwrap();
        assert!(fit.fitted.iter().all(|&v| (v - 35.0 / 6.0).abs() < 1e-15));
        assert_eq!(fit.slope, 0.0);
        assert!(fit.forecast(0).is_empty());
    }

    #[test]
    fn period_one_is_naive() {
        let y = series();
        let (a, b) = (naive(&y).unwrap(), seasonal_naive(&y, 1).unwrap());
        assert_eq!(a.sigma, b.sigma);
        let (fa, fb) = (
            a.forecast_with_intervals(5, 0.2),
            b.forecast_with_intervals(5, 0.2),
        );
        assert_eq!(fa.mean, fb.mean);
        assert_eq!(fa.lower, fb.lower);
    }

    #[test]
    fn intervals_widen_and_nest() {
        let y = series();
        let fit = drift(&y).unwrap();
        let wide = fit.forecast_with_intervals(10, 0.05);
        let narrow = fit.forecast_with_intervals(10, 0.2);
        for h in 0..10 {
            assert!(wide.lower[h] < narrow.lower[h] && narrow.upper[h] < wide.upper[h]);
            assert!(h == 0 || wide.variance[h] > wide.variance[h - 1]);
        }
        // A seasonal naive interval is flat within a season, then steps up.
        let s = seasonal_naive(&y, 6)
            .unwrap()
            .forecast_with_intervals(12, 0.05);
        assert!(s.variance[..6].iter().all(|&v| v == s.variance[0]));
        assert!((s.variance[6] - 2.0 * s.variance[0]).abs() < 1e-12);
        // A bad alpha gives NaN bounds and leaves the point forecast alone.
        let bad = fit.forecast_with_intervals(3, 1.5);
        assert!(bad.lower.iter().chain(&bad.upper).all(|v| v.is_nan()));
        assert_eq!(bad.mean, fit.forecast(3));
    }

    #[test]
    fn errors() {
        let short = Err(BaselineError::SeriesTooShort { n: 1, min: 2 });
        assert_eq!(naive(&[1.0]), short);
        assert_eq!(drift(&[1.0]), short);
        assert_eq!(historic_average(&[1.0]), short);
        assert_eq!(
            naive(&[]),
            Err(BaselineError::SeriesTooShort { n: 0, min: 2 })
        );
        assert_eq!(
            seasonal_naive(&[1.0, 2.0, 3.0], 3),
            Err(BaselineError::SeriesTooShort { n: 3, min: 4 })
        );
        assert_eq!(
            seasonal_naive(&[1.0, 2.0, 3.0], 0),
            Err(BaselineError::InvalidPeriod)
        );
        for bad in [f64::NAN, f64::INFINITY] {
            let y = [1.0, bad, 3.0, 4.0];
            assert_eq!(naive(&y), Err(BaselineError::NonFinite));
            assert_eq!(seasonal_naive(&y, 2), Err(BaselineError::NonFinite));
            assert_eq!(drift(&y), Err(BaselineError::NonFinite));
            assert_eq!(historic_average(&y), Err(BaselineError::NonFinite));
        }
        // A constant series is fine: zero spread, zero-width intervals.
        let fit = naive(&[4.0; 10]).unwrap();
        assert_eq!(fit.sigma, 0.0);
        let f = fit.forecast_with_intervals(2, 0.05);
        assert_eq!(f.lower, f.upper);
    }

    // statsforecast Naive: (sigma, mean, lo-95, hi-95, last fitted)
    const NAIVE: (f64, [f64; 8], [f64; 8], [f64; 8], f64) = (
        8.48483507688356,
        [
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
            36.94747840082273,
        ],
        [
            20.317507235368815,
            13.429147636764295,
            8.143523413851135,
            3.6875360699148985,
            -0.23826758899362943,
            -3.787465391736653,
            -7.051289613143311,
            -10.089183127294142,
        ],
        [
            53.57744956627665,
            60.465809164881165,
            65.75143338779432,
            70.20742073173056,
            74.1332243906391,
            77.68242219338211,
            80.94624641478877,
            83.98413992893961,
        ],
        32.794360199570654,
    );
    // statsforecast SeasonalNaive: (sigma, mean, lo-95, hi-95, last fitted)
    const SEASONAL: (f64, [f64; 8], [f64; 8], [f64; 8], f64) = (
        2.1973299360543486,
        [
            17.039477403089403,
            21.642184774857014,
            25.46162535082549,
            30.21441721441224,
            32.794360199570654,
            36.94747840082273,
            17.039477403089403,
            21.642184774857014,
        ],
        [
            12.73278986627118,
            17.33549723803879,
            21.154937814007265,
            25.907729677594016,
            28.48767266275243,
            32.64079086400451,
            10.948901479617895,
            15.551608851385506,
        ],
        [
            21.346164939907627,
            25.948872311675238,
            29.768312887643713,
            34.52110475123046,
            37.10104773638888,
            41.254165937640956,
            23.130053326560912,
            27.732760698328523,
        ],
        35.978932324890046,
    );
    // statsforecast RandomWalkWithDrift: (sigma, mean, lo-95, hi-95, last fitted)
    const DRIFT: (f64, [f64; 8], [f64; 8], [f64; 8], f64) = (
        8.462776561613465,
        [
            37.55890227189698,
            38.170326142971234,
            38.781750014045485,
            39.39317388511974,
            40.00459775619399,
            40.61602162726824,
            41.22744549834249,
            41.83886936941674,
        ],
        [
            20.832190053906476,
            14.318871261397906,
            9.331334142062182,
            5.113614570295013,
            1.3759105493370996,
            -2.0288943716239842,
            -5.18729722959624,
            -8.155069474904089,
        ],
        [
            54.28561448988749,
            62.021781024544566,
            68.23216588602878,
            73.67273319994446,
            78.63328496305087,
            83.26093762616046,
            87.64218822628122,
            91.83280821373756,
        ],
        33.405784070644906,
    );
    // statsforecast HistoricAverage: (sigma, mean, lo-95, hi-95, last fitted)
    const MEAN: (f64, [f64; 8], [f64; 8], [f64; 8], f64) = (
        8.794179975864942,
        [
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
            18.888546242611483,
        ],
        [
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
            1.5092281286117242,
        ],
        [
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
            36.26786435661124,
        ],
        18.888546242611483,
    );
}
