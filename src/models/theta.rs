//! The Theta method: [`theta`] and [`dynamic_theta`].
//!
//! The Theta method (Assimakopoulos & Nikolopoulos 2000) forecasts with
//! simple exponential smoothing plus a share of the series' linear
//! trend. It took first place in the M3 competition and is a strong,
//! cheap benchmark for trended data.
//!
//! Both functions here fit the state-space form of Fiorucci et al.
//! (2016), with `c = 1 − 1/θ`:
//!
//! ```text
//! μ[t] = ℓ[t−1] + c · ( (1−α)^(t−1) · A + (1 − (1−α)^t)/α · B )
//! ℓ[t] = α · y[t] + (1−α) · ℓ[t−1]
//! ```
//!
//! `μ[t]` is the one-step forecast, `ℓ` the smoothed level, and `A`
//! and `B` the intercept and slope of a straight line fitted to the
//! series against `t = 1, 2, …`. The two models differ in which line:
//!
//! - [`theta`] (the standard theta model, STM) fits it once to the
//!   whole series.
//! - [`dynamic_theta`] (DSTM) refits it at every step from the data
//!   seen so far, so early forecasts don't borrow from the future.
//!
//! The static model's `h`-step forecast extends the last one-step
//! forecast by `c · B` per step. With the default `θ = 2` that is half
//! the trend slope. The dynamic model keeps going past the end of the
//! data, feeding each forecast back in as the next observation, so its
//! line keeps moving over the horizon.
//!
//! The smoothing weight `α` and the initial level `ℓ[0]` are chosen to
//! minimise the sum of squared one-step errors. For seasonal data, set
//! [`ThetaOpts::with_seasonal_periods`]: the series is tested for
//! seasonality and, if it passes, seasonally adjusted before fitting,
//! with the pattern put back onto the forecasts.

use crate::error::ThetaError;
use crate::models::arima::nelder_mead;
use crate::models::forecaster::ForecastResult;
use crate::stats::acf;
use crate::stats::distributions::inv_phi;
use crate::transforms::decomposition::{DecomposeMode, Deseasonalizer};
use crate::validation::check_finite;

/// Bounds on the estimated smoothing weight `α`.
const ALPHA_MIN: f64 = 0.01;
const ALPHA_MAX: f64 = 0.99;

/// Options for [`theta`] and [`dynamic_theta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThetaOpts {
    theta: f64,
    alpha: Option<f64>,
    seasonal_periods: u32,
    mode: DecomposeMode,
}

impl Default for ThetaOpts {
    fn default() -> Self {
        Self::new()
    }
}

impl ThetaOpts {
    /// The classic method: `θ = 2`, `α` estimated, no seasonal
    /// adjustment.
    pub fn new() -> Self {
        Self {
            theta: 2.0,
            alpha: None,
            seasonal_periods: 0,
            mode: DecomposeMode::Multiplicative,
        }
    }

    /// Return θ.
    pub fn theta(&self) -> f64 {
        self.theta
    }
    /// Return the fixed smoothing weight, if one was set.
    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }
    /// Return the seasonal period. Below 2 means no seasonal adjustment.
    pub fn seasonal_periods(&self) -> u32 {
        self.seasonal_periods
    }
    /// Return the seasonal adjustment mode.
    pub fn mode(&self) -> DecomposeMode {
        self.mode
    }

    /// Set θ, which must be at least 1. The forecast trend is
    /// `1 − 1/θ` of the fitted line's slope: none at `θ = 1` (plain
    /// exponential smoothing), half at the default `θ = 2`, and close
    /// to all of it for large θ.
    pub fn with_theta(mut self, value: f64) -> Self {
        self.theta = value;
        self
    }
    /// Fix the smoothing weight `α` in `(0, 1]`, or pass `None` (the
    /// default) to estimate it.
    pub fn with_alpha(mut self, value: Option<f64>) -> Self {
        self.alpha = value;
        self
    }
    /// Set the seasonal period. With a period of 2 or more, the series
    /// is tested for seasonality at that lag and seasonally adjusted
    /// if the test passes. Default 0: no adjustment.
    pub fn with_seasonal_periods(mut self, value: u32) -> Self {
        self.seasonal_periods = value;
        self
    }
    /// Set how the seasonal pattern is removed. Default
    /// multiplicative, as in the original method. A series with zero
    /// or negative values is adjusted additively whatever is set here.
    pub fn with_mode(mut self, value: DecomposeMode) -> Self {
        self.mode = value;
        self
    }
}

/// A fitted Theta model.
#[derive(Debug, Clone)]
pub struct ThetaFit {
    /// `true` for [`dynamic_theta`], `false` for [`theta`].
    pub dynamic: bool,
    /// The θ the model was fitted with.
    pub theta: f64,
    /// The smoothing weight, estimated or as fixed in the options.
    pub alpha: f64,
    /// The estimated initial level `ℓ[0]`, on the seasonally adjusted
    /// scale.
    pub initial_level: f64,
    /// Intercept `A` of the trend line at the end of the series, on
    /// the seasonally adjusted scale.
    pub intercept: f64,
    /// Slope `B` of the trend line at the end of the series, on the
    /// seasonally adjusted scale. Static forecasts rise by
    /// `(1 − 1/θ) · B` per step before the seasonal pattern is put
    /// back. Dynamic forecasts start there and keep updating the line.
    pub slope: f64,
    /// In-sample one-step-ahead fitted values, the same length as the
    /// input, in original units.
    pub fitted: Vec<f64>,
    /// `y − fitted`.
    pub residuals: Vec<f64>,
    /// Standard deviation of the one-step errors on the seasonally
    /// adjusted scale, the scale of the prediction intervals.
    pub sigma: f64,
    /// Number of observations the model was fitted to.
    pub n: usize,
    /// How the series was seasonally adjusted, or `None` if it wasn't:
    /// no period was set, the series was too short, or the seasonality
    /// test didn't pass.
    pub seasonal_mode: Option<DecomposeMode>,
    /// The final smoothed level `ℓ[n]`.
    level: f64,
    deseasonalizer: Option<Deseasonalizer>,
}

impl ThetaFit {
    /// Forecasts on the seasonally adjusted scale.
    fn adjusted_forecast(&self, steps: usize) -> Vec<f64> {
        let c = 1.0 - 1.0 / self.theta;
        let decay = 1.0 - self.alpha;
        let n = self.n as i32;
        let base = self.level
            + c * (decay.powi(n) * self.intercept
                + (1.0 - decay.powi(n + 1)) / self.alpha * self.slope);
        if !self.dynamic {
            return (0..steps)
                .map(|h| base + c * self.slope * h as f64)
                .collect();
        }
        // The dynamic model keeps running past the end of the data:
        // each forecast stands in for the observation, updating the
        // level and the trend line before the next step (Fiorucci et
        // al. 2016, as in R's `forecTheta::dstm`).
        let mut out = Vec::with_capacity(steps);
        let mut level = self.level;
        let mut slope = self.slope;
        let mut mean = self.intercept + self.slope * (self.n as f64 + 1.0) / 2.0;
        let mut decay_prev = decay.powi(n);
        for h in 0..steps {
            let t = (self.n + h + 1) as f64;
            let intercept = mean - slope * t / 2.0;
            let decay_t = decay_prev * decay;
            let mu = level + c * (decay_prev * intercept + (1.0 - decay_t) / self.alpha * slope);
            out.push(mu);
            level = self.alpha * mu + decay * level;
            slope = ((t - 2.0) * slope + 6.0 * (mu - mean) / t) / (t + 1.0);
            mean = ((t - 1.0) * mean + mu) / t;
            decay_prev = decay_t;
        }
        out
    }

    /// Point forecasts for the next `steps` periods.
    ///
    /// ```
    /// use gannet::models::theta::{theta, ThetaOpts};
    ///
    /// let y: Vec<f64> = (0..40).map(|t| 10.0 + 0.5 * t as f64 + (t as f64).sin()).collect();
    /// let fit = theta(&y, ThetaOpts::new()).unwrap();
    /// let f = fit.forecast(3);
    /// // Each step adds half the trend slope.
    /// assert!((f[1] - f[0] - fit.slope / 2.0).abs() < 1e-12);
    /// ```
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        let f = self.adjusted_forecast(steps);
        match &self.deseasonalizer {
            Some(ds) => ds.inverse_forecast(&f),
            None => f,
        }
    }

    /// Point forecasts with Gaussian prediction intervals.
    ///
    /// `alpha` is the tail mass, so `0.05` gives 95% intervals. The
    /// forecast-error variance at step `h` is
    /// `sigma² · (1 + (h − 1) · α²)`, the exponential-smoothing result
    /// of Hyndman & Billah (2003), where `α` is the model's smoothing
    /// weight. With multiplicative seasonal adjustment the interval is
    /// scaled by the seasonal index along with the forecast.
    ///
    /// An `alpha` outside `(0, 1)` gives `NaN` bounds.
    pub fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let z = if alpha > 0.0 && alpha < 1.0 {
            inv_phi(1.0 - alpha / 2.0)
        } else {
            f64::NAN
        };
        let adj = self.adjusted_forecast(steps);
        let sd: Vec<f64> = (0..steps)
            .map(|h| self.sigma * (1.0 + h as f64 * self.alpha * self.alpha).sqrt())
            .collect();
        let lower: Vec<f64> = adj.iter().zip(&sd).map(|(m, s)| m - z * s).collect();
        let upper: Vec<f64> = adj.iter().zip(&sd).map(|(m, s)| m + z * s).collect();
        let (mean, lower, upper) = match &self.deseasonalizer {
            Some(ds) => (
                ds.inverse_forecast(&adj),
                ds.inverse_forecast(&lower),
                ds.inverse_forecast(&upper),
            ),
            None => (adj, lower, upper),
        };
        // Half-width over z recovers the standard error on the original
        // scale, whichever way the seasonal pattern was put back.
        let variance = match &self.deseasonalizer {
            Some(ds) => {
                let ones = ds.inverse_forecast(&vec![1.0; steps]);
                let zeros = ds.inverse_forecast(&vec![0.0; steps]);
                sd.iter()
                    .zip(ones.iter().zip(&zeros))
                    .map(|(s, (one, zero))| {
                        let scale = match ds.mode() {
                            DecomposeMode::Additive => 1.0,
                            DecomposeMode::Multiplicative => one - zero,
                        };
                        (s * scale).powi(2)
                    })
                    .collect()
            }
            None => sd.iter().map(|s| s * s).collect(),
        };
        ForecastResult {
            mean,
            variance,
            lower,
            upper,
        }
    }
}

/// The standard Theta model: exponential smoothing plus a share of the
/// linear trend fitted to the whole series.
///
/// With the default options this is the method of Assimakopoulos &
/// Nikolopoulos (2000) in the state-space form of Fiorucci et al.
/// (2016), their STM. See the [module docs](self) for the equations.
///
/// ```
/// use gannet::models::theta::{theta, ThetaOpts};
///
/// let y: Vec<f64> = (0..60).map(|t| 5.0 + 0.3 * t as f64 + (t as f64 * 0.8).cos()).collect();
/// let fit = theta(&y, ThetaOpts::new()).unwrap();
/// let next = fit.forecast(12);
/// assert_eq!(next.len(), 12);
/// ```
///
/// Needs at least 3 finite observations.
pub fn theta(y: &[f64], opts: ThetaOpts) -> Result<ThetaFit, ThetaError> {
    fit(y, opts, false)
}

/// The dynamic Theta model: like [`theta`], but the trend line is
/// refitted at every step from the data seen up to then.
///
/// This is the DSTM of Fiorucci et al. (2016). Each one-step forecast
/// uses only the past, where [`theta`] uses a slope estimated from the
/// whole series. On a series whose trend changes, the dynamic model's
/// in-sample errors are a fairer guide to its out-of-sample accuracy.
///
/// ```
/// use gannet::models::theta::{dynamic_theta, ThetaOpts};
///
/// let y: Vec<f64> = (0..60).map(|t| 5.0 + 0.3 * t as f64 + (t as f64 * 0.8).cos()).collect();
/// let fit = dynamic_theta(&y, ThetaOpts::new()).unwrap();
/// assert!(fit.dynamic);
/// ```
///
/// Needs at least 3 finite observations.
pub fn dynamic_theta(y: &[f64], opts: ThetaOpts) -> Result<ThetaFit, ThetaError> {
    fit(y, opts, true)
}

/// Intercept and slope of the least-squares line through `y` against
/// `t = 1..=n`.
fn trend_line(y: &[f64]) -> (f64, f64) {
    let n = y.len() as f64;
    let mean = y.iter().sum::<f64>() / n;
    let t_mean = (n + 1.0) / 2.0;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for (i, &v) in y.iter().enumerate() {
        let dt = (i + 1) as f64 - t_mean;
        sxy += dt * (v - mean);
        sxx += dt * dt;
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    (mean - slope * t_mean, slope)
}

/// The trend line after each observation: `out[t−1]` is the intercept
/// and slope of the line through `y[..t]`, by the recursion of
/// Fiorucci et al. (2016). One observation gives a flat line.
fn running_trend_lines(y: &[f64]) -> Vec<(f64, f64)> {
    let mut out = Vec::with_capacity(y.len());
    let mut mean = 0.0;
    let mut slope = 0.0;
    for (i, &v) in y.iter().enumerate() {
        let t = (i + 1) as f64;
        if i == 0 {
            mean = v;
            slope = 0.0;
        } else {
            slope = ((t - 2.0) * slope + 6.0 * (v - mean) / t) / (t + 1.0);
            mean = ((t - 1.0) * mean + v) / t;
        }
        out.push((mean - slope * (t + 1.0) / 2.0, slope));
    }
    out
}

/// One pass of the model over `y`. Returns the one-step forecasts and
/// the final level. `lines[t−1]` is the trend line available after
/// `y[t−1]`; `fixed` is the whole-series line of the static model.
fn run(
    y: &[f64],
    level0: f64,
    alpha: f64,
    c: f64,
    fixed: Option<(f64, f64)>,
    lines: &[(f64, f64)],
) -> (Vec<f64>, f64) {
    let decay = 1.0 - alpha;
    let mut level = level0;
    let mut mu = Vec::with_capacity(y.len());
    // decay_prev = (1−α)^(t−1) at step t.
    let mut decay_prev = 1.0;
    for (i, &v) in y.iter().enumerate() {
        let decay_t = decay_prev * decay;
        let line = match fixed {
            Some(line) => Some(line),
            // The dynamic model has no line before the first value, so
            // it has no forecast of it either: the first fitted value
            // is the observation (Fiorucci et al. 2016).
            None if i == 0 => None,
            None => Some(lines[i - 1]),
        };
        mu.push(match line {
            Some((a, b)) => level + c * (decay_prev * a + (1.0 - decay_t) / alpha * b),
            None => v,
        });
        level = alpha * v + decay * level;
        decay_prev = decay_t;
    }
    (mu, level)
}

/// R `forecast::thetaf`'s seasonality test: is the autocorrelation at
/// lag `m` significant at the 90% level, allowing for the
/// autocorrelation at shorter lags (Bartlett's formula)?
fn is_seasonal(y: &[f64], m: usize) -> bool {
    let n = y.len();
    if m < 2 || n <= 2 * m {
        return false;
    }
    let r = acf(y, m);
    if r.iter().any(|v| v.is_nan()) {
        return false;
    }
    let sum_sq: f64 = r[1..m].iter().map(|v| v * v).sum();
    let se = ((1.0 + 2.0 * sum_sq) / n as f64).sqrt();
    r[m].abs() / se > inv_phi(0.95)
}

fn fit(y: &[f64], opts: ThetaOpts, dynamic: bool) -> Result<ThetaFit, ThetaError> {
    let n = y.len();
    if n < 3 {
        return Err(ThetaError::SeriesTooShort { n, min: 3 });
    }
    check_finite(y).map_err(|_| ThetaError::NonFinite)?;
    if !(opts.theta >= 1.0) || !opts.theta.is_finite() {
        return Err(ThetaError::InvalidTheta(opts.theta));
    }
    if let Some(a) = opts.alpha {
        if !(a > 0.0 && a <= 1.0) {
            return Err(ThetaError::InvalidAlpha(a));
        }
    }

    // Seasonal adjustment, if asked for and warranted.
    let m = opts.seasonal_periods as usize;
    let deseasonalizer = if is_seasonal(y, m) {
        let mode = if y.iter().any(|&v| v <= 0.0) {
            DecomposeMode::Additive
        } else {
            opts.mode
        };
        Deseasonalizer::fit(y, opts.seasonal_periods, mode).ok()
    } else {
        None
    };
    let adjusted: Vec<f64> = match &deseasonalizer {
        Some(ds) => ds.transform(y),
        None => y.to_vec(),
    };
    let x = adjusted.as_slice();

    let c = 1.0 - 1.0 / opts.theta;
    let lines = running_trend_lines(x);
    let whole = trend_line(x);
    let fixed = if dynamic { None } else { Some(whole) };

    // Parameterise the search so both coordinates are of order one:
    // the level as an offset from the first value in units of the
    // series' spread, and α through a logistic map onto its bounds.
    let mean = x.iter().sum::<f64>() / n as f64;
    let spread = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    let unit = if spread > 0.0 { spread } else { 1.0 };
    let to_level = |u: f64| x[0] + unit * u;
    let to_alpha = |u: f64| ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) / (1.0 + (-u).exp());
    let sse = |level0: f64, alpha: f64| -> f64 {
        let (mu, _) = run(x, level0, alpha, c, fixed, &lines);
        x.iter().zip(&mu).map(|(v, f)| (v - f).powi(2)).sum()
    };
    let scale = unit * unit * n as f64;

    let (level0, alpha) = match opts.alpha {
        Some(alpha) => {
            let objective = |u: &[f64]| sse(to_level(u[0]), alpha) / scale;
            let (u, _, _) = nelder_mead::minimize(&[0.0], &objective, 400, 1e-12);
            (to_level(u[0]), alpha)
        }
        None => {
            let objective = |u: &[f64]| sse(to_level(u[0]), to_alpha(u[1])) / scale;
            let mut best = (f64::INFINITY, 0.0, 0.5);
            // A few starts across α: the surface can have a second
            // basin near α = 1 for series that behave like a random walk.
            for start in [-2.0, 0.0, 2.0] {
                let (u, _, _) = nelder_mead::minimize(&[0.0, start], &objective, 800, 1e-12);
                let cand = (
                    sse(to_level(u[0]), to_alpha(u[1])),
                    to_level(u[0]),
                    to_alpha(u[1]),
                );
                if cand.0 < best.0 {
                    best = cand;
                }
            }
            (best.1, best.2)
        }
    };

    let (mu, level) = run(x, level0, alpha, c, fixed, &lines);
    let n_params = if opts.alpha.is_some() { 1 } else { 2 };
    let sse_final: f64 = x.iter().zip(&mu).map(|(v, f)| (v - f).powi(2)).sum();
    let sigma = (sse_final / (n - n_params) as f64).sqrt();

    let fitted = match &deseasonalizer {
        Some(ds) => ds.inverse_transform(&mu),
        None => mu,
    };
    let residuals = y.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    let (intercept, slope) = if dynamic { lines[n - 1] } else { whole };

    Ok(ThetaFit {
        dynamic,
        theta: opts.theta,
        alpha,
        initial_level: level0,
        intercept,
        slope,
        fitted,
        residuals,
        sigma,
        n,
        seasonal_mode: deseasonalizer.as_ref().map(|ds| ds.mode()),
        level,
        deseasonalizer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Trend plus deterministic wobble. Shared with the statsmodels
    /// reference.
    fn fixture(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| {
                let t = i as f64;
                50.0 + 0.4 * t + 4.0 * (t * 0.9).sin() + 3.0 * (t * 0.23).cos() * (t * 1.7).sin()
            })
            .collect()
    }

    fn seasonal_fixture(n: usize) -> Vec<f64> {
        let pattern = [1.3, 1.1, 0.8, 0.6, 0.9, 1.3];
        (0..n)
            .map(|i| {
                let t = i as f64;
                (40.0 + 0.5 * t + 1.5 * (t * 0.7).sin()) * pattern[i % 6]
            })
            .collect()
    }

    #[test]
    fn trend_line_is_ordinary_least_squares() {
        // y = 3 + 2t at t = 1..5.
        let (a, b) = trend_line(&[5.0, 7.0, 9.0, 11.0, 13.0]);
        assert_relative_eq!(a, 3.0, max_relative = 1e-12);
        assert_relative_eq!(b, 2.0, max_relative = 1e-12);
    }

    #[test]
    fn running_lines_match_a_fresh_fit_on_each_prefix() {
        let y = fixture(40);
        let lines = running_trend_lines(&y);
        assert_eq!(lines[0], (y[0], 0.0));
        for t in 2..=y.len() {
            let (a, b) = trend_line(&y[..t]);
            assert_relative_eq!(lines[t - 1].0, a, max_relative = 1e-9, epsilon = 1e-9);
            assert_relative_eq!(lines[t - 1].1, b, max_relative = 1e-9, epsilon = 1e-9);
        }
    }

    #[test]
    fn matches_statsmodels_theta_model() {
        // statsmodels 0.14.6, on the series built below:
        //   res = ThetaModel(y, period=1, deseasonalize=False).fit()
        //   res.params   -> b0 = 0.39985692438167825, alpha = 0.19091016389867002
        //   res.forecast(6)
        // statsmodels estimates α from an IMA(1, 1) model, so fix α at
        // its value and compare the forecasts. They then depend only on
        // the forecast equations: 0.81^200 makes the initial level moot.
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = i as f64;
                50.0 + 0.4 * t
                    + 6.0 * (t * 2.9).sin()
                    + 5.0 * (t * 1.3).cos()
                    + 4.0 * (t * 0.9).sin() * (t * 2.3).cos()
            })
            .collect();
        let want = [
            129.06629623192362,
            129.26622469411444,
            129.4661531563053,
            129.66608161849612,
            129.86601008068698,
            130.0659385428778,
        ];
        let fit = theta(&y, ThetaOpts::new().with_alpha(Some(0.19091016389867002))).unwrap();
        assert_relative_eq!(fit.slope, 0.39985692438167825, max_relative = 1e-10);
        for (got, want) in fit.forecast(6).iter().zip(want) {
            assert_relative_eq!(*got, want, max_relative = 1e-9);
        }
    }

    #[test]
    fn dynamic_forecast_matches_forectheta() {
        // R forecTheta 3.0.3:
        //   dstm(y, h = 5, s = FALSE, par_ini = c(y[1] / 2, 0.3), estimation = FALSE)$mean
        // The initial level differs (R fixes it, we estimate it), but
        // its weight after 80 steps at alpha 0.3 is 0.7^80.
        let reference = [
            83.3229345036274,
            83.5246648760249,
            83.7265137641681,
            83.9283920051358,
            84.1302182714219,
        ];
        let fit = dynamic_theta(&fixture(80), ThetaOpts::new().with_alpha(Some(0.3))).unwrap();
        for (got, want) in fit.forecast(5).iter().zip(reference) {
            assert_relative_eq!(*got, want, max_relative = 1e-10);
        }
        // The static model on the same settings, `stm(...)$mean`.
        let reference = [
            83.3229345036274,
            83.5228659705019,
            83.7227974373763,
            83.9227289042508,
            84.1226603711253,
        ];
        let fit = theta(&fixture(80), ThetaOpts::new().with_alpha(Some(0.3))).unwrap();
        for (got, want) in fit.forecast(5).iter().zip(reference) {
            assert_relative_eq!(*got, want, max_relative = 1e-10);
        }
    }

    #[test]
    fn forecast_rises_by_a_share_of_the_slope() {
        let y = fixture(80);
        for (theta_value, share) in [(1.0, 0.0), (2.0, 0.5), (4.0, 0.75)] {
            let fit = theta(&y, ThetaOpts::new().with_theta(theta_value)).unwrap();
            let f = fit.forecast(5);
            for w in f.windows(2) {
                assert_relative_eq!(w[1] - w[0], share * fit.slope, epsilon = 1e-10);
            }
        }
    }

    #[test]
    fn dynamic_forecast_starts_where_the_static_one_does_then_drifts() {
        let y = fixture(80);
        let opts = ThetaOpts::new().with_alpha(Some(0.3));
        let fixed = theta(&y, opts).unwrap().forecast(6);
        let moving = dynamic_theta(&y, opts).unwrap().forecast(6);
        // Both hold the same line at the end of the data.
        assert_relative_eq!(fixed[0], moving[0], max_relative = 1e-9);
        // After that the dynamic line moves with its own forecasts.
        assert!((fixed[5] - moving[5]).abs() > 1e-4);
        // With θ = 1 there is no trend share, so nothing to update.
        let opts = opts.with_theta(1.0);
        let fixed = theta(&y, opts).unwrap().forecast(6);
        let moving = dynamic_theta(&y, opts).unwrap().forecast(6);
        for (a, b) in fixed.iter().zip(&moving) {
            assert_relative_eq!(*a, *b, max_relative = 1e-9);
        }
    }

    #[test]
    fn theta_one_is_simple_exponential_smoothing() {
        // No trend share: every fitted value is the previous level.
        let y = fixture(60);
        let opts = ThetaOpts::new().with_theta(1.0).with_alpha(Some(0.3));
        let fit = theta(&y, opts).unwrap();
        let mut level = fit.initial_level;
        for (t, &v) in y.iter().enumerate() {
            assert_relative_eq!(fit.fitted[t], level, max_relative = 1e-12);
            level = 0.3 * v + 0.7 * level;
        }
        for f in fit.forecast(4) {
            assert_relative_eq!(f, level, max_relative = 1e-12);
        }
        // With no trend term the static and dynamic models coincide.
        let dynamic = dynamic_theta(&y, opts).unwrap();
        assert_relative_eq!(dynamic.forecast(1)[0], level, max_relative = 1e-6);
    }

    #[test]
    fn static_and_dynamic_end_on_the_same_trend_line() {
        let y = fixture(90);
        let s = theta(&y, ThetaOpts::new()).unwrap();
        let d = dynamic_theta(&y, ThetaOpts::new()).unwrap();
        assert!(!s.dynamic && d.dynamic);
        assert_relative_eq!(s.slope, d.slope, max_relative = 1e-9);
        assert_relative_eq!(s.intercept, d.intercept, max_relative = 1e-9);
        // They differ in-sample, where the dynamic model can't see ahead.
        assert!((s.fitted[5] - d.fitted[5]).abs() > 1e-6);
    }

    #[test]
    fn estimated_alpha_beats_other_values_and_stays_in_bounds() {
        let y = fixture(120);
        for dynamic in [false, true] {
            let run_fit = |opts| {
                if dynamic {
                    dynamic_theta(&y, opts)
                } else {
                    theta(&y, opts)
                }
            };
            let best = run_fit(ThetaOpts::new()).unwrap();
            assert!((ALPHA_MIN..=ALPHA_MAX).contains(&best.alpha));
            let sse = |f: &ThetaFit| f.residuals.iter().map(|r| r * r).sum::<f64>();
            for a in [0.05, 0.2, 0.5, 0.8, 0.95] {
                let other = run_fit(ThetaOpts::new().with_alpha(Some(a))).unwrap();
                assert!(sse(&best) <= sse(&other) * (1.0 + 1e-6), "α = {a}");
            }
        }
    }

    #[test]
    fn residuals_are_y_minus_fitted() {
        let y = fixture(50);
        let fit = dynamic_theta(&y, ThetaOpts::new()).unwrap();
        assert_eq!(fit.n, 50);
        assert_eq!(fit.fitted.len(), 50);
        for i in 0..50 {
            assert_relative_eq!(fit.residuals[i], y[i] - fit.fitted[i], epsilon = 1e-12);
        }
    }

    #[test]
    fn seasonal_series_is_adjusted_and_forecast_carries_the_pattern() {
        let y = seasonal_fixture(96);
        let (train, test) = y.split_at(84);
        let opts = ThetaOpts::new().with_seasonal_periods(6);
        for fit in [
            theta(train, opts).unwrap(),
            dynamic_theta(train, opts).unwrap(),
        ] {
            assert_eq!(fit.seasonal_mode, Some(DecomposeMode::Multiplicative));
            let f = fit.forecast(12);
            let mape: f64 = f
                .iter()
                .zip(test)
                .map(|(a, b)| ((a - b) / b).abs())
                .sum::<f64>()
                / 12.0;
            assert!(mape < 0.08, "mape = {mape}");
            // Without adjustment the forecast is a straight line and misses badly.
            let plain = theta(train, ThetaOpts::new()).unwrap();
            assert_eq!(plain.seasonal_mode, None);
            let plain_mape: f64 = plain
                .forecast(12)
                .iter()
                .zip(test)
                .map(|(a, b)| ((a - b) / b).abs())
                .sum::<f64>()
                / 12.0;
            assert!(mape < plain_mape / 2.0, "{mape} vs {plain_mape}");
        }
    }

    #[test]
    fn seasonal_adjustment_is_skipped_when_not_warranted() {
        // Two cycles with periods near 5.7 and 2.3: nothing repeats at
        // lag 10.
        let y: Vec<f64> = (0..100)
            .map(|i| 50.0 + 4.0 * (i as f64 * 1.1).sin() + 3.0 * (i as f64 * 2.7).sin())
            .collect();
        let fit = theta(&y, ThetaOpts::new().with_seasonal_periods(10)).unwrap();
        assert_eq!(fit.seasonal_mode, None);
        // Too short to test: needs more than two full periods.
        let short = theta(
            &seasonal_fixture(12),
            ThetaOpts::new().with_seasonal_periods(6),
        )
        .unwrap();
        assert_eq!(short.seasonal_mode, None);
    }

    #[test]
    fn non_positive_data_is_adjusted_additively() {
        let y: Vec<f64> = seasonal_fixture(96).iter().map(|v| v - 60.0).collect();
        assert!(y.iter().any(|&v| v <= 0.0));
        let fit = theta(&y, ThetaOpts::new().with_seasonal_periods(6)).unwrap();
        assert_eq!(fit.seasonal_mode, Some(DecomposeMode::Additive));
        assert!(fit.forecast(6).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn intervals_widen_with_the_horizon() {
        let y = fixture(100);
        let fit = theta(&y, ThetaOpts::new()).unwrap();
        let r = fit.forecast_with_intervals(8, 0.05);
        assert_eq!(r.mean, fit.forecast(8));
        let z = 1.959963984540054;
        for h in 0..8 {
            let var = fit.sigma.powi(2) * (1.0 + h as f64 * fit.alpha.powi(2));
            assert_relative_eq!(r.variance[h], var, max_relative = 1e-12);
            assert_relative_eq!(r.upper[h] - r.mean[h], z * var.sqrt(), max_relative = 1e-6);
            assert_relative_eq!(r.mean[h] - r.lower[h], z * var.sqrt(), max_relative = 1e-6);
        }
        assert!(r.variance.windows(2).all(|w| w[1] > w[0]));
        assert!(fit.forecast_with_intervals(2, 1.5).lower[0].is_nan());
    }

    #[test]
    fn multiplicative_intervals_scale_with_the_seasonal_index() {
        let y = seasonal_fixture(96);
        let fit = theta(&y, ThetaOpts::new().with_seasonal_periods(6)).unwrap();
        let r = fit.forecast_with_intervals(6, 0.05);
        let z = 1.959963984540054;
        for h in 0..6 {
            assert!(r.lower[h] < r.mean[h] && r.mean[h] < r.upper[h]);
            assert_relative_eq!(
                (r.upper[h] - r.lower[h]) / 2.0,
                z * r.variance[h].sqrt(),
                max_relative = 1e-6
            );
        }
        // Peak-season steps get wider intervals than trough-season ones.
        let widths: Vec<f64> = (0..6).map(|h| r.upper[h] - r.lower[h]).collect();
        let (max, min) = widths
            .iter()
            .fold((0.0f64, f64::MAX), |(a, b), &w| (a.max(w), b.min(w)));
        assert!(max > 1.5 * min, "{widths:?}");
    }

    #[test]
    fn constant_series_forecasts_the_constant() {
        let fit = theta(&[7.0; 20], ThetaOpts::new()).unwrap();
        for f in fit.forecast(3) {
            assert_relative_eq!(f, 7.0, max_relative = 1e-6);
        }
        assert!(fit.sigma < 1e-6);
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(
            theta(&[1.0, 2.0], ThetaOpts::new()).unwrap_err(),
            ThetaError::SeriesTooShort { n: 2, min: 3 }
        );
        assert_eq!(
            theta(&[1.0, f64::NAN, 3.0], ThetaOpts::new()).unwrap_err(),
            ThetaError::NonFinite
        );
        let y = fixture(20);
        assert_eq!(
            theta(&y, ThetaOpts::new().with_theta(0.5)).unwrap_err(),
            ThetaError::InvalidTheta(0.5)
        );
        assert_eq!(
            dynamic_theta(&y, ThetaOpts::new().with_alpha(Some(0.0))).unwrap_err(),
            ThetaError::InvalidAlpha(0.0)
        );
        assert_eq!(
            theta(&y, ThetaOpts::new().with_alpha(Some(1.2))).unwrap_err(),
            ThetaError::InvalidAlpha(1.2)
        );
    }
}
