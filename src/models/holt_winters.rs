//! Holt-Winters exponential smoothing.
//!
//! In-sample one-step-ahead fitted values for the additive and
//! multiplicative Holt-Winters models. [`holt_winters`] takes the
//! smoothing parameters from the caller. [`auto_holt_winters`] estimates
//! them by minimising the sum of squared one-step errors.
//!
//! Reduces to:
//!
//! - Single exponential smoothing (SES) when `β = 0` and `γ = 0`.
//! - Holt's linear method when `β > 0` and `γ = 0`.
//! - Full Holt-Winters seasonal smoothing when `β > 0`, `γ > 0`, and
//!   `seasonal_periods ≥ 2`.
//!
//! A damped trend (`phi < 1`) flattens the trend as the horizon grows,
//! which usually forecasts better than a straight line far ahead.
//! [`HoltWintersFit::forecast_with_intervals`] adds prediction intervals.
//!
//! Initialisation follows the standard textbook recipe: the level and
//! trend are seeded from the means of the first one (or two) seasonal
//! periods, and the initial seasonal indices from the deviations of the
//! first period from that level (additive: `y - mean`; multiplicative:
//! `y / mean`). Multiplicative mode requires strictly positive `y`.

pub mod ets;
use crate::error::HoltWintersError;
use crate::models::arima::nelder_mead;
use crate::models::forecaster::ForecastResult;
use crate::stats::distributions::{interval_z, valid_alpha};
use crate::transforms::decomposition::DecomposeMode;
use crate::validation::{InputIssue, check_finite, check_positive};

/// Options for [`holt_winters`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HoltWintersOpts {
    /// Level smoothing in `[0, 1]`.
    alpha: f64,
    /// Trend smoothing in `[0, 1]`. `0` disables the trend term.
    beta: f64,
    /// Seasonal smoothing in `[0, 1]`. `0` disables the seasonal term.
    gamma: f64,
    /// Length of one seasonal cycle. Required for seasonal smoothing
    /// (`gamma > 0`); ignored otherwise. The series must contain at
    /// least `2 * seasonal_periods` samples when seasonal smoothing is
    /// active.
    seasonal_periods: u32,
    /// Seasonal combination mode (additive or multiplicative).
    mode: DecomposeMode,
    /// Trend damping in `(0, 1]`. `1` is an undamped, straight-line
    /// trend. Smaller values flatten the trend sooner. Ignored without
    /// a trend term.
    phi: f64,
}

impl HoltWintersOpts {
    /// Set the level smoothing parameter.
    ///
    /// Level smoothing in `[0, 1]`.
    pub fn with_alpha(mut self, value: f64) -> Self {
        self.alpha = value;
        self
    }
    /// Set the trend smoothing parameter.
    ///
    /// Trend smoothing in `[0, 1]`. `0` disables the trend term.
    pub fn with_beta(mut self, value: f64) -> Self {
        self.beta = value;
        self
    }
    /// Set the seasonal smoothing parameter.
    ///
    /// Seasonal smoothing in `[0, 1]`. `0` disables the seasonal term.
    pub fn with_gamma(mut self, value: f64) -> Self {
        self.gamma = value;
        self
    }
    /// Set the length of a seasonal cycle.
    ///
    /// Length of one seasonal cycle. Required for seasonal smoothing
    /// (`gamma > 0`); ignored otherwise. The series must contain at
    /// least `2 * seasonal_periods` samples when seasonal smoothing is
    /// active.
    pub fn with_seasonal_periods(mut self, value: u32) -> Self {
        self.seasonal_periods = value;
        self
    }
    /// Set additive or multiplicative seasonal mode.
    ///
    /// Seasonal combination mode (additive or multiplicative).
    pub fn with_mode(mut self, value: DecomposeMode) -> Self {
        self.mode = value;
        self
    }
    /// Set the trend damping parameter.
    ///
    /// Trend damping in `(0, 1]`. `1` is an undamped, straight-line
    /// trend. Smaller values flatten the trend sooner: the forecast
    /// `h` steps ahead adds `(phi + phi² + … + phiʰ) · trend` and
    /// levels off. Values between 0.8 and 0.98 are typical. Ignored
    /// without a trend term.
    pub fn with_phi(mut self, value: f64) -> Self {
        self.phi = value;
        self
    }
    /// Level smoothing parameter.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }
    /// Trend smoothing parameter.
    pub fn beta(&self) -> f64 {
        self.beta
    }
    /// Seasonal smoothing parameter.
    pub fn gamma(&self) -> f64 {
        self.gamma
    }
    /// Seasonal cycle length.
    pub fn seasonal_periods(&self) -> u32 {
        self.seasonal_periods
    }
    /// Seasonal combination mode.
    pub fn mode(&self) -> DecomposeMode {
        self.mode
    }
    /// Trend damping parameter.
    pub fn phi(&self) -> f64 {
        self.phi
    }

    /// Options for simple exponential smoothing with the given `alpha`.
    /// Trend (`beta`) and seasonality (`gamma`) are disabled; set them
    /// with the builder methods to enable double/triple smoothing.
    pub fn new(alpha: f64) -> Self {
        Self {
            alpha,
            beta: 0.0,
            gamma: 0.0,
            seasonal_periods: 0,
            mode: DecomposeMode::Additive,
            phi: 1.0,
        }
    }
}

/// Fitted Holt-Winters model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HoltWintersFit {
    /// In-sample one-step-ahead fitted values; same length as input.
    pub fitted: Vec<f64>,
    /// Options the model was fitted with.
    pub opts: HoltWintersOpts,
    /// Final level state after the last observation.
    pub level: f64,
    /// Final trend state. `0.0` when `beta == 0`.
    pub trend: f64,
    /// Final seasonal indices, in *time* order (i.e., `seasonal[0]`
    /// corresponds to the first phase of the cycle). Empty when the
    /// seasonal component is disabled. Index `next_idx` is the index
    /// that will be applied at horizon `h = 1`.
    pub seasonal: Vec<f64>,
    /// Sum of squared one-step-ahead errors, `Σ (y[t] - fitted[t])²`.
    /// This is the quantity [`auto_holt_winters`] minimises.
    pub sse: f64,
    /// Internal: phase index for the next forecast step.
    next_idx: usize,
}

impl HoltWintersFit {
    /// Multi-step-ahead forecast.
    ///
    /// - **SES** (`β = 0`, `γ = 0`): flat line at the final level.
    /// - **Holt linear** (`β > 0`, `γ = 0`): linear extrapolation
    ///   `L_T + h · b_T`.
    /// - **Additive seasonal**: `L_T + h · b_T + S_{T+h}`, where the
    ///   seasonal index cycles through the stored `seasonal` buffer.
    /// - **Multiplicative seasonal**: `(L_T + h · b_T) · S_{T+h}`.
    ///
    /// With a damped trend, `h · b_T` becomes
    /// `(phi + phi² + … + phiʰ) · b_T`, which levels off at
    /// `phi / (1 − phi) · b_T`.
    ///
    /// Same convention as `forecast::hw` in R and statsmodels'
    /// `HoltWintersResults.forecast(steps)`.
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        let m = self.opts.seasonal_periods as usize;
        let has_seasonal = self.opts.gamma > 0.0 && m >= 2;
        let multiplicative = matches!(self.opts.mode, DecomposeMode::Multiplicative);
        let mut out = Vec::with_capacity(steps);
        let phi = self.opts.phi;
        let mut damp = 0.0;
        for h in 1..=steps {
            damp += phi.powi(h as i32);
            let combined = self.level + damp * self.trend;
            let val = if has_seasonal {
                let s = self.seasonal[(self.next_idx + h - 1) % m];
                if multiplicative {
                    combined * s
                } else {
                    combined + s
                }
            } else {
                combined
            };
            out.push(val);
        }
        out
    }
}

/// Simulated paths behind the intervals of a multiplicative model.
const SIM_PATHS: usize = 5000;

impl HoltWintersFit {
    /// Forecast with `(1 − alpha)` prediction intervals: `alpha = 0.05`
    /// gives 95% intervals.
    ///
    /// `mean` is the same point forecast [`forecast`](Self::forecast)
    /// returns. The intervals assume the one-step errors are
    /// independent and normal with constant variance, estimated as
    /// `sse / (n − p)`, where `p` counts the smoothing parameters the
    /// model uses (alpha, plus beta, gamma, and phi when active).
    ///
    /// **Additive models** (SES, Holt, damped Holt, additive
    /// Holt-Winters) have an exact forecast variance, the one of the
    /// equivalent ETS model with additive errors:
    ///
    /// ```text
    /// var_h = σ² · (1 + Σ_{j=1}^{h−1} c_j²)
    /// c_j   = α + αβ·(phi + … + phiʲ) + γ(1 − α)·[j is a multiple of m]
    /// ```
    ///
    /// **Multiplicative seasonal models** have no such formula. Their
    /// variance and bounds come from 5000 simulated future paths, drawn
    /// with a fixed seed so the result is the same on every call. The
    /// bounds are the empirical quantiles and need not be symmetric
    /// about `mean`.
    ///
    /// The starting state is fixed, not estimated, so the first cycle
    /// of fitted values is close to the data by construction and the
    /// variance is a little optimistic on short series.
    ///
    /// The variance and bounds are `NaN` when the series is too short
    /// to estimate the error variance (`n ≤ p`) or `alpha` is not
    /// strictly between 0 and 1.
    ///
    /// ```
    /// use gannet::{holt_winters, HoltWintersOpts};
    ///
    /// let y: Vec<f64> = (0..40).map(|t| t as f64 + [0.4, -0.3, 0.1][t % 3]).collect();
    /// let fit = holt_winters(&y, HoltWintersOpts::new(0.5).with_beta(0.2).with_phi(0.9)).unwrap();
    /// let f = fit.forecast_with_intervals(6, 0.05);
    /// assert!(f.lower[0] < f.mean[0] && f.mean[0] < f.upper[0]);
    /// // Uncertainty grows with the horizon.
    /// assert!(f.variance[5] > f.variance[0]);
    /// ```
    pub fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let mean = self.forecast(steps);
        let m = self.opts.seasonal_periods as usize;
        let has_trend = self.opts.beta > 0.0;
        let has_seasonal = self.opts.gamma > 0.0 && m >= 2;
        let phi = if has_trend { self.opts.phi } else { 1.0 };
        let n = self.fitted.len();
        let params =
            1 + has_trend as usize + has_seasonal as usize + (has_trend && phi < 1.0) as usize;
        if n <= params || !valid_alpha(alpha) {
            return ForecastResult {
                mean,
                variance: vec![f64::NAN; steps],
                lower: vec![f64::NAN; steps],
                upper: vec![f64::NAN; steps],
            };
        }
        let sigma2 = self.sse / (n - params) as f64;
        if has_seasonal && matches!(self.opts.mode, DecomposeMode::Multiplicative) {
            return self.simulated_intervals(mean, sigma2.sqrt(), alpha);
        }

        let a = self.opts.alpha;
        let b = if has_trend { a * self.opts.beta } else { 0.0 };
        let g = if has_seasonal {
            self.opts.gamma * (1.0 - a)
        } else {
            0.0
        };
        let z = interval_z(alpha);
        let mut variance = Vec::with_capacity(steps);
        let (mut lower, mut upper) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
        let mut sum_c2 = 0.0;
        let mut damp = 0.0;
        for h in 1..=steps {
            if h > 1 {
                let j = h - 1;
                damp += phi.powi(j as i32);
                let seasonal = if has_seasonal && j % m == 0 { g } else { 0.0 };
                let c = a + b * damp + seasonal;
                sum_c2 += c * c;
            }
            let var = sigma2 * (1.0 + sum_c2);
            let half = z * var.sqrt();
            variance.push(var);
            lower.push(mean[h - 1] - half);
            upper.push(mean[h - 1] + half);
        }
        ForecastResult {
            mean,
            variance,
            lower,
            upper,
        }
    }

    /// Intervals for a multiplicative seasonal model, from simulated
    /// future paths that run the smoothing recursion forward with
    /// normal one-step errors.
    fn simulated_intervals(&self, mean: Vec<f64>, sigma: f64, alpha: f64) -> ForecastResult {
        let steps = mean.len();
        let m = self.opts.seasonal_periods as usize;
        let spec = Spec {
            has_trend: self.opts.beta > 0.0,
            has_seasonal: true,
            multiplicative: true,
            m,
        };
        let params = [
            self.opts.alpha,
            self.opts.beta,
            self.opts.gamma,
            self.opts.phi,
        ];
        // Rotate the seasonal buffer so the next step sits at phase 0,
        // where `run` starts.
        let seasonal: Vec<f64> = (0..m)
            .map(|i| self.seasonal[(self.next_idx + i) % m])
            .collect();
        let mut rng = Normal::new(0x9E37_79B9_7F4A_7C15);
        let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(SIM_PATHS); steps];
        let mut path = vec![0.0; steps];
        for _ in 0..SIM_PATHS {
            let mut state = State {
                level: self.level,
                trend: self.trend,
                seasonal: seasonal.clone(),
            };
            for (h, slot) in path.iter_mut().enumerate() {
                let s = state.seasonal[h % m];
                let point = (state.level + params[3] * state.trend) * s;
                *slot = point + sigma * rng.next();
                // Advance the state by one observation at phase `h`.
                step(*slot, h, &spec, params, &mut state);
            }
            for (h, &v) in path.iter().enumerate() {
                draws[h].push(v);
            }
        }
        let mut variance = Vec::with_capacity(steps);
        let (mut lower, mut upper) = (Vec::with_capacity(steps), Vec::with_capacity(steps));
        for column in draws.iter_mut() {
            column.sort_by(|a, b| a.total_cmp(b));
            let avg = column.iter().sum::<f64>() / SIM_PATHS as f64;
            let var =
                column.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / (SIM_PATHS - 1) as f64;
            variance.push(var);
            lower.push(sorted_quantile(column, alpha / 2.0));
            upper.push(sorted_quantile(column, 1.0 - alpha / 2.0));
        }
        ForecastResult {
            mean,
            variance,
            lower,
            upper,
        }
    }
}

/// Linear-interpolation quantile of sorted values.
fn sorted_quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (pos - lo as f64) * (sorted[hi] - sorted[lo])
}

/// Standard normal draws from a fixed seed: xorshift64* and Box-Muller.
struct Normal {
    state: u64,
    spare: Option<f64>,
}

impl Normal {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }

    fn uniform(&mut self) -> f64 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let bits = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11;
        (bits as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = 2.0 * std::f64::consts::PI * self.uniform();
        self.spare = Some(radius * angle.sin());
        radius * angle.cos()
    }
}

/// Fit a Holt-Winters model and return the in-sample fitted values
/// plus the final state needed for `forecast`.
///
/// Errors when any smoothing parameter is outside `[0, 1]`, when `phi`
/// is outside `(0, 1]`, when the
/// input contains non-finite values, when the input is too short for
/// the requested model (seasonal mode requires `n >= 2 * m`; Holt's
/// linear method requires `n >= 2`), or when multiplicative seasonal
/// mode is requested with a non-positive value present.
pub fn holt_winters(y: &[f64], opts: HoltWintersOpts) -> Result<HoltWintersFit, HoltWintersError> {
    let HoltWintersOpts {
        alpha,
        beta,
        gamma,
        seasonal_periods,
        mode,
        phi,
    } = opts;

    if !(0.0..=1.0).contains(&alpha) {
        return Err(HoltWintersError::InvalidAlpha(alpha));
    }
    if !(0.0..=1.0).contains(&beta) {
        return Err(HoltWintersError::InvalidBeta(beta));
    }
    if !(0.0..=1.0).contains(&gamma) {
        return Err(HoltWintersError::InvalidGamma(gamma));
    }
    if !(phi > 0.0 && phi <= 1.0) {
        return Err(HoltWintersError::InvalidPhi(phi));
    }

    let spec = Spec {
        has_trend: beta > 0.0,
        has_seasonal: gamma > 0.0 && seasonal_periods >= 2,
        multiplicative: matches!(mode, DecomposeMode::Multiplicative),
        m: seasonal_periods as usize,
    };
    let n = y.len();
    if n == 0 {
        return Ok(HoltWintersFit {
            fitted: Vec::new(),
            opts,
            level: 0.0,
            trend: 0.0,
            seasonal: Vec::new(),
            sse: 0.0,
            next_idx: 0,
        });
    }
    check_data(y, &spec)?;
    let mut state = init_state(y, &spec)?;
    let mut fitted: Vec<f64> = Vec::with_capacity(n);
    let sse = run(
        y,
        &spec,
        [alpha, beta, gamma, phi],
        &mut state,
        Some(&mut fitted),
    );

    let next_idx = if spec.has_seasonal { n % spec.m } else { 0 };
    Ok(HoltWintersFit {
        fitted,
        opts,
        level: state.level,
        trend: state.trend,
        seasonal: state.seasonal,
        sse,
        next_idx,
    })
}

/// Which components the model has.
#[derive(Debug, Clone, Copy)]
struct Spec {
    has_trend: bool,
    has_seasonal: bool,
    multiplicative: bool,
    m: usize,
}

/// Level, trend, and seasonal indices at one point in the recursion.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct State {
    level: f64,
    trend: f64,
    seasonal: Vec<f64>,
}

/// Reject non-finite input, and non-positive input in multiplicative mode.
fn check_data(y: &[f64], spec: &Spec) -> Result<(), HoltWintersError> {
    let checked = if spec.multiplicative {
        check_positive(y)
    } else {
        check_finite(y)
    };
    checked.map_err(|issue| match issue {
        InputIssue::NonFinite => HoltWintersError::NonFinite,
        InputIssue::NonPositive { min } => HoltWintersError::NonPositiveForMultiplicative { min },
    })
}

/// Textbook starting state: see the module docs.
fn init_state(y: &[f64], spec: &Spec) -> Result<State, HoltWintersError> {
    let n = y.len();
    let m = spec.m;
    if spec.has_seasonal {
        if n < 2 * m {
            return Err(HoltWintersError::SeriesTooShort { n, min: 2 * m });
        }
        let mean_first: f64 = y[..m].iter().sum::<f64>() / m as f64;
        let mean_second: f64 = y[m..2 * m].iter().sum::<f64>() / m as f64;
        let trend = if spec.has_trend {
            (mean_second - mean_first) / m as f64
        } else {
            0.0
        };
        let seasonal = if spec.multiplicative {
            y[..m].iter().map(|&v| v / mean_first).collect()
        } else {
            y[..m].iter().map(|&v| v - mean_first).collect()
        };
        Ok(State {
            level: mean_first,
            trend,
            seasonal,
        })
    } else if spec.has_trend {
        if n < 2 {
            return Err(HoltWintersError::SeriesTooShort { n, min: 2 });
        }
        Ok(State {
            level: y[0],
            trend: y[1] - y[0],
            seasonal: Vec::new(),
        })
    } else {
        Ok(State {
            level: y[0],
            trend: 0.0,
            seasonal: Vec::new(),
        })
    }
}

/// Run the smoothing recursion over `y` from `state`, leaving the final
/// state in place. Returns the sum of squared one-step errors, and pushes
/// each one-step forecast onto `fitted` when it is given.
fn run(
    y: &[f64],
    spec: &Spec,
    params: [f64; 4],
    state: &mut State,
    mut fitted: Option<&mut Vec<f64>>,
) -> f64 {
    let mut sse = 0.0;
    for (t, &y_t) in y.iter().enumerate() {
        let yhat = step(y_t, t, spec, params, state);
        if let Some(out) = fitted.as_deref_mut() {
            out.push(yhat);
        }
        let err = y_t - yhat;
        sse += err * err;
    }
    sse
}

/// One step of the recursion: forecast observation `t` from `state`,
/// then update the state with its value `y_t`. Returns the forecast.
#[inline]
fn step(
    y_t: f64,
    t: usize,
    spec: &Spec,
    [alpha, beta, gamma, phi]: [f64; 4],
    state: &mut State,
) -> f64 {
    let Spec {
        has_trend,
        has_seasonal,
        multiplicative,
        m,
    } = *spec;
    let level = state.level;
    let trend = state.trend;
    let s_idx = if has_seasonal { t % m } else { 0 };
    let prev_s = if has_seasonal {
        state.seasonal[s_idx]
    } else if multiplicative {
        1.0
    } else {
        0.0
    };
    // Level carried forward, with the trend damped by `phi`.
    let carried = level + phi * trend;

    let yhat = if has_seasonal {
        if multiplicative {
            carried * prev_s
        } else {
            carried + prev_s
        }
    } else {
        carried
    };

    let new_level = if has_seasonal {
        if multiplicative {
            alpha * (y_t / prev_s) + (1.0 - alpha) * carried
        } else {
            alpha * (y_t - prev_s) + (1.0 - alpha) * carried
        }
    } else {
        alpha * y_t + (1.0 - alpha) * carried
    };
    let new_trend = if has_trend {
        beta * (new_level - level) + (1.0 - beta) * phi * trend
    } else {
        0.0
    };
    if has_seasonal {
        let new_s = if multiplicative {
            gamma * (y_t / new_level) + (1.0 - gamma) * prev_s
        } else {
            gamma * (y_t - new_level) + (1.0 - gamma) * prev_s
        };
        state.seasonal[s_idx] = new_s;
    }
    state.level = new_level;
    state.trend = new_trend;
    yhat
}

/// Options for [`auto_holt_winters`]: which components the model has, and
/// any smoothing parameters to hold fixed.
///
/// Start from [`ses`](Self::ses), [`holt`](Self::holt), or
/// [`seasonal`](Self::seasonal) and adjust settings with `with_*` methods.
#[derive(Debug, Clone)]
pub struct AutoHoltWintersOpts {
    /// Include a trend term and estimate `beta`.
    trend: bool,
    /// Length of one seasonal cycle. `2` or more adds a seasonal term and
    /// estimates `gamma`; `0` or `1` leaves it out.
    seasonal_periods: u32,
    /// Seasonal combination mode (additive or multiplicative).
    mode: DecomposeMode,
    /// Hold `alpha` at this value. `None` estimates it.
    alpha: Option<f64>,
    /// Hold `beta` at this value. `None` estimates it. Ignored without a
    /// trend term.
    beta: Option<f64>,
    /// Hold `gamma` at this value. `None` estimates it. Ignored without a
    /// seasonal term.
    gamma: Option<f64>,
    /// Damp the trend. Ignored without a trend term.
    damped: bool,
    /// Hold `phi` at this value. `None` estimates it in `[0.8, 0.98]`.
    /// Ignored unless `damped` is set.
    phi: Option<f64>,
}

impl AutoHoltWintersOpts {
    /// Include or omit a trend component.
    ///
    /// Include a trend term and estimate `beta`.
    pub fn with_trend(mut self, value: bool) -> Self {
        self.trend = value;
        self
    }
    /// Set the seasonal cycle length. Values below 2 disable seasonality.
    ///
    /// Length of one seasonal cycle. `2` or more adds a seasonal term and
    /// estimates `gamma`; `0` or `1` leaves it out.
    pub fn with_seasonal_periods(mut self, value: u32) -> Self {
        self.seasonal_periods = value;
        self
    }
    /// Set additive or multiplicative seasonal mode.
    ///
    /// Seasonal combination mode (additive or multiplicative).
    pub fn with_mode(mut self, value: DecomposeMode) -> Self {
        self.mode = value;
        self
    }
    /// Fix the level smoothing parameter, or pass `None` to estimate it.
    ///
    /// Hold `alpha` at this value. `None` estimates it.
    pub fn with_alpha(mut self, value: Option<f64>) -> Self {
        self.alpha = value;
        self
    }
    /// Fix the trend smoothing parameter, or pass `None` to estimate it.
    ///
    /// Hold `beta` at this value. `None` estimates it. Ignored without a
    /// trend term.
    pub fn with_beta(mut self, value: Option<f64>) -> Self {
        self.beta = value;
        self
    }
    /// Fix the seasonal smoothing parameter, or pass `None` to estimate it.
    ///
    /// Hold `gamma` at this value. `None` estimates it. Ignored without a
    /// seasonal term.
    pub fn with_gamma(mut self, value: Option<f64>) -> Self {
        self.gamma = value;
        self
    }
    /// Damp the trend, so it flattens as the horizon grows.
    ///
    /// Damp the trend. Ignored without a trend term.
    pub fn with_damped(mut self, value: bool) -> Self {
        self.damped = value;
        self
    }
    /// Fix phi or estimate it.
    ///
    /// Hold `phi` at this value. `None` estimates it in `[0.8, 0.98]`,
    /// the range that keeps a damped trend distinct from both no trend
    /// and a straight line. Ignored unless `damped` is set.
    pub fn with_phi(mut self, value: Option<f64>) -> Self {
        self.phi = value;
        self
    }
    /// Whether the model includes a trend.
    pub fn trend(&self) -> bool {
        self.trend
    }
    /// Seasonal cycle length.
    pub fn seasonal_periods(&self) -> u32 {
        self.seasonal_periods
    }
    /// Seasonal combination mode.
    pub fn mode(&self) -> DecomposeMode {
        self.mode
    }
    /// Fixed level smoothing parameter.
    pub fn alpha(&self) -> Option<f64> {
        self.alpha
    }
    /// Fixed trend smoothing parameter.
    pub fn beta(&self) -> Option<f64> {
        self.beta
    }
    /// Fixed seasonal smoothing parameter.
    pub fn gamma(&self) -> Option<f64> {
        self.gamma
    }
    /// Whether the trend is damped.
    pub fn damped(&self) -> bool {
        self.damped
    }
    /// Fixed trend damping parameter.
    pub fn phi(&self) -> Option<f64> {
        self.phi
    }

    /// Simple exponential smoothing: estimate `alpha` only.
    pub fn ses() -> Self {
        Self {
            trend: false,
            seasonal_periods: 0,
            mode: DecomposeMode::Additive,
            alpha: None,
            beta: None,
            gamma: None,
            damped: false,
            phi: None,
        }
    }

    /// Holt's linear method: estimate `alpha` and `beta`.
    pub fn holt() -> Self {
        Self {
            trend: true,
            ..Self::ses()
        }
    }

    /// Additive Holt-Winters with a trend and a seasonal cycle of
    /// `seasonal_periods`: estimate `alpha`, `beta`, and `gamma`. Set
    /// `mode` for multiplicative seasonality, or `trend = false` to drop
    /// the trend.
    pub fn seasonal(seasonal_periods: u32) -> Self {
        Self {
            trend: true,
            seasonal_periods,
            ..Self::ses()
        }
    }
}

impl Default for AutoHoltWintersOpts {
    /// Same as [`AutoHoltWintersOpts::ses`].
    fn default() -> Self {
        Self::ses()
    }
}

/// Estimated parameters stay inside `[PARAM_MIN, PARAM_MAX]`, so a fitted
/// component is never switched off by landing on exactly zero.
const PARAM_MIN: f64 = 1e-4;
const PARAM_MAX: f64 = 1.0 - 1e-4;

/// Range for an estimated `phi`. Below it the trend barely matters, and
/// above it the model can't be told from an undamped one. R's `ets` and
/// statsmodels use the same range.
const PHI_MIN: f64 = 0.8;
const PHI_MAX: f64 = 0.98;

/// Starting values tried for each estimated parameter.
const GRID: [f64; 6] = [0.05, 0.2, 0.4, 0.6, 0.8, 0.95];

/// How many of the best grid points get a local search.
const STARTS: usize = 3;

/// Stand-in objective value where the recursion breaks down, which can
/// happen in multiplicative mode when the level crosses zero.
const BAD: f64 = 1e300;

/// Fit a Holt-Winters model, estimating the smoothing parameters.
///
/// Chooses `alpha`, and `beta` and `gamma` when the model has a trend or
/// a seasonal term, and `phi` when the trend is damped, to minimise the sum of squared one-step-ahead errors.
/// The result is the same [`HoltWintersFit`] that [`holt_winters`]
/// returns, with the estimates in `fit.opts` and the minimum in
/// `fit.sse`.
///
/// The starting level, trend, and seasonal indices are the fixed textbook
/// values [`holt_winters`] uses. They are not estimated. statsmodels
/// estimates them by default and R's `HoltWinters` seeds them
/// differently, so estimates agree with those tools only when the
/// starting state does.
///
/// The search evaluates a coarse grid, then refines the best few points
/// with Nelder-Mead. Estimates lie in `[0.0001, 0.9999]`: an estimate at
/// either end means the data wants the limit. An estimated `phi` lies
/// in `[0.8, 0.98]`. A parameter given in `opts` is held fixed, and may
/// be anywhere in `[0, 1]` (`phi` in `(0, 1]`).
///
/// ```
/// use gannet::models::{auto_holt_winters, AutoHoltWintersOpts};
///
/// // Two years of monthly data: a trend plus a 12-month cycle.
/// let y: Vec<f64> = (0..48)
///     .map(|i| 10.0 + 0.5 * i as f64 + [3.0, -1.0, -2.0][i % 3] + (i % 12) as f64)
///     .collect();
///
/// let fit = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12)).unwrap();
/// println!(
///     "alpha = {}, beta = {}, gamma = {}",
///     fit.opts.alpha(),
///     fit.opts.beta(),
///     fit.opts.gamma()
/// );
/// let forecast = fit.forecast(12);
/// assert_eq!(forecast.len(), 12);
/// ```
///
/// Errors as [`holt_winters`] does, and also when the series is too
/// short to tell parameter values apart: fewer than 3 observations, or
/// fewer than `2 * seasonal_periods + 1` with a seasonal term.
pub fn auto_holt_winters(
    y: &[f64],
    opts: AutoHoltWintersOpts,
) -> Result<HoltWintersFit, HoltWintersError> {
    let AutoHoltWintersOpts {
        trend,
        seasonal_periods,
        mode,
        alpha,
        beta,
        gamma,
        damped,
        phi,
    } = opts;

    if let Some(a) = alpha.filter(|a| !(0.0..=1.0).contains(a)) {
        return Err(HoltWintersError::InvalidAlpha(a));
    }
    // A component fixed at zero is the same as leaving it out.
    let has_trend = trend && beta != Some(0.0);
    let has_seasonal = seasonal_periods >= 2 && gamma != Some(0.0);
    let beta = if has_trend { beta } else { Some(0.0) };
    let gamma = if has_seasonal { gamma } else { Some(0.0) };
    if let Some(b) = beta.filter(|b| !(0.0..=1.0).contains(b)) {
        return Err(HoltWintersError::InvalidBeta(b));
    }
    if let Some(g) = gamma.filter(|g| !(0.0..=1.0).contains(g)) {
        return Err(HoltWintersError::InvalidGamma(g));
    }
    // Without a trend there is nothing to damp.
    let phi = if damped && has_trend { phi } else { Some(1.0) };
    if let Some(f) = phi.filter(|f| !(*f > 0.0 && *f <= 1.0)) {
        return Err(HoltWintersError::InvalidPhi(f));
    }

    let spec = Spec {
        has_trend,
        has_seasonal,
        multiplicative: matches!(mode, DecomposeMode::Multiplicative),
        m: seasonal_periods as usize,
    };
    let n = y.len();
    let min = if has_seasonal { 2 * spec.m + 1 } else { 3 };
    if n < min {
        return Err(HoltWintersError::SeriesTooShort { n, min });
    }
    check_data(y, &spec)?;
    let start = init_state(y, &spec)?;

    let fixed = [alpha, beta, gamma, phi];
    let free: Vec<usize> = (0..4).filter(|&i| fixed[i].is_none()).collect();
    // Allowed range of each free parameter.
    let bounds: Vec<(f64, f64)> = free
        .iter()
        .map(|&i| {
            if i == 3 {
                (PHI_MIN, PHI_MAX)
            } else {
                (PARAM_MIN, PARAM_MAX)
            }
        })
        .collect();
    // Full parameter set from the free values.
    let expand = |values: &[f64]| -> [f64; 4] {
        let mut params = [0.0; 4];
        let mut next = values.iter();
        for (param, fixed) in params.iter_mut().zip(fixed) {
            *param = fixed.unwrap_or_else(|| *next.next().expect("one value per free parameter"));
        }
        params
    };
    let sse_at = |params: [f64; 4]| -> f64 {
        let mut state = start.clone();
        let sse = run(y, &spec, params, &mut state, None);
        if sse.is_finite() { sse } else { BAD }
    };

    let mut best = expand(
        &bounds
            .iter()
            .map(|&(lo, hi)| (lo + hi) / 2.0)
            .collect::<Vec<f64>>(),
    );
    if !free.is_empty() {
        // Coarse grid over the free parameters.
        let mut grid: Vec<(f64, Vec<f64>)> = Vec::with_capacity(GRID.len().pow(free.len() as u32));
        let mut digits = vec![0usize; free.len()];
        'grid: loop {
            // `phi` spreads the grid over its own, narrower range.
            let point: Vec<f64> = digits
                .iter()
                .zip(&free)
                .map(|(&d, &i)| {
                    if i == 3 {
                        PHI_MIN + GRID[d] * (PHI_MAX - PHI_MIN)
                    } else {
                        GRID[d]
                    }
                })
                .collect();
            grid.push((sse_at(expand(&point)), point));
            for d in digits.iter_mut() {
                *d += 1;
                if *d < GRID.len() {
                    continue 'grid;
                }
                *d = 0;
            }
            break;
        }
        grid.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (grid_sse, grid_point) = grid[0].clone();
        best = expand(&grid_point);
        let mut best_sse = grid_sse;

        // Local search from the best grid points. The optimiser works on
        // an unbounded variable that a logistic curve maps into the
        // allowed range, and on the objective scaled by its grid minimum
        // so the stopping rule does not depend on the units of `y`.
        if grid_sse > 0.0 && grid_sse < BAD {
            let to_param = |u: f64, (lo, hi): (f64, f64)| lo + (hi - lo) / (1.0 + (-u).exp());
            let to_free = |p: f64, (lo, hi): (f64, f64)| {
                let q = ((p - lo) / (hi - lo)).clamp(1e-12, 1.0 - 1e-12);
                (q / (1.0 - q)).ln()
            };
            let to_params = |u: &[f64]| -> Vec<f64> {
                u.iter()
                    .zip(&bounds)
                    .map(|(&v, &b)| to_param(v, b))
                    .collect()
            };
            let objective = |u: &[f64]| -> f64 { sse_at(expand(&to_params(u))) / grid_sse };
            for (_, point) in grid.iter().take(STARTS) {
                let u0: Vec<f64> = point
                    .iter()
                    .zip(&bounds)
                    .map(|(&p, &b)| to_free(p, b))
                    .collect();
                let (u, _, _) = nelder_mead::minimize(&u0, &objective, 400 * free.len(), 1e-10);
                let candidate = expand(&to_params(&u));
                let sse = sse_at(candidate);
                if sse < best_sse {
                    best_sse = sse;
                    best = candidate;
                }
            }
        }
    }

    let [alpha, beta, gamma, phi] = best;
    holt_winters(
        y,
        HoltWintersOpts {
            alpha,
            beta,
            gamma,
            seasonal_periods,
            mode,
            phi,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- damped trend and prediction intervals -------------------------
    // Reference: tests/golden/holt_winters_damped_reference.py
    // (statsmodels ETSModel with the starting state pinned).

    fn reference_series(n: usize, m: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|t| {
                x = (x * 1103515245 + 12345) % 2147483648;
                let e = x as f64 / 2147483648.0 - 0.5;
                20.0 + 0.3 * t as f64
                    + 4.0 * (2.0 * std::f64::consts::PI * t as f64 / m as f64).sin()
                    + 2.0 * e
            })
            .collect()
    }

    #[test]
    fn damped_fits_and_interval_widths_match_statsmodels() {
        #[rustfmt::skip]
        #[allow(clippy::type_complexity)]
        let cases: &[(usize, usize, u64, f64, f64, f64, f64, f64, &[f64], &[f64])] = &[
            // ses
            (60, 4, 1, 0.3, 0.0, 0.0, 1.0, 742.6746336474914,
             &[35.89457114258421, 35.89457114258421, 35.89457114258421, 35.89457114258421, 35.89457114258421, 35.89457114258421, 35.89457114258421, 35.89457114258421],
             &[1.0, 1.0900000000000005, 1.1800000000000008, 1.2700000000000014, 1.3600000000000003, 1.4500000000000013, 1.5399999999999996, 1.6300000000000006]),
            // holt
            (60, 4, 2, 0.4, 0.2, 0.0, 1.0, 1258.545066193423,
             &[37.14482443078583, 37.23249040484631, 37.32015637890679, 37.407822352967266, 37.49548832702774, 37.58315430108822, 37.6708202751487, 37.75848624920918],
             &[1.0, 1.2303999999999993, 1.5440000000000007, 1.9536000000000007, 2.472000000000002, 3.1120000000000005, 3.8864000000000036, 4.808000000000005]),
            // damped holt
            (60, 4, 3, 0.4, 0.2, 0.0, 0.9, 942.275221350882,
             &[36.79486042089138, 36.81717369544373, 36.83725564254084, 36.85532939492823, 36.871595772076894, 36.886235511510684, 36.8994112770011, 36.911269465942475],
             &[1.0, 1.2227839999999994, 1.5109382400000015, 1.8651060543999978, 2.2845021760640005, 2.7673148074118408, 3.3110182343235905, 3.9126142860901054]),
            // additive holt-winters
            (72, 12, 4, 0.3, 0.1, 0.2, 1.0, 95.98335751504763,
             &[40.2931216941444, 43.20603249233533, 44.13265255417639, 45.289855726647325, 44.988877415996534, 43.53523563925217, 42.19357906489631, 40.17583222225184, 40.119582809250105, 39.96948391019549, 40.53515210790779, 42.60180649900197, 43.16095486357939, 46.07386566177032],
             &[1.0, 1.1089000000000016, 1.2384999999999988, 1.3905999999999952, 1.5669999999999953, 1.7694999999999967, 1.9998999999999938, 2.2599999999999967, 2.5516, 2.8764999999999987, 3.2364999999999986, 3.633399999999994, 4.273399999999987, 4.749499999999988]),
            // damped additive holt-winters
            (72, 12, 5, 0.3, 0.1, 0.2, 0.85, 128.64263499873215,
             &[40.044742682358695, 41.12436038880783, 42.446487894812066, 43.7163148549961, 42.46612538429955, 41.417704730562306, 39.79661512982116, 38.25318406848693, 37.483943123433704, 36.860701049893926, 37.56542950538354, 39.5988573903506, 40.19632988797542, 41.25320951358205],
             &[1.0, 1.1059502500000011, 1.2264807306250014, 1.3601431766265624, 1.5055015540501924, 1.6611871153981363, 1.8259294095824992, 1.9985712343245927, 2.178073104815576, 2.3635110980428977, 2.5540707186775986, 2.7490385770349235, 3.0922223621398577, 3.2942241284670652]),
            // seasonal, no trend
            (48, 4, 6, 0.5, 0.0, 0.3, 1.0, 48.73339987858081,
             &[33.86459321424622, 37.495651897460014, 33.657541391922564, 30.010183553899175, 33.86459321424622, 37.495651897460014, 33.657541391922564, 30.010183553899175],
             &[1.0, 1.2500000000000007, 1.500000000000002, 1.750000000000003, 2.1725000000000048, 2.4224999999999994, 2.672500000000005, 2.922500000000005]),
        ];
        for &(n, m, seed, alpha, beta, gamma, phi, sse, forecast, ratio) in cases {
            let y = reference_series(n, m, seed);
            let opts = HoltWintersOpts::new(alpha)
                .with_beta(beta)
                .with_gamma(gamma)
                .with_seasonal_periods(m as u32)
                .with_phi(phi);
            let fit = holt_winters(&y, opts).unwrap();
            let label = format!("alpha={alpha} beta={beta} gamma={gamma} phi={phi}");
            assert!(
                (fit.sse - sse).abs() < 1e-7 * sse,
                "{label}: sse {}",
                fit.sse
            );
            let steps = forecast.len();
            let f = fit.forecast_with_intervals(steps, 0.05);
            assert_eq!(f.mean, fit.forecast(steps));
            for h in 0..steps {
                assert!(
                    (f.mean[h] - forecast[h]).abs() < 1e-8,
                    "{label}: forecast {h}"
                );
                let got = f.variance[h] / f.variance[0];
                assert!(
                    (got - ratio[h]).abs() < 1e-9,
                    "{label}: variance ratio {h}: {got}"
                );
                let half = 1.959963984540054 * f.variance[h].sqrt();
                assert!((f.upper[h] - f.mean[h] - half).abs() < 1e-6 * half);
                assert!((f.mean[h] - f.lower[h] - half).abs() < 1e-6 * half);
            }
            // One-step variance is sse over (n - parameters used).
            let used = 1
                + (beta > 0.0) as usize
                + (gamma > 0.0) as usize
                + (beta > 0.0 && phi < 1.0) as usize;
            assert!(
                (f.variance[0] - sse / (n - used) as f64).abs() < 1e-7 * sse,
                "{label}: sigma2"
            );
        }
    }

    #[test]
    fn damped_forecast_levels_off() {
        let y: Vec<f64> = (0..40).map(|t| 2.0 * t as f64).collect();
        let straight = holt_winters(&y, HoltWintersOpts::new(0.5).with_beta(0.3)).unwrap();
        let damped =
            holt_winters(&y, HoltWintersOpts::new(0.5).with_beta(0.3).with_phi(0.8)).unwrap();
        let (s, d) = (straight.forecast(200), damped.forecast(200));
        assert!(d[199] < s[199]);
        // The damped forecast converges to level + phi / (1 - phi) * trend.
        let limit = damped.level + 0.8 / 0.2 * damped.trend;
        assert!((d[199] - limit).abs() < 1e-9);
        assert!((d[199] - d[198]).abs() < 1e-12);
    }

    #[test]
    fn phi_is_validated_and_ignored_without_a_trend() {
        for bad in [0.0, -0.1, 1.5, f64::NAN] {
            let err = holt_winters(&[1.0, 2.0, 3.0], HoltWintersOpts::new(0.5).with_phi(bad))
                .unwrap_err();
            assert!(matches!(err, HoltWintersError::InvalidPhi(_)));
        }
        let y = reference_series(40, 4, 9);
        let plain = holt_winters(&y, HoltWintersOpts::new(0.3)).unwrap();
        let with_phi = holt_winters(&y, HoltWintersOpts::new(0.3).with_phi(0.5)).unwrap();
        assert_eq!(plain.forecast(5), with_phi.forecast(5));
        assert_eq!(
            plain.forecast_with_intervals(5, 0.05).variance,
            with_phi.forecast_with_intervals(5, 0.05).variance
        );
    }

    #[test]
    fn auto_estimates_phi_inside_its_range() {
        // A trend that flattens out: growth slows by 10% a step.
        let mut y = Vec::with_capacity(80);
        let (mut level, mut slope) = (10.0, 3.0);
        let noise = reference_series(80, 4, 11);
        for (t, &sample) in noise.iter().enumerate() {
            level += slope;
            slope *= 0.9;
            y.push(level + 0.05 * (sample - 20.0 - 0.3 * t as f64));
        }
        let damped = auto_holt_winters(&y, AutoHoltWintersOpts::holt().with_damped(true)).unwrap();
        let straight = auto_holt_winters(&y, AutoHoltWintersOpts::holt()).unwrap();
        let phi = damped.opts.phi();
        assert!((PHI_MIN..=PHI_MAX).contains(&phi), "phi = {phi}");
        assert_eq!(straight.opts.phi(), 1.0);
        assert!(damped.sse < straight.sse);

        // A fixed phi is used as given, even outside the estimation range.
        let fixed = auto_holt_winters(
            &y,
            AutoHoltWintersOpts::holt()
                .with_damped(true)
                .with_phi(Some(0.5)),
        )
        .unwrap();
        assert_eq!(fixed.opts.phi(), 0.5);
        // Damping without a trend does nothing.
        let ses = auto_holt_winters(&y, AutoHoltWintersOpts::ses().with_damped(true)).unwrap();
        assert_eq!(ses.opts.phi(), 1.0);
        let err = auto_holt_winters(
            &y,
            AutoHoltWintersOpts::holt()
                .with_damped(true)
                .with_phi(Some(1.2)),
        )
        .unwrap_err();
        assert_eq!(err, HoltWintersError::InvalidPhi(1.2));
    }

    #[test]
    fn multiplicative_intervals_are_simulated_and_repeatable() {
        let y: Vec<f64> = reference_series(72, 12, 13)
            .iter()
            .map(|v| v + 20.0)
            .collect();
        let opts = HoltWintersOpts::new(0.3)
            .with_beta(0.1)
            .with_gamma(0.2)
            .with_seasonal_periods(12)
            .with_mode(DecomposeMode::Multiplicative);
        let fit = holt_winters(&y, opts).unwrap();
        let f = fit.forecast_with_intervals(12, 0.05);
        let again = fit.forecast_with_intervals(12, 0.05);
        assert_eq!(f.lower, again.lower);
        assert_eq!(f.mean, fit.forecast(12));
        for h in 0..12 {
            assert!(f.lower[h] < f.mean[h] && f.mean[h] < f.upper[h], "step {h}");
        }
        // The one-step spread is close to the error variance scale, and
        // uncertainty grows over the horizon.
        let sigma2 = fit.sse / (72.0 - 3.0);
        assert!(
            (f.variance[0] / sigma2 - 1.0).abs() < 0.1,
            "{}",
            f.variance[0] / sigma2
        );
        assert!(f.variance[11] > f.variance[0]);
        // A wider level gives a narrower interval.
        let wide = fit.forecast_with_intervals(12, 0.2);
        assert!(wide.upper[5] - wide.lower[5] < f.upper[5] - f.lower[5]);
    }

    #[test]
    fn intervals_are_nan_when_they_cannot_be_estimated() {
        let fit = holt_winters(&[5.0], HoltWintersOpts::new(0.5)).unwrap();
        let f = fit.forecast_with_intervals(3, 0.05);
        assert_eq!(f.mean, vec![5.0; 3]);
        assert!(f.variance.iter().all(|v| v.is_nan()));
        let fit = holt_winters(&[1.0, 2.0, 4.0, 3.0], HoltWintersOpts::new(0.5)).unwrap();
        for alpha in [0.0, 1.0, -0.5, f64::NAN] {
            assert!(
                fit.forecast_with_intervals(2, alpha)
                    .lower
                    .iter()
                    .all(|v| v.is_nan())
            );
        }
        let empty = holt_winters(&[], HoltWintersOpts::new(0.5)).unwrap();
        assert!(
            empty
                .forecast_with_intervals(2, 0.05)
                .variance
                .iter()
                .all(|v| v.is_nan())
        );
    }

    #[test]
    fn ses_first_fitted_is_y0() {
        // alpha-only smoothing (SES) initialises level = y[0], so the
        // first one-step forecast equals y[0].
        let fit = holt_winters(&[1.0, 2.0, 3.0, 4.0], HoltWintersOpts::new(0.5)).unwrap();
        assert_eq!(fit.fitted.len(), 4);
        assert_eq!(fit.fitted[0], 1.0);
    }

    #[test]
    fn holt_linear_runs() {
        let opts = HoltWintersOpts {
            beta: 0.3,
            ..HoltWintersOpts::new(0.5)
        };
        let fit = holt_winters(&[1.0, 2.0, 3.0, 4.0, 5.0], opts).unwrap();
        assert_eq!(fit.fitted.len(), 5);
        for v in &fit.fitted {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn seasonal_too_short() {
        let opts = HoltWintersOpts {
            beta: 0.1,
            gamma: 0.3,
            seasonal_periods: 4,
            ..HoltWintersOpts::new(0.5)
        };
        let err = holt_winters(&[1.0, 2.0, 3.0, 4.0, 5.0], opts).unwrap_err();
        assert_eq!(err, HoltWintersError::SeriesTooShort { n: 5, min: 8 });
    }

    #[test]
    fn invalid_alpha_errors() {
        let err = holt_winters(&[1.0, 2.0], HoltWintersOpts::new(1.5)).unwrap_err();
        assert_eq!(err, HoltWintersError::InvalidAlpha(1.5));
    }

    #[test]
    fn multiplicative_rejects_non_positive() {
        let opts = HoltWintersOpts {
            beta: 0.1,
            gamma: 0.3,
            seasonal_periods: 2,
            mode: DecomposeMode::Multiplicative,
            ..HoltWintersOpts::new(0.5)
        };
        let err = holt_winters(&[1.0, 0.0, 2.0, 3.0], opts).unwrap_err();
        assert!(matches!(
            err,
            HoltWintersError::NonPositiveForMultiplicative { .. }
        ));
    }

    #[test]
    fn rejects_nan() {
        let err = holt_winters(&[1.0, f64::NAN, 3.0], HoltWintersOpts::new(0.5)).unwrap_err();
        assert_eq!(err, HoltWintersError::NonFinite);
    }

    #[test]
    fn empty_input_returns_empty() {
        let fit = holt_winters(&[], HoltWintersOpts::new(0.5)).unwrap();
        assert!(fit.fitted.is_empty());
    }

    #[test]
    fn ses_forecast_is_flat_at_final_level() {
        let fit = holt_winters(&[1.0, 2.0, 3.0, 4.0], HoltWintersOpts::new(0.5)).unwrap();
        let f = fit.forecast(5);
        for v in &f {
            assert!((v - fit.level).abs() < 1e-12);
        }
    }

    #[test]
    fn holt_forecast_extrapolates_linearly() {
        let opts = HoltWintersOpts {
            beta: 0.5,
            ..HoltWintersOpts::new(0.5)
        };
        let fit = holt_winters(&[1.0, 2.0, 3.0, 4.0, 5.0], opts).unwrap();
        let f = fit.forecast(3);
        for (h, fc) in f.iter().enumerate() {
            let expected = fit.level + (h as f64 + 1.0) * fit.trend;
            assert!((fc - expected).abs() < 1e-12, "h={h}: {fc} vs {expected}");
        }
    }

    #[test]
    fn additive_seasonal_forecast_cycles_through_indices() {
        // Perfect [10, 20] additive cycle, m = 2. After fitting, the
        // forecast should repeat 10, 20, 10, 20, ...
        let y = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
        let opts = HoltWintersOpts {
            alpha: 0.5,
            beta: 0.0,
            gamma: 0.5,
            seasonal_periods: 2,
            mode: DecomposeMode::Additive,
            phi: 1.0,
        };
        let fit = holt_winters(&y, opts).unwrap();
        let f = fit.forecast(4);
        let expected = [10.0, 20.0, 10.0, 20.0];
        for (a, e) in f.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
        }
    }
}
