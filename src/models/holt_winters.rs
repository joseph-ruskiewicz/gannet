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
//! Initialisation follows the standard textbook recipe: the level and
//! trend are seeded from the means of the first one (or two) seasonal
//! periods, and the initial seasonal indices from the deviations of the
//! first period from that level (additive: `y - mean`; multiplicative:
//! `y / mean`). Multiplicative mode requires strictly positive `y`.

use crate::error::HoltWintersError;
use crate::models::arima::nelder_mead;
use crate::models::seasonal::DecomposeMode;
use crate::validation::{check_finite, check_positive, InputIssue};

/// Options for [`holt_winters`].
#[derive(Debug, Clone)]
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
        }
    }
}

/// Fitted Holt-Winters model.
#[derive(Debug, Clone)]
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
    /// Same convention as `forecast::hw` in R and statsmodels'
    /// `HoltWintersResults.forecast(steps)`.
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        let m = self.opts.seasonal_periods as usize;
        let has_seasonal = self.opts.gamma > 0.0 && m >= 2;
        let multiplicative = matches!(self.opts.mode, DecomposeMode::Multiplicative);
        let mut out = Vec::with_capacity(steps);
        for h in 1..=steps {
            let combined = self.level + (h as f64) * self.trend;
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

/// Fit a Holt-Winters model and return the in-sample fitted values
/// plus the final state needed for `forecast`.
///
/// Errors when any smoothing parameter is outside `[0, 1]`, when the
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
        [alpha, beta, gamma],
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
    [alpha, beta, gamma]: [f64; 3],
    state: &mut State,
    mut fitted: Option<&mut Vec<f64>>,
) -> f64 {
    let Spec {
        has_trend,
        has_seasonal,
        multiplicative,
        m,
    } = *spec;
    let mut level = state.level;
    let mut trend = state.trend;
    let s_buf = &mut state.seasonal;
    let mut sse = 0.0;

    // For each t, emit ŷ_t (one-step forecast from previous state),
    // then update level/trend/seasonal.
    for (t, &y_t) in y.iter().enumerate() {
        let s_idx = if has_seasonal { t % m } else { 0 };
        let prev_s = if has_seasonal {
            s_buf[s_idx]
        } else if multiplicative {
            1.0
        } else {
            0.0
        };

        let yhat = if has_seasonal {
            if multiplicative {
                (level + trend) * prev_s
            } else {
                level + trend + prev_s
            }
        } else {
            level + trend
        };
        if let Some(out) = fitted.as_deref_mut() {
            out.push(yhat);
        }
        let err = y_t - yhat;
        sse += err * err;

        let new_level = if has_seasonal {
            if multiplicative {
                alpha * (y_t / prev_s) + (1.0 - alpha) * (level + trend)
            } else {
                alpha * (y_t - prev_s) + (1.0 - alpha) * (level + trend)
            }
        } else {
            alpha * y_t + (1.0 - alpha) * (level + trend)
        };
        let new_trend = if has_trend {
            beta * (new_level - level) + (1.0 - beta) * trend
        } else {
            0.0
        };
        if has_seasonal {
            let new_s = if multiplicative {
                gamma * (y_t / new_level) + (1.0 - gamma) * prev_s
            } else {
                gamma * (y_t - new_level) + (1.0 - gamma) * prev_s
            };
            s_buf[s_idx] = new_s;
        }
        level = new_level;
        trend = new_trend;
    }
    state.level = level;
    state.trend = trend;
    sse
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

    /// Simple exponential smoothing: estimate `alpha` only.
    pub fn ses() -> Self {
        Self {
            trend: false,
            seasonal_periods: 0,
            mode: DecomposeMode::Additive,
            alpha: None,
            beta: None,
            gamma: None,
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
/// a seasonal term, to minimise the sum of squared one-step-ahead errors.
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
/// either end means the data wants the limit. A parameter given in
/// `opts` is held fixed, and may be anywhere in `[0, 1]`.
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

    let fixed = [alpha, beta, gamma];
    let free: Vec<usize> = (0..3).filter(|&i| fixed[i].is_none()).collect();
    // Full parameter triple from the free values.
    let expand = |values: &[f64]| -> [f64; 3] {
        let mut params = [0.0; 3];
        let mut next = values.iter();
        for (param, fixed) in params.iter_mut().zip(fixed) {
            *param = fixed.unwrap_or_else(|| *next.next().expect("one value per free parameter"));
        }
        params
    };
    let sse_at = |params: [f64; 3]| -> f64 {
        let mut state = start.clone();
        let sse = run(y, &spec, params, &mut state, None);
        if sse.is_finite() {
            sse
        } else {
            BAD
        }
    };

    let mut best = expand(&vec![0.5; free.len()]);
    if !free.is_empty() {
        // Coarse grid over the free parameters.
        let mut grid: Vec<(f64, Vec<f64>)> = Vec::with_capacity(GRID.len().pow(free.len() as u32));
        let mut digits = vec![0usize; free.len()];
        'grid: loop {
            let point: Vec<f64> = digits.iter().map(|&d| GRID[d]).collect();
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
            let to_param = |u: f64| PARAM_MIN + (PARAM_MAX - PARAM_MIN) / (1.0 + (-u).exp());
            let to_free = |p: f64| {
                let q = ((p - PARAM_MIN) / (PARAM_MAX - PARAM_MIN)).clamp(1e-12, 1.0 - 1e-12);
                (q / (1.0 - q)).ln()
            };
            let objective = |u: &[f64]| -> f64 {
                let point: Vec<f64> = u.iter().map(|&v| to_param(v)).collect();
                sse_at(expand(&point)) / grid_sse
            };
            for (_, point) in grid.iter().take(STARTS) {
                let u0: Vec<f64> = point.iter().map(|&p| to_free(p)).collect();
                let (u, _, _) = nelder_mead::minimize(&u0, &objective, 400 * free.len(), 1e-10);
                let candidate = expand(&u.iter().map(|&v| to_param(v)).collect::<Vec<f64>>());
                let sse = sse_at(candidate);
                if sse < best_sse {
                    best_sse = sse;
                    best = candidate;
                }
            }
        }
    }

    let [alpha, beta, gamma] = best;
    holt_winters(
        y,
        HoltWintersOpts {
            alpha,
            beta,
            gamma,
            seasonal_periods,
            mode,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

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
        };
        let fit = holt_winters(&y, opts).unwrap();
        let f = fit.forecast(4);
        let expected = [10.0, 20.0, 10.0, 20.0];
        for (a, e) in f.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-12, "got {a}, expected {e}");
        }
    }
}
