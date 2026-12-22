//! ARIMA and seasonal ARIMA, with optional predictors.
//!
//! Use [`arima`] to fit a series from its history. Use [`arima_with_predictors`]
//! to include predictor columns. Both accept seasonal orders through
//! [`ArimaOpts::seasonal`] and use the estimation method in [`ArimaOpts`].
//! The default is conditional sum of squares ([`ArimaMethod::Css`]).
//!
//! For a fit with external predictors, pass their future values to
//! [`ArimaFit::forecast_with_predictors`] in the same column order used for fitting.

use crate::error::ArimaError;
use crate::models::forecaster::{
    ForecastInputError, ForecastResult, validate_alpha, validate_predictors,
};
use crate::stats::distributions::interval_z;
use crate::validation::check_finite;

mod auto;
mod kalman;
pub(crate) mod lbfgs;
pub(crate) mod nelder_mead;
mod transform;

pub use auto::{AutoArimaOpts, auto_arima};

/// Estimation method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ArimaMethod {
    /// Conditional Sum of Squares (default). Fast and robust; uses the
    /// CSS recursion as the objective.
    Css,
    /// Exact Gaussian MLE via Kalman filter. Asymptotically equivalent
    /// to CSS but slightly more efficient at finite n; the cost is one
    /// state-space build + filter run per likelihood evaluation. Matches
    /// the default in `statsmodels.tsa.statespace.SARIMAX`.
    Mle,
    /// CSS for initial values, then MLE refinement (R's
    /// `arima(method = "CSS-ML")` default). Combines CSS's robustness
    /// with MLE's accuracy.
    CssMle,
}

/// Order and configuration for [`arima`].
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArimaOpts {
    /// AR order. `0` ≤ p ≤ 10.
    p: u32,
    /// Differencing order. `0` ≤ d ≤ 2.
    d: u32,
    /// MA order. `0` ≤ q ≤ 10.
    q: u32,
    /// Seasonal AR order `P`. `0` ≤ P ≤ 10. Ignored when
    /// `seasonal_period == 0`.
    seasonal_p: u32,
    /// Seasonal differencing order `D`. `0` ≤ D ≤ 2.
    seasonal_d: u32,
    /// Seasonal MA order `Q`. `0` ≤ Q ≤ 10.
    seasonal_q: u32,
    /// Seasonal period `m`. `0` means no seasonal terms (the
    /// non-seasonal ARIMA(p, d, q) model).
    seasonal_period: u32,
    /// Include a constant (intercept) term in the differenced series.
    /// When `d > 0` (or `D > 0`) this is the drift of the integrated
    /// process.
    include_constant: bool,
    /// Estimation method.
    method: ArimaMethod,
}

impl ArimaOpts {
    /// Build a non-seasonal ARIMA(p, d, q) with the default CSS
    /// estimation method.
    pub fn new(p: u32, d: u32, q: u32) -> Self {
        Self {
            p,
            d,
            q,
            seasonal_p: 0,
            seasonal_d: 0,
            seasonal_q: 0,
            seasonal_period: 0,
            include_constant: true,
            method: ArimaMethod::Css,
        }
    }

    /// Set the seasonal AR order `P`.
    ///
    /// Seasonal AR order `P`. `0` ≤ P ≤ 10. Ignored when
    /// `seasonal_period == 0`.
    pub fn with_seasonal_p(mut self, value: u32) -> Self {
        self.seasonal_p = value;
        self
    }

    /// Set the seasonal differencing order `D`.
    ///
    /// Seasonal differencing order `D`. `0` ≤ D ≤ 2.
    pub fn with_seasonal_d(mut self, value: u32) -> Self {
        self.seasonal_d = value;
        self
    }

    /// Set the seasonal MA order `Q`.
    ///
    /// Seasonal MA order `Q`. `0` ≤ Q ≤ 10.
    pub fn with_seasonal_q(mut self, value: u32) -> Self {
        self.seasonal_q = value;
        self
    }

    /// Set the seasonal period. Use `0` for a non-seasonal model.
    ///
    /// Seasonal period `m`. `0` means no seasonal terms (the
    /// non-seasonal ARIMA(p, d, q) model).
    pub fn with_seasonal_period(mut self, value: u32) -> Self {
        self.seasonal_period = value;
        self
    }

    /// Include or omit the constant (or drift for differenced models).
    ///
    /// Include a constant (intercept) term in the differenced series.
    /// When `d > 0` (or `D > 0`) this is the drift of the integrated
    /// process.
    pub fn with_include_constant(mut self, value: bool) -> Self {
        self.include_constant = value;
        self
    }

    /// Select the estimation method.
    ///
    /// Estimation method.
    pub fn with_method(mut self, value: ArimaMethod) -> Self {
        self.method = value;
        self
    }

    /// AR order.
    pub fn p(&self) -> u32 {
        self.p
    }
    /// Differencing order.
    pub fn d(&self) -> u32 {
        self.d
    }
    /// MA order.
    pub fn q(&self) -> u32 {
        self.q
    }
    /// Seasonal AR order.
    pub fn seasonal_p(&self) -> u32 {
        self.seasonal_p
    }
    /// Seasonal differencing order.
    pub fn seasonal_d(&self) -> u32 {
        self.seasonal_d
    }
    /// Seasonal MA order.
    pub fn seasonal_q(&self) -> u32 {
        self.seasonal_q
    }
    /// Seasonal period, or zero for a non-seasonal model.
    pub fn seasonal_period(&self) -> u32 {
        self.seasonal_period
    }
    /// Whether the model includes a constant or drift.
    pub fn include_constant(&self) -> bool {
        self.include_constant
    }
    /// Estimation method.
    pub fn method(&self) -> ArimaMethod {
        self.method
    }

    /// Build a seasonal `ARIMA(p, d, q)(P, D, Q)[m]`.
    pub fn seasonal(p: u32, d: u32, q: u32, big_p: u32, big_d: u32, big_q: u32, m: u32) -> Self {
        Self {
            p,
            d,
            q,
            seasonal_p: big_p,
            seasonal_d: big_d,
            seasonal_q: big_q,
            seasonal_period: m,
            include_constant: true,
            method: ArimaMethod::Css,
        }
    }
}

/// Fitted ARIMA model.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ArimaFit {
    /// AR coefficients `[φ₁, …, φ_p]` (length `p`).
    pub phi: Vec<f64>,
    /// MA coefficients `[θ₁, …, θ_q]` (length `q`). Sign convention:
    /// `y_t = … + ε_t + θ₁ ε_{t−1} + …` (matches R `arima` /
    /// statsmodels `SARIMAX`).
    pub theta: Vec<f64>,
    /// Seasonal AR coefficients `[Φ₁, …, Φ_P]` (length `P`). Empty for
    /// non-seasonal fits.
    pub seasonal_phi: Vec<f64>,
    /// Seasonal MA coefficients `[Θ₁, …, Θ_Q]` (length `Q`). Empty for
    /// non-seasonal fits.
    pub seasonal_theta: Vec<f64>,
    /// Predictor coefficients, one per column of `predictors` in the order
    /// they were passed. Empty when the model was fitted without predictors.
    pub beta: Vec<f64>,
    /// Standard error of the intercept. `NaN` when the model has no
    /// constant, when a fit with predictors is differenced (differencing removes
    /// the level), or when the Hessian inversion failed (rare; near a
    /// stationarity boundary). All
    /// `*_se` fields are computed in the natural parameter space via
    /// the numerical Hessian of the objective the fit minimised: the
    /// conditional sum of squares for [`ArimaMethod::Css`], the Kalman
    /// likelihood otherwise. R's `var.coef` makes the same split.
    pub intercept_se: f64,
    /// Standard errors of `phi`.
    pub phi_se: Vec<f64>,
    /// Standard errors of `theta`.
    pub theta_se: Vec<f64>,
    /// Standard errors of `seasonal_phi`.
    pub seasonal_phi_se: Vec<f64>,
    /// Standard errors of `seasonal_theta`.
    pub seasonal_theta_se: Vec<f64>,
    /// Standard errors of `beta`.
    pub beta_se: Vec<f64>,
    /// Intercept. For a fit without predictors this is the mean of the
    /// differenced series (`0.0` if `include_constant = false`). For a
    /// fit with predictors it is the level intercept returned by the joint optimizer
    /// (`β_0`); the inner ARIMA is fitted on the residuals with no
    /// additional constant. Differencing removes the level intercept from the
    /// fitting objective, so differenced data cannot identify it.
    pub intercept: f64,
    /// Innovation variance. For [`ArimaMethod::Css`], the sum of squared
    /// innovations over the observations the recursion doesn't
    /// condition on (all but the first `p + P·m` differences).
    /// Otherwise the Kalman filter's estimate.
    pub sigma2: f64,
    /// Gaussian log-likelihood at the fitted parameters: conditional
    /// for [`ArimaMethod::Css`], exact for the other two. Matches the
    /// `loglik` of R's `arima`.
    pub log_likelihood: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Corrected AIC (Hurvich-Tsai 1989) — adds a finite-sample
    /// penalty to AIC that becomes important when `k / n` is not small.
    /// `auto_arima` uses this by default.
    pub aicc: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// In-sample one-step-ahead fitted values on the *original*
    /// (un-differenced) scale, same length as the input series. Each is
    /// the forecast of `y[t]` from the observations before it. The
    /// first `d + D·m` entries, which differencing consumes, are the
    /// observations themselves.
    pub fitted: Vec<f64>,
    /// Residuals `y - fitted`, same length as the input series: the
    /// one-step errors. The first `d + D·m` entries are zero.
    pub residuals: Vec<f64>,
    /// Observations left after differencing, `n - d - D·m`. The
    /// likelihood and the information criteria count all of them.
    pub n_obs: usize,
    /// Options the model was fitted with.
    pub opts: ArimaOpts,

    // Internal state for forecast continuation. Order matches
    // `last_obs`: oldest → newest.
    last_obs: Vec<f64>, // last `d` raw observations
    w_tail: Vec<f64>,   // last `max(p, q)` differenced observations
    eps_tail: Vec<f64>, // last `max(p, q)` residuals (zero before start)
}

const MAX_ORDER: u32 = 10;

/// Fit an ARIMA or seasonal ARIMA model using the method in `opts`.
pub fn arima(y: &[f64], opts: ArimaOpts) -> Result<ArimaFit, ArimaError> {
    arima_with_predictors(y, &[], opts)
}

/// Renamed to [`arima_with_predictors`].
#[deprecated(note = "renamed to `arima_with_predictors`")]
pub fn arima_with_exog(
    y: &[f64],
    exog: &[&[f64]],
    opts: ArimaOpts,
) -> Result<ArimaFit, ArimaError> {
    arima_with_predictors(y, exog, opts)
}

/// Fit a regression with ARIMA or seasonal ARIMA errors.
///
/// Ordinary least squares supplies starting values for the regression
/// coefficients. The optimizer then fits the regression and ARIMA coefficients
/// jointly. [`ArimaMethod::Css`] minimizes conditional sum of squares (default).
/// [`ArimaMethod::Mle`] uses the Gaussian likelihood from the Kalman filter.
/// [`ArimaMethod::CssMle`] initializes the likelihood fit with a CSS fit.
///
/// `predictors` is a slice of predictor columns, each of length `y.len()`.
/// Empty `predictors` is allowed and equivalent to [`arima`].
pub fn arima_with_predictors(
    y: &[f64],
    predictors: &[&[f64]],
    opts: ArimaOpts,
) -> Result<ArimaFit, ArimaError> {
    if opts.p > MAX_ORDER || opts.q > MAX_ORDER || opts.d > 2 {
        return Err(ArimaError::InvalidOrder {
            p: opts.p,
            d: opts.d,
            q: opts.q,
        });
    }
    let n = y.len();
    for col in predictors {
        if col.len() != n {
            return Err(ArimaError::SeriesTooShort {
                n: col.len(),
                min: n,
                p: opts.p,
                d: opts.d,
                q: opts.q,
            });
        }
    }
    if predictors.is_empty() {
        return arima_no_predictors(y, opts);
    }
    arima_joint_predictors(y, predictors, opts)
}

/// Joint CSS or likelihood fit, initialized by OLS on the predictor columns
/// and Hannan-Rissanen on the differenced OLS residuals.
fn arima_joint_predictors(
    y: &[f64],
    predictors: &[&[f64]],
    opts: ArimaOpts,
) -> Result<ArimaFit, ArimaError> {
    let p = opts.p as usize;
    let q = opts.q as usize;
    let d = opts.d as usize;
    let mm = opts.seasonal_period as usize;
    let has_seasonal = mm > 0;
    let big_p = if has_seasonal {
        opts.seasonal_p as usize
    } else {
        0
    };
    let big_d = if has_seasonal {
        opts.seasonal_d as usize
    } else {
        0
    };
    let big_q = if has_seasonal {
        opts.seasonal_q as usize
    } else {
        0
    };

    let n = y.len();
    let k = predictors.len();
    let ar_order = p + big_p * mm;
    let ma_order = q + big_q * mm;
    let recursion_order = ar_order.max(ma_order);
    let total_diff = d + big_d * mm;
    let min_n = total_diff + recursion_order + 2;
    if n < min_n {
        return Err(ArimaError::SeriesTooShort {
            n,
            min: min_n,
            p: opts.p,
            d: opts.d,
            q: opts.q,
        });
    }
    check_finite(y).map_err(|_| ArimaError::NonFinite)?;
    for column in predictors {
        check_finite(column).map_err(|_| ArimaError::NonFinite)?;
    }

    // ── 1. Two-stage seed for the joint optimiser. ─────────────────
    let cols = 1 + k;
    let mut design = vec![0.0f64; n * cols];
    for i in 0..n {
        design[i * cols] = 1.0;
        for j in 0..k {
            design[i * cols + 1 + j] = predictors[j][i];
        }
    }
    let coefs = solve_rows(&design, y, n, cols).ok_or(ArimaError::Singular)?;
    let beta0_seed = coefs[0];
    let beta_seed: Vec<f64> = coefs[1..].to_vec();

    // Residuals from the OLS step, then their differencing → HR seed.
    let mut r = y.to_vec();
    for i in 0..n {
        r[i] -= beta0_seed;
        for j in 0..k {
            r[i] -= beta_seed[j] * predictors[j][i];
        }
    }
    let w_r = full_difference(&r, d, big_d, mm);
    let (phi_seed, theta_seed) = hannan_rissanen_seed(&w_r, p, q)?;

    // ── 2. Pack initial parameter vector. ──────────────────────────
    //   layout: [β₀, β_1, …, β_k, real_φ…, real_Φ…, real_θ…, real_Θ…]
    let pn = p + big_p + q + big_q;
    let total_params = 1 + k + pn;
    let mut x0 = vec![0.0f64; total_params];
    x0[0] = beta0_seed;
    x0[1..1 + k].copy_from_slice(&beta_seed[..k]);
    let mut idx = 1 + k;
    let phi_pacf = transform::ar_poly_to_pacf(&phi_seed);
    for v in &phi_pacf {
        x0[idx] = transform::pacf_to_real(*v);
        idx += 1;
    }
    for _ in 0..big_p {
        x0[idx] = 0.0;
        idx += 1;
    }
    let theta_pacf = transform::ma_poly_to_pacf(&theta_seed);
    for v in &theta_pacf {
        x0[idx] = transform::pacf_to_real(*v);
        idx += 1;
    }
    for _ in 0..big_q {
        x0[idx] = 0.0;
        idx += 1;
    }

    // ── 3. Joint objectives. ───────────────────────────────────────
    //   `purge` rebuilds e_t = y_t − β₀ − β·x_t into a scratch buffer
    //   each call. We allocate one Vec inside the closure to keep the
    //   borrow checker happy; cost is small relative to the Kalman /
    //   CSS pass that follows.
    let css_obj = |x: &[f64]| -> f64 {
        let beta0 = x[0];
        let beta = &x[1..1 + k];
        let params = &x[1 + k..];
        let (phi, phi_s, theta, theta_s) = unpack_full(params, p, big_p, q, big_q);
        let total_ar = convolve_ar(&phi, &phi_s, mm);
        let total_ma = convolve_ma(&theta, &theta_s, mm);
        let mut e = vec![0.0f64; n];
        for i in 0..n {
            e[i] = y[i] - beta0;
            for j in 0..k {
                e[i] -= beta[j] * predictors[j][i];
            }
        }
        let w_e = full_difference(&e, d, big_d, mm);
        css_sse(&w_e, &total_ar, &total_ma)
    };
    let mle_obj = |x: &[f64]| -> f64 {
        let beta0 = x[0];
        let beta = &x[1..1 + k];
        let params = &x[1 + k..];
        let (phi, phi_s, theta, theta_s) = unpack_full(params, p, big_p, q, big_q);
        let total_ar = convolve_ar(&phi, &phi_s, mm);
        let total_ma = convolve_ma(&theta, &theta_s, mm);
        let mut e = vec![0.0f64; n];
        for i in 0..n {
            e[i] = y[i] - beta0;
            for j in 0..k {
                e[i] -= beta[j] * predictors[j][i];
            }
        }
        let w_e = full_difference(&e, d, big_d, mm);
        kalman::concentrated_neg_loglik(&w_e, &total_ar, &total_ma)
    };

    // ── 4. Dispatch identical to arima_no_predictors. ────────────────────
    let max_iter = 2_000 + 200 * total_params;
    let use_lbfgs = has_seasonal;
    let x_star = match opts.method {
        ArimaMethod::Css => {
            let (x, _, ok) = nelder_mead::minimize(&x0, &css_obj, max_iter, 1e-8);
            if !ok {
                return Err(ArimaError::OptimizationFailed { iters: max_iter });
            }
            x
        }
        ArimaMethod::Mle => {
            if use_lbfgs {
                optimize_arima_mle(&x0, &mle_obj, total_params)?
            } else {
                let (x, _, ok) = nelder_mead::minimize(&x0, &mle_obj, max_iter, 1e-8);
                if !ok {
                    return Err(ArimaError::OptimizationFailed { iters: max_iter });
                }
                x
            }
        }
        ArimaMethod::CssMle => {
            let (x_css, _, css_ok) = nelder_mead::minimize(&x0, &css_obj, max_iter, 1e-8);
            if !css_ok {
                return Err(ArimaError::OptimizationFailed { iters: max_iter });
            }
            if use_lbfgs {
                optimize_arima_mle(&x_css, &mle_obj, total_params)?
            } else {
                let (x, _, ok) = nelder_mead::minimize(&x_css, &mle_obj, max_iter, 1e-8);
                if !ok {
                    return Err(ArimaError::OptimizationFailed { iters: max_iter });
                }
                x
            }
        }
    };

    // Same escape from a boundary fit as in `arima_no_predictors`, keeping the
    // regression coefficients where the first pass left them.
    let x_star = if opts.method != ArimaMethod::Css && on_boundary(&x_star[1 + k..]) {
        let mut start = x_star.clone();
        start[1 + k..].fill(0.0);
        let retry = if use_lbfgs {
            optimize_arima_mle(&start, &mle_obj, total_params).ok()
        } else {
            let (x, _, ok) = nelder_mead::minimize(&start, &mle_obj, max_iter, 1e-8);
            ok.then_some(x)
        };
        match retry {
            Some(x) if mle_obj(&x) < mle_obj(&x_star) => x,
            _ => x_star,
        }
    } else {
        x_star
    };

    // ── 5. Extract final parameters. ───────────────────────────────
    let beta0_final = x_star[0];
    let beta_final: Vec<f64> = x_star[1..1 + k].to_vec();
    let params = &x_star[1 + k..];
    let (phi, phi_s, theta, theta_s) = unpack_full(params, p, big_p, q, big_q);
    let total_ar = convolve_ar(&phi, &phi_s, mm);
    let total_ma = convolve_ma(&theta, &theta_s, mm);

    // ── 6. Residuals / fitted on the original scale. ───────────────
    let mut e = vec![0.0f64; n];
    for i in 0..n {
        e[i] = y[i] - beta0_final;
        for j in 0..k {
            e[i] -= beta_final[j] * predictors[j][i];
        }
    }
    let w_e = full_difference(&e, d, big_d, mm);
    let n_w = w_e.len();
    let eps = compute_eps(&w_e, &total_ar, &total_ma);
    let m_eff = n_w.saturating_sub(ar_order);
    let sigma2 = match opts.method {
        ArimaMethod::Css => {
            let sse: f64 = eps.iter().skip(ar_order).map(|e| e * e).sum();
            if m_eff > 0 {
                sse / m_eff as f64
            } else {
                f64::NAN
            }
        }
        ArimaMethod::Mle | ArimaMethod::CssMle => {
            kalman::concentrated_sigma2(&w_e, &total_ar, &total_ma)
        }
    };
    // Kalman one-step-ahead predictions on the centered, fully-differenced
    // series — same convention as R's `fitted(arima)`. No zero warm-up:
    // the filter's diffuse start handles the early observations naturally
    // (`ŷ_0 = 0` = unconditional mean, then it learns from each `y_t`).
    let (fitted_w_e, _innov) = kalman::fitted_residuals(&w_e, &total_ar, &total_ma);
    let fitted_e = full_integrate_in_sample(&e, &fitted_w_e, d, big_d, mm);
    let mut fitted = vec![0.0f64; n];
    let mut residuals = vec![0.0f64; n];
    for i in 0..n {
        let mut adj = beta0_final;
        for j in 0..k {
            adj += beta_final[j] * predictors[j][i];
        }
        fitted[i] = fitted_e[i] + adj;
        residuals[i] = y[i] - fitted[i];
    }

    // ── 7. Information criteria. ───────────────────────────────────
    let k_ic = total_params as f64 + 1.0; // params + sigma2
    let (log_lik, aic, aicc, bic) =
        information_criteria(opts.method, &w_e, &total_ar, &total_ma, sigma2, k_ic);

    // ── 8. Tail state — forecasts integrate on the residual (e) scale
    //   and then add β₀ + β·x_future, so save e's tail not y's.
    let take_n = recursion_order.max(1);
    let w_tail: Vec<f64> = w_e
        .iter()
        .rev()
        .take(take_n)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let eps_tail: Vec<f64> = eps
        .iter()
        .rev()
        .take(take_n)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let last_obs: Vec<f64> = e[n.saturating_sub(total_diff)..].to_vec();

    // Differencing removes a level, so it can't be estimated from the
    // differenced likelihood.
    let role = if total_diff == 0 {
        InterceptRole::Level
    } else {
        InterceptRole::Fixed
    };
    let ses = standard_errors(
        y,
        predictors,
        role,
        opts.method,
        beta0_final,
        &beta_final,
        &phi,
        &phi_s,
        &theta,
        &theta_s,
        d,
        big_d,
        mm,
    );
    Ok(ArimaFit {
        phi,
        theta,
        seasonal_phi: phi_s,
        seasonal_theta: theta_s,
        beta: beta_final,
        intercept: beta0_final,
        intercept_se: ses.intercept,
        phi_se: ses.phi,
        theta_se: ses.theta,
        seasonal_phi_se: ses.seasonal_phi,
        seasonal_theta_se: ses.seasonal_theta,
        beta_se: ses.beta,
        sigma2,
        log_likelihood: log_lik,
        aic,
        aicc,
        bic,
        fitted,
        residuals,
        n_obs: n_w,
        opts,
        last_obs,
        w_tail,
        eps_tail,
    })
}

/// Fit a series without external regressors. Handles both non-seasonal
/// ARIMA(p, d, q) and seasonal ARIMA(p, d, q)(P, D, Q)[m] uniformly via
/// polynomial convolution.
fn arima_no_predictors(y: &[f64], opts: ArimaOpts) -> Result<ArimaFit, ArimaError> {
    let p = opts.p as usize;
    let q = opts.q as usize;
    let d = opts.d as usize;
    let mm = opts.seasonal_period as usize;
    let has_seasonal = mm > 0;
    let big_p = if has_seasonal {
        opts.seasonal_p as usize
    } else {
        0
    };
    let big_d = if has_seasonal {
        opts.seasonal_d as usize
    } else {
        0
    };
    let big_q = if has_seasonal {
        opts.seasonal_q as usize
    } else {
        0
    };

    let n = y.len();
    let ar_order = p + big_p * mm;
    let ma_order = q + big_q * mm;
    let recursion_order = ar_order.max(ma_order);
    let total_diff = d + big_d * mm;
    let min_n = total_diff + recursion_order + 2;
    if n < min_n {
        return Err(ArimaError::SeriesTooShort {
            n,
            min: min_n,
            p: opts.p,
            d: opts.d,
            q: opts.q,
        });
    }
    check_finite(y).map_err(|_| ArimaError::NonFinite)?;

    // 1. Full differencing: seasonal first, then non-seasonal.
    let w = full_difference(y, d, big_d, mm);
    let n_w = w.len();

    // 2. Optionally subtract mean of w.
    let intercept = if opts.include_constant {
        w.iter().sum::<f64>() / n_w as f64
    } else {
        0.0
    };
    let w_centered: Vec<f64> = w.iter().map(|v| v - intercept).collect();

    // 3. Hannan-Rissanen seed for the non-seasonal block. Seasonal seeds
    //    start at zero — the optimiser refines them.
    let (phi_seed, theta_seed) = hannan_rissanen_seed(&w_centered, p, q)?;

    // 4. Pack into unconstrained ℝ^(p + P + q + Q) starting vector
    //    [φ_real, Φ_real, θ_real, Θ_real].
    let pn = p + big_p + q + big_q;
    let mut x0 = vec![0.0f64; pn];
    let mut idx = 0;
    let phi_pacf = transform::ar_poly_to_pacf(&phi_seed);
    for v in &phi_pacf {
        x0[idx] = transform::pacf_to_real(*v);
        idx += 1;
    }
    for _ in 0..big_p {
        x0[idx] = 0.0;
        idx += 1;
    }
    let theta_pacf = transform::ma_poly_to_pacf(&theta_seed);
    for v in &theta_pacf {
        x0[idx] = transform::pacf_to_real(*v);
        idx += 1;
    }
    for _ in 0..big_q {
        x0[idx] = 0.0;
        idx += 1;
    }

    // 5. Optimisation. The unconstrained parameter vector is the same
    //    for both objectives — only the objective itself changes.
    let css_obj = |x: &[f64]| -> f64 {
        let (phi, phi_s, theta, theta_s) = unpack_full(x, p, big_p, q, big_q);
        let total_ar = convolve_ar(&phi, &phi_s, mm);
        let total_ma = convolve_ma(&theta, &theta_s, mm);
        css_sse(&w_centered, &total_ar, &total_ma)
    };
    let mle_obj = |x: &[f64]| -> f64 {
        let (phi, phi_s, theta, theta_s) = unpack_full(x, p, big_p, q, big_q);
        let total_ar = convolve_ar(&phi, &phi_s, mm);
        let total_ma = convolve_ma(&theta, &theta_s, mm);
        kalman::concentrated_neg_loglik(&w_centered, &total_ar, &total_ma)
    };
    let mle_obj_with_grad = |x: &[f64]| -> (f64, Vec<f64>) {
        mle_value_and_grad(x, &w_centered, p, big_p, q, big_q, mm)
    };
    // Optimisation strategy. Strong-Wolfe L-BFGS with analytic Kalman
    // gradient (forward sensitivity propagation through the filter)
    // replaces the previous `2·n + 1`-feval finite-difference gradient.
    // Seasonal models benefit; non-seasonal MLE stays on Nelder-Mead
    // (the ARMA identifiability ridge makes L-BFGS oscillate there).
    //
    //   - CSS                          → Nelder-Mead
    //   - non-seasonal MLE / CSS-ML    → Nelder-Mead
    //   - seasonal MLE / CSS-ML        → L-BFGS w/ analytic gradient
    let max_iter = 2_000 + 200 * pn;
    let use_lbfgs_for_mle = has_seasonal;
    let x_star = match opts.method {
        ArimaMethod::Css => {
            let (x, _, ok) = nelder_mead::minimize(&x0, &css_obj, max_iter, 1e-8);
            if !ok {
                return Err(ArimaError::OptimizationFailed { iters: max_iter });
            }
            x
        }
        ArimaMethod::Mle => {
            if use_lbfgs_for_mle {
                optimize_arima_mle_with_grad(&x0, &mle_obj, &mle_obj_with_grad, pn)?
            } else {
                let (x, _, ok) = nelder_mead::minimize(&x0, &mle_obj, max_iter, 1e-8);
                if !ok {
                    return Err(ArimaError::OptimizationFailed { iters: max_iter });
                }
                x
            }
        }
        ArimaMethod::CssMle => {
            let (x_css, _, css_ok) = nelder_mead::minimize(&x0, &css_obj, max_iter, 1e-8);
            if !css_ok {
                return Err(ArimaError::OptimizationFailed { iters: max_iter });
            }
            if use_lbfgs_for_mle {
                optimize_arima_mle_with_grad(&x_css, &mle_obj, &mle_obj_with_grad, pn)?
            } else {
                let (x, _, ok) = nelder_mead::minimize(&x_css, &mle_obj, max_iter, 1e-8);
                if !ok {
                    return Err(ArimaError::OptimizationFailed { iters: max_iter });
                }
                x
            }
        }
    };
    // A likelihood fit that ends on the edge of the stationary or
    // invertible region usually got there down a ridge of near-cancelling
    // AR and MA roots, not because the optimum is there. Try again from
    // white noise and keep whichever fits better.
    let x_star = if opts.method != ArimaMethod::Css && on_boundary(&x_star) {
        let start = vec![0.0; pn];
        let retry = if use_lbfgs_for_mle {
            optimize_arima_mle_with_grad(&start, &mle_obj, &mle_obj_with_grad, pn).ok()
        } else {
            let (x, _, ok) = nelder_mead::minimize(&start, &mle_obj, max_iter, 1e-8);
            ok.then_some(x)
        };
        match retry {
            Some(x) if mle_obj(&x) < mle_obj(&x_star) => x,
            _ => x_star,
        }
    } else {
        x_star
    };
    let (phi, phi_s, theta, theta_s) = unpack_full(&x_star, p, big_p, q, big_q);

    // 6. Residuals/fitted on the centered, fully-differenced series.
    //    For CSS we use the SSR over the m_eff effective observations;
    //    for MLE / CSS-ML we use the Kalman-concentrated σ̂² (uses all
    //    observations via the exact initial covariance).
    let total_ar = convolve_ar(&phi, &phi_s, mm);
    let total_ma = convolve_ma(&theta, &theta_s, mm);
    let eps = compute_eps(&w_centered, &total_ar, &total_ma);
    let m_eff = n_w.saturating_sub(ar_order);
    let sigma2 = match opts.method {
        ArimaMethod::Css => {
            let sse: f64 = eps.iter().skip(ar_order).map(|e| e * e).sum();
            if m_eff > 0 {
                sse / m_eff as f64
            } else {
                f64::NAN
            }
        }
        ArimaMethod::Mle | ArimaMethod::CssMle => {
            kalman::concentrated_sigma2(&w_centered, &total_ar, &total_ma)
        }
    };

    // 7. Lift fitted / residuals back to original scale via the Kalman
    //    filter's one-step-ahead predictions on the centered, fully-
    //    differenced series. Matches R's `fitted(arima)`; the diffuse
    //    start avoids the zero warm-up that CSS-based fitted values had.
    let (fitted_w_centered, _innov) = kalman::fitted_residuals(&w_centered, &total_ar, &total_ma);
    let fitted_w: Vec<f64> = (0..n_w).map(|t| fitted_w_centered[t] + intercept).collect();
    let fitted = full_integrate_in_sample(y, &fitted_w, d, big_d, mm);
    let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(a, b)| a - b).collect();

    // 8. Information criteria.
    let k = pn as f64 + 1.0 + if opts.include_constant { 1.0 } else { 0.0 };
    let (log_lik, aic, aicc, bic) =
        information_criteria(opts.method, &w_centered, &total_ar, &total_ma, sigma2, k);

    // 9. Tail state for forecasting.
    let take_n = recursion_order.max(1);
    let w_tail: Vec<f64> = w_centered
        .iter()
        .rev()
        .take(take_n)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let eps_tail: Vec<f64> = eps
        .iter()
        .rev()
        .take(take_n)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let last_obs: Vec<f64> = y[n.saturating_sub(total_diff)..].to_vec();

    let role = if opts.include_constant {
        InterceptRole::DifferencedMean
    } else {
        InterceptRole::Fixed
    };
    let ses = standard_errors(
        y,
        &[],
        role,
        opts.method,
        intercept,
        &[],
        &phi,
        &phi_s,
        &theta,
        &theta_s,
        d,
        big_d,
        mm,
    );
    Ok(ArimaFit {
        phi,
        theta,
        seasonal_phi: phi_s,
        seasonal_theta: theta_s,
        beta: Vec::new(),
        intercept,
        intercept_se: ses.intercept,
        phi_se: ses.phi,
        theta_se: ses.theta,
        seasonal_phi_se: ses.seasonal_phi,
        seasonal_theta_se: ses.seasonal_theta,
        beta_se: ses.beta,
        sigma2,
        log_likelihood: log_lik,
        aic,
        aicc,
        bic,
        fitted,
        residuals,
        n_obs: n_w,
        opts,
        last_obs,
        w_tail,
        eps_tail,
    })
}

impl ArimaFit {
    /// Ljung-Box test on the model residuals. `lags` is the cutoff
    /// `h`; rule of thumb is `min(10, n/5)` for non-seasonal residuals
    /// and `2·m` for seasonal. The χ² degrees of freedom are reduced
    /// by the count of ARMA parameters used in the fit
    /// (`p + q + P + Q`), so `LjungBox::p_value` reflects the residual
    /// test for *this* model, not a raw white-noise check.
    pub fn ljung_box(&self, lags: usize) -> crate::diagnostics::LjungBox {
        let warmup = (self.opts.d as usize)
            + (self.opts.seasonal_d as usize) * (self.opts.seasonal_period as usize)
            + (self.opts.p as usize).max(self.opts.q as usize)
            + (self.opts.seasonal_p as usize) * (self.opts.seasonal_period as usize)
            + (self.opts.seasonal_q as usize) * (self.opts.seasonal_period as usize);
        let m = self.opts.p as usize
            + self.opts.q as usize
            + self.opts.seasonal_p as usize
            + self.opts.seasonal_q as usize;
        let tail = &self.residuals[warmup.min(self.residuals.len())..];
        crate::diagnostics::ljung_box(tail, lags, m)
    }

    /// Multi-step-ahead point forecasts on the *original* scale.
    ///
    /// Future innovations are taken to be zero (their expectation), so
    /// AR/MA recursion proceeds with `ε_{T+h} = 0` for `h ≥ 1`. For a
    /// model with differencing, the recursion runs on the centered
    /// differenced scale and then re-integrates against the last `d`
    /// observed values.
    ///
    /// # Panics
    /// Panics on a fit with external predictors. Supply future values with [`Self::try_forecast`].
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        self.try_forecast(steps, &[])
            .expect("invalid ARIMA forecast inputs")
    }

    /// Forecast exactly `steps` rows. Supply one finite predictor column of
    /// that length per fitted coefficient, in training order.
    pub fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, ForecastInputError> {
        validate_predictors(future, self.beta.len(), steps)?;
        Ok(self.forecast_predictors_impl(steps, future))
    }

    /// Forecast with future predictors, taking the horizon from the first column.
    /// Panics on invalid predictors. Use [`Self::try_forecast`] for a checked result.
    pub fn forecast_with_predictors(&self, future: &[&[f64]]) -> Vec<f64> {
        let steps = future.first().map_or(0, |col| col.len());
        self.try_forecast(steps, future)
            .expect("invalid ARIMA forecast inputs")
    }

    /// Checked interval forecast for an explicit horizon and future predictor matrix.
    /// Returns [`ForecastInputError::InvalidAlpha`] unless `0 < alpha < 1`.
    pub fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, ForecastInputError> {
        validate_alpha(alpha)?;
        let mean = self.try_forecast(steps, future)?;
        Ok(self.intervals_for(mean, steps, alpha))
    }

    /// Interval forecast with the horizon taken from the first predictor column.
    /// Invalid `alpha` gives NaN bounds.
    /// Panics on invalid predictors. Use [`Self::try_forecast_with_intervals`] for a checked result.
    pub fn forecast_intervals_with_predictors(
        &self,
        future: &[&[f64]],
        alpha: f64,
    ) -> ForecastResult {
        let steps = future.first().map_or(0, |col| col.len());
        let mean = self.forecast_with_predictors(future);
        self.intervals_for(mean, steps, alpha)
    }

    /// Renamed to [`Self::forecast_with_predictors`].
    #[deprecated(note = "renamed to `forecast_with_predictors`")]
    pub fn forecast_exog(&self, future: &[&[f64]]) -> Vec<f64> {
        self.forecast_with_predictors(future)
    }

    /// Renamed to [`Self::forecast_intervals_with_predictors`].
    #[deprecated(note = "renamed to `forecast_intervals_with_predictors`")]
    pub fn forecast_intervals_exog(&self, future: &[&[f64]], alpha: f64) -> ForecastResult {
        self.forecast_intervals_with_predictors(future, alpha)
    }

    fn forecast_predictors_impl(&self, steps: usize, future_predictors: &[&[f64]]) -> Vec<f64> {
        let d = self.opts.d as usize;
        let mm = self.opts.seasonal_period as usize;
        let big_d = if mm > 0 {
            self.opts.seasonal_d as usize
        } else {
            0
        };

        // Build the combined AR / MA polynomials at forecast time.
        let total_ar = convolve_ar(&self.phi, &self.seasonal_phi, mm);
        let total_ma = convolve_ma(&self.theta, &self.seasonal_theta, mm);

        let mut w_tail = self.w_tail.clone();
        let mut eps_tail = self.eps_tail.clone();
        let mut w_forecasts = Vec::with_capacity(steps);

        for _ in 0..steps {
            let mut wf = 0.0;
            for (i, &coef) in total_ar.iter().enumerate() {
                let idx = w_tail.len() - 1 - i;
                wf += coef * w_tail[idx];
            }
            for (i, &coef) in total_ma.iter().enumerate() {
                let idx = eps_tail.len() - 1 - i;
                wf += coef * eps_tail[idx];
            }
            w_forecasts.push(wf);
            if !w_tail.is_empty() {
                w_tail.rotate_left(1);
                let last = w_tail.len() - 1;
                w_tail[last] = wf;
            }
            if !eps_tail.is_empty() {
                eps_tail.rotate_left(1);
                let last = eps_tail.len() - 1;
                eps_tail[last] = 0.0;
            }
        }

        // Re-add the differenced-series mean if any. For an ARIMAX fit
        // the inner ARIMA was centered, so its intercept is 0.
        let inner_intercept = if self.beta.is_empty() {
            self.intercept
        } else {
            0.0
        };
        let w_forecasts: Vec<f64> = w_forecasts.iter().map(|v| v + inner_intercept).collect();
        let mut out = full_integrate_from_tail(&w_forecasts, &self.last_obs, d, big_d, mm);

        // ARIMAX: add β₀ + β·x_future per horizon.
        if !self.beta.is_empty() {
            for h in 0..steps {
                let mut adj = self.intercept;
                for (j, col) in future_predictors.iter().enumerate() {
                    adj += self.beta[j] * col[h];
                }
                out[h] += adj;
            }
        }
        out
    }

    fn intervals_for(&self, mean: Vec<f64>, steps: usize, alpha: f64) -> ForecastResult {
        let z = interval_z(alpha);
        // ψ-weights of the combined (seasonal × non-seasonal) ARMA.
        let mm = self.opts.seasonal_period as usize;
        let total_ar = convolve_ar(&self.phi, &self.seasonal_phi, mm);
        let total_ma = convolve_ma(&self.theta, &self.seasonal_theta, mm);
        let psi = psi_weights(&total_ar, &total_ma, steps);
        // Both differencing levels broaden the prediction error. The
        // integrating filter (1 − B)^{-d} (1 − B^m)^{-D} applied to the
        // ψ-weights produces the running-sum / seasonal-running-sum
        // sequence whose squared entries give Var(h).
        let d = self.opts.d as usize;
        let big_d = if mm > 0 {
            self.opts.seasonal_d as usize
        } else {
            0
        };
        let psi_star = integrate_psi_seasonal(&psi, d, big_d, mm);
        let mut variance = Vec::with_capacity(steps);
        let mut running = 0.0f64;
        for &weight in &psi_star[..steps] {
            running += weight * weight;
            variance.push(self.sigma2 * running);
        }
        let lower: Vec<f64> = mean
            .iter()
            .zip(&variance)
            .map(|(m, v)| m - z * v.sqrt())
            .collect();
        let upper: Vec<f64> = mean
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

    /// Multi-step forecasts with Gaussian prediction intervals.
    /// An `alpha` outside `(0, 1)` gives NaN bounds.
    ///
    /// `alpha` is the tail mass (so 0.05 ↦ 95% intervals). The variance
    /// at horizon `h` is `σ² · Σ_{j=0}^{h−1} (ψ*_j)²`, where the
    /// `ψ*` weights come from the infinite-MA representation of the
    /// (possibly differenced) process; for `d > 0` they are
    /// cumulatively-integrated `d` times.
    ///
    /// Intervals assume Gaussian innovations and treat the fitted
    /// parameters as known (i.e., they capture innovation uncertainty
    /// but not parameter uncertainty — same convention as R `predict.Arima`
    /// and statsmodels' default).
    ///
    /// This method panics for fits with external predictors. For those fits use
    /// [`Self::forecast_intervals_with_predictors`].
    ///
    /// ```rust
    /// use gannet::{arima, ArimaOpts};
    ///
    /// let y = [10., 12., 11., 13., 12., 15., 14., 13., 15., 17., 16., 18.];
    /// let fit = arima(&y, ArimaOpts::new(0, 1, 0))?;
    /// let bands = fit.forecast_with_intervals(24, 0.05);
    /// assert_eq!(bands.mean.len(), 24);
    /// assert_eq!(bands.variance.len(), 24);
    /// assert_eq!(bands.lower.len(), 24);
    /// assert_eq!(bands.upper.len(), 24);
    /// # Ok::<(), gannet::error::ArimaError>(())
    /// ```
    pub fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        let mean = self.forecast(steps);
        self.intervals_for(mean, steps, alpha)
    }
}

// ----------------------------------------------------------------------
// ψ-weights and inverse normal CDF for prediction intervals
// ----------------------------------------------------------------------

/// Infinite-MA representation: ψ_0 = 1; ψ_k = θ_k + Σ_{j=1..min(k,p)} φ_j ψ_{k-j},
/// with θ_k = 0 for k > q. Length = `len`.
fn psi_weights(phi: &[f64], theta: &[f64], len: usize) -> Vec<f64> {
    let p = phi.len();
    let q = theta.len();
    let mut psi = vec![0.0f64; len.max(1)];
    psi[0] = 1.0;
    for k in 1..len {
        let mut v = if k <= q { theta[k - 1] } else { 0.0 };
        let lim = p.min(k);
        for j in 1..=lim {
            v += phi[j - 1] * psi[k - j];
        }
        psi[k] = v;
    }
    psi
}

// ----------------------------------------------------------------------
// Differencing / integration
// ----------------------------------------------------------------------

/// Apply the full differencing operator `(1 − B)^d (1 − B^m)^D` to `y`.
/// Seasonal differencing runs first, then non-seasonal.
fn full_difference(y: &[f64], d: usize, big_d: usize, m: usize) -> Vec<f64> {
    let mut cur: Vec<f64> = y.to_vec();
    for _ in 0..big_d {
        if cur.len() <= m {
            return Vec::new();
        }
        cur = (m..cur.len()).map(|i| cur[i] - cur[i - m]).collect();
    }
    for _ in 0..d {
        if cur.is_empty() {
            return cur;
        }
        cur = (1..cur.len()).map(|i| cur[i] - cur[i - 1]).collect();
    }
    cur
}

/// Polynomial multiplication of two coefficient vectors.
fn poly_mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0.0f64; a.len() + b.len() - 1];
    for (i, &av) in a.iter().enumerate() {
        for (j, &bv) in b.iter().enumerate() {
            out[i + j] += av * bv;
        }
    }
    out
}

/// Expand `(1 − B)^d · (1 − B^m)^D` into its coefficient vector
/// (constant term first; total length `1 + d + D·m`).
fn full_diff_polynomial(d: usize, big_d: usize, m: usize) -> Vec<f64> {
    let mut poly = vec![1.0f64];
    let one_minus_b = vec![1.0f64, -1.0];
    for _ in 0..d {
        poly = poly_mul(&poly, &one_minus_b);
    }
    if big_d > 0 && m > 0 {
        let mut one_minus_bm = vec![0.0f64; m + 1];
        one_minus_bm[0] = 1.0;
        one_minus_bm[m] = -1.0;
        for _ in 0..big_d {
            poly = poly_mul(&poly, &one_minus_bm);
        }
    }
    poly
}

/// In-sample integration: one-step-ahead fitted values on the scale of
/// `y`. Given the original `y` (length n) and the fitted values `w` of
/// its fully differenced series (length n - d - D·m), return a sequence
/// of length n. The first `d + D·m` entries are `y` itself (there is no
/// model for them).
///
/// Each fitted value is built from the observations before it, not from
/// earlier fitted values, so `y − fitted` is the one-step error of the
/// differenced series and errors don't pile up along the series.
fn full_integrate_in_sample(y: &[f64], w: &[f64], d: usize, big_d: usize, m: usize) -> Vec<f64> {
    let total_diff = d + big_d * m;
    if total_diff == 0 {
        return w.to_vec();
    }
    let n = y.len();
    let p_coeffs = full_diff_polynomial(d, big_d, m);
    let mut out = y[..total_diff].to_vec();
    for (i, &w_t) in w.iter().enumerate() {
        // ŷ_t = ŵ_t − Σ_{k=1..total_diff} p_k · y_{t-k}.
        let t = total_diff + i;
        let mut y_t = w_t;
        for k in 1..=total_diff {
            y_t -= p_coeffs[k] * y[t - k];
        }
        out.push(y_t);
    }
    debug_assert_eq!(out.len(), n);
    out
}

/// Forecast-scale integration: take the last `d + D·m` raw observations
/// of `y` as the tail and append the differenced-scale forecasts,
/// inverting the full differencing operator.
fn full_integrate_from_tail(
    w_forecasts: &[f64],
    y_tail: &[f64],
    d: usize,
    big_d: usize,
    m: usize,
) -> Vec<f64> {
    let total_diff = d + big_d * m;
    if total_diff == 0 {
        return w_forecasts.to_vec();
    }
    debug_assert_eq!(y_tail.len(), total_diff);
    let p_coeffs = full_diff_polynomial(d, big_d, m);
    let mut buf = y_tail.to_vec();
    for &w_t in w_forecasts {
        let mut y_t = w_t;
        for k in 1..=total_diff {
            y_t -= p_coeffs[k] * buf[buf.len() - k];
        }
        buf.push(y_t);
    }
    buf[total_diff..].to_vec()
}

/// Combine non-seasonal AR polynomial `phi` and seasonal AR polynomial
/// `seasonal_phi` (coefficients of `B^m`, `B^(2m)`, …, `B^(P·m)`) into
/// one polynomial of length `p + P·m`. Sign convention follows the
/// non-seasonal `phi` (i.e., the combined polynomial is `1 − Σ c_k B^k`).
fn convolve_ar(phi: &[f64], seasonal_phi: &[f64], m: usize) -> Vec<f64> {
    if seasonal_phi.is_empty() {
        return phi.to_vec();
    }
    let p = phi.len();
    let big_p = seasonal_phi.len();
    let total = p + big_p * m;
    let mut out = vec![0.0f64; total];
    for i in 1..=p {
        out[i - 1] += phi[i - 1];
    }
    for j in 1..=big_p {
        out[j * m - 1] += seasonal_phi[j - 1];
    }
    for i in 1..=p {
        for j in 1..=big_p {
            let k = i + j * m;
            out[k - 1] -= phi[i - 1] * seasonal_phi[j - 1];
        }
    }
    out
}

/// Combine non-seasonal MA polynomial `theta` and seasonal MA polynomial
/// `seasonal_theta` (coefficients of `B^m`, `B^(2m)`, …) into one
/// polynomial of length `q + Q·m`. MA sign convention: combined
/// polynomial is `1 + Σ c_k B^k`.
fn convolve_ma(theta: &[f64], seasonal_theta: &[f64], m: usize) -> Vec<f64> {
    if seasonal_theta.is_empty() {
        return theta.to_vec();
    }
    let q = theta.len();
    let big_q = seasonal_theta.len();
    let total = q + big_q * m;
    let mut out = vec![0.0f64; total];
    for i in 1..=q {
        out[i - 1] += theta[i - 1];
    }
    for j in 1..=big_q {
        out[j * m - 1] += seasonal_theta[j - 1];
    }
    for i in 1..=q {
        for j in 1..=big_q {
            let k = i + j * m;
            out[k - 1] += theta[i - 1] * seasonal_theta[j - 1];
        }
    }
    out
}

/// Integrate ψ-weights through both differencing operators. For
/// non-seasonal `d` we cumulatively sum; for seasonal `D` we cumulatively
/// sum with stride `m`.
fn integrate_psi_seasonal(psi: &[f64], d: usize, big_d: usize, m: usize) -> Vec<f64> {
    let mut cur = psi.to_vec();
    for _ in 0..d {
        let mut running = 0.0f64;
        for v in cur.iter_mut() {
            running += *v;
            *v = running;
        }
    }
    if big_d > 0 && m > 0 {
        for _ in 0..big_d {
            // Stride-m running sum: cur[i] += cur[i - m].
            for i in m..cur.len() {
                cur[i] += cur[i - m];
            }
        }
    }
    cur
}

// ----------------------------------------------------------------------
// CSS objective
// ----------------------------------------------------------------------

/// Compute the innovation sequence ε_t for an ARMA(p, q) on the centered
/// series `w`, given (φ, θ). The recursion conditions on the first `p`
/// values, so ε_t = 0 for t < p, and innovations before the start count
/// as zero. R's `arima(method = "CSS")` does the same, which keeps
/// every observation an MA term would otherwise use up.
fn compute_eps(w: &[f64], phi: &[f64], theta: &[f64]) -> Vec<f64> {
    let n = w.len();
    let p = phi.len();
    let q = theta.len();
    let mut eps = vec![0.0f64; n];
    for t in p..n {
        let mut e = w[t];
        for i in 0..p {
            e -= phi[i] * w[t - 1 - i];
        }
        // Innovations before the first one count as zero.
        for i in 0..q.min(t) {
            e -= theta[i] * eps[t - 1 - i];
        }
        eps[t] = e;
    }
    eps
}

/// Sum of squared innovations — the CSS objective.
fn css_sse(w: &[f64], phi: &[f64], theta: &[f64]) -> f64 {
    let eps = compute_eps(w, phi, theta);
    eps.iter().skip(phi.len()).map(|e| e * e).sum()
}

/// Unpack the unconstrained vector `x` into the four polynomial blocks
/// via PACF transformation. Layout: `[φ_real…, Φ_real…, θ_real…, Θ_real…]`.
fn unpack_full(
    x: &[f64],
    p: usize,
    big_p: usize,
    q: usize,
    big_q: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut idx = 0;
    let phi_pacf: Vec<f64> = x[idx..idx + p]
        .iter()
        .map(|&v| transform::real_to_pacf(v))
        .collect();
    idx += p;
    let phi_s_pacf: Vec<f64> = x[idx..idx + big_p]
        .iter()
        .map(|&v| transform::real_to_pacf(v))
        .collect();
    idx += big_p;
    let theta_pacf: Vec<f64> = x[idx..idx + q]
        .iter()
        .map(|&v| transform::real_to_pacf(v))
        .collect();
    idx += q;
    let theta_s_pacf: Vec<f64> = x[idx..idx + big_q]
        .iter()
        .map(|&v| transform::real_to_pacf(v))
        .collect();
    let phi = transform::pacf_to_ar_poly(&phi_pacf);
    let phi_s = transform::pacf_to_ar_poly(&phi_s_pacf);
    let theta = transform::pacf_to_ma_poly(&theta_pacf);
    let theta_s = transform::pacf_to_ma_poly(&theta_s_pacf);
    (phi, phi_s, theta, theta_s)
}

// ----------------------------------------------------------------------
// Hannan-Rissanen starting values
// ----------------------------------------------------------------------

/// Two-step OLS to get an initial (φ, θ) seed for the optimiser.
///
/// Step 1: fit a long AR(k) by OLS (k ≈ max(p+q, log n)), get residuals ε̂.
/// Step 2: regress w_t on w_{t-1..t-p} and ε̂_{t-1..t-q}.
///
/// Returns (φ_seed, θ_seed). If either step's normal-equations matrix is
/// singular, returns zeros (a perfectly safe starting point — the
/// optimiser will still converge from there).
/// Bundle of standard errors keyed by coefficient kind. Each component
/// has length matching its corresponding coefficient vector on
/// `ArimaFit`. NaN entries indicate the Hessian inversion failed for
/// that block.
struct ArimaSes {
    intercept: f64,
    beta: Vec<f64>,
    phi: Vec<f64>,
    seasonal_phi: Vec<f64>,
    theta: Vec<f64>,
    seasonal_theta: Vec<f64>,
}

/// The log-likelihood and the AIC, AICc and BIC built on it, for a
/// fit with `k` estimated parameters (σ² included) on the differenced
/// series `w`.
///
/// Every method counts all of `w`, as R's `arima` does, so fits of
/// different orders on the same series can be compared. CSS uses the
/// conditional Gaussian likelihood at its `sigma2`. The other two use
/// the exact likelihood from the Kalman filter, which also carries the
/// `Σ ln F` term for the start-up variances.
fn information_criteria(
    method: ArimaMethod,
    w: &[f64],
    total_ar: &[f64],
    total_ma: &[f64],
    sigma2: f64,
    k: f64,
) -> (f64, f64, f64, f64) {
    let n = w.len() as f64;
    let constant = n * ((2.0 * std::f64::consts::PI).ln() + 1.0);
    let log_lik = match method {
        ArimaMethod::Css => -0.5 * (constant + n * sigma2.ln()),
        ArimaMethod::Mle | ArimaMethod::CssMle => {
            -0.5 * (constant + kalman::concentrated_neg_loglik(w, total_ar, total_ma))
        }
    };
    let aic = 2.0 * k - 2.0 * log_lik;
    let aicc = if n - k - 1.0 > 0.0 {
        aic + 2.0 * k * (k + 1.0) / (n - k - 1.0)
    } else {
        f64::INFINITY
    };
    let bic = n.ln() * k - 2.0 * log_lik;
    (log_lik, aic, aicc, bic)
}

/// How the intercept enters the likelihood behind [`standard_errors`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InterceptRole {
    /// The mean of the differenced series: a level when nothing is
    /// differenced, a drift otherwise.
    DifferencedMean,
    /// A level under the regressors, with nothing differenced.
    Level,
    /// Not estimated, or wiped out by differencing. It gets no standard
    /// error and stays out of the Hessian.
    Fixed,
}

/// Compute coefficient standard errors via the numerical Hessian of
/// the objective the fit minimised, evaluated at the optimum in the
/// *natural* parameter space (no PACF reparameterisation). The
/// inverse Hessian's diagonal gives `Var(θ̂)`; sqrt of those is the
/// reported SE.
///
/// The objective is the conditional sum-of-squares likelihood for
/// [`ArimaMethod::Css`] and the Kalman likelihood for the other two
/// methods. R's `arima` makes the same split for `var.coef`.
///
/// Returns NaN-filled SEs if the Hessian fails to be positive definite
/// — typically when the optimum sits near a stationarity boundary,
/// where the likelihood surface is flat and the finite-difference
/// Hessian is ill-conditioned.
///
/// `role` says how the intercept enters the likelihood. Getting it
/// wrong makes the likelihood flat in the intercept, which leaves the
/// Hessian singular and every standard error NaN.
#[allow(clippy::too_many_arguments)]
fn standard_errors(
    y: &[f64],
    predictors: &[&[f64]],
    role: InterceptRole,
    method: ArimaMethod,
    beta0: f64,
    beta: &[f64],
    phi: &[f64],
    seasonal_phi: &[f64],
    theta: &[f64],
    seasonal_theta: &[f64],
    d: usize,
    big_d: usize,
    mm: usize,
) -> ArimaSes {
    let k = beta.len();
    let p = phi.len();
    let big_p = seasonal_phi.len();
    let q = theta.len();
    let big_q = seasonal_theta.len();
    let total = 1 + k + p + big_p + q + big_q;

    // Pack natural-parameter vector.
    let mut x = Vec::with_capacity(total);
    x.push(beta0);
    x.extend_from_slice(beta);
    x.extend_from_slice(phi);
    x.extend_from_slice(seasonal_phi);
    x.extend_from_slice(theta);
    x.extend_from_slice(seasonal_theta);

    // Natural-space NLL: build (β₀, β, φ, Φ, θ, Θ) from `v`, compute
    // e = y − β₀ − β·X, difference, and run the Kalman concentrated
    // negative log-likelihood.
    let n = y.len();
    let nat_nll = |v: &[f64]| -> f64 {
        let beta0 = v[0];
        let beta = &v[1..1 + k];
        let phi = &v[1 + k..1 + k + p];
        let phi_s = &v[1 + k + p..1 + k + p + big_p];
        let theta = &v[1 + k + p + big_p..1 + k + p + big_p + q];
        let theta_s = &v[1 + k + p + big_p + q..];
        let level = if role == InterceptRole::DifferencedMean {
            0.0
        } else {
            beta0
        };
        let mut e = vec![0.0f64; n];
        for i in 0..n {
            e[i] = y[i] - level;
            for j in 0..k {
                e[i] -= beta[j] * predictors[j][i];
            }
        }
        let mut w_e = full_difference(&e, d, big_d, mm);
        if role == InterceptRole::DifferencedMean {
            for w in &mut w_e {
                *w -= beta0;
            }
        }
        let total_ar = convolve_ar(phi, phi_s, mm);
        let total_ma = convolve_ma(theta, theta_s, mm);
        // Differentiate the objective the fit minimised. The Kalman
        // likelihood has a non-zero gradient at a CSS optimum, and its
        // Hessian there need not be positive definite.
        if method == ArimaMethod::Css {
            let used = w_e.len().saturating_sub(total_ar.len());
            let sse = css_sse(&w_e, &total_ar, &total_ma);
            // The conditional Gaussian negative log-likelihood with σ²
            // profiled out, up to a constant.
            return 0.5 * used as f64 * (sse / used as f64).ln();
        }
        // The objective is −2 × the log-likelihood up to a constant.
        // Halve it, or every variance comes out half its size.
        0.5 * kalman::concentrated_neg_loglik(&w_e, &total_ar, &total_ma)
    };

    let spread = |cov: Option<Vec<f64>>, size: usize| -> Vec<f64> {
        match cov {
            Some(cov) => (0..size)
                .map(|i| {
                    let v = cov[i * size + i];
                    if v.is_finite() && v > 0.0 {
                        v.sqrt()
                    } else {
                        f64::NAN
                    }
                })
                .collect(),
            None => vec![f64::NAN; size],
        }
    };
    let ses_flat = if role == InterceptRole::Fixed {
        // Hold the intercept where it is and differentiate the rest.
        let rest = total - 1;
        let held = |v: &[f64]| -> f64 {
            let mut full = Vec::with_capacity(total);
            full.push(x[0]);
            full.extend_from_slice(v);
            nat_nll(&full)
        };
        let hessian = numerical_hessian(&held, &x[1..]);
        let mut ses = vec![f64::NAN];
        ses.extend(spread(crate::linalg::invert_spd(&hessian, rest, 0.0), rest));
        ses
    } else {
        let hessian = numerical_hessian(&nat_nll, &x);
        spread(crate::linalg::invert_spd(&hessian, total, 0.0), total)
    };

    let mut idx = 0;
    let intercept = ses_flat[idx];
    idx += 1;
    let beta_se: Vec<f64> = ses_flat[idx..idx + k].to_vec();
    idx += k;
    let phi_se: Vec<f64> = ses_flat[idx..idx + p].to_vec();
    idx += p;
    let seasonal_phi_se: Vec<f64> = ses_flat[idx..idx + big_p].to_vec();
    idx += big_p;
    let theta_se: Vec<f64> = ses_flat[idx..idx + q].to_vec();
    idx += q;
    let seasonal_theta_se: Vec<f64> = ses_flat[idx..idx + big_q].to_vec();

    ArimaSes {
        intercept,
        beta: beta_se,
        phi: phi_se,
        seasonal_phi: seasonal_phi_se,
        theta: theta_se,
        seasonal_theta: seasonal_theta_se,
    }
}

/// Numerical Hessian via four-point central differences. Diagonals use
/// the three-point central second-derivative stencil; off-diagonals use
/// the standard four-corner mixed-derivative stencil.
///
/// Step size is scaled per-coordinate so the relative resolution is
/// uniform across well-scaled and badly-scaled parameters.
fn numerical_hessian<F: Fn(&[f64]) -> f64>(f: &F, x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut hess = vec![0.0f64; n * n];
    let mut buf = x.to_vec();
    let fx = f(&buf);
    let h: Vec<f64> = x.iter().map(|&v| 1e-4 * (1.0 + v.abs())).collect();

    // Diagonals
    for i in 0..n {
        let orig = buf[i];
        buf[i] = orig + h[i];
        let f_pp = f(&buf);
        buf[i] = orig - h[i];
        let f_mm = f(&buf);
        buf[i] = orig;
        hess[i * n + i] = (f_pp - 2.0 * fx + f_mm) / (h[i] * h[i]);
    }

    // Off-diagonals (upper triangle, then mirror)
    for i in 0..n {
        for j in (i + 1)..n {
            let oi = buf[i];
            let oj = buf[j];
            buf[i] = oi + h[i];
            buf[j] = oj + h[j];
            let fpp = f(&buf);
            buf[j] = oj - h[j];
            let fpm = f(&buf);
            buf[i] = oi - h[i];
            let fmm = f(&buf);
            buf[j] = oj + h[j];
            let fmp = f(&buf);
            buf[i] = oi;
            buf[j] = oj;
            let v = (fpp - fpm - fmp + fmm) / (4.0 * h[i] * h[j]);
            hess[i * n + j] = v;
            hess[j * n + i] = v;
        }
    }

    hess
}

/// Whether any ARMA parameter, in the optimiser's unconstrained
/// coordinates, has run off to where its partial autocorrelation is
/// within 0.001 of ±1.
fn on_boundary(params: &[f64]) -> bool {
    params.iter().any(|&r| {
        transform::real_to_pacf(r).abs().partial_cmp(&0.999) != Some(std::cmp::Ordering::Less)
    })
}

/// L-BFGS for the Kalman MLE objective, with a Nelder-Mead fallback
/// when the gradient norm doesn't quite reach `grad_tol`. Both arms
/// converge to the same neighbourhood — strong-Wolfe L-BFGS lands
/// fast; if the surface has a near-zero-gradient ridge (ARMA
/// identifiability, etc.), NM picks up from L-BFGS's last iterate
/// and certifies completion via simplex-spread.
fn optimize_arima_mle<F: Fn(&[f64]) -> f64>(
    x0: &[f64],
    f: &F,
    pn: usize,
) -> Result<Vec<f64>, ArimaError> {
    let lbfgs_max = 200 + 50 * pn;
    let nm_max = 2_000 + 200 * pn;
    let (x_lbfgs, _f_lb, lb_ok) = lbfgs::minimize(x0, f, lbfgs_max, 1e-6);
    if lb_ok {
        return Ok(x_lbfgs);
    }
    let (x_nm, _f_nm, nm_ok) = nelder_mead::minimize(&x_lbfgs, f, nm_max, 1e-8);
    if !nm_ok {
        return Err(ArimaError::OptimizationFailed {
            iters: lbfgs_max + nm_max,
        });
    }
    Ok(x_nm)
}

/// Variant of [`optimize_arima_mle`] that uses an *analytic*
/// gradient via [`lbfgs::minimize_with_grad`]. The gradient closure
/// `fg` must return `(NLL, ∇NLL)` at the input point; in the ARIMA
/// MLE path that's the hand-derived Kalman gradient pre-chained
/// through the PACF reparameterisation and convolution.
fn optimize_arima_mle_with_grad<F, FG>(
    x0: &[f64],
    f: &F,
    fg: &FG,
    pn: usize,
) -> Result<Vec<f64>, ArimaError>
where
    F: Fn(&[f64]) -> f64,
    FG: Fn(&[f64]) -> (f64, Vec<f64>),
{
    let lbfgs_max = 200 + 50 * pn;
    let nm_max = 2_000 + 200 * pn;
    // Analytic gradient is exact up to the cheap finite-difference
    // chain through `pacf → total_poly`. 1e-5 is ample parameter
    // precision — going tighter just triggers spurious NM fall-backs
    // when the gradient noise floor is hit, which is several ms per
    // fit. (The CSS-ML path is particularly prone: starting from the
    // CSS seed already near the optimum, the gradient is tiny.)
    let (x_lbfgs, _f_lb, lb_ok) = lbfgs::minimize_with_grad(x0, f, fg, lbfgs_max, 1e-5);
    if lb_ok {
        return Ok(x_lbfgs);
    }
    let (x_nm, _f_nm, nm_ok) = nelder_mead::minimize(&x_lbfgs, f, nm_max, 1e-8);
    if !nm_ok {
        return Err(ArimaError::OptimizationFailed {
            iters: lbfgs_max + nm_max,
        });
    }
    Ok(x_nm)
}

/// PACF-space parameter vector → (total_ar, total_ma) for use as
/// Kalman state-space inputs. Same chain the MLE objective runs;
/// pulled out so the analytic-gradient code can finite-difference
/// it (cheap polynomial path) and feed the resulting per-parameter
/// `∂(T, R)` sensitivities into the analytic Kalman gradient.
fn pacf_x_to_total_poly(
    x: &[f64],
    p: usize,
    big_p: usize,
    q: usize,
    big_q: usize,
    m: usize,
) -> (Vec<f64>, Vec<f64>) {
    let (phi, phi_s, theta, theta_s) = unpack_full(x, p, big_p, q, big_q);
    let total_ar = convolve_ar(&phi, &phi_s, m);
    let total_ma = convolve_ma(&theta, &theta_s, m);
    (total_ar, total_ma)
}

/// Compute the MLE objective and its analytic gradient at `x`
/// (PACF-space parameters, no predictor coefficients).
///
/// The Kalman ∂NLL/∂(T, R) part is hand-derived (Koopman-style
/// forward sensitivity propagation through the filter). The chain
/// rule from PACF-space parameters down to `(T, R)` runs through
/// `pacf_to_*_poly` (Durbin-Levinson) and `convolve_*` — both
/// cheap polynomial maps. We finite-difference *that* chain (free
/// in comparison to a Kalman pass) and feed the resulting
/// `∂(T, R)/∂x_i` directions into the analytic Kalman gradient.
fn mle_value_and_grad(
    x: &[f64],
    w: &[f64],
    p: usize,
    big_p: usize,
    q: usize,
    big_q: usize,
    m: usize,
) -> (f64, Vec<f64>) {
    let n_pacf = x.len();
    let (total_ar, total_ma) = pacf_x_to_total_poly(x, p, big_p, q, big_q, m);
    if n_pacf == 0 {
        return (
            kalman::concentrated_neg_loglik(w, &total_ar, &total_ma),
            Vec::new(),
        );
    }
    let total_ar_len = total_ar.len();
    let total_ma_len = total_ma.len();
    let r = total_ar_len.max(total_ma_len + 1).max(1);

    // ∂T column 0 and full ∂R per parameter, via central differences
    // on the cheap pacf→poly chain. The Kalman primitive exploits the
    // column-0 sparsity of ∂T to keep the per-step sensitivity update
    // at O(r²) — only the unavoidable `T · ∂P_upd · Tᵀ` stays O(r³).
    let h = 1e-6f64;
    let mut dt_col0_stack: Vec<Vec<f64>> = vec![vec![0.0; r]; n_pacf];
    let mut dr_stack: Vec<Vec<f64>> = vec![vec![0.0; r]; n_pacf];
    let mut x_buf = x.to_vec();
    for i in 0..n_pacf {
        let orig = x_buf[i];
        let step = h * (1.0 + orig.abs());
        x_buf[i] = orig + step;
        let (tar_p, tma_p) = pacf_x_to_total_poly(&x_buf, p, big_p, q, big_q, m);
        x_buf[i] = orig - step;
        let (tar_m, tma_m) = pacf_x_to_total_poly(&x_buf, p, big_p, q, big_q, m);
        x_buf[i] = orig;
        let inv_2h = 1.0 / (2.0 * step);
        for k in 0..total_ar_len.min(r) {
            dt_col0_stack[i][k] = (tar_p[k] - tar_m[k]) * inv_2h;
        }
        for k in 0..total_ma_len.min(r.saturating_sub(1)) {
            dr_stack[i][k + 1] = (tma_p[k] - tma_m[k]) * inv_2h;
        }
    }

    kalman::concentrated_nll_and_grad_with_stacks(
        w,
        &total_ar,
        &total_ma,
        &dt_col0_stack,
        &dr_stack,
    )
}

fn hannan_rissanen_seed(w: &[f64], p: usize, q: usize) -> Result<(Vec<f64>, Vec<f64>), ArimaError> {
    if p == 0 && q == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let n = w.len();
    let pure_ar = q == 0;

    if pure_ar {
        let phi = ols_ar(w, p)?;
        return Ok((phi, Vec::new()));
    }

    // Step 1: high-order AR for innovation estimates.
    let k = (p + q + 2).max(((n as f64).ln() as usize).max(p + q + 1));
    let k = k.min(n / 2).max(p + q + 1);
    if k >= n {
        return Ok((vec![0.0; p], vec![0.0; q]));
    }
    let ar_long = ols_ar(w, k).unwrap_or_else(|_| vec![0.0; k]);

    // Compute residuals from the long AR.
    let mut eps_hat = vec![0.0f64; n];
    for t in k..n {
        let mut e = w[t];
        for i in 0..k {
            e -= ar_long[i] * w[t - 1 - i];
        }
        eps_hat[t] = e;
    }

    // Step 2: regress w_t on [w_{t-1..t-p}, ε̂_{t-1..t-q}].
    let start = k.max(p).max(q);
    if start >= n {
        return Ok((vec![0.0; p], vec![0.0; q]));
    }
    let rows = n - start;
    let cols = p + q;
    let mut x = vec![0.0f64; rows * cols];
    let mut y = vec![0.0f64; rows];
    for (r, t) in (start..n).enumerate() {
        y[r] = w[t];
        for i in 0..p {
            x[r * cols + i] = w[t - 1 - i];
        }
        for i in 0..q {
            x[r * cols + p + i] = eps_hat[t - 1 - i];
        }
    }
    let beta = solve_rows(&x, &y, rows, cols).unwrap_or_else(|| vec![0.0; cols]);
    let mut phi = beta[..p].to_vec();
    let mut theta = beta[p..p + q].to_vec();

    // Clamp seed to stationary / invertible region if needed by lightly
    // shrinking. The optimiser handles fine-tuning.
    shrink_to_stationary(&mut phi);
    shrink_to_stationary(&mut theta);
    Ok((phi, theta))
}

/// Least-squares coefficients for a row-major `rows × cols` design.
/// `None` if its columns are linearly dependent.
fn solve_rows(x: &[f64], y: &[f64], rows: usize, cols: usize) -> Option<Vec<f64>> {
    debug_assert_eq!(x.len(), rows * cols);
    let columns = (0..cols)
        .map(|c| (0..rows).map(|r| x[r * cols + c]).collect())
        .collect();
    crate::linalg::least_squares(columns, y.to_vec()).map(|fit| fit.beta)
}

fn ols_ar(w: &[f64], p: usize) -> Result<Vec<f64>, ArimaError> {
    if p == 0 {
        return Ok(Vec::new());
    }
    let n = w.len();
    if n <= p {
        return Ok(vec![0.0; p]);
    }
    let rows = n - p;
    let mut x = vec![0.0f64; rows * p];
    let mut y = vec![0.0f64; rows];
    for (r, t) in (p..n).enumerate() {
        y[r] = w[t];
        for i in 0..p {
            x[r * p + i] = w[t - 1 - i];
        }
    }
    Ok(solve_rows(&x, &y, rows, p).unwrap_or_else(|| vec![0.0; p]))
}

/// If the PACF representation has any |pacf| ≥ 1, shrink the polynomial
/// coefficients uniformly until stable. Cheap and safe.
fn shrink_to_stationary(c: &mut [f64]) {
    if c.is_empty() {
        return;
    }
    let mut iter = 0;
    while iter < 20 {
        let pacf = transform::ar_poly_to_pacf(c);
        if pacf.iter().all(|&p| p.abs() < 0.999) {
            return;
        }
        for v in c.iter_mut() {
            *v *= 0.8;
        }
        iter += 1;
    }
}

#[cfg(test)]
mod tests;
