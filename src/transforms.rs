//! Per-element transforms over `&[f64]`.
//!
//! Standardisation / scaling helpers that consume a slice and produce a
//! `Vec<f64>` of the same length. All aggregates (mean, std, min, max)
//! are computed over the finite entries; `NaN` inputs propagate to the
//! corresponding output positions, but do not contaminate the
//! aggregates themselves.
//!
//! `center`, `z_score`, and `min_max_scale` dispatch through hand-rolled
//! `core::arch` intrinsics for runtime SIMD acceleration: AVX2 + FMA on
//! x86_64 (gated on CPUID detection), NEON on aarch64, scalar fallback
//! elsewhere. `box_cox` is scalar — its transcendental kernel
//! (`ln` / `powf`) has no SIMD analogue in `core::arch`.
//!
//! Edge cases:
//!
//! - Empty input → empty output (no error).
//! - Constant input (or all-NaN aggregate) → an all-zero output for
//!   `z_score` and `min_max_scale`. `NaN` positions still propagate.
//! - `box_cox` is the only transform here that can fail: it requires
//!   strictly positive finite values and returns
//!   [`BoxCoxError::NonPositive`] otherwise.

use crate::error::BoxCoxError;

/// Subtract the (finite-entry) mean from every value.
///
/// `NaN` inputs propagate to the same positions in the output. An
/// all-NaN input is treated as having a mean of zero.
pub fn center(y: &[f64]) -> Vec<f64> {
    simd_impl::center(y)
}

/// Z-score normalisation: `(x - mean) / std` with sample standard
/// deviation (ddof = 1).
///
/// Aggregates are computed over the finite entries; `NaN` inputs
/// propagate. Constant inputs (and inputs with fewer than two finite
/// entries) produce an all-zero output at finite positions.
pub fn z_score(y: &[f64]) -> Vec<f64> {
    simd_impl::z_score(y)
}

/// Min-max rescaling into `[0, 1]`: `(x - min) / (max - min)`.
///
/// Aggregates are computed over the finite entries; `NaN` inputs
/// propagate. Constant inputs produce an all-zero output at finite
/// positions.
pub fn min_max_scale(y: &[f64]) -> Vec<f64> {
    simd_impl::min_max_scale(y)
}

/// Z-score (standard) scaler: subtracts mean, divides by sample
/// standard deviation (ddof = 1, matching R's `scale()`).
///
/// Use this when you need to apply the *same* scaling to multiple
/// series — typical ML train/test split or threading a forecast back
/// through `inverse_transform` to recover original units. For a
/// one-shot call, the free [`z_score`] function is shorter.
///
/// ```ignore
/// let s = StandardScaler::fit(&y_train);
/// let z_train = s.transform(&y_train);
/// let z_test  = s.transform(&y_test);
/// // … model on z_train, forecast z_hat …
/// let y_hat   = s.inverse_transform(&z_hat);
/// ```
///
/// `fit` on empty or all-NaN input produces a degenerate scaler with
/// `mean = std_dev = 0`; `transform` then maps every finite value to
/// 0, matching the free-function behaviour.
#[derive(Debug, Clone, Copy)]
pub struct StandardScaler {
    mean: f64,
    std_dev: f64,
}

impl StandardScaler {
    /// Compute mean + sample SD (ddof = 1) over the finite entries.
    pub fn fit(y: &[f64]) -> Self {
        let (mean, std_dev) = simd_impl::mean_std(y);
        Self { mean, std_dev }
    }

    /// Apply `(y − mean) / std_dev`. When `std_dev == 0`, all finite
    /// entries collapse to 0 (NaNs propagate).
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        let inv = if self.std_dev == 0.0 { 0.0 } else { 1.0 / self.std_dev };
        simd_impl::affine(y, self.mean, inv)
    }

    /// Undo the forward transform: `z · std_dev + mean`. When
    /// `std_dev == 0`, every finite `z` maps to `mean` (the forward
    /// step was lossy) and NaNs propagate.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        if self.std_dev == 0.0 {
            let m = self.mean;
            return z
                .iter()
                .map(|&v| if v.is_nan() { f64::NAN } else { m })
                .collect();
        }
        simd_impl::mul_add(z, self.std_dev, self.mean)
    }

    /// Fitted mean.
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }
    /// Fitted sample standard deviation (ddof = 1).
    #[inline]
    pub fn std_dev(&self) -> f64 {
        self.std_dev
    }
}

/// Min-max scaler: maps `[min, max]` from the training data into
/// `[0, 1]`. Parallels [`StandardScaler`] in shape.
///
/// ```ignore
/// let s = MinMaxScaler::fit(&y_train);
/// let z_train = s.transform(&y_train);
/// let z_test  = s.transform(&y_test);     // may fall outside [0, 1]
/// let y_hat   = s.inverse_transform(&z_hat);
/// ```
///
/// Test-time inputs that lie outside the fitted range produce outputs
/// outside `[0, 1]` — that's the standard contract (sklearn behaves the
/// same; the scaler is not a clamp). `fit` on empty / all-NaN input
/// produces a degenerate scaler with `min = max = 0`, and `transform`
/// maps every finite value to 0.
#[derive(Debug, Clone, Copy)]
pub struct MinMaxScaler {
    min: f64,
    max: f64,
}

impl MinMaxScaler {
    /// Compute min + max over the finite entries.
    pub fn fit(y: &[f64]) -> Self {
        let (min, max) = simd_impl::finite_extrema(y);
        Self { min, max }
    }

    /// Apply `(y − min) / (max − min)`. Constant fits (`max == min`)
    /// collapse every finite value to 0.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        let range = self.max - self.min;
        let inv = if range == 0.0 { 0.0 } else { 1.0 / range };
        simd_impl::affine(y, self.min, inv)
    }

    /// Undo: `z · (max − min) + min`. Constant fits return `min` for
    /// every finite `z`; NaNs propagate.
    pub fn inverse_transform(&self, z: &[f64]) -> Vec<f64> {
        let range = self.max - self.min;
        if range == 0.0 {
            let m = self.min;
            return z
                .iter()
                .map(|&v| if v.is_nan() { f64::NAN } else { m })
                .collect();
        }
        simd_impl::mul_add(z, range, self.min)
    }

    /// Fitted minimum.
    #[inline]
    pub fn min(&self) -> f64 {
        self.min
    }
    /// Fitted maximum.
    #[inline]
    pub fn max(&self) -> f64 {
        self.max
    }
}

/// Inverse Box-Cox: given `y = box_cox(x, λ)`, recover `x`.
///
/// ```text
/// x = (1 + λ·y)^(1/λ)   when λ ≠ 0
/// x = exp(y)            when λ = 0
/// ```
///
/// `NaN` entries propagate. Returns [`BoxCoxError::NonInvertible`] when
/// any finite `y` violates `1 + λ·y > 0` (the transform clamps to a
/// half-line that excludes those values).
pub fn inv_box_cox(y: &[f64], lmbda: f64) -> Result<Vec<f64>, BoxCoxError> {
    if lmbda == 0.0 {
        return Ok(y.iter().map(|&v| v.exp()).collect());
    }
    let inv = 1.0 / lmbda;
    let mut out = Vec::with_capacity(y.len());
    for &v in y {
        if v.is_nan() {
            out.push(f64::NAN);
            continue;
        }
        let z = 1.0 + lmbda * v;
        if !v.is_infinite() && z <= 0.0 {
            return Err(BoxCoxError::NonInvertible { value: v, lambda: lmbda });
        }
        out.push(z.powf(inv));
    }
    Ok(out)
}

/// Specification for `box_cox`'s λ parameter — either a fixed numeric
/// value or one of the supported automatic-estimation methods.
///
/// The `box_cox` function accepts anything `impl Into<Lambda>`, and a
/// blanket `From<f64>` conversion is provided, so plain literals work
/// out of the box:
///
/// ```ignore
/// box_cox(&y, 0.5)?;                             // fixed λ
/// box_cox(&y, Lambda::Mle)?;                     // auto, MLE
/// box_cox(&y, Lambda::Pearsonr)?;                // auto, Q-Q robust
/// box_cox(&y, Lambda::Guerrero { period: 12 })?; // auto, R-style
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Lambda {
    /// Use the caller-supplied λ verbatim.
    Fixed(f64),
    /// Maximum-likelihood estimate under a Gaussian model for the
    /// transformed series. Matches `scipy.stats.boxcox(x)` and R
    /// `forecast::BoxCox.lambda(method = "loglik")`.
    Mle,
    /// Maximise the Pearson correlation between the *sorted*
    /// transformed values and the corresponding theoretical normal
    /// quantiles. Matches `scipy.stats.boxcox_normmax(x,
    /// method = "pearsonr")`. Rank-based, so more robust to outliers
    /// than `Mle`.
    Pearsonr,
    /// Guerrero (1993) variance-stabilisation criterion: minimise the
    /// coefficient of variation of `σ_b / μ_b^(1−λ)` across consecutive
    /// cycles of length `period`. Matches R
    /// `forecast::BoxCox.lambda(method = "guerrero")`. The canonical
    /// choice for forecasting workflows with seasonal data.
    Guerrero { period: usize },
}

impl From<f64> for Lambda {
    #[inline]
    fn from(v: f64) -> Self {
        Lambda::Fixed(v)
    }
}

/// Result of [`box_cox`]: the transformed series and the λ that was
/// used. The λ is always returned (even when the caller supplied one
/// explicitly) so the same value can be threaded into [`inv_box_cox`]
/// for the back-transformation without bookkeeping.
#[derive(Debug, Clone)]
pub struct BoxCoxOutput {
    /// Box-Cox-transformed series, same length as the input.
    pub transformed: Vec<f64>,
    /// The λ value that was applied — either the caller's fixed input
    /// or the estimator's output.
    pub lambda: f64,
}

/// A Box-Cox transformer that owns its λ.
///
/// Use when you need to apply the *same* transform to multiple series
/// (train/test split, multiple sub-cohorts, etc.) or thread the
/// forward/inverse pair through a forecasting pipeline. For one-shot
/// "transform this single series" use the free [`box_cox`] function
/// instead — it's a thin wrapper around `BoxCox::fit` + `transform`.
///
/// ```ignore
/// // Auto-estimate λ from training data, then apply to test data:
/// let bc = BoxCox::fit(&y_train, Lambda::Guerrero { period: 12 })?;
/// let z_train = bc.transform(&y_train)?;
/// let z_test  = bc.transform(&y_test)?;
/// // …model on z_train, forecast z_hat…
/// let y_hat = bc.inverse_transform(&z_hat)?;
/// ```
#[derive(Debug, Clone, Copy)]
pub struct BoxCox {
    lambda: f64,
}

impl BoxCox {
    /// Construct from a known λ. No data required.
    #[inline]
    pub fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Fit a `BoxCox` to `y` using the supplied [`Lambda`] (or a fixed
    /// numeric λ via `From<f64>`). For `Lambda::Fixed(v)` this is
    /// equivalent to [`BoxCox::new(v)`] and doesn't actually look at the
    /// data; for the estimator variants (`Mle`, `Pearsonr`, `Guerrero`)
    /// `y` is consumed to recover λ.
    pub fn fit(y: &[f64], lambda: impl Into<Lambda>) -> Result<Self, BoxCoxError> {
        let lmbda = match lambda.into() {
            Lambda::Fixed(v) => v,
            Lambda::Mle => lambda_mle(y)?,
            Lambda::Pearsonr => lambda_pearsonr(y)?,
            Lambda::Guerrero { period } => lambda_guerrero(y, period)?,
        };
        Ok(Self { lambda: lmbda })
    }

    /// The fitted λ.
    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Apply the forward transform with the stored λ.
    pub fn transform(&self, y: &[f64]) -> Result<Vec<f64>, BoxCoxError> {
        box_cox_apply(y, self.lambda)
    }

    /// Invert the transform with the stored λ.
    pub fn inverse_transform(&self, y: &[f64]) -> Result<Vec<f64>, BoxCoxError> {
        inv_box_cox(y, self.lambda)
    }
}

/// Maximum-likelihood λ under the Gaussian transformed-series model
/// (the `scipy.stats.boxcox` objective):
///
/// ```text
/// L(λ) = -n/2 · ln σ²(λ) + (λ − 1) · Σ ln x_i.
/// ```
///
/// Internal helper for [`Lambda::Mle`].
fn lambda_mle(y: &[f64]) -> Result<f64, BoxCoxError> {
    let mut min_finite = f64::INFINITY;
    let mut log_sum = 0.0;
    let mut n_finite = 0usize;
    for &v in y {
        if v.is_finite() {
            if v < min_finite {
                min_finite = v;
            }
            log_sum += v.ln();
            n_finite += 1;
        }
    }
    if min_finite.is_finite() && !(min_finite > 0.0) {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    if n_finite < 2 {
        return Err(BoxCoxError::TooFewObservations {
            n: n_finite,
            min: 2,
        });
    }
    let nf = n_finite as f64;
    let neg_loglik = |lmbda: f64| -> f64 {
        // Transformed values over the finite entries.
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for &v in y {
            if !v.is_finite() {
                continue;
            }
            let t = if lmbda == 0.0 {
                v.ln()
            } else {
                (v.powf(lmbda) - 1.0) / lmbda
            };
            sum += t;
            sum_sq += t * t;
        }
        let mean = sum / nf;
        let var = (sum_sq / nf) - mean * mean;
        if var <= 0.0 {
            return f64::INFINITY;
        }
        0.5 * nf * var.ln() - (lmbda - 1.0) * log_sum
    };
    Ok(golden_section_minimize(&neg_loglik, -2.0, 2.0, 1e-8, 200))
}

/// Pearson Q-Q-correlation λ. Internal helper for [`Lambda::Pearsonr`].
fn lambda_pearsonr(y: &[f64]) -> Result<f64, BoxCoxError> {
    let mut min_finite = f64::INFINITY;
    let mut n_finite = 0usize;
    for &v in y {
        if v.is_finite() {
            if v < min_finite {
                min_finite = v;
            }
            n_finite += 1;
        }
    }
    if min_finite.is_finite() && !(min_finite > 0.0) {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    if n_finite < 4 {
        return Err(BoxCoxError::TooFewObservations {
            n: n_finite,
            min: 4,
        });
    }
    let n = n_finite;
    // Theoretical normal quantiles at Blom's plotting positions
    // `(i − 0.375) / (n + 0.25)`. scipy uses the same.
    let q: Vec<f64> = (1..=n)
        .map(|i| inv_phi((i as f64 - 0.375) / (n as f64 + 0.25)))
        .collect();
    let q_mean: f64 = q.iter().sum::<f64>() / n as f64;
    let q_centered: Vec<f64> = q.iter().map(|v| v - q_mean).collect();
    let q_ss_sqrt: f64 = q_centered.iter().map(|v| v * v).sum::<f64>().sqrt();
    if q_ss_sqrt <= 0.0 {
        return Err(BoxCoxError::TooFewObservations { n, min: 4 });
    }
    // Pre-allocate the transformed-and-sorted buffer once.
    let neg_corr = |lmbda: f64| -> f64 {
        let mut z: Vec<f64> = Vec::with_capacity(n);
        for &v in y {
            if !v.is_finite() {
                continue;
            }
            let t = if lmbda == 0.0 {
                v.ln()
            } else {
                (v.powf(lmbda) - 1.0) / lmbda
            };
            if !t.is_finite() {
                return f64::INFINITY;
            }
            z.push(t);
        }
        z.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let z_mean: f64 = z.iter().sum::<f64>() / n as f64;
        let mut num = 0.0;
        let mut z_ss = 0.0;
        for i in 0..n {
            let zc = z[i] - z_mean;
            num += zc * q_centered[i];
            z_ss += zc * zc;
        }
        let z_ss_sqrt = z_ss.sqrt();
        if z_ss_sqrt <= 0.0 {
            return f64::INFINITY;
        }
        // We minimise; maximising r means minimising −r.
        -(num / (z_ss_sqrt * q_ss_sqrt))
    };
    Ok(golden_section_minimize(&neg_corr, -2.0, 2.0, 1e-8, 200))
}

/// Inverse standard-normal CDF via Acklam's algorithm (~1.15e-9
/// accuracy). Private to this module; the same rational approximation
/// lives in `tsa::arima` for prediction intervals.
fn inv_phi(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    let p_low = 0.02425;
    let p_high = 1.0 - p_low;
    if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Guerrero (1993) variance-stabilisation λ. Internal helper for
/// [`Lambda::Guerrero`].
fn lambda_guerrero(y: &[f64], period: usize) -> Result<f64, BoxCoxError> {
    if period < 2 {
        return Err(BoxCoxError::InvalidPeriod(period));
    }
    let n_blocks = y.len() / period;
    if n_blocks < 2 {
        return Err(BoxCoxError::TooFewObservations {
            n: y.len(),
            min: 2 * period,
        });
    }
    let mut min_finite = f64::INFINITY;
    for &v in &y[..n_blocks * period] {
        if v.is_finite() && v < min_finite {
            min_finite = v;
        }
    }
    if min_finite.is_finite() && !(min_finite > 0.0) {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    // Pre-compute per-block means and sample standard deviations.
    let mut means = Vec::with_capacity(n_blocks);
    let mut sds = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let block = &y[b * period..(b + 1) * period];
        let mean: f64 = block.iter().sum::<f64>() / period as f64;
        let var: f64 = block
            .iter()
            .map(|v| (v - mean).powi(2))
            .sum::<f64>()
            / (period as f64 - 1.0);
        means.push(mean);
        sds.push(var.sqrt());
    }
    let n_b = n_blocks as f64;
    let criterion = |lmbda: f64| -> f64 {
        let mut ratios = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let denom = means[b].powf(1.0 - lmbda);
            if denom <= 0.0 || !denom.is_finite() {
                return f64::INFINITY;
            }
            ratios.push(sds[b] / denom);
        }
        let mean_r: f64 = ratios.iter().sum::<f64>() / n_b;
        if mean_r == 0.0 {
            return f64::INFINITY;
        }
        let var_r: f64 = ratios
            .iter()
            .map(|v| (v - mean_r).powi(2))
            .sum::<f64>()
            / (n_b - 1.0);
        var_r.sqrt() / mean_r.abs()
    };
    Ok(golden_section_minimize(&criterion, -1.0, 2.0, 1e-8, 200))
}

/// Golden-section minimum search on a unimodal `f` over `[a, b]`.
fn golden_section_minimize<F: Fn(f64) -> f64>(
    f: &F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> f64 {
    // Resphi = 2 - φ = (3 - √5) / 2.
    const RESPHI: f64 = 0.381_966_011_250_105_2;
    let mut x1 = a + RESPHI * (b - a);
    let mut x2 = b - RESPHI * (b - a);
    let mut f1 = f(x1);
    let mut f2 = f(x2);
    for _ in 0..max_iter {
        if (b - a).abs() < tol {
            break;
        }
        if f1 < f2 {
            b = x2;
            x2 = x1;
            f2 = f1;
            x1 = a + RESPHI * (b - a);
            f1 = f(x1);
        } else {
            a = x1;
            x1 = x2;
            f1 = f2;
            x2 = b - RESPHI * (b - a);
            f2 = f(x2);
        }
    }
    if f1 < f2 {
        x1
    } else {
        x2
    }
}

/// Box-Cox power transformation.
///
/// ```text
/// (x^λ − 1) / λ   when λ ≠ 0
/// ln(x)           when λ = 0
/// ```
///
/// The second argument can be either a numeric λ (via the `From<f64>`
/// conversion) or a [`Lambda`] enum variant that selects an automatic
/// estimator:
///
/// ```ignore
/// box_cox(&y, 0.5)?;                                    // fixed
/// box_cox(&y, Lambda::Mle)?;                            // MLE
/// box_cox(&y, Lambda::Pearsonr)?;                       // Q-Q (robust)
/// box_cox(&y, Lambda::Guerrero { period: 12 })?;        // R-style
/// ```
///
/// Returns a [`BoxCoxOutput`] carrying both the transformed series and
/// the λ that was applied. The λ is needed by [`inv_box_cox`] to
/// reverse the transformation, so it's always returned — even when the
/// caller supplied a fixed value (in which case `out.lambda` simply
/// echoes the input).
///
/// Requires every finite input to be strictly positive. `NaN` entries
/// propagate to the output unchanged; `+∞` is treated as finite for
/// propagation purposes but never satisfies the positivity check on
/// its own (only finite values gate the check).
pub fn box_cox(y: &[f64], lambda: impl Into<Lambda>) -> Result<BoxCoxOutput, BoxCoxError> {
    let bc = BoxCox::fit(y, lambda)?;
    let transformed = bc.transform(y)?;
    Ok(BoxCoxOutput {
        transformed,
        lambda: bc.lambda(),
    })
}

/// Apply Box-Cox with a known λ. Internal helper — public callers go
/// through [`box_cox`].
fn box_cox_apply(y: &[f64], lmbda: f64) -> Result<Vec<f64>, BoxCoxError> {
    let mut min_finite = f64::INFINITY;
    for &v in y {
        if v.is_finite() && v < min_finite {
            min_finite = v;
        }
    }
    if min_finite.is_finite() && !(min_finite > 0.0) {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }

    if lmbda == 0.0 {
        Ok(y.iter().map(|&v| v.ln()).collect())
    } else {
        let inv = 1.0 / lmbda;
        Ok(y.iter().map(|&v| (v.powf(lmbda) - 1.0) * inv).collect())
    }
}

// ============================================================================
// Scalar reference implementations.
//
// Kept private and compiled only under `cfg(test)`: they exist solely as
// an oracle for the SIMD parity tests below. External callers always go
// through the public functions, which dispatch to the `core::arch`
// SIMD kernels.
// ============================================================================

#[cfg(test)]
mod scalar {
    fn finite_mean(y: &[f64]) -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for &v in y {
            if v.is_finite() {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f64
        }
    }

    /// Sample standard deviation (ddof = 1) over the finite entries.
    /// Returns `0.0` when fewer than two finite entries are present.
    fn finite_std_ddof1(y: &[f64], mean: f64) -> f64 {
        let mut sum_sq = 0.0;
        let mut count = 0usize;
        for &v in y {
            if v.is_finite() {
                let d = v - mean;
                sum_sq += d * d;
                count += 1;
            }
        }
        if count < 2 {
            0.0
        } else {
            (sum_sq / (count - 1) as f64).sqrt()
        }
    }

    fn finite_min_max(y: &[f64]) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut any = false;
        for &v in y {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                any = true;
            }
        }
        if any {
            (lo, hi)
        } else {
            (0.0, 0.0)
        }
    }

    pub(super) fn center(y: &[f64]) -> Vec<f64> {
        let mean = finite_mean(y);
        y.iter().map(|&v| v - mean).collect()
    }

    pub(super) fn z_score(y: &[f64]) -> Vec<f64> {
        let mean = finite_mean(y);
        let std = finite_std_ddof1(y, mean);
        if std == 0.0 {
            y.iter().map(|&v| (v - mean) * 0.0).collect()
        } else {
            y.iter().map(|&v| (v - mean) / std).collect()
        }
    }

    pub(super) fn min_max_scale(y: &[f64]) -> Vec<f64> {
        let (lo, hi) = finite_min_max(y);
        let range = hi - lo;
        if range == 0.0 {
            y.iter().map(|&v| (v - lo) * 0.0).collect()
        } else {
            y.iter().map(|&v| (v - lo) / range).collect()
        }
    }
}

// ============================================================================
// SIMD kernels — hand-rolled `core::arch` intrinsics with runtime dispatch.
//
//   x86_64 → AVX2 + FMA (4 f64 lanes), gated on runtime CPUID detection.
//   aarch64 → NEON       (2 f64 lanes), baseline on tier-1 aarch64 targets.
//   elsewhere → scalar fallback.
//
// The kernels preserve the scalar contracts: NaN inputs propagate to the
// same output positions, aggregates are computed over the finite entries
// only, and degenerate inputs (empty / constant / fewer than two finite
// values) produce the same zeros-or-NaN pattern as the scalar path.
// ============================================================================

mod simd_impl {
    // ── Public entry points ─────────────────────────────────────────────

    pub(super) fn center(y: &[f64]) -> Vec<f64> {
        let (sum, cnt) = finite_sum_count(y);
        let mean = if cnt == 0 { 0.0 } else { sum / cnt as f64 };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, mean, 1.0);
        out
    }

    pub(super) fn z_score(y: &[f64]) -> Vec<f64> {
        let (mean, std) = mean_std(y);
        // std == 0 → multiplying by 0 inside `affine_into` preserves NaN
        // (NaN * 0 = NaN) and zeros every finite position — the same as
        // the scalar `(v - mean) * 0.0` contract.
        let inv = if std == 0.0 { 0.0 } else { 1.0 / std };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, mean, inv);
        out
    }

    pub(super) fn min_max_scale(y: &[f64]) -> Vec<f64> {
        let (lo, hi) = finite_extrema(y);
        let range = hi - lo;
        let inv = if range == 0.0 { 0.0 } else { 1.0 / range };
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, lo, inv);
        out
    }

    /// `(y − c) · k` per element — used by `StandardScaler` and
    /// `MinMaxScaler` for the forward direction.
    pub(super) fn affine(y: &[f64], c: f64, k: f64) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        affine_into(y, &mut out, c, k);
        out
    }

    /// `y · k + c` per element — used by the scaler `inverse_transform`
    /// methods to undo a previously-applied affine.
    pub(super) fn mul_add(y: &[f64], k: f64, c: f64) -> Vec<f64> {
        let mut out = vec![0.0; y.len()];
        mul_add_into(y, &mut out, k, c);
        out
    }

    /// Fit-time mean + sample SD (ddof = 1) over the finite entries.
    /// Used by `StandardScaler::fit`. Returns `(mean, std)`; either may
    /// be `0.0` for degenerate inputs (empty / single finite value).
    pub(super) fn mean_std(y: &[f64]) -> (f64, f64) {
        let (sum, cnt) = finite_sum_count(y);
        let mean = if cnt == 0 { 0.0 } else { sum / cnt as f64 };
        let std = if cnt < 2 {
            0.0
        } else {
            (finite_sum_sq(y, mean) / (cnt - 1) as f64).sqrt()
        };
        (mean, std)
    }

    /// Fit-time min + max over the finite entries. Returns `(0.0, 0.0)`
    /// when no finite value is present.
    pub(super) fn finite_extrema(y: &[f64]) -> (f64, f64) {
        finite_min_max(y)
    }

    // ── Dispatch layer ──────────────────────────────────────────────────

    fn finite_sum_count(y: &[f64]) -> (f64, usize) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: feature gate verified at runtime.
            return unsafe { x86::finite_sum_count_avx2(y) };
        }
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on tier-1 aarch64 targets.
        return unsafe { arm::finite_sum_count_neon(y) };
        #[allow(unreachable_code)]
        scalar::finite_sum_count(y)
    }

    fn finite_sum_sq(y: &[f64], mean: f64) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { x86::finite_sum_sq_avx2(y, mean) };
        }
        #[cfg(target_arch = "aarch64")]
        return unsafe { arm::finite_sum_sq_neon(y, mean) };
        #[allow(unreachable_code)]
        scalar::finite_sum_sq(y, mean)
    }

    fn finite_min_max(y: &[f64]) -> (f64, f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            return unsafe { x86::finite_min_max_avx2(y) };
        }
        #[cfg(target_arch = "aarch64")]
        return unsafe { arm::finite_min_max_neon(y) };
        #[allow(unreachable_code)]
        scalar::finite_min_max(y)
    }

    fn affine_into(y: &[f64], out: &mut [f64], c: f64, k: f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe { x86::affine_into_avx2(y, out, c, k) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { arm::affine_into_neon(y, out, c, k) };
            return;
        }
        #[allow(unreachable_code)]
        scalar::affine_into(y, out, c, k);
    }

    fn mul_add_into(y: &[f64], out: &mut [f64], k: f64, c: f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe { x86::mul_add_into_avx2(y, out, k, c) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe { arm::mul_add_into_neon(y, out, k, c) };
            return;
        }
        #[allow(unreachable_code)]
        scalar::mul_add_into(y, out, k, c);
    }

    // ── x86_64 feature detection (cached) ───────────────────────────────

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn has_avx2_fma() -> bool {
        use std::sync::OnceLock;
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
        })
    }

    // ── x86_64 AVX2 + FMA kernels (4 f64 lanes) ─────────────────────────

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use core::arch::x86_64::*;

        const LANES: usize = 4;

        #[inline(always)]
        unsafe fn abs_pd(v: __m256d) -> __m256d {
            // andnot(sign_mask, v) clears bit 63 of every lane.
            _mm256_andnot_pd(_mm256_set1_pd(-0.0_f64), v)
        }

        /// Lanewise finite mask: `abs(v) < +∞`. NaN propagates as false
        /// because any comparison with NaN under `_CMP_LT_OQ` is false.
        #[inline(always)]
        unsafe fn finite_mask(v: __m256d) -> __m256d {
            _mm256_cmp_pd::<_CMP_LT_OQ>(abs_pd(v), _mm256_set1_pd(f64::INFINITY))
        }

        #[inline]
        #[target_feature(enable = "avx")]
        unsafe fn reduce_sum(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let s = _mm_add_pd(lo, hi);
            let s = _mm_add_sd(s, _mm_unpackhi_pd(s, s));
            _mm_cvtsd_f64(s)
        }

        #[inline]
        #[target_feature(enable = "avx")]
        unsafe fn reduce_min(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let m = _mm_min_pd(lo, hi);
            let m = _mm_min_sd(m, _mm_unpackhi_pd(m, m));
            _mm_cvtsd_f64(m)
        }

        #[inline]
        #[target_feature(enable = "avx")]
        unsafe fn reduce_max(v: __m256d) -> f64 {
            let hi = _mm256_extractf128_pd::<1>(v);
            let lo = _mm256_castpd256_pd128(v);
            let m = _mm_max_pd(lo, hi);
            let m = _mm_max_sd(m, _mm_unpackhi_pd(m, m));
            _mm_cvtsd_f64(m)
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_sum_count_avx2(y: &[f64]) -> (f64, usize) {
            let zero = _mm256_setzero_pd();
            let one = _mm256_set1_pd(1.0);
            let mut sum_v = zero;
            let mut cnt_v = zero;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = _mm256_loadu_pd(chunk.as_ptr());
                let m = finite_mask(v);
                sum_v = _mm256_add_pd(sum_v, _mm256_blendv_pd(zero, v, m));
                cnt_v = _mm256_add_pd(cnt_v, _mm256_blendv_pd(zero, one, m));
            }

            let mut sum = reduce_sum(sum_v);
            let mut cnt = reduce_sum(cnt_v) as usize;
            for &v in chunks.remainder() {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            (sum, cnt)
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_sum_sq_avx2(y: &[f64], mean: f64) -> f64 {
            let mean_v = _mm256_set1_pd(mean);
            let zero = _mm256_setzero_pd();
            let mut acc = zero;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = _mm256_loadu_pd(chunk.as_ptr());
                let m = finite_mask(v);
                let d = _mm256_sub_pd(v, mean_v);
                let dd = _mm256_mul_pd(d, d);
                acc = _mm256_add_pd(acc, _mm256_blendv_pd(zero, dd, m));
            }

            let mut s = reduce_sum(acc);
            for &v in chunks.remainder() {
                if v.is_finite() {
                    let d = v - mean;
                    s += d * d;
                }
            }
            s
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn finite_min_max_avx2(y: &[f64]) -> (f64, f64) {
            let pos_inf = _mm256_set1_pd(f64::INFINITY);
            let neg_inf = _mm256_set1_pd(f64::NEG_INFINITY);
            let mut lo_v = pos_inf;
            let mut hi_v = neg_inf;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = _mm256_loadu_pd(chunk.as_ptr());
                let m = finite_mask(v);
                // Non-finite lanes become the losing sentinel before each
                // reduce so they can't poison the min/max.
                lo_v = _mm256_min_pd(lo_v, _mm256_blendv_pd(pos_inf, v, m));
                hi_v = _mm256_max_pd(hi_v, _mm256_blendv_pd(neg_inf, v, m));
            }

            let mut lo = reduce_min(lo_v);
            let mut hi = reduce_max(hi_v);
            for &v in chunks.remainder() {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            // No finite value at all → collapse to (0, 0).
            if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                (0.0, 0.0)
            } else {
                (lo, hi)
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn affine_into_avx2(
            y: &[f64],
            out: &mut [f64],
            c: f64,
            k: f64,
        ) {
            let c_v = _mm256_set1_pd(c);
            let k_v = _mm256_set1_pd(k);

            let mut y_iter = y.chunks_exact(LANES);
            let mut o_iter = out.chunks_exact_mut(LANES);
            for (yc, oc) in (&mut y_iter).zip(&mut o_iter) {
                let v = _mm256_loadu_pd(yc.as_ptr());
                let r = _mm256_mul_pd(_mm256_sub_pd(v, c_v), k_v);
                _mm256_storeu_pd(oc.as_mut_ptr(), r);
            }
            let y_tail = y_iter.remainder();
            let o_tail = o_iter.into_remainder();
            for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                *ov = (*yv - c) * k;
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub(super) unsafe fn mul_add_into_avx2(
            y: &[f64],
            out: &mut [f64],
            k: f64,
            c: f64,
        ) {
            let c_v = _mm256_set1_pd(c);
            let k_v = _mm256_set1_pd(k);

            let mut y_iter = y.chunks_exact(LANES);
            let mut o_iter = out.chunks_exact_mut(LANES);
            for (yc, oc) in (&mut y_iter).zip(&mut o_iter) {
                let v = _mm256_loadu_pd(yc.as_ptr());
                // y * k + c — one fused multiply-add per chunk.
                let r = _mm256_fmadd_pd(v, k_v, c_v);
                _mm256_storeu_pd(oc.as_mut_ptr(), r);
            }
            let y_tail = y_iter.remainder();
            let o_tail = o_iter.into_remainder();
            for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                *ov = *yv * k + c;
            }
        }
    }

    // ── aarch64 NEON kernels (2 f64 lanes) ──────────────────────────────

    #[cfg(target_arch = "aarch64")]
    mod arm {
        use core::arch::aarch64::*;

        const LANES: usize = 2;

        #[inline(always)]
        unsafe fn finite_mask(v: float64x2_t) -> uint64x2_t {
            vcltq_f64(vabsq_f64(v), vdupq_n_f64(f64::INFINITY))
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_sum_count_neon(y: &[f64]) -> (f64, usize) {
            let zero = vdupq_n_f64(0.0);
            let one = vdupq_n_f64(1.0);
            let mut sum_v = zero;
            let mut cnt_v = zero;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = vld1q_f64(chunk.as_ptr());
                let m = finite_mask(v);
                sum_v = vaddq_f64(sum_v, vbslq_f64(m, v, zero));
                cnt_v = vaddq_f64(cnt_v, vbslq_f64(m, one, zero));
            }

            let mut sum = vaddvq_f64(sum_v);
            let mut cnt = vaddvq_f64(cnt_v) as usize;
            for &v in chunks.remainder() {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            (sum, cnt)
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_sum_sq_neon(y: &[f64], mean: f64) -> f64 {
            let mean_v = vdupq_n_f64(mean);
            let zero = vdupq_n_f64(0.0);
            let mut acc = zero;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = vld1q_f64(chunk.as_ptr());
                let m = finite_mask(v);
                let d = vsubq_f64(v, mean_v);
                let dd = vmulq_f64(d, d);
                acc = vaddq_f64(acc, vbslq_f64(m, dd, zero));
            }

            let mut s = vaddvq_f64(acc);
            for &v in chunks.remainder() {
                if v.is_finite() {
                    let d = v - mean;
                    s += d * d;
                }
            }
            s
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn finite_min_max_neon(y: &[f64]) -> (f64, f64) {
            let pos_inf = vdupq_n_f64(f64::INFINITY);
            let neg_inf = vdupq_n_f64(f64::NEG_INFINITY);
            let mut lo_v = pos_inf;
            let mut hi_v = neg_inf;

            let mut chunks = y.chunks_exact(LANES);
            for chunk in &mut chunks {
                let v = vld1q_f64(chunk.as_ptr());
                let m = finite_mask(v);
                lo_v = vminq_f64(lo_v, vbslq_f64(m, v, pos_inf));
                hi_v = vmaxq_f64(hi_v, vbslq_f64(m, v, neg_inf));
            }

            let mut lo = vminvq_f64(lo_v);
            let mut hi = vmaxvq_f64(hi_v);
            for &v in chunks.remainder() {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                (0.0, 0.0)
            } else {
                (lo, hi)
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn affine_into_neon(
            y: &[f64],
            out: &mut [f64],
            c: f64,
            k: f64,
        ) {
            let c_v = vdupq_n_f64(c);
            let k_v = vdupq_n_f64(k);

            let mut y_iter = y.chunks_exact(LANES);
            let mut o_iter = out.chunks_exact_mut(LANES);
            for (yc, oc) in (&mut y_iter).zip(&mut o_iter) {
                let v = vld1q_f64(yc.as_ptr());
                let r = vmulq_f64(vsubq_f64(v, c_v), k_v);
                vst1q_f64(oc.as_mut_ptr(), r);
            }
            let y_tail = y_iter.remainder();
            let o_tail = o_iter.into_remainder();
            for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                *ov = (*yv - c) * k;
            }
        }

        #[target_feature(enable = "neon")]
        pub(super) unsafe fn mul_add_into_neon(
            y: &[f64],
            out: &mut [f64],
            k: f64,
            c: f64,
        ) {
            let c_v = vdupq_n_f64(c);
            let k_v = vdupq_n_f64(k);

            let mut y_iter = y.chunks_exact(LANES);
            let mut o_iter = out.chunks_exact_mut(LANES);
            for (yc, oc) in (&mut y_iter).zip(&mut o_iter) {
                let v = vld1q_f64(yc.as_ptr());
                // vfmaq_f64(a, b, c) = a + b*c — i.e. addend, factor_a, factor_b.
                let r = vfmaq_f64(c_v, v, k_v);
                vst1q_f64(oc.as_mut_ptr(), r);
            }
            let y_tail = y_iter.remainder();
            let o_tail = o_iter.into_remainder();
            for (yv, ov) in y_tail.iter().zip(o_tail.iter_mut()) {
                *ov = *yv * k + c;
            }
        }
    }

    // ── Scalar fallback ─────────────────────────────────────────────────

    mod scalar {
        pub(super) fn finite_sum_count(y: &[f64]) -> (f64, usize) {
            let mut sum = 0.0;
            let mut cnt = 0;
            for &v in y {
                if v.is_finite() {
                    sum += v;
                    cnt += 1;
                }
            }
            (sum, cnt)
        }

        pub(super) fn finite_sum_sq(y: &[f64], mean: f64) -> f64 {
            let mut s = 0.0;
            for &v in y {
                if v.is_finite() {
                    let d = v - mean;
                    s += d * d;
                }
            }
            s
        }

        pub(super) fn finite_min_max(y: &[f64]) -> (f64, f64) {
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in y {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            if lo == f64::INFINITY && hi == f64::NEG_INFINITY {
                (0.0, 0.0)
            } else {
                (lo, hi)
            }
        }

        pub(super) fn affine_into(y: &[f64], out: &mut [f64], c: f64, k: f64) {
            for (yv, ov) in y.iter().zip(out.iter_mut()) {
                *ov = (*yv - c) * k;
            }
        }

        pub(super) fn mul_add_into(y: &[f64], out: &mut [f64], k: f64, c: f64) {
            for (yv, ov) in y.iter().zip(out.iter_mut()) {
                *ov = *yv * k + c;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn center_subtracts_mean() {
        let out = center(&[1.0, 2.0, 3.0]);
        assert_eq!(out, vec![-1.0, 0.0, 1.0]);
    }

    #[test]
    fn center_empty() {
        assert_eq!(center(&[]), Vec::<f64>::new());
    }

    #[test]
    fn center_propagates_nan() {
        let out = center(&[1.0, f64::NAN, 3.0]);
        // mean over finite = 2.0
        assert_relative_eq!(out[0], -1.0);
        assert!(out[1].is_nan());
        assert_relative_eq!(out[2], 1.0);
    }

    #[test]
    fn z_score_unit_variance() {
        let out = z_score(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        // mean=3, std=sqrt(2.5)
        let s = (2.5_f64).sqrt();
        assert_relative_eq!(out[0], -2.0 / s, max_relative = 1e-12);
        assert_relative_eq!(out[4], 2.0 / s, max_relative = 1e-12);
    }

    #[test]
    fn z_score_constant_returns_zeros() {
        assert_eq!(z_score(&[4.0, 4.0, 4.0]), vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn min_max_scale_basic() {
        let out = min_max_scale(&[0.0, 5.0, 10.0]);
        assert_eq!(out, vec![0.0, 0.5, 1.0]);
    }

    #[test]
    fn min_max_scale_constant() {
        assert_eq!(min_max_scale(&[7.0, 7.0]), vec![0.0, 0.0]);
    }

    #[test]
    fn box_cox_lmbda_zero_is_ln() {
        let out = box_cox(&[1.0, std::f64::consts::E], 0.0).unwrap();
        assert_eq!(out.lambda, 0.0);
        assert_relative_eq!(out.transformed[0], 0.0, max_relative = 1e-12, epsilon = 1e-12);
        assert_relative_eq!(out.transformed[1], 1.0, max_relative = 1e-12);
    }

    #[test]
    fn box_cox_lmbda_two() {
        // (x^2 - 1) / 2
        let out = box_cox(&[1.0, 2.0, 3.0], 2.0).unwrap();
        assert_relative_eq!(out.transformed[0], 0.0, max_relative = 1e-12, epsilon = 1e-12);
        assert_relative_eq!(out.transformed[1], 1.5);
        assert_relative_eq!(out.transformed[2], 4.0);
    }

    #[test]
    fn box_cox_rejects_non_positive() {
        let err = box_cox(&[1.0, 0.0, 2.0], 1.0).unwrap_err();
        assert_eq!(err, BoxCoxError::NonPositive { min: 0.0 });
    }

    #[test]
    fn box_cox_propagates_nan() {
        let out = box_cox(&[1.0, f64::NAN, 4.0], 2.0).unwrap();
        assert_eq!(out.transformed[0], 0.0);
        assert!(out.transformed[1].is_nan());
        assert_relative_eq!(out.transformed[2], 7.5);
    }

    #[test]
    fn box_cox_echoes_fixed_lambda() {
        // The returned `lambda` should match whatever the caller passed.
        let out = box_cox(&[1.0, 2.0, 4.0], 0.75).unwrap();
        assert_eq!(out.lambda, 0.75);
    }

    // --- inverse Box-Cox ---

    #[test]
    fn inv_box_cox_lambda_zero_is_exp() {
        let out = inv_box_cox(&[0.0, 1.0, 2.0], 0.0).unwrap();
        assert_relative_eq!(out[0], 1.0, max_relative = 1e-12);
        assert_relative_eq!(out[1], std::f64::consts::E, max_relative = 1e-12);
        assert_relative_eq!(out[2], std::f64::consts::E * std::f64::consts::E, max_relative = 1e-12);
    }

    #[test]
    fn inv_box_cox_lambda_two_roundtrips() {
        let x = vec![1.0, 2.0, 3.5, 7.25];
        let y = box_cox(&x, 2.0).unwrap();
        let back = inv_box_cox(&y.transformed, y.lambda).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn inv_box_cox_lambda_half_roundtrips() {
        let x = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let y = box_cox(&x, 0.5).unwrap();
        let back = inv_box_cox(&y.transformed, y.lambda).unwrap();
        for (a, b) in x.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn inv_box_cox_propagates_nan() {
        let out = inv_box_cox(&[0.0, f64::NAN, 1.0], 0.0).unwrap();
        assert_relative_eq!(out[0], 1.0, max_relative = 1e-12);
        assert!(out[1].is_nan());
        assert_relative_eq!(out[2], std::f64::consts::E, max_relative = 1e-12);
    }

    #[test]
    fn inv_box_cox_rejects_out_of_domain() {
        // λ = 1, y = -2 → 1 + 1·(-2) = -1 ≤ 0 → error.
        let err = inv_box_cox(&[-2.0], 1.0).unwrap_err();
        assert!(matches!(err, BoxCoxError::NonInvertible { .. }));
    }

    // --- Lambda estimators (Mle / Pearsonr / Guerrero) ---

    #[test]
    fn lambda_mle_near_one_on_normal_data() {
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = (i as f64) * 0.31;
                10.0 + t.sin() + (t * 1.7).cos() * 0.5 + (t * 0.3).sin() * 0.3
            })
            .collect();
        let out = box_cox(&y, Lambda::Mle).unwrap();
        assert!(
            (out.lambda - 1.0).abs() < 0.5,
            "expected λ near 1 for ~normal data, got {}",
            out.lambda
        );
    }

    #[test]
    fn lambda_mle_near_zero_on_lognormal_data() {
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = (i as f64) * 0.31;
                (t.sin() + (t * 1.7).cos() * 0.5).exp() * 10.0
            })
            .collect();
        let out = box_cox(&y, Lambda::Mle).unwrap();
        assert!(
            out.lambda.abs() < 0.5,
            "expected λ near 0 for lognormal data, got {}",
            out.lambda
        );
    }

    #[test]
    fn lambda_pearsonr_near_one_on_normal_data() {
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = i as f64 * 0.31;
                10.0 + t.sin() + (t * 1.7).cos() * 0.5 + (t * 0.3).sin() * 0.3
            })
            .collect();
        let out = box_cox(&y, Lambda::Pearsonr).unwrap();
        assert!((out.lambda - 1.0).abs() < 0.5, "got {}", out.lambda);
    }

    #[test]
    fn lambda_pearsonr_near_zero_on_lognormal_data() {
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = i as f64 * 0.31;
                (t.sin() + (t * 1.7).cos() * 0.5).exp() * 10.0
            })
            .collect();
        let out = box_cox(&y, Lambda::Pearsonr).unwrap();
        assert!(out.lambda.abs() < 0.5, "got {}", out.lambda);
    }

    #[test]
    fn lambda_pearsonr_rejects_non_positive() {
        let err = box_cox(&[1.0, -2.0, 3.0], Lambda::Pearsonr).unwrap_err();
        assert!(matches!(err, BoxCoxError::NonPositive { .. }));
    }

    #[test]
    fn lambda_pearsonr_close_to_mle_under_outlier() {
        // Both estimators target marginal normality; under a single
        // outlier the MLE pulls harder than the Q-Q-correlation form,
        // but they should still land in the same ballpark.
        let mut y: Vec<f64> = (0..200)
            .map(|i| 10.0 + (i as f64 * 0.31).sin() * 0.5)
            .collect();
        y[100] = 200.0;
        let mle = box_cox(&y, Lambda::Mle).unwrap().lambda;
        let pearson = box_cox(&y, Lambda::Pearsonr).unwrap().lambda;
        assert!(mle.is_finite() && pearson.is_finite());
        assert!(
            (mle - pearson).abs() < 1.5,
            "estimators wildly diverge: mle={mle}, pearson={pearson}"
        );
    }

    #[test]
    fn lambda_mle_rejects_non_positive() {
        let err = box_cox(&[1.0, -2.0, 3.0], Lambda::Mle).unwrap_err();
        assert!(matches!(err, BoxCoxError::NonPositive { .. }));
    }

    #[test]
    fn lambda_guerrero_rejects_invalid_period() {
        let y = vec![1.0; 100];
        let err = box_cox(&y, Lambda::Guerrero { period: 1 }).unwrap_err();
        assert!(matches!(err, BoxCoxError::InvalidPeriod(1)));
    }

    // --- BoxCox struct ---

    #[test]
    fn boxcox_new_stores_lambda() {
        let bc = BoxCox::new(0.5);
        assert_eq!(bc.lambda(), 0.5);
    }

    #[test]
    fn boxcox_fit_with_fixed_lambda_doesnt_touch_data() {
        // Even on an empty slice, Lambda::Fixed should succeed.
        let bc = BoxCox::fit(&[], 0.7).unwrap();
        assert_eq!(bc.lambda(), 0.7);
    }

    #[test]
    fn boxcox_fit_runs_estimator_on_data() {
        // Lognormal data → MLE should pick λ near 0.
        let y: Vec<f64> = (0..200)
            .map(|i| {
                let t = (i as f64) * 0.31;
                (t.sin() + (t * 1.7).cos() * 0.5).exp() * 10.0
            })
            .collect();
        let bc = BoxCox::fit(&y, Lambda::Mle).unwrap();
        assert!(bc.lambda().abs() < 0.5, "got λ = {}", bc.lambda());
    }

    #[test]
    fn boxcox_transform_inverse_roundtrips() {
        let y = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let bc = BoxCox::new(0.5);
        let z = bc.transform(&y).unwrap();
        let back = bc.inverse_transform(&z).unwrap();
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn boxcox_transform_matches_free_function() {
        // The struct path and the one-shot free function must produce
        // bit-identical transforms for the same λ.
        let y = vec![1.5, 2.5, 4.0, 8.5];
        let from_struct = BoxCox::new(0.75).transform(&y).unwrap();
        let from_free = box_cox(&y, 0.75).unwrap().transformed;
        for (a, b) in from_struct.iter().zip(from_free.iter()) {
            assert_eq!(a, b);
        }
    }

    // --- StandardScaler ---

    #[test]
    fn standard_scaler_fit_matches_free_function() {
        // For the same input, transform via the struct must equal the
        // free `z_score` output to machine precision.
        let y = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let s = StandardScaler::fit(&y);
        let z_struct = s.transform(&y);
        let z_free = z_score(&y);
        for (a, b) in z_struct.iter().zip(z_free.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn standard_scaler_transform_inverse_roundtrips() {
        let y = vec![10.0, 12.5, 9.0, 11.0, 13.0, 8.5];
        let s = StandardScaler::fit(&y);
        let z = s.transform(&y);
        let back = s.inverse_transform(&z);
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn standard_scaler_applies_train_params_to_test() {
        // Fitting on train and transforming test means the test mean is
        // *not* zero (only the train's would be).
        let train = vec![10.0, 11.0, 12.0, 13.0, 14.0];
        let test = vec![20.0, 21.0]; // shifted up by 10
        let s = StandardScaler::fit(&train);
        let z_test = s.transform(&test);
        // (20 - 12) / sd  where sd = sqrt(2.5) ≈ 1.5811
        let sd = (2.5f64).sqrt();
        assert_relative_eq!(z_test[0], 8.0 / sd, max_relative = 1e-12);
        assert_relative_eq!(z_test[1], 9.0 / sd, max_relative = 1e-12);
    }

    #[test]
    fn standard_scaler_constant_input_collapses_to_zero() {
        let y = vec![4.2; 5];
        let s = StandardScaler::fit(&y);
        assert_eq!(s.std_dev(), 0.0);
        let z = s.transform(&y);
        for v in &z {
            assert_eq!(*v, 0.0);
        }
        // Inverse maps every finite value back to the mean.
        let back = s.inverse_transform(&z);
        for v in &back {
            assert_eq!(*v, 4.2);
        }
    }

    #[test]
    fn standard_scaler_propagates_nan() {
        let y = vec![1.0, f64::NAN, 3.0, 5.0];
        let s = StandardScaler::fit(&y);
        let z = s.transform(&y);
        assert!(z[1].is_nan());
        let back = s.inverse_transform(&z);
        assert!(back[1].is_nan());
    }

    #[test]
    fn standard_scaler_accessors_match_fit() {
        let y = vec![2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let s = StandardScaler::fit(&y);
        assert_relative_eq!(s.mean(), 5.0, max_relative = 1e-12);
        // ddof=1 SD = sqrt(32/7).
        assert_relative_eq!(s.std_dev(), (32.0_f64 / 7.0).sqrt(), max_relative = 1e-12);
    }

    // --- MinMaxScaler ---

    #[test]
    fn min_max_scaler_fit_matches_free_function() {
        let y = vec![-2.0, 0.5, 3.0, 7.0, 11.0];
        let s = MinMaxScaler::fit(&y);
        let z_struct = s.transform(&y);
        let z_free = min_max_scale(&y);
        for (a, b) in z_struct.iter().zip(z_free.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn min_max_scaler_endpoints_exact() {
        let y = vec![0.0, 5.0, 10.0];
        let s = MinMaxScaler::fit(&y);
        let z = s.transform(&y);
        assert_eq!(z[0], 0.0);
        assert_eq!(z[2], 1.0);
        assert_relative_eq!(z[1], 0.5, max_relative = 1e-12);
    }

    #[test]
    fn min_max_scaler_transform_inverse_roundtrips() {
        let y = vec![1.5, 7.25, 3.0, 4.5, 9.0, 2.25];
        let s = MinMaxScaler::fit(&y);
        let z = s.transform(&y);
        let back = s.inverse_transform(&z);
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-12);
        }
    }

    #[test]
    fn min_max_scaler_test_data_can_exit_unit_interval() {
        // Fit on train, transform test that's above train.max — the
        // standard sklearn contract: outputs above 1.0 are allowed.
        let train = vec![0.0, 5.0, 10.0];
        let test = vec![15.0, -5.0];
        let s = MinMaxScaler::fit(&train);
        let z = s.transform(&test);
        assert_relative_eq!(z[0], 1.5, max_relative = 1e-12);
        assert_relative_eq!(z[1], -0.5, max_relative = 1e-12);
    }

    #[test]
    fn min_max_scaler_constant_input_collapses_to_zero() {
        let y = vec![7.0, 7.0, 7.0];
        let s = MinMaxScaler::fit(&y);
        assert_eq!(s.min(), 7.0);
        assert_eq!(s.max(), 7.0);
        let z = s.transform(&y);
        for v in &z {
            assert_eq!(*v, 0.0);
        }
        let back = s.inverse_transform(&z);
        for v in &back {
            assert_eq!(*v, 7.0);
        }
    }

    #[test]
    fn boxcox_applies_to_multiple_series_with_same_lambda() {
        // The motivating use case: fit λ once, apply to several series.
        let y_train: Vec<f64> = (1..=50).map(|i| (i as f64).sqrt() * 5.0 + 10.0).collect();
        let y_test: Vec<f64> = (51..=60).map(|i| (i as f64).sqrt() * 5.0 + 10.0).collect();
        let bc = BoxCox::fit(&y_train, Lambda::Mle).unwrap();
        let z_train = bc.transform(&y_train).unwrap();
        let z_test = bc.transform(&y_test).unwrap();
        assert_eq!(z_train.len(), y_train.len());
        assert_eq!(z_test.len(), y_test.len());
        // Both calls used the same λ; the inverse on either round-trips.
        let back = bc.inverse_transform(&z_test).unwrap();
        for (a, b) in y_test.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-10);
        }
    }

    #[test]
    fn guerrero_picks_log_for_multiplicative_seasonal_variance() {
        // Series where the cycle-to-cycle standard deviation grows
        // proportionally to the cycle mean (classic "multiplicative
        // seasonality"). Guerrero should recommend λ ≈ 0 (log) to
        // stabilise that.
        let period = 12;
        let n_cycles = 30;
        let mut y = Vec::with_capacity(period * n_cycles);
        for c in 0..n_cycles {
            let level = 10.0 + 0.5 * c as f64;
            for i in 0..period {
                let phase = 2.0 * std::f64::consts::PI * i as f64 / period as f64;
                let seasonal = (phase).sin();
                // σ ∝ μ ⇒ noise scales with level; classic
                // multiplicative-variance case.
                y.push(level * (1.0 + 0.2 * seasonal));
            }
        }
        let out = box_cox(&y, Lambda::Guerrero { period }).unwrap();
        // Guerrero should return small λ — close to 0 or even slightly
        // negative — indicating a log-ish transform.
        assert!(
            out.lambda < 0.5,
            "expected small λ for multiplicative-variance series, got {}",
            out.lambda,
        );
    }

    #[test]
    fn guerrero_picks_one_for_additive_seasonal_variance() {
        // Series with constant-variance noise on top of a stable level
        // — Guerrero should leave it alone (λ ≈ 1).
        let period = 12;
        let n_cycles = 30;
        let mut y = Vec::with_capacity(period * n_cycles);
        for c in 0..n_cycles {
            for i in 0..period {
                let phase = 2.0 * std::f64::consts::PI * i as f64 / period as f64;
                let seasonal = (phase).sin();
                // σ is constant across cycles ⇒ λ = 1 is optimal.
                y.push(10.0 + 0.5 * c as f64 + seasonal);
            }
        }
        let out = box_cox(&y, Lambda::Guerrero { period }).unwrap();
        assert!(
            (out.lambda - 1.0).abs() < 0.5,
            "expected λ near 1 for additive-variance series, got {}",
            out.lambda,
        );
    }

    // --- SIMD vs. scalar parity ---
    //
    // The public functions go through `core::arch` SIMD; the private
    // `scalar` module is the oracle. Outputs must agree to ~1e-12 on a
    // mixed-size input that crosses the SIMD lane boundary and includes
    // NaN.

    fn parity_check(scalar_out: &[f64], simd_out: &[f64], ctx: &str) {
        assert_eq!(scalar_out.len(), simd_out.len(), "{ctx}: length mismatch");
        for (i, (a, b)) in scalar_out.iter().zip(simd_out.iter()).enumerate() {
            if a.is_nan() {
                assert!(b.is_nan(), "{ctx}[{i}]: scalar NaN but simd {b}");
            } else {
                assert!(
                    (a - b).abs() < 1e-12,
                    "{ctx}[{i}]: scalar {a}, simd {b}, |Δ| = {}",
                    (a - b).abs()
                );
            }
        }
    }

    fn make_fixture() -> Vec<f64> {
        // length 11 — guarantees a remainder past any 2/4/8-lane SIMD chunk
        vec![
            1.0, -2.5, 3.25, f64::NAN, 5.5, 0.0, -7.125, 8.75,
            f64::NAN, 11.5, -3.0,
        ]
    }

    #[test]
    fn simd_center_matches_scalar() {
        let y = make_fixture();
        parity_check(&super::scalar::center(&y), &center(&y), "center");
    }

    #[test]
    fn simd_z_score_matches_scalar() {
        let y = make_fixture();
        parity_check(&super::scalar::z_score(&y), &z_score(&y), "z_score");

        // Constant path: SIMD must also collapse to zeros.
        let constant = vec![4.2; 9];
        parity_check(
            &super::scalar::z_score(&constant),
            &z_score(&constant),
            "z_score constant",
        );
    }

    #[test]
    fn simd_min_max_matches_scalar() {
        let y = make_fixture();
        parity_check(
            &super::scalar::min_max_scale(&y),
            &min_max_scale(&y),
            "min_max",
        );
    }

    #[test]
    fn simd_handles_empty_and_short_inputs() {
        assert!(center(&[]).is_empty());
        assert!(z_score(&[]).is_empty());
        assert!(min_max_scale(&[]).is_empty());

        let y = vec![1.0, 2.0, 3.0];
        parity_check(&super::scalar::center(&y), &center(&y), "short center");
        parity_check(&super::scalar::z_score(&y), &z_score(&y), "short z_score");
        parity_check(
            &super::scalar::min_max_scale(&y),
            &min_max_scale(&y),
            "short min_max",
        );
    }
}
