//! Power transforms: Box-Cox and Yeo-Johnson.
//!
//! Both raise the data to a power λ to stabilise variance and pull a
//! skewed series toward normality. [`box_cox`] requires strictly
//! positive values. [`yeo_johnson`] accepts any real value, so use it
//! when the series has zeros or negatives.
//!
//! Each comes as a stateless function with an inverse ([`box_cox`] /
//! [`inv_box_cox`], [`yeo_johnson`] / [`inv_yeo_johnson`]) and as a
//! fitted type ([`BoxCox`], [`YeoJohnson`]) that owns its λ. λ is either
//! supplied or estimated from the data; see [`Lambda`].
//!
//! `ln` and `powf` have no SIMD form in `core::arch`, so the speed here
//! comes from three other places. Common exponents (½, 2, ±1) use a
//! square root, a multiply, or a divide in place of `powf`. Series of
//! [`PAR_MIN`] values or more are split across threads. And the λ
//! search takes each logarithm once, then evaluates every trial λ as
//! `exp(λ · ln x)`.

use crate::error::{BoxCoxError, YeoJohnsonError};
use rayon::prelude::*;

/// Shortest series worth splitting across threads.
const PAR_MIN: usize = 1 << 15;

/// `f` applied to every element, in order, on several threads when the
/// series is long enough to pay for them.
fn map_elems(y: &[f64], f: impl Fn(f64) -> f64 + Sync + Send) -> Vec<f64> {
    if y.len() >= PAR_MIN {
        y.par_iter().map(|&v| f(v)).collect()
    } else {
        y.iter().map(|&v| f(v)).collect()
    }
}

/// `(Σ f(v), Σ f(v)²)` over `values`. Summed in fixed blocks, so the
/// result doesn't depend on how many threads ran.
fn sum_and_squares(values: &[f64], f: impl Fn(f64) -> f64 + Sync + Send) -> (f64, f64) {
    let block = |chunk: &[f64]| {
        chunk.iter().fold((0.0, 0.0), |(s, q), &v| {
            let t = f(v);
            (s + t, q + t * t)
        })
    };
    let parts: Vec<(f64, f64)> = if values.len() >= PAR_MIN {
        values.par_chunks(4096).map(block).collect()
    } else {
        values.chunks(4096).map(block).collect()
    };
    parts
        .iter()
        .fold((0.0, 0.0), |(s, q), p| (s + p.0, q + p.1))
}
use crate::stats::distributions::inv_phi;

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
        return Ok(map_elems(y, f64::exp));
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
            return Err(BoxCoxError::NonInvertible {
                value: v,
                lambda: lmbda,
            });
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
    Guerrero {
        /// Length of one seasonal cycle used to form the variance groups.
        period: usize,
    },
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
    let mut n_finite = 0usize;
    for &v in y {
        if v.is_finite() {
            if v < min_finite {
                min_finite = v;
            }
            n_finite += 1;
        }
    }
    if min_finite.is_finite() && min_finite <= 0.0 {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    if n_finite < 2 {
        return Err(BoxCoxError::TooFewObservations {
            n: n_finite,
            min: 2,
        });
    }
    let nf = n_finite as f64;
    // Take each logarithm once. Every trial λ is then an `exp`, since
    // (x^λ − 1) / λ = expm1(λ · ln x) / λ.
    let finite: Vec<f64> = y.iter().copied().filter(|v| v.is_finite()).collect();
    let logs = map_elems(&finite, f64::ln);
    let log_sum: f64 = logs.iter().sum();
    let neg_loglik = |lmbda: f64| -> f64 {
        let (sum, sum_sq) = if lmbda == 0.0 {
            sum_and_squares(&logs, |l| l)
        } else {
            sum_and_squares(&logs, |l| (lmbda * l).exp_m1() / lmbda)
        };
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
    if min_finite.is_finite() && min_finite <= 0.0 {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    if n_finite < 4 {
        return Err(BoxCoxError::TooFewObservations {
            n: n_finite,
            min: 4,
        });
    }
    let kernel = |v: f64, lmbda: f64| {
        if lmbda == 0.0 {
            v.ln()
        } else {
            (v.powf(lmbda) - 1.0) / lmbda
        }
    };
    qq_correlation_lambda(y, n_finite, kernel).ok_or(BoxCoxError::TooFewObservations {
        n: n_finite,
        min: 4,
    })
}

/// Search `λ ∈ [−2, 2]` for the value that maximises the Pearson
/// correlation between the sorted `kernel(y_i, λ)` and the theoretical
/// normal quantiles. Shared by the Box-Cox and Yeo-Johnson
/// [`Lambda::Pearsonr`] estimators. `n` is the number of finite entries
/// in `y`. Returns `None` when the quantiles are degenerate.
fn qq_correlation_lambda<K: Fn(f64, f64) -> f64>(y: &[f64], n: usize, kernel: K) -> Option<f64> {
    // Theoretical normal quantiles at Blom's plotting positions
    // `(i − 0.375) / (n + 0.25)`. scipy uses the same.
    let q: Vec<f64> = (1..=n)
        .map(|i| inv_phi((i as f64 - 0.375) / (n as f64 + 0.25)))
        .collect();
    let q_mean: f64 = q.iter().sum::<f64>() / n as f64;
    let q_centered: Vec<f64> = q.iter().map(|v| v - q_mean).collect();
    let q_ss_sqrt: f64 = q_centered.iter().map(|v| v * v).sum::<f64>().sqrt();
    if q_ss_sqrt <= 0.0 {
        return None;
    }
    let neg_corr = |lmbda: f64| -> f64 {
        let mut z: Vec<f64> = Vec::with_capacity(n);
        for &v in y {
            if !v.is_finite() {
                continue;
            }
            let t = kernel(v, lmbda);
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
    Some(golden_section_minimize(&neg_corr, -2.0, 2.0, 1e-8, 200))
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
    if min_finite.is_finite() && min_finite <= 0.0 {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }
    // Pre-compute per-block means and sample standard deviations.
    let mut means = Vec::with_capacity(n_blocks);
    let mut sds = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let block = &y[b * period..(b + 1) * period];
        let mean: f64 = block.iter().sum::<f64>() / period as f64;
        let var: f64 =
            block.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (period as f64 - 1.0);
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
        let var_r: f64 = ratios.iter().map(|v| (v - mean_r).powi(2)).sum::<f64>() / (n_b - 1.0);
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
    if f1 < f2 { x1 } else { x2 }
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
    let lambda = estimate_lambda(y, lambda.into())?;
    let transformed = box_cox_apply(y, lambda)?;
    Ok(BoxCoxOutput {
        transformed,
        lambda,
    })
}

/// Resolve a [`Lambda`] to a number: a fixed value passes through, and an
/// estimator variant is run on `y`.
pub(crate) fn estimate_lambda(y: &[f64], lambda: Lambda) -> Result<f64, BoxCoxError> {
    match lambda {
        Lambda::Fixed(v) => Ok(v),
        Lambda::Mle => lambda_mle(y),
        Lambda::Pearsonr => lambda_pearsonr(y),
        Lambda::Guerrero { period } => lambda_guerrero(y, period),
    }
}

/// Apply Box-Cox with a known λ. Internal helper — public callers go
/// through [`box_cox`].
pub(crate) fn box_cox_apply(y: &[f64], lmbda: f64) -> Result<Vec<f64>, BoxCoxError> {
    let mut min_finite = f64::INFINITY;
    for &v in y {
        if v.is_finite() && v < min_finite {
            min_finite = v;
        }
    }
    if min_finite.is_finite() && min_finite <= 0.0 {
        return Err(BoxCoxError::NonPositive { min: min_finite });
    }

    let inv = 1.0 / lmbda;
    Ok(if lmbda == 0.0 {
        map_elems(y, f64::ln)
    } else if lmbda == 1.0 {
        map_elems(y, |v| v - 1.0)
    } else if lmbda == 2.0 {
        map_elems(y, |v| (v * v - 1.0) * inv)
    } else if lmbda == 0.5 {
        map_elems(y, |v| (v.sqrt() - 1.0) * inv)
    } else if lmbda == -1.0 {
        map_elems(y, |v| 1.0 - 1.0 / v)
    } else {
        map_elems(y, |v| (v.powf(lmbda) - 1.0) * inv)
    })
}

/// A Box-Cox transformer that owns its λ.
///
/// Use when you need to apply the *same* transform to multiple series
/// (train/test split, multiple sub-cohorts, etc.) or thread the
/// forward/inverse pair through a forecasting pipeline. For one-shot
/// "transform this single series" use the free [`box_cox`](box_cox) function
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
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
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
    /// equivalent to `BoxCox::new(v)` and doesn't actually look at the
    /// data; for the estimator variants (`Mle`, `Pearsonr`, `Guerrero`)
    /// `y` is consumed to recover λ.
    pub fn fit(y: &[f64], lambda: impl Into<Lambda>) -> Result<Self, BoxCoxError> {
        let lambda = estimate_lambda(y, lambda.into())?;
        Ok(Self { lambda })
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

// ============================================================================
// Yeo-Johnson
// ============================================================================

/// Result of [`yeo_johnson`]: the transformed series and the λ that was
/// used. Mirrors [`BoxCoxOutput`].
#[derive(Debug, Clone)]
pub struct YeoJohnsonOutput {
    /// Yeo-Johnson-transformed series, same length as the input.
    pub transformed: Vec<f64>,
    /// The λ value that was applied — either the caller's fixed input
    /// or the estimator's output.
    pub lambda: f64,
}

/// Yeo-Johnson kernel for one value. `NaN` propagates.
#[inline]
fn yj_forward(x: f64, lmbda: f64) -> f64 {
    if x >= 0.0 {
        if lmbda == 0.0 {
            x.ln_1p()
        } else {
            (lmbda * x.ln_1p()).exp_m1() / lmbda
        }
    } else if lmbda == 2.0 {
        -(-x).ln_1p()
    } else {
        let k = 2.0 - lmbda;
        -(k * (-x).ln_1p()).exp_m1() / k
    }
}

/// Yeo-Johnson power transformation (Yeo & Johnson, 2000): the
/// extension of Box-Cox to zero and negative values.
///
/// ```text
/// ((x + 1)^λ − 1) / λ             x ≥ 0, λ ≠ 0
/// ln(x + 1)                       x ≥ 0, λ = 0
/// −((1 − x)^(2−λ) − 1) / (2 − λ)  x < 0, λ ≠ 2
/// −ln(1 − x)                      x < 0, λ = 2
/// ```
///
/// The second argument is a numeric λ or a [`Lambda`] estimator:
///
/// ```ignore
/// yeo_johnson(&y, 0.5)?;              // fixed
/// yeo_johnson(&y, Lambda::Mle)?;      // MLE, matches scipy.stats.yeojohnson(x)
/// yeo_johnson(&y, Lambda::Pearsonr)?; // Q-Q correlation
/// ```
///
/// [`Lambda::Guerrero`] is defined only for positive data and returns
/// [`YeoJohnsonError::UnsupportedLambda`]. The estimators search
/// `λ ∈ [−2, 2]`, the same interval the Box-Cox estimators use.
///
/// Every real input is in the domain, so a fixed λ never fails. `NaN`
/// entries propagate and are ignored by the estimators.
pub fn yeo_johnson(
    y: &[f64],
    lambda: impl Into<Lambda>,
) -> Result<YeoJohnsonOutput, YeoJohnsonError> {
    let lambda = estimate_yj_lambda(y, lambda.into())?;
    Ok(YeoJohnsonOutput {
        transformed: yeo_johnson_apply(y, lambda),
        lambda,
    })
}

/// Inverse Yeo-Johnson: given `y = yeo_johnson(x, λ)`, recover `x`.
///
/// ```text
/// (λ·y + 1)^(1/λ) − 1              y ≥ 0, λ ≠ 0
/// exp(y) − 1                       y ≥ 0, λ = 0
/// 1 − (1 − (2−λ)·y)^(1/(2−λ))      y < 0, λ ≠ 2
/// 1 − exp(−y)                      y < 0, λ = 2
/// ```
///
/// `NaN` entries propagate. Returns [`YeoJohnsonError::NonInvertible`]
/// when a finite `y` lies outside the transform's range, which is
/// bounded above for `λ < 0` and below for `λ > 2`.
pub fn inv_yeo_johnson(y: &[f64], lmbda: f64) -> Result<Vec<f64>, YeoJohnsonError> {
    let mut out = Vec::with_capacity(y.len());
    for &v in y {
        if v.is_nan() {
            out.push(f64::NAN);
            continue;
        }
        let x = if v >= 0.0 {
            if lmbda == 0.0 {
                v.exp_m1()
            } else {
                let base = lmbda * v + 1.0;
                if !v.is_infinite() && base <= 0.0 {
                    return Err(YeoJohnsonError::NonInvertible {
                        value: v,
                        lambda: lmbda,
                    });
                }
                (base.ln() / lmbda).exp_m1()
            }
        } else if lmbda == 2.0 {
            -(-v).exp_m1()
        } else {
            let k = 2.0 - lmbda;
            let base = 1.0 - k * v;
            if !v.is_infinite() && base <= 0.0 {
                return Err(YeoJohnsonError::NonInvertible {
                    value: v,
                    lambda: lmbda,
                });
            }
            -(base.ln() / k).exp_m1()
        };
        out.push(x);
    }
    Ok(out)
}

/// Apply Yeo-Johnson with a known λ.
fn yeo_johnson_apply(y: &[f64], lmbda: f64) -> Vec<f64> {
    map_elems(y, |v| yj_forward(v, lmbda))
}

/// Resolve a [`Lambda`] to a number for Yeo-Johnson.
fn estimate_yj_lambda(y: &[f64], lambda: Lambda) -> Result<f64, YeoJohnsonError> {
    match lambda {
        Lambda::Fixed(v) => Ok(v),
        Lambda::Mle => yj_lambda_mle(y),
        Lambda::Pearsonr => yj_lambda_pearsonr(y),
        Lambda::Guerrero { .. } => Err(YeoJohnsonError::UnsupportedLambda),
    }
}

/// Maximum-likelihood λ (the `scipy.stats.yeojohnson` objective):
///
/// ```text
/// L(λ) = -n/2 · ln σ²(λ) + (λ − 1) · Σ sign(x_i) · ln(|x_i| + 1).
/// ```
fn yj_lambda_mle(y: &[f64]) -> Result<f64, YeoJohnsonError> {
    // ln(1 + |x|) once per value, split by sign. Every trial λ is then
    // an `expm1` per value: the transform is expm1(λ·l)/λ on the
    // non-negative side and −expm1((2 − λ)·l)/(2 − λ) on the other.
    let finite = |keep: fn(f64) -> bool| -> Vec<f64> {
        y.iter()
            .copied()
            .filter(|v| v.is_finite() && keep(*v))
            .collect()
    };
    let pos = map_elems(&finite(|v| v >= 0.0), f64::ln_1p);
    let neg = map_elems(&finite(|v| v < 0.0), |v| (-v).ln_1p());
    let n_finite = pos.len() + neg.len();
    if n_finite < 2 {
        return Err(YeoJohnsonError::TooFewObservations {
            n: n_finite,
            min: 2,
        });
    }
    let log_sum = pos.iter().sum::<f64>() - neg.iter().sum::<f64>();
    let nf = n_finite as f64;
    let neg_loglik = |lmbda: f64| -> f64 {
        let (ps, pq) = if lmbda == 0.0 {
            sum_and_squares(&pos, |l| l)
        } else {
            sum_and_squares(&pos, |l| (lmbda * l).exp_m1() / lmbda)
        };
        let k = 2.0 - lmbda;
        let (ns, nq) = if k == 0.0 {
            sum_and_squares(&neg, |l| -l)
        } else {
            sum_and_squares(&neg, |l| -(k * l).exp_m1() / k)
        };
        let (sum, sum_sq) = (ps + ns, pq + nq);
        let mean = sum / nf;
        let var = (sum_sq / nf) - mean * mean;
        if var <= 0.0 {
            return f64::INFINITY;
        }
        0.5 * nf * var.ln() - (lmbda - 1.0) * log_sum
    };
    Ok(golden_section_minimize(&neg_loglik, -2.0, 2.0, 1e-8, 200))
}

/// Pearson Q-Q-correlation λ for Yeo-Johnson.
fn yj_lambda_pearsonr(y: &[f64]) -> Result<f64, YeoJohnsonError> {
    let n_finite = y.iter().filter(|v| v.is_finite()).count();
    let too_few = YeoJohnsonError::TooFewObservations {
        n: n_finite,
        min: 4,
    };
    if n_finite < 4 {
        return Err(too_few);
    }
    qq_correlation_lambda(y, n_finite, yj_forward).ok_or(too_few)
}

/// A Yeo-Johnson transformer that owns its λ. Parallels [`BoxCox`], for
/// series that include zeros or negatives.
///
/// ```ignore
/// let yj = YeoJohnson::fit(&y_train, Lambda::Mle)?;
/// let z_train = yj.transform(&y_train);
/// let z_test  = yj.transform(&y_test);
/// // …model on z_train, forecast z_hat…
/// let y_hat = yj.inverse_transform(&z_hat)?;
/// ```
#[derive(Debug, Clone, Copy)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct YeoJohnson {
    lambda: f64,
}

impl YeoJohnson {
    /// Construct from a known λ. No data required.
    #[inline]
    pub fn new(lambda: f64) -> Self {
        Self { lambda }
    }

    /// Fit to `y` using the supplied [`Lambda`] (or a fixed numeric λ
    /// via `From<f64>`). `Lambda::Guerrero` is not supported.
    pub fn fit(y: &[f64], lambda: impl Into<Lambda>) -> Result<Self, YeoJohnsonError> {
        let lambda = estimate_yj_lambda(y, lambda.into())?;
        Ok(Self { lambda })
    }

    /// The fitted λ.
    #[inline]
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// Apply the forward transform with the stored λ. Never fails:
    /// every real value is in the domain.
    pub fn transform(&self, y: &[f64]) -> Vec<f64> {
        yeo_johnson_apply(y, self.lambda)
    }

    /// Invert the transform with the stored λ.
    pub fn inverse_transform(&self, y: &[f64]) -> Result<Vec<f64>, YeoJohnsonError> {
        inv_yeo_johnson(y, self.lambda)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn box_cox_lmbda_zero_is_ln() {
        let out = box_cox(&[1.0, std::f64::consts::E], 0.0).unwrap();
        assert_eq!(out.lambda, 0.0);
        assert_relative_eq!(
            out.transformed[0],
            0.0,
            max_relative = 1e-12,
            epsilon = 1e-12
        );
        assert_relative_eq!(out.transformed[1], 1.0, max_relative = 1e-12);
    }

    #[test]
    fn box_cox_lmbda_two() {
        // (x^2 - 1) / 2
        let out = box_cox(&[1.0, 2.0, 3.0], 2.0).unwrap();
        assert_relative_eq!(
            out.transformed[0],
            0.0,
            max_relative = 1e-12,
            epsilon = 1e-12
        );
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
        assert_relative_eq!(
            out[2],
            std::f64::consts::E * std::f64::consts::E,
            max_relative = 1e-12
        );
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

    // --- Yeo-Johnson ---

    const YJ_X: [f64; 8] = [-3.5, -1.0, -0.25, 0.0, 0.4, 1.0, 2.5, 7.0];

    /// Mixed-sign, right-skewed fixture shared with the scipy reference.
    fn yj_fixture() -> Vec<f64> {
        (0..120)
            .map(|i| {
                let t = (i as f64) * 0.37;
                (t.sin() + 0.5 * (1.7 * t).cos()).exp() * 3.0 - 2.0
            })
            .collect()
    }

    #[test]
    fn yeo_johnson_matches_scipy_fixed_lambda() {
        // scipy 1.17.1: stats.yeojohnson(x, lmbda=l)
        let cases: [(f64, [f64; 8]); 6] = [
            (
                0.0,
                [
                    -9.625000000000002,
                    -1.5,
                    -0.28125,
                    0.0,
                    0.33647223662121295,
                    std::f64::consts::LN_2,
                    1.252762968495368,
                    2.0794415416798357,
                ],
            ),
            (
                0.5,
                [
                    -5.697294364012261,
                    -1.21895141649746,
                    -0.26502832395824577,
                    0.0,
                    0.3664319132398464,
                    0.8284271247461901,
                    1.7416573867739416,
                    3.6568542494923797,
                ],
            ),
            (1.0, [-3.5, -1.0, -0.25, 0.0, 0.4, 1.0, 2.5, 7.0]),
            (
                2.0,
                [
                    -1.5040773967762742,
                    -std::f64::consts::LN_2,
                    -0.22314355131420976,
                    0.0,
                    0.48,
                    1.5,
                    5.625,
                    31.5,
                ],
            ),
            (
                -1.0,
                [
                    -30.041666666666668,
                    -2.3333333333333335,
                    -0.31770833333333337,
                    0.0,
                    0.28571428571428575,
                    0.5,
                    0.7142857142857143,
                    0.875,
                ],
            ),
            (
                3.0,
                [
                    -0.7777777777777778,
                    -0.5,
                    -0.2,
                    0.0,
                    0.5813333333333334,
                    2.3333333333333335,
                    13.958333333333334,
                    170.33333333333334,
                ],
            ),
        ];
        for (lmbda, want) in cases {
            let out = yeo_johnson(&YJ_X, lmbda).unwrap();
            assert_eq!(out.lambda, lmbda);
            for (g, w) in out.transformed.iter().zip(want.iter()) {
                assert_relative_eq!(g, w, max_relative = 1e-12, epsilon = 1e-15);
            }
        }
    }

    #[test]
    fn yeo_johnson_roundtrips_across_lambdas() {
        for lmbda in [-1.5, -0.5, 0.0, 0.3, 1.0, 2.0, 2.7] {
            let z = yeo_johnson(&YJ_X, lmbda).unwrap().transformed;
            let back = inv_yeo_johnson(&z, lmbda).unwrap();
            for (a, b) in YJ_X.iter().zip(back.iter()) {
                assert_relative_eq!(a, b, max_relative = 1e-10, epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn yeo_johnson_propagates_nan() {
        let out = yeo_johnson(&[1.0, f64::NAN, -2.0], 0.5).unwrap();
        assert!(out.transformed[1].is_nan());
        assert!(out.transformed[0].is_finite() && out.transformed[2].is_finite());
        let back = inv_yeo_johnson(&out.transformed, 0.5).unwrap();
        assert!(back[1].is_nan());
    }

    #[test]
    fn yeo_johnson_empty_input() {
        assert!(yeo_johnson(&[], 0.5).unwrap().transformed.is_empty());
    }

    #[test]
    fn inv_yeo_johnson_rejects_out_of_range() {
        // λ = −1 maps x ≥ 0 into [0, 1); y = 1.5 has no preimage.
        let err = inv_yeo_johnson(&[1.5], -1.0).unwrap_err();
        assert_eq!(
            err,
            YeoJohnsonError::NonInvertible {
                value: 1.5,
                lambda: -1.0
            }
        );
        // λ = 3 maps x < 0 into (−1, 0); y = −2 has no preimage.
        let err = inv_yeo_johnson(&[-2.0], 3.0).unwrap_err();
        assert!(matches!(err, YeoJohnsonError::NonInvertible { .. }));
    }

    #[test]
    fn yeo_johnson_mle_matches_scipy() {
        // scipy 1.17.1: stats.yeojohnson(y) → λ = 0.2992919722887037
        let y = yj_fixture();
        let out = yeo_johnson(&y, Lambda::Mle).unwrap();
        assert_relative_eq!(out.lambda, 0.2992919722887037, epsilon = 1e-6);
        assert_relative_eq!(out.transformed[0], 1.6976766327110586, epsilon = 1e-5);
        assert_relative_eq!(out.transformed[2], 2.3327994233990283, epsilon = 1e-5);
    }

    #[test]
    fn yeo_johnson_mle_ignores_nan() {
        let mut y = yj_fixture();
        let clean = yeo_johnson(&y, Lambda::Mle).unwrap().lambda;
        y.push(f64::NAN);
        let with_nan = yeo_johnson(&y, Lambda::Mle).unwrap().lambda;
        assert_eq!(clean, with_nan);
    }

    #[test]
    fn yeo_johnson_pearsonr_close_to_mle() {
        let y = yj_fixture();
        let mle = yeo_johnson(&y, Lambda::Mle).unwrap().lambda;
        let qq = yeo_johnson(&y, Lambda::Pearsonr).unwrap().lambda;
        assert!((mle - qq).abs() < 0.5, "mle = {mle}, pearsonr = {qq}");
    }

    #[test]
    fn yeo_johnson_rejects_guerrero() {
        let err = yeo_johnson(&yj_fixture(), Lambda::Guerrero { period: 12 }).unwrap_err();
        assert_eq!(err, YeoJohnsonError::UnsupportedLambda);
    }

    #[test]
    fn yeo_johnson_estimators_need_enough_data() {
        let err = yeo_johnson(&[1.0], Lambda::Mle).unwrap_err();
        assert_eq!(err, YeoJohnsonError::TooFewObservations { n: 1, min: 2 });
        let err = yeo_johnson(&[1.0, -2.0, 3.0], Lambda::Pearsonr).unwrap_err();
        assert_eq!(err, YeoJohnsonError::TooFewObservations { n: 3, min: 4 });
    }

    #[test]
    fn yeojohnson_struct_matches_free_function_and_roundtrips() {
        let y = yj_fixture();
        let yj = YeoJohnson::fit(&y, Lambda::Mle).unwrap();
        let free = yeo_johnson(&y, Lambda::Mle).unwrap();
        assert_eq!(yj.lambda(), free.lambda);
        let z = yj.transform(&y);
        assert_eq!(z, free.transformed);
        let back = yj.inverse_transform(&z).unwrap();
        for (a, b) in y.iter().zip(back.iter()) {
            assert_relative_eq!(a, b, max_relative = 1e-10, epsilon = 1e-12);
        }
        assert_eq!(YeoJohnson::new(0.5).lambda(), 0.5);
    }
}
