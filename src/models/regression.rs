//! Linear regression: ordinary least squares, ridge, and lasso.
//!
//! All three fit `y ≈ intercept + x · coefficients` and return a
//! [`RegressionFit`] that can predict from new regressor values.
//!
//! - [`linear_regression`] is ordinary least squares, with standard
//!   errors, t-statistics, and p-values for each coefficient.
//! - [`ridge`] adds a penalty on the size of the coefficients, which
//!   steadies the fit when regressors are many or nearly collinear.
//! - [`lasso`] uses a penalty that sets some coefficients to exactly
//!   zero, which picks out the regressors that matter.
//!
//! Regressors are passed as columns, one slice per variable, the same
//! way [`arima_with_exog`](crate::models::arima_with_exog) takes them.
//! For forecasting, the columns are typically lags of the series and
//! outside variables known in advance.

use crate::diagnostics::dist::f_sf;
use crate::error::RegressionError;
use crate::validation::has_non_finite;

/// Options for [`linear_regression`] and [`ridge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegressionOpts {
    /// Fit an intercept term.
    fit_intercept: bool,
}

impl Default for RegressionOpts {
    /// Fits an intercept.
    fn default() -> Self {
        Self {
            fit_intercept: true,
        }
    }
}

impl RegressionOpts {
    /// The defaults: fit an intercept.
    pub fn new() -> Self {
        Self::default()
    }
    /// Fit an intercept or force the line through the origin.
    ///
    /// Fit an intercept term. Turn it off only when the data is already
    /// centred or the model has to pass through zero.
    pub fn with_fit_intercept(mut self, value: bool) -> Self {
        self.fit_intercept = value;
        self
    }
    /// Whether an intercept is fitted.
    pub fn fit_intercept(&self) -> bool {
        self.fit_intercept
    }
}

/// A fitted linear regression, from [`linear_regression`], [`ridge`], or
/// [`lasso`].
#[derive(Debug, Clone)]
pub struct RegressionFit {
    /// The intercept. `0` when the model was fitted without one.
    pub intercept: f64,
    /// One coefficient per regressor column, in the order given.
    pub coefficients: Vec<f64>,
    /// Standard error of the intercept. `NaN` for a ridge fit or a
    /// model without an intercept.
    pub intercept_std_error: f64,
    /// Standard error of each coefficient. `NaN` for a ridge fit, whose
    /// coefficients are biased on purpose and have no standard error in
    /// the usual sense.
    pub std_errors: Vec<f64>,
    /// In-sample predictions, one per observation.
    pub fitted: Vec<f64>,
    /// `y − fitted`.
    pub residuals: Vec<f64>,
    /// Sum of squared residuals.
    pub sse: f64,
    /// Residual variance, `sse / df_residual`. `NaN` when there are no
    /// degrees of freedom left.
    pub sigma2: f64,
    /// Share of the variance of `y` the model explains. With an
    /// intercept this is `1 − sse / Σ(y − ȳ)²`. Without one it is
    /// `1 − sse / Σy²`, as statsmodels reports it.
    pub r_squared: f64,
    /// `r_squared` adjusted for the number of regressors.
    pub adj_r_squared: f64,
    /// Number of observations.
    pub n: usize,
    /// Observations minus fitted terms (regressors, plus the intercept).
    pub df_residual: usize,
    /// The ridge or lasso penalty. `0` for ordinary least squares.
    pub lambda: f64,
    /// Whether the model has an intercept.
    pub fit_intercept: bool,
}

impl RegressionFit {
    /// Predict from new regressor values.
    ///
    /// `x` holds one column per regressor, in the order used to fit,
    /// all of the same length. Returns one prediction per row.
    ///
    /// ```
    /// use gannet::models::regression::{linear_regression, RegressionOpts};
    ///
    /// let x = [1.0, 2.0, 3.0, 4.0];
    /// let y = [3.1, 4.9, 7.2, 8.8];
    /// let fit = linear_regression(&y, &[&x], RegressionOpts::new()).unwrap();
    /// let next = fit.predict(&[&[5.0, 6.0]]).unwrap();
    /// assert_eq!(next.len(), 2);
    /// assert!(next[1] > next[0]);
    /// ```
    pub fn predict(&self, x: &[&[f64]]) -> Result<Vec<f64>, RegressionError> {
        if x.len() != self.coefficients.len() {
            return Err(RegressionError::ColumnCount {
                expected: self.coefficients.len(),
                got: x.len(),
            });
        }
        let rows = x.first().map_or(0, |c| c.len());
        for column in x {
            if column.len() != rows {
                return Err(RegressionError::LengthMismatch {
                    expected: rows,
                    got: column.len(),
                });
            }
        }
        Ok((0..rows)
            .map(|r| {
                self.intercept
                    + x.iter()
                        .zip(&self.coefficients)
                        .map(|(column, b)| column[r] * b)
                        .sum::<f64>()
            })
            .collect())
    }

    /// The t-statistic of each coefficient: the coefficient over its
    /// standard error. `NaN` for a ridge fit.
    pub fn t_statistics(&self) -> Vec<f64> {
        self.coefficients
            .iter()
            .zip(&self.std_errors)
            .map(|(b, se)| b / se)
            .collect()
    }

    /// Two-sided p-value of each coefficient, for the null hypothesis
    /// that it is zero, from the t distribution with `df_residual`
    /// degrees of freedom. `NaN` for a ridge fit.
    pub fn p_values(&self) -> Vec<f64> {
        let df = self.df_residual as f64;
        self.t_statistics()
            .iter()
            .map(|t| {
                if t.is_nan() || self.df_residual == 0 {
                    f64::NAN
                } else {
                    // A squared t variable is F with (1, df) degrees.
                    f_sf(t * t, 1.0, df)
                }
            })
            .collect()
    }
}

/// Ordinary least squares regression of `y` on the columns of `x`.
///
/// Solves by Householder QR, which stays accurate when the regressors
/// are correlated. Standard errors assume independent errors with
/// constant variance.
///
/// `x` may be empty when an intercept is fitted: the model is then the
/// mean of `y`.
///
/// Coefficients, standard errors, and R² match statsmodels' `OLS` and
/// scikit-learn's `LinearRegression`.
///
/// ```
/// use gannet::models::regression::{linear_regression, RegressionOpts};
///
/// // y = 1 + 2·a − b, with a little noise.
/// let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
/// let b = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0];
/// let y = [1.1, 3.9, 3.0, 6.1, 4.9, 8.0];
/// let fit = linear_regression(&y, &[&a, &b], RegressionOpts::new()).unwrap();
/// assert!((fit.coefficients[0] - 2.0).abs() < 0.2);
/// assert!((fit.coefficients[1] + 1.0).abs() < 0.2);
/// assert!(fit.r_squared > 0.99);
/// ```
///
/// # Errors
///
/// - [`RegressionError::LengthMismatch`] when a column's length differs
///   from `y`'s.
/// - [`RegressionError::NonFinite`] for a `NaN` or infinity anywhere.
/// - [`RegressionError::NoRegressors`] when `x` is empty and no
///   intercept is fitted.
/// - [`RegressionError::TooFewObservations`] when there are fewer
///   observations than terms to fit.
/// - [`RegressionError::Singular`] when the regressors are collinear,
///   or one is constant alongside an intercept. Use [`ridge`] there.
pub fn linear_regression(
    y: &[f64],
    x: &[&[f64]],
    opts: RegressionOpts,
) -> Result<RegressionFit, RegressionError> {
    check_inputs(y, x, opts)?;
    let n = y.len();
    let terms = x.len() + opts.fit_intercept as usize;
    if n < terms {
        return Err(RegressionError::TooFewObservations { n, min: terms });
    }
    let mut design: Vec<Vec<f64>> = Vec::with_capacity(terms);
    if opts.fit_intercept {
        design.push(vec![1.0; n]);
    }
    design.extend(x.iter().map(|c| c.to_vec()));
    let solution = solve_qr(design, y.to_vec(), terms).ok_or(RegressionError::Singular)?;

    let offset = opts.fit_intercept as usize;
    let intercept = if opts.fit_intercept {
        solution.beta[0]
    } else {
        0.0
    };
    let coefficients = solution.beta[offset..].to_vec();
    let mut fit = summarise(y, x, intercept, coefficients, opts, 0.0);
    let scale = |d: f64| (fit.sigma2 * d).sqrt();
    fit.std_errors = solution.inv_diag[offset..]
        .iter()
        .map(|&d| scale(d))
        .collect();
    if opts.fit_intercept {
        fit.intercept_std_error = scale(solution.inv_diag[0]);
    }
    Ok(fit)
}

/// Ridge regression: least squares with a penalty of `lambda` times the
/// sum of squared coefficients.
///
/// The penalty shrinks coefficients toward zero. That trades a little
/// bias for a steadier fit, and it makes collinear regressors solvable.
/// `lambda = 0` is ordinary least squares, and larger values shrink
/// more.
///
/// The intercept is not penalised, and the regressors are used as
/// given: put them on a common scale first, for example with
/// [`StandardScaler`](crate::transforms::StandardScaler), or the
/// penalty falls hardest on the columns with the smallest units.
///
/// This is scikit-learn's `Ridge(alpha = lambda)`, and the coefficients
/// match it. Standard errors are `NaN`: ridge estimates are biased by
/// design. `sigma2` and `df_residual` count terms as least squares
/// would, which overstates the terms a ridge fit uses.
///
/// ```
/// use gannet::models::regression::{ridge, RegressionOpts};
///
/// // Two copies of the same regressor: least squares can't split them.
/// let a = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let y = [2.0, 4.1, 5.9, 8.2, 9.9];
/// let fit = ridge(&y, &[&a, &a], 0.1, RegressionOpts::new()).unwrap();
/// // Ridge shares the effect equally between them.
/// assert!((fit.coefficients[0] - fit.coefficients[1]).abs() < 1e-9);
/// ```
///
/// # Errors
///
/// As [`linear_regression`], plus [`RegressionError::InvalidLambda`]
/// for a negative or non-finite `lambda`. With `lambda > 0` the fit
/// always exists, so there is no minimum number of observations beyond
/// one and no `Singular` error.
pub fn ridge(
    y: &[f64],
    x: &[&[f64]],
    lambda: f64,
    opts: RegressionOpts,
) -> Result<RegressionFit, RegressionError> {
    if !(lambda >= 0.0 && lambda.is_finite()) {
        return Err(RegressionError::InvalidLambda(lambda));
    }
    if lambda == 0.0 {
        return linear_regression(y, x, opts);
    }
    check_inputs(y, x, opts)?;
    let n = y.len();
    let k = x.len();
    if k == 0 {
        // Only an unpenalised intercept: the mean of y.
        return linear_regression(y, x, opts).map(|mut fit| {
            fit.lambda = lambda;
            fit
        });
    }

    // With an intercept, centre everything so it drops out, then add it
    // back from the means.
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
    let (y_mean, x_means): (f64, Vec<f64>) = if opts.fit_intercept {
        (mean(y), x.iter().map(|c| mean(c)).collect())
    } else {
        (0.0, vec![0.0; k])
    };
    // Least squares on the data stacked over √λ·I is the ridge solution.
    let root = lambda.sqrt();
    let design: Vec<Vec<f64>> = x
        .iter()
        .zip(&x_means)
        .enumerate()
        .map(|(j, (column, m))| {
            let mut col: Vec<f64> = column.iter().map(|v| v - m).collect();
            col.extend((0..k).map(|i| if i == j { root } else { 0.0 }));
            col
        })
        .collect();
    let mut target: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    target.extend(std::iter::repeat(0.0).take(k));
    let solution = solve_qr(design, target, k).ok_or(RegressionError::Singular)?;

    let coefficients = solution.beta;
    let intercept = if opts.fit_intercept {
        y_mean
            - x_means
                .iter()
                .zip(&coefficients)
                .map(|(m, b)| m * b)
                .sum::<f64>()
    } else {
        0.0
    };
    Ok(summarise(y, x, intercept, coefficients, opts, lambda))
}

/// Sweeps over the coefficients before [`lasso`] gives up.
const LASSO_MAX_SWEEPS: usize = 100_000;

/// Lasso regression: least squares with a penalty of `lambda` times the
/// sum of the absolute coefficients.
///
/// Where ridge shrinks every coefficient a little, the lasso sets the
/// weakest to exactly zero. Use it to find which of many regressors, or
/// which lags, carry the signal. `lambda = 0` is ordinary least
/// squares, and a large enough `lambda` zeroes every coefficient.
///
/// The objective is scikit-learn's:
///
/// ```text
/// (1 / 2n) · Σ (y − intercept − x·b)²  +  lambda · Σ |b|
/// ```
///
/// so `lambda` here is `alpha` in `sklearn.linear_model.Lasso`, and the
/// coefficients match it. Note the `1 / 2n`: this `lambda` is on a
/// different scale from [`ridge`]'s.
///
/// The intercept is not penalised, and the regressors are used as
/// given: put them on a common scale first, for example with
/// [`StandardScaler`](crate::transforms::StandardScaler).
///
/// Solved by cyclic coordinate descent, run until no coefficient moves
/// by more than a rounding-level amount. Standard errors are `NaN`, and
/// `sigma2` and `df_residual` count terms as least squares would.
///
/// ```
/// use gannet::models::regression::{lasso, RegressionOpts};
///
/// // y depends on a, not on b.
/// let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
/// let b = [0.3, -0.2, 0.1, 0.4, -0.3, 0.2, -0.1, 0.0];
/// let y = [2.1, 3.9, 6.2, 8.0, 9.8, 12.1, 14.0, 15.9];
/// let fit = lasso(&y, &[&a, &b], 0.1, RegressionOpts::new()).unwrap();
/// assert!(fit.coefficients[0] > 1.5);
/// assert_eq!(fit.coefficients[1], 0.0);
/// ```
///
/// # Errors
///
/// As [`linear_regression`], except that collinear and constant
/// columns are allowed and one observation is enough, plus
/// [`RegressionError::InvalidLambda`] for a negative or non-finite
/// `lambda` and [`RegressionError::NotConverged`] if the descent runs
/// out of sweeps.
pub fn lasso(
    y: &[f64],
    x: &[&[f64]],
    lambda: f64,
    opts: RegressionOpts,
) -> Result<RegressionFit, RegressionError> {
    if !(lambda >= 0.0 && lambda.is_finite()) {
        return Err(RegressionError::InvalidLambda(lambda));
    }
    if lambda == 0.0 {
        return linear_regression(y, x, opts);
    }
    check_inputs(y, x, opts)?;
    let n = y.len();
    let k = x.len();
    let nf = n as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / nf;
    let (y_mean, x_means): (f64, Vec<f64>) = if opts.fit_intercept {
        (mean(y), x.iter().map(|c| mean(c)).collect())
    } else {
        (0.0, vec![0.0; k])
    };
    let columns: Vec<Vec<f64>> = x
        .iter()
        .zip(&x_means)
        .map(|(column, m)| column.iter().map(|v| v - m).collect())
        .collect();
    // Mean square of each column.
    let scale: Vec<f64> = columns
        .iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>() / nf)
        .collect();
    let mut residual: Vec<f64> = y.iter().map(|v| v - y_mean).collect();
    let y_scale = (residual.iter().map(|v| v * v).sum::<f64>() / nf).sqrt();
    let mut beta = vec![0.0; k];
    let mut converged = y_scale == 0.0;
    for _ in 0..LASSO_MAX_SWEEPS {
        if converged {
            break;
        }
        // Largest change this sweep, in units of the fitted values.
        let mut moved: f64 = 0.0;
        for j in 0..k {
            if scale[j] == 0.0 {
                continue;
            }
            let dot: f64 = columns[j].iter().zip(&residual).map(|(a, r)| a * r).sum();
            let rho = dot / nf + scale[j] * beta[j];
            // Soft threshold.
            let updated = (rho.abs() - lambda).max(0.0) * rho.signum() / scale[j];
            let step = updated - beta[j];
            if step != 0.0 {
                for (r, a) in residual.iter_mut().zip(&columns[j]) {
                    *r -= step * a;
                }
                beta[j] = updated;
                moved = moved.max(step.abs() * scale[j].sqrt());
            }
        }
        converged = moved <= 1e-13 * y_scale;
    }
    if !converged {
        return Err(RegressionError::NotConverged);
    }
    let intercept = if opts.fit_intercept {
        y_mean - x_means.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>()
    } else {
        0.0
    };
    Ok(summarise(y, x, intercept, beta, opts, lambda))
}

/// Shape and finiteness checks shared by the fits.
fn check_inputs(y: &[f64], x: &[&[f64]], opts: RegressionOpts) -> Result<(), RegressionError> {
    if x.is_empty() && !opts.fit_intercept {
        return Err(RegressionError::NoRegressors);
    }
    for column in x {
        if column.len() != y.len() {
            return Err(RegressionError::LengthMismatch {
                expected: y.len(),
                got: column.len(),
            });
        }
    }
    if y.is_empty() {
        return Err(RegressionError::TooFewObservations { n: 0, min: 1 });
    }
    if has_non_finite(y) || x.iter().any(|c| has_non_finite(c)) {
        return Err(RegressionError::NonFinite);
    }
    Ok(())
}

/// Fitted values, residuals, and goodness of fit for given estimates.
/// Standard errors start as `NaN`.
fn summarise(
    y: &[f64],
    x: &[&[f64]],
    intercept: f64,
    coefficients: Vec<f64>,
    opts: RegressionOpts,
    lambda: f64,
) -> RegressionFit {
    let n = y.len();
    let k = coefficients.len();
    let fitted: Vec<f64> = (0..n)
        .map(|r| {
            intercept
                + x.iter()
                    .zip(&coefficients)
                    .map(|(column, b)| column[r] * b)
                    .sum::<f64>()
        })
        .collect();
    let residuals: Vec<f64> = y.iter().zip(&fitted).map(|(a, f)| a - f).collect();
    let sse: f64 = residuals.iter().map(|e| e * e).sum();
    let terms = k + opts.fit_intercept as usize;
    let df_residual = n.saturating_sub(terms);
    let sigma2 = if df_residual > 0 {
        sse / df_residual as f64
    } else {
        f64::NAN
    };
    let total: f64 = if opts.fit_intercept {
        let y_mean = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|v| (v - y_mean).powi(2)).sum()
    } else {
        y.iter().map(|v| v * v).sum()
    };
    let r_squared = if total > 0.0 {
        1.0 - sse / total
    } else {
        f64::NAN
    };
    let df_total = (n - opts.fit_intercept as usize) as f64;
    let adj_r_squared = if df_residual > 0 {
        1.0 - (1.0 - r_squared) * df_total / df_residual as f64
    } else {
        f64::NAN
    };
    RegressionFit {
        intercept,
        coefficients,
        intercept_std_error: f64::NAN,
        std_errors: vec![f64::NAN; k],
        fitted,
        residuals,
        sse,
        sigma2,
        r_squared,
        adj_r_squared,
        n,
        df_residual,
        lambda,
        fit_intercept: opts.fit_intercept,
    }
}

struct QrSolution {
    beta: Vec<f64>,
    /// Diagonal of `(AᵀA)⁻¹`.
    inv_diag: Vec<f64>,
}

/// Least squares by Householder QR. `columns` is the design matrix, one
/// vector per column, each as long as `target`. Returns `None` when the
/// columns are linearly dependent.
fn solve_qr(mut columns: Vec<Vec<f64>>, mut target: Vec<f64>, k: usize) -> Option<QrSolution> {
    let rows = target.len();
    if k == 0 {
        return Some(QrSolution {
            beta: Vec::new(),
            inv_diag: Vec::new(),
        });
    }
    if rows < k {
        return None;
    }
    // Upper-triangular R, row-major k × k.
    let mut r = vec![0.0; k * k];
    let norms: Vec<f64> = columns
        .iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    for j in 0..k {
        // Reflect column j so that everything below row j becomes zero.
        let tail: f64 = columns[j][j..].iter().map(|v| v * v).sum::<f64>().sqrt();
        // What is left of the column after removing the earlier ones is
        // noise relative to its original size: the column is dependent.
        if !(tail > norms[j] * 1e-11) || norms[j] == 0.0 {
            return None;
        }
        let alpha = if columns[j][j] > 0.0 { -tail } else { tail };
        let mut v: Vec<f64> = columns[j][j..].to_vec();
        v[0] -= alpha;
        let vtv: f64 = v.iter().map(|x| x * x).sum();
        r[j * k + j] = alpha;
        if vtv > 0.0 {
            let reflect = |col: &mut [f64]| {
                let dot: f64 = v.iter().zip(col.iter()).map(|(a, b)| a * b).sum();
                let scale = 2.0 * dot / vtv;
                for (c, a) in col.iter_mut().zip(&v) {
                    *c -= scale * a;
                }
            };
            for later in columns.iter_mut().skip(j + 1) {
                reflect(&mut later[j..]);
            }
            reflect(&mut target[j..]);
        }
        for (c, column) in columns.iter().enumerate().skip(j + 1) {
            r[j * k + c] = column[j];
        }
    }
    // Back-substitute R·beta = Qᵀy.
    let mut beta = vec![0.0; k];
    for i in (0..k).rev() {
        let mut s = target[i];
        for c in i + 1..k {
            s -= r[i * k + c] * beta[c];
        }
        beta[i] = s / r[i * k + i];
    }
    // (AᵀA)⁻¹ = R⁻¹·R⁻ᵀ, so its diagonal is the squared row norms of R⁻¹.
    let mut inv = vec![0.0; k * k];
    for c in 0..k {
        for i in (0..=c).rev() {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for m in i + 1..=c {
                s -= r[i * k + m] * inv[m * k + c];
            }
            inv[i * k + c] = s / r[i * k + i];
        }
    }
    let inv_diag = (0..k)
        .map(|i| (i..k).map(|c| inv[i * k + c].powi(2)).sum())
        .collect();
    Some(QrSolution { beta, inv_diag })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference: tests/golden/regression_reference.py (statsmodels OLS,
    // scikit-learn Ridge).
    const OLS_PARAMS: &[f64] = &[
        1.4717417112389,
        2.0343549156009457,
        -1.0264277504281936,
        0.3120658384908113,
    ];
    const OLS_BSE: &[f64] = &[
        0.017738100526060667,
        0.0709560819365877,
        0.05735891959202818,
        0.006840935593333744,
    ];
    const OLS_PVALUES: &[f64] = &[
        1.0309466060725326e-42,
        2.188843203214919e-26,
        1.6789742667881648e-19,
        1.88346604589312e-33,
    ];
    const OLS_SUMMARY: &[f64] = &[
        0.41355157521046826,
        0.01148754375584634,
        0.9860435297228102,
        0.9848804905330444,
        36.0,
    ];
    const OLS_NC_PARAMS: &[f64] = &[2.5866639017532624, -0.8139797616793771, 0.1713628963046555];
    const OLS_NC_BSE: &[f64] = &[0.966109286193563, 0.7836534122955262, 0.0906359062499488];
    const OLS_NC_PVALUES: &[f64] = &[
        0.010996825320662554,
        0.30568543070314047,
        0.06651882504196127,
    ];
    const OLS_NC_SUMMARY: &[f64] = &[
        79.49527988239491,
        2.148521077902565,
        0.19543534836749832,
        0.1302003766135117,
        37.0,
    ];
    const RIDGE_1: &[f64] = &[
        1.4822602266977927,
        1.3517030875483682,
        -0.6563071979165528,
        0.29800881603134854,
    ];
    const RIDGE_10: &[f64] = &[
        1.4936199731277908,
        0.3377146604711844,
        -0.14603032730291338,
        0.26964318784943747,
    ];
    const RIDGE_NC: &[f64] = &[
        0.0,
        1.2000099199868255,
        -0.23708132550191455,
        0.14190566236687938,
    ];
    const RIDGE_DUP: &[f64] = &[1.2708972524438742, 0.5061226092800544, 0.5061226092800539];

    const LASSO_SMALL: &[f64] = &[
        1.4732242747754691,
        1.8023611386920337,
        -0.8568351428841864,
        0.30589082779942345,
    ];
    const LASSO_MID: &[f64] = &[
        1.495809705291195,
        0.027566147468495686,
        0.0,
        0.2587779877339575,
    ];
    const LASSO_NC: &[f64] = &[0.0, 1.4460872980757578, 0.0, 0.1401767478475354];
    const LASSO_DUP: &[f64] = &[1.2796406935973677, 0.8117735524783827, 0.0];

    fn lcg(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect()
    }

    /// `(y, [a, b, c])`, as the reference script builds them.
    fn data() -> (Vec<f64>, [Vec<f64>; 3]) {
        let n = 40;
        let (a, e) = (lcg(n, 1), lcg(n, 4));
        let b: Vec<f64> = lcg(n, 2).iter().zip(&a).map(|(b, a)| b + 0.6 * a).collect();
        let c: Vec<f64> = lcg(n, 3).iter().map(|c| 10.0 * c).collect();
        let y = (0..n)
            .map(|i| 1.5 + 2.0 * a[i] - b[i] + 0.3 * c[i] + 0.4 * e[i])
            .collect();
        (y, [a, b, c])
    }

    fn close(got: f64, want: f64, rel: f64) -> bool {
        (got - want).abs() <= rel * want.abs().max(1e-300)
    }

    #[test]
    fn ols_matches_statsmodels() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        let fit = linear_regression(&y, &x, RegressionOpts::new()).unwrap();
        assert!(close(fit.intercept, OLS_PARAMS[0], 1e-10));
        assert!(close(fit.intercept_std_error, OLS_BSE[0], 1e-9));
        let p = fit.p_values();
        for j in 0..3 {
            assert!(
                close(fit.coefficients[j], OLS_PARAMS[j + 1], 1e-10),
                "coef {j}"
            );
            assert!(close(fit.std_errors[j], OLS_BSE[j + 1], 1e-9), "se {j}");
            assert!(close(p[j], OLS_PVALUES[j + 1], 1e-6), "p {j}: {}", p[j]);
        }
        assert!(close(fit.sse, OLS_SUMMARY[0], 1e-10));
        assert!(close(fit.sigma2, OLS_SUMMARY[1], 1e-10));
        assert!(close(fit.r_squared, OLS_SUMMARY[2], 1e-12));
        assert!(close(fit.adj_r_squared, OLS_SUMMARY[3], 1e-12));
        assert_eq!(fit.df_residual as f64, OLS_SUMMARY[4]);
        assert_eq!((fit.n, fit.lambda, fit.fit_intercept), (40, 0.0, true));
        // Residuals are orthogonal to the regressors and sum to zero.
        assert!(fit.residuals.iter().sum::<f64>().abs() < 1e-10);
        assert!(
            fit.residuals
                .iter()
                .zip(&a)
                .map(|(e, v)| e * v)
                .sum::<f64>()
                .abs()
                < 1e-10
        );
    }

    #[test]
    fn ols_without_intercept_matches_statsmodels() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        let fit =
            linear_regression(&y, &x, RegressionOpts::new().with_fit_intercept(false)).unwrap();
        assert_eq!(fit.intercept, 0.0);
        assert!(fit.intercept_std_error.is_nan());
        let p = fit.p_values();
        for j in 0..3 {
            assert!(
                close(fit.coefficients[j], OLS_NC_PARAMS[j], 1e-10),
                "coef {j}"
            );
            assert!(close(fit.std_errors[j], OLS_NC_BSE[j], 1e-9), "se {j}");
            assert!(close(p[j], OLS_NC_PVALUES[j], 1e-6), "p {j}: {}", p[j]);
        }
        assert!(close(fit.sse, OLS_NC_SUMMARY[0], 1e-10));
        assert!(close(fit.sigma2, OLS_NC_SUMMARY[1], 1e-10));
        assert!(close(fit.r_squared, OLS_NC_SUMMARY[2], 1e-11));
        assert!(close(fit.adj_r_squared, OLS_NC_SUMMARY[3], 1e-11));
        assert_eq!(fit.df_residual as f64, OLS_NC_SUMMARY[4]);
    }

    #[test]
    fn ridge_matches_scikit_learn() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        let cases: [(&[f64], f64, bool); 3] = [
            (RIDGE_1, 1.0, true),
            (RIDGE_10, 10.0, true),
            (RIDGE_NC, 2.5, false),
        ];
        for (want, lambda, intercept) in cases {
            let opts = RegressionOpts::new().with_fit_intercept(intercept);
            let fit = ridge(&y, &x, lambda, opts).unwrap();
            assert!(
                (fit.intercept - want[0]).abs() < 1e-10,
                "lambda {lambda}: intercept"
            );
            for j in 0..3 {
                assert!(
                    close(fit.coefficients[j], want[j + 1], 1e-9),
                    "lambda {lambda}: coef {j}"
                );
            }
            assert_eq!(fit.lambda, lambda);
            assert!(fit.std_errors.iter().all(|v| v.is_nan()));
            assert!(fit.p_values().iter().all(|v| v.is_nan()));
        }
        // A larger penalty shrinks the coefficients.
        let size = |l: f64| -> f64 {
            ridge(&y, &x, l, RegressionOpts::new())
                .unwrap()
                .coefficients
                .iter()
                .map(|b| b * b)
                .sum()
        };
        assert!(size(10.0) < size(1.0) && size(1.0) < size(0.0));
    }

    #[test]
    fn collinear_columns_fail_in_ols_and_work_in_ridge() {
        let (y, [a, _, _]) = data();
        let x: [&[f64]; 2] = [&a, &a];
        assert_eq!(
            linear_regression(&y, &x, RegressionOpts::new()).unwrap_err(),
            RegressionError::Singular
        );
        // A constant column duplicates the intercept.
        let ones = vec![3.0; 40];
        let with_const: [&[f64]; 2] = [&a, &ones];
        assert_eq!(
            linear_regression(&y, &with_const, RegressionOpts::new()).unwrap_err(),
            RegressionError::Singular
        );
        let fit = ridge(&y, &x, 0.5, RegressionOpts::new()).unwrap();
        assert!((fit.intercept - RIDGE_DUP[0]).abs() < 1e-10);
        assert!(close(fit.coefficients[0], RIDGE_DUP[1], 1e-9));
        assert!(close(fit.coefficients[1], RIDGE_DUP[2], 1e-9));
    }

    #[test]
    fn ridge_with_zero_penalty_is_ols() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        let ols = linear_regression(&y, &x, RegressionOpts::new()).unwrap();
        let zero = ridge(&y, &x, 0.0, RegressionOpts::new()).unwrap();
        assert_eq!(ols.coefficients, zero.coefficients);
        assert_eq!(ols.std_errors, zero.std_errors);
    }

    #[test]
    fn predict_reproduces_the_fitted_values() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        for fit in [
            linear_regression(&y, &x, RegressionOpts::new()).unwrap(),
            ridge(&y, &x, 2.0, RegressionOpts::new()).unwrap(),
        ] {
            let again = fit.predict(&x).unwrap();
            for (p, f) in again.iter().zip(&fit.fitted) {
                assert!((p - f).abs() < 1e-12);
            }
            assert_eq!(
                fit.predict(&[&a, &b]).unwrap_err(),
                RegressionError::ColumnCount {
                    expected: 3,
                    got: 2
                }
            );
            assert_eq!(
                fit.predict(&[&a[..5], &b[..5], &c[..4]]).unwrap_err(),
                RegressionError::LengthMismatch {
                    expected: 5,
                    got: 4
                }
            );
        }
    }

    #[test]
    fn intercept_only_model_is_the_mean() {
        let y = [2.0, 4.0, 9.0];
        let fit = linear_regression(&y, &[], RegressionOpts::new()).unwrap();
        assert!((fit.intercept - 5.0).abs() < 1e-12);
        assert!(fit.coefficients.is_empty());
        assert_eq!(fit.predict(&[]).unwrap(), Vec::<f64>::new());
        // Standard error of a mean: s / sqrt(n).
        let s2 = (9.0 + 1.0 + 16.0) / 2.0;
        assert!((fit.intercept_std_error - (s2 / 3.0_f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn a_perfect_fit_uses_every_degree_of_freedom() {
        let x = [1.0, 2.0];
        let y = [3.0, 5.0];
        let fit = linear_regression(&y, &[&x], RegressionOpts::new()).unwrap();
        assert!((fit.intercept - 1.0).abs() < 1e-12 && (fit.coefficients[0] - 2.0).abs() < 1e-12);
        assert_eq!(fit.df_residual, 0);
        assert!(fit.sigma2.is_nan() && fit.std_errors[0].is_nan() && fit.p_values()[0].is_nan());
    }

    #[test]
    fn bad_inputs_are_errors() {
        let y = [1.0, 2.0, 3.0, 4.0];
        let x = [1.0, 3.0, 2.0, 5.0];
        let opts = RegressionOpts::new();
        assert_eq!(
            linear_regression(&y, &[&x[..3]], opts).unwrap_err(),
            RegressionError::LengthMismatch {
                expected: 4,
                got: 3
            }
        );
        assert_eq!(
            linear_regression(&y, &[], opts.with_fit_intercept(false)).unwrap_err(),
            RegressionError::NoRegressors
        );
        assert_eq!(
            linear_regression(&y[..1], &[&x[..1]], opts).unwrap_err(),
            RegressionError::TooFewObservations { n: 1, min: 2 }
        );
        assert_eq!(
            linear_regression(&[], &[], opts).unwrap_err(),
            RegressionError::TooFewObservations { n: 0, min: 1 }
        );
        let with_nan = [1.0, f64::NAN, 3.0, 4.0];
        assert_eq!(
            linear_regression(&with_nan, &[&x], opts).unwrap_err(),
            RegressionError::NonFinite
        );
        assert_eq!(
            linear_regression(&y, &[&with_nan], opts).unwrap_err(),
            RegressionError::NonFinite
        );
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                ridge(&y, &[&x], bad, opts).unwrap_err(),
                RegressionError::InvalidLambda(_)
            ));
        }
        // Ridge needs no minimum sample: one row is enough.
        assert!(ridge(&y[..1], &[&x[..1]], 1.0, opts).is_ok());
    }

    #[test]
    fn lasso_matches_scikit_learn() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        for (lambda, intercept, want) in [
            (0.01, true, LASSO_SMALL),
            (0.1, true, LASSO_MID),
            (0.05, false, LASSO_NC),
        ] {
            let opts = RegressionOpts::new().with_fit_intercept(intercept);
            let fit = lasso(&y, &x, lambda, opts).unwrap();
            assert!(
                (fit.intercept - want[0]).abs() < 1e-9,
                "intercept at {lambda}"
            );
            for j in 0..3 {
                let got = fit.coefficients[j];
                assert!(
                    (got - want[j + 1]).abs() < 1e-9,
                    "coef {j} at {lambda}: {got}"
                );
                // Dropped regressors are exactly zero.
                assert_eq!(got == 0.0, want[j + 1] == 0.0, "zero pattern {j}");
            }
            assert_eq!(fit.lambda, lambda);
            assert!(fit.std_errors.iter().all(|v| v.is_nan()));
            assert!(fit.p_values().iter().all(|v| v.is_nan()));
            let sse: f64 = fit.residuals.iter().map(|e| e * e).sum();
            assert!(close(fit.sse, sse, 1e-12));
        }
        // Two identical columns: one takes the weight, the other is dropped.
        let fit = lasso(&y, &[&a, &a], 0.02, RegressionOpts::new()).unwrap();
        assert!((fit.intercept - LASSO_DUP[0]).abs() < 1e-9);
        assert!((fit.coefficients[0] - LASSO_DUP[1]).abs() < 1e-9);
        assert_eq!(fit.coefficients[1], 0.0);
    }

    #[test]
    fn lasso_limits_and_errors() {
        let (y, [a, b, c]) = data();
        let x: [&[f64]; 3] = [&a, &b, &c];
        // No penalty is least squares.
        let ols = linear_regression(&y, &x, RegressionOpts::new()).unwrap();
        let zero = lasso(&y, &x, 0.0, RegressionOpts::new()).unwrap();
        assert_eq!(zero.coefficients, ols.coefficients);
        // A tiny penalty lands next to it.
        let tiny = lasso(&y, &x, 1e-9, RegressionOpts::new()).unwrap();
        for j in 0..3 {
            assert!((tiny.coefficients[j] - ols.coefficients[j]).abs() < 1e-6);
        }
        // A heavy one leaves the mean.
        let heavy = lasso(&y, &x, 100.0, RegressionOpts::new()).unwrap();
        assert_eq!(heavy.coefficients, [0.0; 3]);
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        assert!((heavy.intercept - mean).abs() < 1e-12);
        assert_eq!(
            heavy.predict(&[&[1.0], &[2.0], &[3.0]]).unwrap(),
            [heavy.intercept]
        );
        // Constant columns and a constant target are fine.
        let ones = vec![1.0; y.len()];
        let fit = lasso(&y, &[&ones, &c], 0.01, RegressionOpts::new()).unwrap();
        assert_eq!(fit.coefficients[0], 0.0);
        let flat = lasso(&ones, &x, 0.01, RegressionOpts::new()).unwrap();
        assert_eq!(
            (flat.intercept, flat.coefficients.as_slice()),
            (1.0, &[0.0; 3][..])
        );

        for bad in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(matches!(
                lasso(&y, &x, bad, RegressionOpts::new()).unwrap_err(),
                RegressionError::InvalidLambda(_)
            ));
        }
        assert_eq!(
            lasso(&y[..10], &x, 0.1, RegressionOpts::new()).unwrap_err(),
            RegressionError::LengthMismatch {
                expected: 10,
                got: 40
            }
        );
        let mut bad = a.clone();
        bad[3] = f64::NAN;
        assert_eq!(
            lasso(&y, &[&bad], 0.1, RegressionOpts::new()).unwrap_err(),
            RegressionError::NonFinite
        );
    }
}
