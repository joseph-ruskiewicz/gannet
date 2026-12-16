//! Stationarity and unit-root tests.
//!
//! The tests come in two families with opposite null hypotheses:
//!
//! - [`kpss`] has the null that the series **is** stationary (around a
//!   level or a trend). Rejecting it says to difference.
//! - [`adf`], [`phillips_perron`], and [`zivot_andrews`] have the null
//!   that the series has a **unit root**. Rejecting it says the series
//!   is stationary. ADF handles serial correlation with lagged
//!   differences, Phillips-Perron with a long-run variance correction,
//!   and Zivot-Andrews allows one structural break at an unknown date.
//!
//! Running one of each family is a useful cross-check: a series that
//! KPSS rejects and ADF doesn't is a clear case for differencing.
//!
//! To turn these tests into a number of differences, see
//! [`ndiffs`](super::ndiffs).

use crate::validation::all_finite;

/// Result of a KPSS test.
#[derive(Debug, Clone, Copy)]
pub struct KpssResult {
    /// KPSS statistic.
    pub statistic: f64,
    /// Truncation lag `L` used for the Newey-West long-run variance.
    pub lag_used: usize,
    /// Asymptotic critical value at α = 0.05.
    pub critical_5pct: f64,
    /// Linear-interpolated p-value against the (0.01, 0.025, 0.05, 0.10)
    /// critical-value grid. Clamped to [0.01, 0.10]; "0.10" means
    /// `p ≥ 0.10` (cannot reject) and "0.01" means `p ≤ 0.01`.
    pub p_value: f64,
    /// True iff we reject stationarity at α = 0.05 (`statistic > critical_5pct`).
    /// `auto_arima` interprets this as "needs differencing."
    pub reject_stationarity: bool,
}

/// Choice of deterministic regressor to detrend against before the
/// stationarity check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KpssRegression {
    /// Test for stationarity around a constant (default — appropriate
    /// for selecting `d` in ARIMA).
    Constant,
    /// Test for stationarity around a linear trend (use when the
    /// series has a deterministic linear trend you want to exclude).
    ConstantTrend,
}

/// KPSS stationarity test.
///
/// Returns the test statistic, asymptotic 5% critical value, and an
/// interpolated p-value. The null hypothesis is *stationarity*; reject
/// (and difference) when `statistic > critical_5pct`, or equivalently
/// `p_value < 0.05`.
///
/// The test needs at least 3 observations. With fewer, the statistic and
/// p-value are `NaN` and `reject_stationarity` is false.
pub fn kpss(y: &[f64], regression: KpssRegression) -> KpssResult {
    let n = y.len();
    if n < 3 {
        let crits = match regression {
            KpssRegression::Constant => 0.463,
            KpssRegression::ConstantTrend => 0.146,
        };
        return KpssResult {
            statistic: f64::NAN,
            lag_used: 0,
            critical_5pct: crits,
            p_value: f64::NAN,
            reject_stationarity: false,
        };
    }

    // 1. Residuals from the deterministic regression.
    let residuals: Vec<f64> = match regression {
        KpssRegression::Constant => {
            let mean: f64 = y.iter().sum::<f64>() / n as f64;
            y.iter().map(|v| v - mean).collect()
        }
        KpssRegression::ConstantTrend => {
            let nf = n as f64;
            let sum_t = (n - 1) as f64 * nf / 2.0;
            let sum_t2 = (n - 1) as f64 * nf * (2.0 * (n - 1) as f64 + 1.0) / 6.0;
            let sum_y: f64 = y.iter().sum();
            let sum_ty: f64 = y.iter().enumerate().map(|(t, v)| t as f64 * v).sum();
            // OLS for (a + b·t): solve 2x2 normal equations.
            let det = nf * sum_t2 - sum_t * sum_t;
            let a = (sum_t2 * sum_y - sum_t * sum_ty) / det;
            let b = (nf * sum_ty - sum_t * sum_y) / det;
            (0..n).map(|t| y[t] - a - b * t as f64).collect()
        }
    };

    // 2. Partial sums of residuals.
    let partial: Vec<f64> = residuals
        .iter()
        .scan(0.0f64, |acc, &v| {
            *acc += v;
            Some(*acc)
        })
        .collect();
    let s_sq = crate::linalg::dot(&partial, &partial);

    // 3. Long-run variance via Newey-West (Bartlett kernel). Truncation
    //    lag from Schwert's rule (statsmodels' "auto" default):
    //    L = floor(12 · (n/100)^(1/4)).
    let lag = ((12.0 * (n as f64 / 100.0).powf(0.25)).floor() as usize).max(1);
    let lag = lag.min(n.saturating_sub(1));
    let mut s2 = crate::linalg::dot(&residuals, &residuals) / n as f64;
    for k in 1..=lag {
        let acov = crate::linalg::dot(&residuals[k..], &residuals[..n - k]) / n as f64;
        let w = 1.0 - k as f64 / (lag + 1) as f64;
        s2 += 2.0 * w * acov;
    }

    let statistic = s_sq / ((n as f64).powi(2) * s2);

    // 4. Critical values (KPSS 1992 Table 1, asymptotic).
    //    For "Constant" (level stationarity) and "ConstantTrend" (trend
    //    stationarity). Columns: 1%, 2.5%, 5%, 10%.
    let crits = match regression {
        KpssRegression::Constant => [0.739, 0.574, 0.463, 0.347],
        KpssRegression::ConstantTrend => [0.216, 0.176, 0.146, 0.119],
    };
    let p_value = interp_p_value(statistic, &crits);
    let critical_5pct = crits[2];

    KpssResult {
        statistic,
        lag_used: lag,
        critical_5pct,
        p_value,
        reject_stationarity: statistic > critical_5pct,
    }
}

/// Linear interpolation of `statistic` against the descending critical-
/// value grid `(0.01, 0.025, 0.05, 0.10)` → `p_value`. Clamped to the
/// grid bounds: statistics above the 1% critical map to `0.01`, below
/// the 10% critical map to `0.10`.
fn interp_p_value(statistic: f64, crits: &[f64; 4]) -> f64 {
    let probs = [0.01_f64, 0.025, 0.05, 0.10];
    if statistic >= crits[0] {
        return 0.01;
    }
    if statistic <= crits[3] {
        return 0.10;
    }
    for i in 0..3 {
        if statistic >= crits[i + 1] {
            let t = (crits[i] - statistic) / (crits[i] - crits[i + 1]);
            return probs[i] + t * (probs[i + 1] - probs[i]);
        }
    }
    0.10
}

// ----------------------------------------------------------------------
// Unit-root tests: ADF, Phillips-Perron, Zivot-Andrews
// ----------------------------------------------------------------------

/// Deterministic terms in the test regression of [`adf`] and
/// [`phillips_perron`].
///
/// Pick the one that matches what the series would look like if it were
/// stationary: flat around zero, flat around some level, or following a
/// straight line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnitRootRegression {
    /// No constant and no trend. Only for a series known to have a zero
    /// mean, such as residuals.
    None,
    /// A constant. The usual choice.
    #[default]
    Constant,
    /// A constant and a linear trend. Use it when the series trends:
    /// the alternative is then "stationary around a trend line".
    ConstantTrend,
}

impl UnitRootRegression {
    fn has_const(self) -> bool {
        self != UnitRootRegression::None
    }

    fn has_trend(self) -> bool {
        self == UnitRootRegression::ConstantTrend
    }

    /// Number of deterministic terms.
    fn terms(self) -> usize {
        self.has_const() as usize + self.has_trend() as usize
    }
}

/// How [`adf`] and [`zivot_andrews`] pick the number of lagged
/// differences in the test regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LagSelection {
    /// Try every lag count from 0 to the maximum and keep the one with
    /// the lowest AIC.
    #[default]
    Aic,
    /// The same search, scored by BIC. It tends to pick fewer lags.
    Bic,
    /// Use the maximum lag as given, with no search.
    Fixed,
}

/// Result of a unit-root test ([`adf`] or [`phillips_perron`]).
///
/// The null hypothesis is that the series has a unit root, so it is
/// **not** stationary. A statistic below the critical value (more
/// negative), or a small `p_value`, rejects that and points to a
/// stationary series. This is the reverse of [`kpss`], whose null is
/// stationarity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UnitRootResult {
    /// The test statistic. More negative is stronger evidence against a
    /// unit root.
    pub statistic: f64,
    /// Approximate p-value from MacKinnon's (1994) response surface.
    pub p_value: f64,
    /// Lags used: lagged differences in the regression for [`adf`], the
    /// Newey-West truncation lag for [`phillips_perron`].
    pub lags_used: usize,
    /// Observations in the test regression, after losing some to
    /// differencing and lags.
    pub n_obs: usize,
    /// Critical value at the 1% level, from MacKinnon (2010), adjusted
    /// for the sample size.
    pub critical_1pct: f64,
    /// Critical value at the 5% level.
    pub critical_5pct: f64,
    /// Critical value at the 10% level.
    pub critical_10pct: f64,
    /// True when the unit root is rejected at the 5% level
    /// (`statistic < critical_5pct`): the series looks stationary.
    pub reject_unit_root: bool,
}

impl UnitRootResult {
    fn undefined() -> Self {
        UnitRootResult {
            statistic: f64::NAN,
            p_value: f64::NAN,
            lags_used: 0,
            n_obs: 0,
            critical_1pct: f64::NAN,
            critical_5pct: f64::NAN,
            critical_10pct: f64::NAN,
            reject_unit_root: false,
        }
    }

    fn new(statistic: f64, regression: UnitRootRegression, lags_used: usize, n_obs: usize) -> Self {
        let [c1, c5, c10] = mackinnon_crit(regression, n_obs);
        UnitRootResult {
            statistic,
            p_value: mackinnon_p(statistic, regression),
            lags_used,
            n_obs,
            critical_1pct: c1,
            critical_5pct: c5,
            critical_10pct: c10,
            reject_unit_root: statistic < c5,
        }
    }
}

/// Options for [`adf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AdfOpts {
    /// Deterministic terms in the regression.
    regression: UnitRootRegression,
    /// Largest number of lagged differences to consider. `None` uses
    /// Schwert's rule, `ceil(12 · (n / 100)^(1/4))`. Either way it is
    /// capped so the regression keeps enough observations.
    max_lag: Option<usize>,
    /// How to choose the lag count up to `max_lag`.
    lag_selection: LagSelection,
}

impl AdfOpts {
    /// Set the deterministic regression terms.
    ///
    /// Deterministic terms in the regression.
    pub fn with_regression(mut self, value: UnitRootRegression) -> Self {
        self.regression = value;
        self
    }
    /// Set the largest lag count, or use `None` for the automatic rule.
    ///
    /// Largest number of lagged differences to consider. `None` uses
    /// Schwert's rule, `ceil(12 · (n / 100)^(1/4))`. Either way it is
    /// capped so the regression keeps enough observations.
    pub fn with_max_lag(mut self, value: Option<usize>) -> Self {
        self.max_lag = value;
        self
    }
    /// Set the lag-selection rule.
    ///
    /// How to choose the lag count up to `max_lag`.
    pub fn with_lag_selection(mut self, value: LagSelection) -> Self {
        self.lag_selection = value;
        self
    }
    /// Deterministic regression terms.
    pub fn regression(&self) -> UnitRootRegression {
        self.regression
    }
    /// Maximum lag count.
    pub fn max_lag(&self) -> Option<usize> {
        self.max_lag
    }
    /// Lag-selection rule.
    pub fn lag_selection(&self) -> LagSelection {
        self.lag_selection
    }
}

/// Augmented Dickey-Fuller test for a unit root.
///
/// Fits
///
/// ```text
/// Δy_t = [c + δ·t] + γ·y_{t−1} + Σ_{i=1..p} φ_i·Δy_{t−i} + ε_t
/// ```
///
/// and returns the t-statistic on `γ`. Under the null of a unit root
/// `γ = 0`. The lagged differences soak up serial correlation in the
/// errors, and `p` is chosen by [`AdfOpts::lag_selection`].
///
/// With default options this matches statsmodels' `adfuller(y)`:
/// a constant, Schwert's maximum lag, and AIC lag selection.
///
/// Every field of the result is `NaN` (and `reject_unit_root` false)
/// when the test can't be run: the series is too short, is constant,
/// holds a non-finite value, or makes the regression singular.
///
/// ```
/// use gannet::diagnostics::{adf, AdfOpts};
///
/// // A straight line plus a wiggle, differenced once, is stationary.
/// let y: Vec<f64> = (0..200)
///     .map(|t| 0.5 * t as f64 + ((t * 37 % 11) as f64 - 5.0))
///     .collect();
/// let diff: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
/// assert!(adf(&diff, AdfOpts::default()).reject_unit_root);
/// ```
pub fn adf(y: &[f64], opts: AdfOpts) -> UnitRootResult {
    match adf_core(y, opts) {
        Some((stat, lags, n_obs)) => UnitRootResult::new(stat, opts.regression, lags, n_obs),
        None => UnitRootResult::undefined(),
    }
}

/// The ADF statistic, the lag count used, and the regression's
/// observation count.
pub(super) fn adf_core(y: &[f64], opts: AdfOpts) -> Option<(f64, usize, usize)> {
    let n = y.len();
    if !testable(y) {
        return None;
    }
    let reg = opts.regression;
    // Keep at least as many observations as regressors, as statsmodels
    // does: max_lag <= n/2 − terms − 1.
    let cap = (n / 2).checked_sub(reg.terms() + 1)?;
    let max_lag = opts.max_lag.unwrap_or_else(|| schwert_lag(n)).min(cap);
    let diff: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();

    // Regression on rows `start..` of the differenced series, with
    // `lags` lagged differences. Column 0 is the lagged level.
    let fit = |lags: usize, start: usize| -> Option<Ols> {
        let rows = diff.len() - start;
        let mut cols: Vec<Vec<f64>> = Vec::with_capacity(lags + 2);
        cols.push(y[start..start + rows].to_vec());
        for i in 1..=lags {
            cols.push(diff[start - i..start - i + rows].to_vec());
        }
        if reg.has_trend() {
            cols.push((1..=rows).map(|t| t as f64).collect());
        }
        ols(&cols, &diff[start..], reg.has_const())
    };

    let lags = match opts.lag_selection {
        LagSelection::Fixed => max_lag,
        criterion => {
            // Score every candidate on the same rows so the criteria
            // are comparable. The candidates are nested, so one pass
            // gives every residual sum of squares. If that pass can't
            // factor its matrix, fit each candidate on its own.
            let rows = (diff.len() - max_lag) as f64;
            let ssr = nested_ssr(y, &diff, max_lag, reg).unwrap_or_else(|| {
                (0..=max_lag)
                    .map(|lags| fit(lags, max_lag).map_or(f64::NAN, |f| f.ssr))
                    .collect()
            });
            let penalty = match criterion {
                LagSelection::Bic => rows.ln(),
                _ => 2.0,
            };
            let mut best: Option<(f64, usize)> = None;
            for (lags, &ssr) in ssr.iter().enumerate() {
                let k = lags + 1 + reg.terms();
                if ssr <= 0.0 || ssr.is_nan() || rows <= k as f64 {
                    continue;
                }
                let ic = rows * (ssr / rows).ln() + penalty * k as f64;
                if best.is_none_or(|(b, _)| ic < b) {
                    best = Some((ic, lags));
                }
            }
            best?.1
        }
    };

    let f = fit(lags, lags)?;
    let stat = f.t(0);
    stat.is_finite().then_some((stat, lags, f.n))
}

/// Options for [`phillips_perron`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PhillipsPerronOpts {
    /// Deterministic terms in the regression.
    regression: UnitRootRegression,
    /// Truncation lag of the Newey-West long-run variance. `None` uses
    /// `ceil(12 · (n / 100)^(1/4))`.
    lags: Option<usize>,
}

impl PhillipsPerronOpts {
    /// Set deterministic regression terms.
    ///
    /// Deterministic terms in the regression.
    pub fn with_regression(mut self, value: UnitRootRegression) -> Self {
        self.regression = value;
        self
    }
    /// Set the Newey-West truncation lag, or `None` for the automatic rule.
    ///
    /// Truncation lag of the Newey-West long-run variance. `None` uses
    /// `ceil(12 · (n / 100)^(1/4))`.
    pub fn with_lags(mut self, value: Option<usize>) -> Self {
        self.lags = value;
        self
    }
    /// Deterministic regression terms.
    pub fn regression(&self) -> UnitRootRegression {
        self.regression
    }
    /// Newey-West truncation lag.
    pub fn lags(&self) -> Option<usize> {
        self.lags
    }
}

/// Phillips-Perron test for a unit root (the `Z_τ` form).
///
/// Fits the plain Dickey-Fuller regression
///
/// ```text
/// y_t = [c + δ·t] + ρ·y_{t−1} + u_t
/// ```
///
/// with no lagged differences, then corrects the t-statistic on
/// `ρ = 1` for serial correlation and changing variance in `u_t`, using
/// a Newey-West (Bartlett kernel) long-run variance. It tests the same
/// null as [`adf`] and uses the same p-values and critical values.
///
/// Compared with ADF there is no lag order to choose for the
/// regression, and the correction copes with heteroskedastic errors.
/// It is known to reject too often when the errors have a strong
/// negative moving-average part.
///
/// The statistic matches `arch.unitroot.PhillipsPerron` in Python and
/// R's `urca::ur.pp(type = "Z-tau")`.
///
/// Every field of the result is `NaN` (and `reject_unit_root` false)
/// when the test can't be run: the series is too short, is constant,
/// holds a non-finite value, or makes the regression singular.
///
/// ```
/// use gannet::diagnostics::{phillips_perron, PhillipsPerronOpts};
///
/// let y: Vec<f64> = (0..200).map(|t| (t * 37 % 11) as f64 - 5.0).collect();
/// let r = phillips_perron(&y, PhillipsPerronOpts::default());
/// assert!(r.reject_unit_root);
/// ```
pub fn phillips_perron(y: &[f64], opts: PhillipsPerronOpts) -> UnitRootResult {
    let reg = opts.regression;
    let len = y.len();
    if !testable(y) || len < reg.terms() + 3 {
        return UnitRootResult::undefined();
    }
    let n = len - 1;
    let mut cols = vec![y[..n].to_vec()];
    if reg.has_trend() {
        cols.push((1..=n).map(|t| t as f64).collect());
    }
    let Some(f) = ols(&cols, &y[1..], reg.has_const()) else {
        return UnitRootResult::undefined();
    };
    let lags = opts.lags.unwrap_or_else(|| schwert_lag(len)).min(n - 1);

    let nf = n as f64;
    let u = &f.resid;
    let gamma0 = f.ssr / nf;
    let mut lam2 = f.ssr;
    for j in 1..=lags {
        let w = 1.0 - j as f64 / (lags + 1) as f64;
        let cross: f64 = u[j..].iter().zip(u).map(|(a, b)| a * b).sum();
        lam2 += 2.0 * w * cross;
    }
    lam2 /= nf;

    let s = (f.ssr / (n - f.k) as f64).sqrt();
    let sigma = f.se(0);
    let rho = f.beta[0];
    let stat = (gamma0 / lam2).sqrt() * (rho - 1.0) / sigma
        - 0.5 * (lam2 - gamma0) / lam2.sqrt() * (nf * sigma / s);
    if !stat.is_finite() {
        return UnitRootResult::undefined();
    }
    UnitRootResult::new(stat, reg, lags, n)
}

/// Where [`zivot_andrews`] allows the structural break.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreakRegression {
    /// A one-time shift in the level.
    #[default]
    Constant,
    /// A one-time change in the slope of the trend.
    Trend,
    /// Both at once.
    ConstantTrend,
}

/// Options for [`zivot_andrews`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZivotAndrewsOpts {
    /// What is allowed to break.
    regression: BreakRegression,
    /// Share of the sample at each end where no break is searched for,
    /// in `[0, 1/3]`.
    trim: f64,
    /// Largest number of lagged differences to consider. `None` uses
    /// Schwert's rule.
    max_lag: Option<usize>,
    /// How to choose the lag count. The search runs once, on an ADF
    /// regression with a constant and trend and no break.
    lag_selection: LagSelection,
}

impl ZivotAndrewsOpts {
    /// Set the break regression form.
    ///
    /// What is allowed to break.
    pub fn with_regression(mut self, value: BreakRegression) -> Self {
        self.regression = value;
        self
    }
    /// Set the sample fraction trimmed at each end.
    ///
    /// Share of the sample at each end where no break is searched for,
    /// in `[0, 1/3]`.
    pub fn with_trim(mut self, value: f64) -> Self {
        self.trim = value;
        self
    }
    /// Set the maximum lag count, or `None` for the automatic rule.
    ///
    /// Largest number of lagged differences to consider. `None` uses
    /// Schwert's rule.
    pub fn with_max_lag(mut self, value: Option<usize>) -> Self {
        self.max_lag = value;
        self
    }
    /// Set the lag-selection rule.
    ///
    /// How to choose the lag count. The search runs once, on an ADF
    /// regression with a constant and trend and no break.
    pub fn with_lag_selection(mut self, value: LagSelection) -> Self {
        self.lag_selection = value;
        self
    }
    /// Break regression form.
    pub fn regression(&self) -> BreakRegression {
        self.regression
    }
    /// Trim fraction.
    pub fn trim(&self) -> f64 {
        self.trim
    }
    /// Maximum lag count.
    pub fn max_lag(&self) -> Option<usize> {
        self.max_lag
    }
    /// Lag-selection rule.
    pub fn lag_selection(&self) -> LagSelection {
        self.lag_selection
    }
}

impl Default for ZivotAndrewsOpts {
    /// statsmodels' defaults: a break in the level, 15% trimmed from
    /// each end, and AIC lag selection up to Schwert's maximum.
    fn default() -> Self {
        ZivotAndrewsOpts {
            regression: BreakRegression::Constant,
            trim: 0.15,
            max_lag: None,
            lag_selection: LagSelection::Aic,
        }
    }
}

/// Result of a [`zivot_andrews`] test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZivotAndrewsResult {
    /// The smallest (most negative) unit-root t-statistic over all
    /// candidate break dates.
    pub statistic: f64,
    /// p-value interpolated from Zivot and Andrews' simulated
    /// distribution. It bottoms out at `0.00001` and tops out at
    /// `0.999`.
    pub p_value: f64,
    /// Lagged differences in the regression.
    pub lags_used: usize,
    /// Index of the last observation before the break that gave the
    /// smallest statistic.
    pub break_index: usize,
    /// Critical value at the 1% level.
    pub critical_1pct: f64,
    /// Critical value at the 5% level.
    pub critical_5pct: f64,
    /// Critical value at the 10% level.
    pub critical_10pct: f64,
    /// True when the unit root is rejected at the 5% level
    /// (`statistic < critical_5pct`): the series looks stationary around
    /// a broken trend.
    pub reject_unit_root: bool,
}

impl ZivotAndrewsResult {
    fn undefined() -> Self {
        ZivotAndrewsResult {
            statistic: f64::NAN,
            p_value: f64::NAN,
            lags_used: 0,
            break_index: 0,
            critical_1pct: f64::NAN,
            critical_5pct: f64::NAN,
            critical_10pct: f64::NAN,
            reject_unit_root: false,
        }
    }
}

/// Zivot-Andrews test for a unit root, allowing one structural break at
/// an unknown date.
///
/// A level shift or a change of slope can make a stationary series look
/// like it has a unit root to [`adf`]. This test adds a break dummy to
/// the ADF regression, tries every break date in the untrimmed middle
/// of the sample, and keeps the date that gives the most negative
/// t-statistic on the lagged level. The null is still a unit root
/// (with no break). The alternative is a series that is stationary
/// around a trend with one break.
///
/// Because the break date is chosen to hurt the null most, the critical
/// values are further out than ADF's: `−4.81` at 5% for a level break
/// against about `−2.86`.
///
/// Matches statsmodels' `zivot_andrews`, including its choice of the
/// lag count from a no-break ADF regression.
///
/// Every field of the result is `NaN` (and `reject_unit_root` false)
/// when the test can't be run: the series is too short, is constant,
/// holds a non-finite value, `trim` is outside `[0, 1/3]`, or no break
/// date gives a regression that can be solved.
///
/// ```
/// use gannet::diagnostics::{zivot_andrews, ZivotAndrewsOpts};
///
/// // Stationary wiggle around a level that jumps at t = 120.
/// let y: Vec<f64> = (0..200)
///     .map(|t| (t * 37 % 11) as f64 + if t >= 120 { 40.0 } else { 0.0 })
///     .collect();
/// let r = zivot_andrews(&y, ZivotAndrewsOpts::default());
/// assert!(r.reject_unit_root);
/// assert!((r.break_index as i64 - 119).abs() <= 1);
/// ```
pub fn zivot_andrews(y: &[f64], opts: ZivotAndrewsOpts) -> ZivotAndrewsResult {
    let n = y.len();
    if !testable(y) || !(0.0..=1.0 / 3.0).contains(&opts.trim) {
        return ZivotAndrewsResult::undefined();
    }
    let lags = match opts.lag_selection {
        LagSelection::Fixed => opts
            .max_lag
            .unwrap_or_else(|| (12.0 * (n as f64 / 100.0).powf(0.25)) as usize),
        lag_selection => {
            let base = AdfOpts {
                regression: UnitRootRegression::ConstantTrend,
                max_lag: opts.max_lag,
                lag_selection,
            };
            match adf_core(y, base) {
                Some((_, lags, _)) => lags,
                None => return ZivotAndrewsResult::undefined(),
            }
        }
    };
    let with_shift = opts.regression != BreakRegression::Trend;
    let with_slope = opts.regression != BreakRegression::Constant;
    let fixed_cols = 2 + lags; // lagged level, trend, lagged differences
    let k = fixed_cols + 1 + with_shift as usize + with_slope as usize;
    if n < lags + 2 || n - 1 - lags <= k {
        return ZivotAndrewsResult::undefined();
    }
    let rows = n - 1 - lags;
    let diff: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();

    // Row i is time t = i + lags + 1. Column 0 is the lagged level.
    let time = |i: usize| i + lags + 1;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    cols.push(y[lags..lags + rows].to_vec());
    cols.push((0..rows).map(|i| time(i) as f64).collect());
    for l in 1..=lags {
        cols.push(diff[lags - l..lags - l + rows].to_vec());
    }
    let shift_col = with_shift.then(|| {
        cols.push(vec![0.0; rows]);
        cols.len() - 1
    });
    let slope_col = with_slope.then(|| {
        cols.push(vec![0.0; rows]);
        cols.len() - 1
    });
    let endog = &diff[lags..];

    let trimmed = (n as f64 * opts.trim) as usize;
    let breaks = trimmed + 1..=n - trimmed;
    // Scan every break date cheaply, then refit the winner in full so
    // the reported statistic comes from the same QR fit as before. If
    // the scan can't run, fit every date in full.
    let scan = za_scan(
        &cols[..fixed_cols],
        endog,
        lags,
        with_shift,
        with_slope,
        breaks.clone(),
    );
    // The t-statistic on the lagged level with the break at `bp`, from
    // a full fit.
    let mut stat_at = |bp: usize| -> Option<f64> {
        if let Some(c) = shift_col {
            for (i, v) in cols[c].iter_mut().enumerate() {
                *v = (time(i) >= bp) as u8 as f64;
            }
        }
        if let Some(c) = slope_col {
            // With a level shift in the model the slope dummy starts at
            // the break. Without one, statsmodels starts it a step
            // early; follow that so the statistics agree.
            let origin = if with_shift { bp } else { bp - 1 };
            let offset = if with_shift { 0.0 } else { 1.0 };
            for (i, v) in cols[c].iter_mut().enumerate() {
                let t = time(i);
                *v = if t >= origin {
                    (t - origin) as f64 + offset
                } else {
                    0.0
                };
            }
        }
        let stat = ols(&cols, endog, true)?.t(0);
        stat.is_finite().then_some(stat)
    };
    let lowest = |stats: &mut dyn Iterator<Item = (usize, f64)>| -> Option<(f64, usize)> {
        let mut best: Option<(f64, usize)> = None;
        for (bp, stat) in stats {
            if stat.is_finite() && best.is_none_or(|(b, _)| stat < b) {
                best = Some((stat, bp));
            }
        }
        best
    };
    let best = match scan {
        Some(stats) => lowest(&mut breaks.clone().zip(stats))
            .and_then(|(_, bp)| stat_at(bp).map(|stat| (stat, bp))),
        None => None,
    }
    .or_else(|| {
        let mut all = breaks.filter_map(|bp| stat_at(bp).map(|s| (bp, s)));
        lowest(&mut all)
    });
    let Some((statistic, bp)) = best else {
        return ZivotAndrewsResult::undefined();
    };

    let table: &[(f64, f64)] = match opts.regression {
        BreakRegression::Constant => &ZA_TABLE_C,
        BreakRegression::Trend => &ZA_TABLE_T,
        BreakRegression::ConstantTrend => &ZA_TABLE_CT,
    };
    let crit = |pct: f64| table.iter().find(|r| r.0 == pct).map_or(f64::NAN, |r| r.1);
    let critical_5pct = crit(5.0);
    ZivotAndrewsResult {
        statistic,
        p_value: za_p_value(statistic, table),
        lags_used: lags,
        break_index: bp - 1,
        critical_1pct: crit(1.0),
        critical_5pct,
        critical_10pct: crit(10.0),
        reject_unit_root: statistic < critical_5pct,
    }
}

/// Whether a series can go into a unit-root regression at all: a few
/// points, all finite, not constant.
fn testable(y: &[f64]) -> bool {
    y.len() >= 4 && all_finite(y) && y.iter().any(|&v| v != y[0])
}

/// Schwert's rule for the maximum lag: `ceil(12 · (n / 100)^(1/4))`.
fn schwert_lag(n: usize) -> usize {
    (12.0 * (n as f64 / 100.0).powf(0.25)).ceil() as usize
}

/// The Zivot-Andrews t-statistic on the lagged level for every break
/// date in `breaks`, without refitting the regression each time.
///
/// Only the break dummies change from one date to the next. So the
/// fixed columns (`fixed`: the lagged level first, then the trend and
/// the lagged differences) are orthogonalised once, and each date then
/// needs only the dummies' inner products with that basis. The dummies
/// are a step and a ramp, so those inner products are suffix sums that
/// update in constant time as the break moves. Each date costs
/// `O(columns)` in place of a full `O(n · columns²)` fit.
///
/// Entries are `NaN` where the dummies are collinear with the rest.
/// `None` if the fixed columns are themselves collinear.
fn za_scan(
    fixed: &[Vec<f64>],
    endog: &[f64],
    lags: usize,
    with_shift: bool,
    with_slope: bool,
    breaks: std::ops::RangeInclusive<usize>,
) -> Option<Vec<f64>> {
    use crate::linalg::dot;
    let rows = endog.len();
    let nf = rows as f64;
    let centred = |v: &[f64]| -> Vec<f64> {
        let m = v.iter().sum::<f64>() / nf;
        v.iter().map(|x| x - m).collect()
    };
    let y = centred(endog);

    // Orthonormal basis of the centred fixed columns, by Gram-Schmidt
    // run twice per column. The lagged level goes last, so its
    // coefficient is the last basis coordinate over `r_level`.
    let kf = fixed.len();
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(kf);
    let mut r_level = 0.0;
    for c in (1..kf).chain(std::iter::once(0)) {
        let mut v = centred(&fixed[c]);
        let scale = dot(&v, &v).sqrt();
        for _ in 0..2 {
            for basis in &q {
                let proj = dot(basis, &v);
                for (x, b) in v.iter_mut().zip(basis) {
                    *x -= proj * b;
                }
            }
        }
        let norm = dot(&v, &v).sqrt();
        if norm.partial_cmp(&(scale * 1e-10)) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        for x in &mut v {
            *x /= norm;
        }
        r_level = norm;
        q.push(v);
    }
    let g: Vec<f64> = q.iter().map(|b| dot(b, &y)).collect();
    let base_ssr = dot(&y, &y) - dot(&g, &g);

    // Suffix sums over rows `s..`: Σv and Σv·i, for each basis vector
    // and for y. Indices 0..kf are the basis, kf is y.
    let nb = with_shift as usize + with_slope as usize;
    let dof = rows as f64 - (kf + nb + 1) as f64;
    let value = |c: usize, i: usize| if c < kf { q[c][i] } else { y[i] };
    let mut sum = vec![0.0; kf + 1];
    let mut sum_i = vec![0.0; kf + 1];
    // The slope dummy starts a step before the break when there is no
    // level shift in the model.
    let back = if with_shift { 0 } else { 1 };
    let start_of = |bp: usize| (bp - back).saturating_sub(lags + 1).min(rows);
    let mut s = start_of(*breaks.start());
    for c in 0..=kf {
        for i in s..rows {
            let v = value(c, i);
            sum[c] += v;
            sum_i[c] += v * i as f64;
        }
    }

    let mut out = Vec::with_capacity(breaks.clone().count());
    for bp in breaks {
        let next = start_of(bp);
        while s < next {
            for c in 0..=kf {
                let v = value(c, s);
                sum[c] -= v;
                sum_i[c] -= v * s as f64;
            }
            s += 1;
        }
        let count = (rows - s) as f64;
        if s == 0 || s >= rows {
            // The step is constant over the sample.
            out.push(f64::NAN);
            continue;
        }
        // Slope dummy on row i ≥ s is i + shift.
        let origin = bp - back;
        let shift = (lags + 1) as f64 - origin as f64 + back as f64;
        // Σi and Σi² over s..rows.
        let (a, b) = (s as f64, rows as f64);
        let si = (b * (b - 1.0) - a * (a - 1.0)) / 2.0;
        let si2 = ((b - 1.0) * b * (2.0 * b - 1.0) - (a - 1.0) * a * (2.0 * a - 1.0)) / 6.0;
        let ramp_sum = si + shift * count;
        let ramp_sq = si2 + 2.0 * shift * si + shift * shift * count;

        // Inner products of each dummy with the basis (c) and with y
        // (h), and the dummies' own centred cross-products (bb).
        let mut c = [vec![0.0; 0], vec![0.0; 0]];
        let mut h = [0.0; 2];
        let mut bb = [[0.0; 2]; 2];
        let mut idx = 0;
        if with_shift {
            c[idx] = sum[..kf].to_vec();
            h[idx] = sum[kf];
            bb[idx][idx] = count - count * count / nf;
            idx += 1;
        }
        if with_slope {
            c[idx] = (0..kf).map(|j| sum_i[j] + shift * sum[j]).collect();
            h[idx] = sum_i[kf] + shift * sum[kf];
            bb[idx][idx] = ramp_sq - ramp_sum * ramp_sum / nf;
            if idx == 1 {
                let cross = ramp_sum - count * ramp_sum / nf;
                bb[0][1] = cross;
                bb[1][0] = cross;
            }
        }
        // Schur complement of the dummies, and its right-hand side.
        let mut sc = [[0.0; 2]; 2];
        let mut rhs = [0.0; 2];
        for i in 0..nb {
            rhs[i] = h[i] - dot(&c[i], &g);
            for j in 0..nb {
                sc[i][j] = bb[i][j] - dot(&c[i], &c[j]);
            }
        }
        let last = [
            c[0].last().copied().unwrap_or(0.0),
            c[1].last().copied().unwrap_or(0.0),
        ];
        // x = S⁻¹·rhs and w = S⁻¹·last.
        let (x, w) = if nb == 1 {
            if sc[0][0].partial_cmp(&(bb[0][0] * 1e-10)) != Some(std::cmp::Ordering::Greater) {
                out.push(f64::NAN);
                continue;
            }
            ([rhs[0] / sc[0][0], 0.0], [last[0] / sc[0][0], 0.0])
        } else {
            let det = sc[0][0] * sc[1][1] - sc[0][1] * sc[1][0];
            if sc[0][0].partial_cmp(&(bb[0][0] * 1e-10)) != Some(std::cmp::Ordering::Greater)
                || det.partial_cmp(&(sc[0][0] * bb[1][1] * 1e-10))
                    != Some(std::cmp::Ordering::Greater)
            {
                out.push(f64::NAN);
                continue;
            }
            let solve = |v: [f64; 2]| {
                [
                    (sc[1][1] * v[0] - sc[0][1] * v[1]) / det,
                    (sc[0][0] * v[1] - sc[1][0] * v[0]) / det,
                ]
            };
            (solve(rhs), solve(last))
        };
        let ssr = base_ssr - (rhs[0] * x[0] + rhs[1] * x[1]);
        let beta = (g[kf - 1] - (last[0] * x[0] + last[1] * x[1])) / r_level;
        let var = ssr / dof * (1.0 + last[0] * w[0] + last[1] * w[1]) / (r_level * r_level);
        out.push(beta / var.sqrt());
    }
    Some(out)
}

/// Residual sums of squares of the ADF regressions with `0..=max_lag`
/// lagged differences, all fitted on the rows from `max_lag` on.
///
/// The regressions are nested: each adds one lag to the one before. So
/// one Cholesky factor of the full cross-product matrix gives them all,
/// since the fit with the first `j` columns leaves
/// `‖y‖² − z₁² − … − z_j²`, where `z = L⁻¹X'y`. The cross-products of
/// the lag columns are sums over a sliding window, so each comes from
/// its diagonal neighbour in constant time. The whole pass costs
/// `O(n · max_lag)`, against `O(n · max_lag³)` for fitting each
/// candidate on its own.
///
/// The normal equations lose digits a QR fit keeps, so this is used
/// only to rank the candidates. The test statistic comes from a QR fit
/// of the winner. `None` if the matrix isn't positive definite to
/// working precision.
fn nested_ssr(
    y: &[f64],
    diff: &[f64],
    max_lag: usize,
    reg: UnitRootRegression,
) -> Option<Vec<f64>> {
    let start = max_lag;
    let rows = diff.len().checked_sub(start)?;
    if rows == 0 {
        return None;
    }
    let centre = reg.has_const();
    let centred = |v: &[f64]| -> Vec<f64> {
        if !centre {
            return v.to_vec();
        }
        let m = v.iter().sum::<f64>() / v.len() as f64;
        v.iter().map(|x| x - m).collect()
    };
    // A constant in the regression absorbs any shift of the lagged
    // differences, so centre them once, up front. The window means left
    // over are then tiny and the correction below loses nothing.
    let d = centred(diff);
    let target = centred(&diff[start..]);
    let mut fixed = vec![centred(&y[start..start + rows])];
    if reg.has_trend() {
        let trend: Vec<f64> = (1..=rows).map(|t| t as f64).collect();
        fixed.push(centred(&trend));
    }
    let m = fixed.len();
    let k = m + max_lag;
    let dot = |a: &[f64], b: &[f64]| -> f64 { crate::linalg::dot(a, b) };
    let lag = |i: usize| &d[start - i..start - i + rows];

    // Lower triangle of X'X, and X'y.
    let mut gram = vec![0.0; k * k];
    let mut rhs = vec![0.0; k];
    for a in 0..m {
        for b in 0..=a {
            gram[a * k + b] = dot(&fixed[a], &fixed[b]);
        }
        rhs[a] = dot(&fixed[a], &target);
    }
    if max_lag > 0 {
        // Window sums of each lag column, by sliding the window back.
        let mut sums = vec![0.0; max_lag + 1];
        sums[1] = lag(1).iter().sum();
        for i in 1..max_lag {
            sums[i + 1] = sums[i] + d[start - i - 1] - d[start - i - 1 + rows];
        }
        let n = rows as f64;
        let adjust = |i: usize, j: usize| if centre { sums[i] * sums[j] / n } else { 0.0 };
        for i in 1..=max_lag {
            let col = lag(i);
            for (a, f) in fixed.iter().enumerate() {
                gram[(m + i - 1) * k + a] = dot(f, col);
            }
            rhs[m + i - 1] = dot(col, &target);
        }
        // raw[i][j] = Σ lag_i · lag_j. The first column directly, the
        // rest from the entry up and to the left.
        let mut raw = vec![0.0; (max_lag + 1) * (max_lag + 1)];
        let w = max_lag + 1;
        for i in 1..=max_lag {
            raw[i * w + 1] = dot(lag(i), lag(1));
        }
        for i in 2..=max_lag {
            for j in 2..=i {
                raw[i * w + j] = raw[(i - 1) * w + (j - 1)] + d[start - i] * d[start - j]
                    - d[start - i + rows] * d[start - j + rows];
            }
        }
        for i in 1..=max_lag {
            for j in 1..=i {
                gram[(m + i - 1) * k + (m + j - 1)] = raw[i * w + j] - adjust(i, j);
            }
        }
    }

    // Cholesky row by row, with the forward solve folded in.
    let mut l = vec![0.0; k * k];
    let mut z = vec![0.0; k];
    let mut left = dot(&target, &target);
    let mut ssr = Vec::with_capacity(max_lag + 1);
    for i in 0..k {
        for j in 0..=i {
            let mut s = gram[i * k + j];
            for c in 0..j {
                s -= l[i * k + c] * l[j * k + c];
            }
            if i == j {
                if s.partial_cmp(&(gram[i * k + i] * 1e-10)) != Some(std::cmp::Ordering::Greater) {
                    return None;
                }
                l[i * k + i] = s.sqrt();
            } else {
                l[i * k + j] = s / l[j * k + j];
            }
        }
        let mut s = rhs[i];
        for c in 0..i {
            s -= l[i * k + c] * z[c];
        }
        z[i] = s / l[i * k + i];
        left -= z[i] * z[i];
        if i + 1 >= m {
            ssr.push(left);
        }
    }
    ssr.iter().all(|s| s.is_finite()).then_some(ssr)
}

/// A least-squares fit, with what the tests need from it.
struct Ols {
    /// Coefficients on the columns passed in (not the constant).
    beta: Vec<f64>,
    /// Diagonal of `(X'X)⁻¹` for those columns.
    inv_diag: Vec<f64>,
    resid: Vec<f64>,
    ssr: f64,
    /// Observations.
    n: usize,
    /// Regressors, counting the constant.
    k: usize,
}

impl Ols {
    /// Standard error of coefficient `j`.
    fn se(&self, j: usize) -> f64 {
        (self.ssr / (self.n - self.k) as f64 * self.inv_diag[j]).sqrt()
    }

    /// t-statistic of coefficient `j`.
    fn t(&self, j: usize) -> f64 {
        self.beta[j] / self.se(j)
    }
}

/// Regress `y` on `cols`, plus a constant when `with_const` is set.
///
/// The constant is handled by centring every column, which gives the
/// same slopes and residuals and keeps a series far from zero from
/// wrecking the conditioning. The centred system is solved by QR.
/// `None` if the regressors are collinear or there are no degrees of
/// freedom left.
fn ols(cols: &[Vec<f64>], y: &[f64], with_const: bool) -> Option<Ols> {
    let n = y.len();
    let p = cols.len();
    let k = p + with_const as usize;
    if n <= k || p == 0 {
        return None;
    }
    let centre = |v: &[f64]| -> Vec<f64> {
        if !with_const {
            return v.to_vec();
        }
        let m = v.iter().sum::<f64>() / n as f64;
        v.iter().map(|x| x - m).collect()
    };
    let mut resid = centre(y);
    let x: Vec<Vec<f64>> = cols.iter().map(|c| centre(c)).collect();
    let fit = crate::linalg::least_squares(x.clone(), resid.clone())?;
    for (c, b) in x.iter().zip(&fit.beta) {
        for (r, v) in resid.iter_mut().zip(c) {
            *r -= b * v;
        }
    }
    let ssr = resid.iter().map(|r| r * r).sum();
    Some(Ols {
        beta: fit.beta,
        inv_diag: fit.inv_diag,
        resid,
        ssr,
        n,
        k,
    })
}

/// MacKinnon (1994) response-surface coefficients for the p-value of a
/// Dickey-Fuller t-statistic with one unit root. The p-value is
/// `Φ(polynomial in the statistic)`, with one polynomial below `star`
/// and another above it.
struct MacKinnon {
    min: f64,
    max: f64,
    star: f64,
    small_p: [f64; 3],
    large_p: [f64; 4],
    /// MacKinnon (2010) critical values at 1%, 5%, 10%: coefficients of
    /// `1, 1/n, 1/n², 1/n³`.
    crit: [[f64; 4]; 3],
}

fn mackinnon(regression: UnitRootRegression) -> &'static MacKinnon {
    const NONE: MacKinnon = MacKinnon {
        min: -19.04,
        max: f64::INFINITY,
        star: -1.04,
        small_p: [0.6344, 1.2378, 0.032496],
        large_p: [0.4797, 0.93557, -0.06999, 0.033066],
        crit: [
            [-2.56574, -2.2358, -3.627, 0.0],
            [-1.941, -0.2686, -3.365, 31.223],
            [-1.61682, 0.2656, -2.714, 25.364],
        ],
    };
    const CONSTANT: MacKinnon = MacKinnon {
        min: -18.83,
        max: 2.74,
        star: -1.61,
        small_p: [2.1659, 1.4412, 0.038269],
        large_p: [1.7339, 0.93202, -0.12745, -0.010368],
        crit: [
            [-3.43035, -6.5393, -16.786, -79.433],
            [-2.86154, -2.8903, -4.234, -40.04],
            [-2.56677, -1.5384, -2.809, 0.0],
        ],
    };
    const CONSTANT_TREND: MacKinnon = MacKinnon {
        min: -16.18,
        max: 0.7,
        star: -2.89,
        small_p: [3.2512, 1.6047, 0.049588],
        large_p: [2.5261, 0.61654, -0.37956, -0.060285],
        crit: [
            [-3.95877, -9.0531, -28.428, -134.155],
            [-3.41049, -4.3904, -9.036, -45.374],
            [-3.12705, -2.5856, -3.925, -22.38],
        ],
    };
    match regression {
        UnitRootRegression::None => &NONE,
        UnitRootRegression::Constant => &CONSTANT,
        UnitRootRegression::ConstantTrend => &CONSTANT_TREND,
    }
}

fn mackinnon_p(stat: f64, regression: UnitRootRegression) -> f64 {
    let m = mackinnon(regression);
    if stat > m.max {
        return 1.0;
    }
    if stat < m.min {
        return 0.0;
    }
    let poly = |c: &[f64]| c.iter().rev().fold(0.0, |acc, &b| acc * stat + b);
    let z = if stat <= m.star {
        poly(&m.small_p)
    } else {
        poly(&m.large_p)
    };
    super::autocorrelation::phi_cdf(z)
}

/// Critical values at 1%, 5%, and 10% for a regression with `n_obs`
/// observations.
fn mackinnon_crit(regression: UnitRootRegression, n_obs: usize) -> [f64; 3] {
    let inv = 1.0 / n_obs as f64;
    mackinnon(regression)
        .crit
        .map(|c| c.iter().rev().fold(0.0, |acc, &b| acc * inv + b))
}

/// p-value for a Zivot-Andrews statistic: linear interpolation in the
/// `(percentile, statistic)` table, held flat past either end.
fn za_p_value(stat: f64, table: &[(f64, f64)]) -> f64 {
    let (first, last) = (table[0], table[table.len() - 1]);
    if stat <= first.1 {
        return first.0 / 100.0;
    }
    if stat >= last.1 {
        return last.0 / 100.0;
    }
    for pair in table.windows(2) {
        let ((p0, s0), (p1, s1)) = (pair[0], pair[1]);
        if stat <= s1 {
            return (p0 + (p1 - p0) * (stat - s0) / (s1 - s0)) / 100.0;
        }
    }
    last.0 / 100.0
}

// Zivot-Andrews distribution: `(percentile, statistic)`, simulated. The
// tables are the ones statsmodels ships, after Zivot and Andrews (1992).
#[rustfmt::skip]
const ZA_TABLE_C: [(f64, f64); 48] = [
    (0.001, -6.78442), (0.1, -5.83192), (0.2, -5.68139), (0.3, -5.58461),
    (0.4, -5.51308), (0.5, -5.45043), (0.6, -5.39924), (0.7, -5.36023),
    (0.8, -5.33219), (0.9, -5.30294), (1.0, -5.27644), (2.5, -5.0334),
    (5.0, -4.81067), (7.5, -4.67636), (10.0, -4.56618), (12.5, -4.4813),
    (15.0, -4.40507), (17.5, -4.33947), (20.0, -4.28155), (22.5, -4.22683),
    (25.0, -4.1783), (27.5, -4.13101), (30.0, -4.08586), (32.5, -4.04455),
    (35.0, -4.0038), (37.5, -3.96144), (40.0, -3.92078), (42.5, -3.88178),
    (45.0, -3.84503), (47.5, -3.80549), (50.0, -3.77031), (52.5, -3.73209),
    (55.0, -3.696), (57.5, -3.65985), (60.0, -3.62126), (65.0, -3.5458),
    (70.0, -3.46848), (75.0, -3.38533), (80.0, -3.29112), (85.0, -3.17832),
    (90.0, -3.04165), (92.5, -2.95146), (95.0, -2.83179), (96.0, -2.76465),
    (97.0, -2.68624), (98.0, -2.57884), (99.0, -2.40044), (99.9, -1.88932),
];
#[rustfmt::skip]
const ZA_TABLE_T: [(f64, f64); 48] = [
    (0.001, -83.9094), (0.1, -13.8837), (0.2, -9.13205), (0.3, -6.32564),
    (0.4, -5.60803), (0.5, -5.38794), (0.6, -5.26585), (0.7, -5.18734),
    (0.8, -5.12756), (0.9, -5.07984), (1.0, -5.03421), (2.5, -4.65634),
    (5.0, -4.4058), (7.5, -4.25214), (10.0, -4.13678), (12.5, -4.03765),
    (15.0, -3.95185), (17.5, -3.87945), (20.0, -3.81295), (22.5, -3.75273),
    (25.0, -3.69836), (27.5, -3.64785), (30.0, -3.59819), (32.5, -3.55146),
    (35.0, -3.50522), (37.5, -3.45987), (40.0, -3.41672), (42.5, -3.37465),
    (45.0, -3.33394), (47.5, -3.29393), (50.0, -3.25316), (52.5, -3.21244),
    (55.0, -3.17124), (57.5, -3.13211), (60.0, -3.09204), (65.0, -3.01135),
    (70.0, -2.92897), (75.0, -2.83614), (80.0, -2.73893), (85.0, -2.6284),
    (90.0, -2.49611), (92.5, -2.41337), (95.0, -2.3082), (96.0, -2.25797),
    (97.0, -2.19648), (98.0, -2.1132), (99.0, -1.99138), (99.9, -1.67466),
];
#[rustfmt::skip]
const ZA_TABLE_CT: [(f64, f64); 48] = [
    (0.001, -38.178), (0.1, -6.43107), (0.2, -6.07279), (0.3, -5.95496),
    (0.4, -5.86254), (0.5, -5.77081), (0.6, -5.72541), (0.7, -5.68406),
    (0.8, -5.65163), (0.9, -5.60419), (1.0, -5.57556), (2.5, -5.29704),
    (5.0, -5.07332), (7.5, -4.93003), (10.0, -4.82668), (12.5, -4.73711),
    (15.0, -4.6602), (17.5, -4.5897), (20.0, -4.52855), (22.5, -4.471),
    (25.0, -4.42011), (27.5, -4.37387), (30.0, -4.32705), (32.5, -4.28126),
    (35.0, -4.23793), (37.5, -4.19822), (40.0, -4.158), (42.5, -4.11946),
    (45.0, -4.08064), (47.5, -4.04286), (50.0, -4.00489), (52.5, -3.96837),
    (55.0, -3.932), (57.5, -3.89496), (60.0, -3.85577), (65.0, -3.77795),
    (70.0, -3.69794), (75.0, -3.61852), (80.0, -3.52485), (85.0, -3.41665),
    (90.0, -3.28527), (92.5, -3.19724), (95.0, -3.08769), (96.0, -3.03088),
    (97.0, -2.96091), (98.0, -2.85581), (99.0, -2.71015), (99.9, -2.28767),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kpss_on_fewer_than_three_points_is_nan() {
        for y in [&[][..], &[1.0], &[1.0, 2.0]] {
            for regression in [KpssRegression::Constant, KpssRegression::ConstantTrend] {
                let r = kpss(y, regression);
                assert!(r.statistic.is_nan() && r.p_value.is_nan());
                assert!(!r.reject_stationarity);
            }
        }
    }

    #[test]
    fn kpss_flags_random_walk() {
        // Random walk is non-stationary; KPSS should reject.
        let mut s = 1u64;
        let n = 500usize;
        let mut y = vec![0.0f64; n];
        for t in 1..n {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u1 = (s as f64 / u64::MAX as f64).max(1e-300);
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u2 = s as f64 / u64::MAX as f64;
            let eps = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            y[t] = y[t - 1] + eps;
        }
        let r = kpss(&y, KpssRegression::Constant);
        assert!(
            r.reject_stationarity,
            "expected to reject stationarity for RW, got stat={} crit={}",
            r.statistic, r.critical_5pct
        );
    }

    #[test]
    fn kpss_accepts_white_noise() {
        // White noise around a constant is stationary; KPSS should not reject.
        let mut s = 1u64;
        let n = 500usize;
        let mut y = vec![0.0f64; n];
        for v in y.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u1 = (s as f64 / u64::MAX as f64).max(1e-300);
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u2 = s as f64 / u64::MAX as f64;
            *v = 5.0 + (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        }
        let r = kpss(&y, KpssRegression::Constant);
        assert!(
            !r.reject_stationarity,
            "white noise flagged: stat={} crit={}",
            r.statistic, r.critical_5pct
        );
    }

    // ------------------------------------------------------------------
    // Unit-root tests. References: statsmodels 0.14.6 for ADF and
    // Zivot-Andrews, arch 9.0.0 for Phillips-Perron.
    // ------------------------------------------------------------------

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

    /// A stationary AR(1).
    fn ar1(n: usize) -> Vec<f64> {
        let u = noise(n, 7);
        let mut y = vec![0.0; n];
        for t in 1..n {
            y[t] = 0.6 * y[t - 1] + u[t];
        }
        y
    }

    /// A random walk with drift and a level shift two thirds of the way
    /// in.
    fn walk(n: usize) -> Vec<f64> {
        let u = noise(n, 99);
        let mut y = vec![0.0; n];
        for t in 1..n {
            y[t] = y[t - 1] + u[t] + 0.02;
        }
        for v in &mut y[2 * n / 3..] {
            *v += 3.0;
        }
        y
    }

    use UnitRootRegression::{Constant as C, ConstantTrend as Ct, None as N};

    #[test]
    fn generators_match_the_python_ones() {
        let a = ar1(150);
        assert_eq!(a[1], -0.20073516806587577);
        assert_eq!(a[3], 0.018713548146188252);
        let w = walk(150);
        assert_eq!(w[99], 1.8764223293587579);
        assert_eq!(w[100], 5.099660300649704);
    }

    fn check_unit_root(r: UnitRootResult, stat: f64, p: f64, lags: usize, n_obs: usize) {
        assert!(
            (r.statistic - stat).abs() < 1e-8,
            "stat {} vs {stat}",
            r.statistic
        );
        assert!((r.p_value - p).abs() < 2e-6, "p {} vs {p}", r.p_value);
        assert_eq!(r.lags_used, lags);
        assert_eq!(r.n_obs, n_obs);
        assert_eq!(r.reject_unit_root, r.statistic < r.critical_5pct);
    }

    #[test]
    fn za_scan_matches_fitting_each_break() {
        let walk = |n: usize, seed: u64, jump_at: usize| -> Vec<f64> {
            let mut s = seed;
            let mut level = 50.0;
            (0..n)
                .map(|t| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                    level += 0.05 + u + if t == jump_at { 4.0 } else { 0.0 };
                    level
                })
                .collect()
        };
        use BreakRegression::{Constant, ConstantTrend, Trend};
        for (n, seed) in [(80, 3), (250, 9)] {
            let y = walk(n, seed, n / 2);
            let diff: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
            for regression in [Constant, Trend, ConstantTrend] {
                for lags in [0, 1, 4] {
                    let with_shift = regression != Trend;
                    let with_slope = regression != Constant;
                    let rows = n - 1 - lags;
                    let time = |i: usize| i + lags + 1;
                    let mut cols = vec![y[lags..lags + rows].to_vec()];
                    cols.push((0..rows).map(|i| time(i) as f64).collect());
                    for l in 1..=lags {
                        cols.push(diff[lags - l..lags - l + rows].to_vec());
                    }
                    let fixed = cols.len();
                    let trimmed = (n as f64 * 0.15) as usize;
                    let breaks = trimmed + 1..=n - trimmed;
                    let fast = za_scan(
                        &cols,
                        &diff[lags..],
                        lags,
                        with_shift,
                        with_slope,
                        breaks.clone(),
                    )
                    .unwrap();
                    assert_eq!(fast.len(), breaks.clone().count());
                    for (bp, got) in breaks.zip(fast) {
                        let mut all = cols[..fixed].to_vec();
                        if with_shift {
                            all.push((0..rows).map(|i| (time(i) >= bp) as u8 as f64).collect());
                        }
                        if with_slope {
                            let origin = if with_shift { bp } else { bp - 1 };
                            let offset = if with_shift { 0.0 } else { 1.0 };
                            all.push(
                                (0..rows)
                                    .map(|i| {
                                        let t = time(i);
                                        if t >= origin {
                                            (t - origin) as f64 + offset
                                        } else {
                                            0.0
                                        }
                                    })
                                    .collect(),
                            );
                        }
                        let want = ols(&all, &diff[lags..], true).unwrap().t(0);
                        assert!(
                            (got - want).abs() <= 1e-7 * want.abs().max(1.0),
                            "n={n} {regression:?} lags={lags} bp={bp}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn nested_ssr_matches_fitting_each_lag() {
        // Deterministic pseudo-random walks, with and without drift and
        // a large offset, which stress the centring.
        let series = |n: usize, drift: f64, offset: f64, seed: u64| -> Vec<f64> {
            let mut s = seed;
            let mut level = offset;
            (0..n)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                    level += drift + u;
                    level
                })
                .collect()
        };
        use UnitRootRegression::{Constant, ConstantTrend, None as NoConst};
        for (n, drift, offset) in [(60, 0.0, 0.0), (400, 0.3, 1e6), (1500, -2.0, -5e4)] {
            for seed in 1..4 {
                let y = series(n, drift, offset, seed);
                let diff: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();
                for reg in [NoConst, Constant, ConstantTrend] {
                    for max_lag in [0, 1, 5, 14] {
                        let fast = nested_ssr(&y, &diff, max_lag, reg).unwrap();
                        assert_eq!(fast.len(), max_lag + 1);
                        let rows = diff.len() - max_lag;
                        for (lags, got) in fast.iter().enumerate() {
                            let mut cols = vec![y[max_lag..max_lag + rows].to_vec()];
                            for i in 1..=lags {
                                cols.push(diff[max_lag - i..max_lag - i + rows].to_vec());
                            }
                            if reg.has_trend() {
                                cols.push((1..=rows).map(|t| t as f64).collect());
                            }
                            let want = ols(&cols, &diff[max_lag..], reg.has_const()).unwrap().ssr;
                            assert!(
                                (got - want).abs() <= 1e-8 * want,
                                "n={n} {reg:?} max_lag={max_lag} lags={lags}: {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn adf_matches_statsmodels() {
        let opts = |regression, lag_selection, max_lag| AdfOpts {
            regression,
            max_lag,
            lag_selection,
        };
        use LagSelection::{Aic, Bic, Fixed};
        let a = ar1(150);
        check_unit_root(
            adf(&a, opts(N, Aic, None)),
            -7.368806491174755,
            8.950153827674347e-12,
            0,
            149,
        );
        check_unit_root(
            adf(&a, opts(N, Fixed, Some(4))),
            -4.77242766768916,
            2.9106227190392867e-06,
            4,
            145,
        );
        check_unit_root(
            adf(&a, opts(C, Aic, None)),
            -7.350274269247941,
            1.0102544974896452e-10,
            0,
            149,
        );
        check_unit_root(
            adf(&a, opts(C, Bic, None)),
            -7.350274269247941,
            1.0102544974896452e-10,
            0,
            149,
        );
        check_unit_root(
            adf(&a, opts(C, Fixed, Some(4))),
            -4.759384175586979,
            6.499827906018992e-05,
            4,
            145,
        );
        check_unit_root(
            adf(&a, opts(Ct, Aic, None)),
            -7.328599543718104,
            2.522015660908411e-09,
            0,
            149,
        );
        check_unit_root(
            adf(&a, opts(Ct, Fixed, Some(4))),
            -4.75528711918379,
            0.0005604331144069092,
            4,
            145,
        );

        let w = walk(150);
        check_unit_root(
            adf(&w, opts(N, Aic, None)),
            -0.0022684260768742227,
            0.6835244788786144,
            0,
            149,
        );
        check_unit_root(
            adf(&w, opts(N, Fixed, Some(4))),
            0.18227961876092816,
            0.7415431373902235,
            4,
            145,
        );
        check_unit_root(
            adf(&w, opts(C, Aic, None)),
            -1.7328839731291277,
            0.41425423463713124,
            0,
            149,
        );
        check_unit_root(
            adf(&w, opts(C, Fixed, Some(4))),
            -1.6146897455974634,
            0.47551433526363485,
            4,
            145,
        );
        check_unit_root(
            adf(&w, opts(Ct, Bic, None)),
            -3.2200661627534957,
            0.08047691230620341,
            0,
            149,
        );
        check_unit_root(
            adf(&w, opts(Ct, Fixed, Some(4))),
            -3.048824026080674,
            0.1189382340732954,
            4,
            145,
        );

        // The default is statsmodels' `adfuller(y)`.
        assert_eq!(adf(&a, AdfOpts::default()), adf(&a, opts(C, Aic, None)));
        assert!(adf(&a, AdfOpts::default()).reject_unit_root);
        assert!(!adf(&w, AdfOpts::default()).reject_unit_root);
    }

    // (statistic, p-value, lags, observations)
    const ADF_AR3_AIC: (f64, f64, usize, usize) = (-1.4193379524492735, 0.5729709560177133, 3, 196);
    const ADF_AR3_BIC: (f64, f64, usize, usize) = (-1.4193379524492735, 0.5729709560177133, 3, 196);

    #[test]
    fn adf_lag_search_picks_a_nonzero_lag() {
        // An AR(3) in differences: the search has something to find.
        // `adfuller(y)` and `adfuller(y, autolag="BIC")`.
        let u = noise(200, 5);
        let mut d = vec![0.0; 200];
        for t in 3..200 {
            d[t] = 0.5 * d[t - 1] - 0.4 * d[t - 2] + 0.3 * d[t - 3] + u[t];
        }
        let mut y = vec![0.0; 200];
        for t in 1..200 {
            y[t] = y[t - 1] + d[t];
        }
        let aic = adf(&y, AdfOpts::default());
        check_unit_root(
            aic,
            ADF_AR3_AIC.0,
            ADF_AR3_AIC.1,
            ADF_AR3_AIC.2,
            ADF_AR3_AIC.3,
        );
        let bic = adf(
            &y,
            AdfOpts {
                lag_selection: LagSelection::Bic,
                ..AdfOpts::default()
            },
        );
        check_unit_root(
            bic,
            ADF_AR3_BIC.0,
            ADF_AR3_BIC.1,
            ADF_AR3_BIC.2,
            ADF_AR3_BIC.3,
        );
        assert!(aic.lags_used > 0);
    }

    #[test]
    fn mackinnon_critical_values_match_statsmodels() {
        // `adfuller(...)[4]` at 149 and 145 observations.
        let close = |got: [f64; 3], want: [f64; 3]| {
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-12, "{got:?} vs {want:?}");
            }
        };
        close(
            mackinnon_crit(N, 149),
            [-2.5809087401468402, -1.942944815533734, -1.6151520288190657],
        );
        close(
            mackinnon_crit(C, 149),
            [-3.4750180242954167, -2.8811408028842043, -2.577221358046935],
        );
        close(
            mackinnon_crit(Ct, 149),
            [-4.020850098604906, -3.4403764971618362, -3.1445865794938195],
        );
        close(
            mackinnon_crit(Ct, 145),
            [-4.022601282135389, -3.441213278199188, -3.1450757476731313],
        );
        let r = adf(&ar1(150), AdfOpts::default());
        close(
            [r.critical_1pct, r.critical_5pct, r.critical_10pct],
            mackinnon_crit(C, 149),
        );
        // p-values are pinned at the ends of MacKinnon's range.
        assert_eq!(mackinnon_p(3.0, C), 1.0);
        assert_eq!(mackinnon_p(-19.0, C), 0.0);
    }

    #[test]
    fn phillips_perron_matches_arch() {
        // Statistics and lags are arch's. The p-values are statsmodels'
        // `mackinnonp` of those statistics: arch ships a different fit of
        // MacKinnon's p-value surface, which differs from the one used
        // here (for ADF and Phillips-Perron alike) by up to about 0.005.
        let check_pp = check_unit_root;
        let pp = |y: &[f64], regression, lags| {
            phillips_perron(y, PhillipsPerronOpts { regression, lags })
        };
        let a = ar1(150);
        check_pp(
            pp(&a, N, None),
            -6.789535990149851,
            1.3490286162493851e-12,
            14,
            149,
        );
        check_pp(
            pp(&a, N, Some(3)),
            -7.3422616160325465,
            6.476677737519226e-15,
            3,
            149,
        );
        check_pp(
            pp(&a, C, None),
            -6.758064402711813,
            5.261461810858505e-10,
            14,
            149,
        );
        check_pp(
            pp(&a, C, Some(3)),
            -7.322302117180592,
            6.94017078761968e-12,
            3,
            149,
        );
        check_pp(
            pp(&a, Ct, None),
            -6.718095974279137,
            1.337898465734537e-08,
            14,
            149,
        );
        check_pp(
            pp(&a, Ct, Some(3)),
            -7.301111203931528,
            1.9920763806687964e-10,
            3,
            149,
        );
        let w = walk(150);
        check_pp(
            pp(&w, N, None),
            0.39607067504406723,
            0.7999175711452383,
            14,
            149,
        );
        check_pp(
            pp(&w, N, Some(3)),
            0.21081435242713267,
            0.749885933037909,
            3,
            149,
        );
        check_pp(
            pp(&w, C, None),
            -1.4817475993325413,
            0.542520445229124,
            14,
            149,
        );
        check_pp(
            pp(&w, C, Some(3)),
            -1.5766618342333119,
            0.4953055266069117,
            3,
            149,
        );
        check_pp(
            pp(&w, Ct, None),
            -3.2373982628086972,
            0.0772038885514623,
            14,
            149,
        );
        check_pp(
            pp(&w, Ct, Some(3)),
            -3.122091314370203,
            0.10107267523250618,
            3,
            149,
        );

        assert!(pp(&a, C, None).reject_unit_root);
        assert!(!pp(&w, C, None).reject_unit_root);
    }

    #[test]
    fn phillips_perron_with_zero_lags_is_dickey_fuller() {
        // No serial-correlation correction left: the plain DF t-statistic,
        // which is ADF with zero lags.
        for y in [ar1(150), walk(150)] {
            for regression in [N, C, Ct] {
                let pp = phillips_perron(
                    &y,
                    PhillipsPerronOpts {
                        regression,
                        lags: Some(0),
                    },
                );
                let df = adf(
                    &y,
                    AdfOpts {
                        regression,
                        max_lag: Some(0),
                        lag_selection: LagSelection::Fixed,
                    },
                );
                assert!((pp.statistic - df.statistic).abs() < 1e-9, "{regression:?}");
            }
        }
    }

    fn check_za(r: ZivotAndrewsResult, stat: f64, p: f64, lags: usize, break_index: usize) {
        assert!(
            (r.statistic - stat).abs() < 1e-7,
            "stat {} vs {stat}",
            r.statistic
        );
        assert!((r.p_value - p).abs() < 1e-7, "p {} vs {p}", r.p_value);
        assert_eq!(r.lags_used, lags);
        assert_eq!(r.break_index, break_index);
        assert_eq!(r.reject_unit_root, r.statistic < r.critical_5pct);
    }

    #[test]
    fn zivot_andrews_matches_statsmodels() {
        let za = |y: &[f64], regression| {
            zivot_andrews(
                y,
                ZivotAndrewsOpts {
                    regression,
                    ..ZivotAndrewsOpts::default()
                },
            )
        };
        use BreakRegression::{Constant, ConstantTrend, Trend};
        let a = ar1(150);
        check_za(za(&a, Constant), -7.4937967467854865, 1e-05, 0, 36);
        check_za(
            za(&a, Trend),
            -7.388336711805674,
            0.0026213323385372504,
            0,
            48,
        );
        check_za(
            za(&a, ConstantTrend),
            -7.545154691861886,
            0.0009652582519020495,
            0,
            52,
        );
        let w = walk(150);
        check_za(
            za(&w, Constant),
            -3.682100881305329,
            0.5596121152798557,
            0,
            41,
        );
        check_za(
            za(&w, Trend),
            -3.5759216254552415,
            0.3119133182884435,
            0,
            48,
        );
        check_za(
            za(&w, ConstantTrend),
            -4.259309766247437,
            0.3376645705934474,
            0,
            99,
        );

        // `zivot_andrews(y, autolag=None, maxlag=3, trim=0.1)`.
        let fixed = ZivotAndrewsOpts {
            trim: 0.1,
            max_lag: Some(3),
            lag_selection: LagSelection::Fixed,
            ..ZivotAndrewsOpts::default()
        };
        check_za(
            zivot_andrews(&a, fixed),
            -6.141297232483434,
            0.0006784425615132812,
            3,
            40,
        );
        check_za(
            zivot_andrews(&w, fixed),
            -3.130329270012214,
            0.8675571559185578,
            3,
            41,
        );

        let r = za(&a, Constant);
        assert_eq!(
            (r.critical_1pct, r.critical_5pct, r.critical_10pct),
            (-5.27644, -4.81067, -4.56618)
        );
        let r = za(&a, Trend);
        assert_eq!(
            (r.critical_1pct, r.critical_5pct, r.critical_10pct),
            (-5.03421, -4.4058, -4.13678)
        );
        let r = za(&a, ConstantTrend);
        assert_eq!(
            (r.critical_1pct, r.critical_5pct, r.critical_10pct),
            (-5.57556, -5.07332, -4.82668)
        );
    }

    #[test]
    fn zivot_andrews_sees_through_a_level_shift() {
        // Stationary noise around a level that jumps: ADF is fooled into
        // keeping the unit root, Zivot-Andrews is not.
        let u = noise(300, 3);
        let y: Vec<f64> = (0..300)
            .map(|t| u[t] + if t >= 180 { 6.0 } else { 0.0 })
            .collect();
        let fixed = |lag| AdfOpts {
            max_lag: Some(lag),
            lag_selection: LagSelection::Fixed,
            ..AdfOpts::default()
        };
        assert!(!adf(&y, fixed(4)).reject_unit_root);
        let r = zivot_andrews(
            &y,
            ZivotAndrewsOpts {
                max_lag: Some(4),
                lag_selection: LagSelection::Fixed,
                ..ZivotAndrewsOpts::default()
            },
        );
        assert!(r.reject_unit_root, "{r:?}");
        assert!(r.break_index.abs_diff(179) <= 2, "{}", r.break_index);
    }

    #[test]
    fn unit_root_tests_do_not_depend_on_level_or_scale() {
        let w = walk(150);
        let moved: Vec<f64> = w.iter().map(|v| 1e6 + 250.0 * v).collect();
        let a = adf(&w, AdfOpts::default());
        let b = adf(&moved, AdfOpts::default());
        assert!(
            (a.statistic - b.statistic).abs() < 1e-6,
            "{} {}",
            a.statistic,
            b.statistic
        );
        let a = phillips_perron(&w, PhillipsPerronOpts::default());
        let b = phillips_perron(&moved, PhillipsPerronOpts::default());
        assert!((a.statistic - b.statistic).abs() < 1e-6);
        let a = zivot_andrews(&w, ZivotAndrewsOpts::default());
        let b = zivot_andrews(&moved, ZivotAndrewsOpts::default());
        assert!((a.statistic - b.statistic).abs() < 1e-6);
        assert_eq!(a.break_index, b.break_index);
    }

    #[test]
    fn unit_root_tests_report_nan_when_they_cannot_run() {
        let nan_ur = |r: UnitRootResult| {
            r.statistic.is_nan()
                && r.p_value.is_nan()
                && r.critical_5pct.is_nan()
                && !r.reject_unit_root
        };
        let nan_za = |r: ZivotAndrewsResult| {
            r.statistic.is_nan() && r.p_value.is_nan() && !r.reject_unit_root
        };
        let mut holed = ar1(50);
        holed[20] = f64::NAN;
        for y in [vec![], vec![1.0, 2.0, 4.0], vec![5.0; 40], holed] {
            assert!(nan_ur(adf(&y, AdfOpts::default())), "{y:?}");
            assert!(
                nan_ur(phillips_perron(&y, PhillipsPerronOpts::default())),
                "{y:?}"
            );
            assert!(
                nan_za(zivot_andrews(&y, ZivotAndrewsOpts::default())),
                "{y:?}"
            );
        }
        for trim in [-0.1, 0.4, f64::NAN] {
            let opts = ZivotAndrewsOpts {
                trim,
                ..ZivotAndrewsOpts::default()
            };
            assert!(nan_za(zivot_andrews(&ar1(100), opts)));
        }
        // An oversized max_lag is cut down, not an error.
        let r = adf(
            &ar1(40),
            AdfOpts {
                max_lag: Some(1000),
                lag_selection: LagSelection::Fixed,
                ..AdfOpts::default()
            },
        );
        assert_eq!(r.lags_used, 40 / 2 - 2);
        assert!(r.statistic.is_finite());
    }
}
