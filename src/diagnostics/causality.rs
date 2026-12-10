//! Relationships between series: Granger causality and cointegration.
//!
//! - [`granger_causality`] asks whether the past of one series helps
//!   predict another, beyond what the second series' own past already
//!   gives. Both series should be stationary.
//! - [`engle_granger`] and [`johansen`] ask whether non-stationary
//!   series move together in the long run: whether some combination of
//!   them is stationary even though each one wanders. Such series are
//!   called cointegrated.
//!
//! Engle-Granger is a single-equation test: regress one series on the
//! others and test the residuals for a unit root. It finds at most one
//! relationship and depends on which series goes on the left.
//! Johansen's test treats the series as a system, can find several
//! relationships, and estimates them.
//!
//! "Granger causality" is a statement about prediction, not about cause
//! and effect. A third series driving both can produce it.

use super::dist::{chi2_sf, f_sf};
use super::stationarity::{adf_core, AdfOpts, LagSelection, UnitRootRegression};
use crate::validation::{all_finite, all_finite_columns};

/// Result of a [`granger_causality`] test.
///
/// Three statistics test the same restriction, that every coefficient
/// on the lagged cause is zero. They agree closely unless the sample is
/// small, where the F form is the most trustworthy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrangerResult {
    /// F statistic comparing the regressions with and without the
    /// lagged cause.
    pub f_statistic: f64,
    /// p-value of `f_statistic` from the F distribution with
    /// (`df_num`, `df_denom`) degrees of freedom.
    pub f_p_value: f64,
    /// Numerator degrees of freedom: the number of lags tested.
    pub df_num: usize,
    /// Denominator degrees of freedom: observations less parameters in
    /// the full regression.
    pub df_denom: usize,
    /// Wald chi-squared form of the same comparison.
    pub chi2_statistic: f64,
    /// p-value of `chi2_statistic`, chi-squared with `df_num` degrees
    /// of freedom.
    pub chi2_p_value: f64,
    /// Likelihood-ratio statistic.
    pub lr_statistic: f64,
    /// p-value of `lr_statistic`, chi-squared with `df_num` degrees of
    /// freedom.
    pub lr_p_value: f64,
    /// True when "no Granger causality" is rejected at the 5% level by
    /// the F test (`f_p_value < 0.05`).
    pub causes: bool,
}

/// Granger causality test: does the past of `x` help predict `y`?
///
/// Fits two regressions for `y_t`. One uses a constant and `lags` past
/// values of `y`. The other adds `lags` past values of `x`. If the
/// second fits enough better, `x` is said to Granger-cause `y`. The
/// null hypothesis is that it does not.
///
/// The test is directional. To ask whether `y` Granger-causes `x`, swap
/// the arguments. Both series should be stationary: on trending or
/// unit-root series the test rejects far too often, so difference them
/// first. The answer can change with `lags`, so try a few values or
/// pick one by an information criterion.
///
/// Matches statsmodels' `grangercausalitytests` on a two-column array
/// `[y, x]`: its `ssr_ftest`, `ssr_chi2test`, and `lrtest` entries.
///
/// Every number in the result is `NaN` when `lags` is zero, there are
/// too few observations, the regressors are collinear (a constant
/// series, for one), the full regression fits perfectly, or the input
/// holds a non-finite value.
///
/// # Panics
///
/// Panics if `y` and `x` differ in length.
///
/// ```
/// use gannet::diagnostics::granger_causality;
///
/// // y follows x with a one-step delay.
/// let x: Vec<f64> = (0..200).map(|t| ((t * 37) % 23) as f64 - 11.0).collect();
/// let mut y = vec![0.0; 200];
/// for t in 1..200 {
///     y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 1] + ((t * 13) % 7) as f64 - 3.0;
/// }
/// assert!(granger_causality(&y, &x, 2).causes);
/// assert!(!granger_causality(&x, &y, 2).causes);
/// ```
pub fn granger_causality(y: &[f64], x: &[f64], lags: usize) -> GrangerResult {
    assert_eq!(y.len(), x.len(), "y and x must be the same length");
    let undefined = GrangerResult {
        f_statistic: f64::NAN,
        f_p_value: f64::NAN,
        df_num: lags,
        df_denom: 0,
        chi2_statistic: f64::NAN,
        chi2_p_value: f64::NAN,
        lr_statistic: f64::NAN,
        lr_p_value: f64::NAN,
        causes: false,
    };
    let n = y.len();
    let params = 2 * lags + 1;
    if lags == 0 || n <= lags + params || !all_finite(y) || !all_finite(x) {
        return undefined;
    }
    let rows = n - lags;
    let lagged = |v: &[f64], l: usize| v[lags - l..lags - l + rows].to_vec();
    let mut cols: Vec<Vec<f64>> = vec![vec![1.0; rows]];
    cols.extend((1..=lags).map(|l| lagged(y, l)));
    let own = basis(&cols);
    cols.extend((1..=lags).map(|l| lagged(x, l)));
    let joint = basis(&cols);
    if own.len() != lags + 1 || joint.len() != params {
        return undefined;
    }

    let target = &y[lags..];
    let ssr = |q: &[Vec<f64>]| -> f64 { residual(target, q).iter().map(|e| e * e).sum() };
    let (ssr_own, ssr_joint) = (ssr(&own), ssr(&joint));
    let mean = target.iter().sum::<f64>() / rows as f64;
    let tss: f64 = target.iter().map(|v| (v - mean) * (v - mean)).sum();
    if !(tss > 0.0) || !(ssr_joint / tss > f64::EPSILON) {
        return undefined;
    }

    let df_denom = rows - params;
    let gain = ((ssr_own - ssr_joint) / ssr_joint).max(0.0);
    let f_statistic = gain / lags as f64 * df_denom as f64;
    let chi2_statistic = rows as f64 * gain;
    let lr_statistic = (rows as f64 * (ssr_own / ssr_joint).ln()).max(0.0);
    let f_p_value = f_sf(f_statistic, lags as f64, df_denom as f64);
    GrangerResult {
        f_statistic,
        f_p_value,
        df_num: lags,
        df_denom,
        chi2_statistic,
        chi2_p_value: chi2_sf(chi2_statistic, lags as f64),
        lr_statistic,
        lr_p_value: chi2_sf(lr_statistic, lags as f64),
        causes: f_p_value < 0.05,
    }
}

/// Options for [`engle_granger`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EngleGrangerOpts {
    /// Deterministic terms in the cointegrating regression. The default
    /// is a constant.
    trend: UnitRootRegression,
    /// Largest number of lagged differences in the unit-root regression
    /// on the residuals. `None` uses Schwert's rule.
    max_lag: Option<usize>,
    /// How to choose the lag count up to `max_lag`.
    lag_selection: LagSelection,
}

impl EngleGrangerOpts {
    /// Set deterministic terms in the cointegrating regression.
    ///
    /// Deterministic terms in the cointegrating regression. The default
    /// is a constant.
    pub fn with_trend(mut self, value: UnitRootRegression) -> Self {
        self.trend = value;
        self
    }
    /// Set the maximum residual-regression lag, or `None` for automatic selection.
    ///
    /// Largest number of lagged differences in the unit-root regression
    /// on the residuals. `None` uses Schwert's rule.
    pub fn with_max_lag(mut self, value: Option<usize>) -> Self {
        self.max_lag = value;
        self
    }
    /// Set the residual-regression lag-selection rule.
    ///
    /// How to choose the lag count up to `max_lag`.
    pub fn with_lag_selection(mut self, value: LagSelection) -> Self {
        self.lag_selection = value;
        self
    }
    /// Deterministic terms in the cointegrating regression.
    pub fn trend(&self) -> UnitRootRegression {
        self.trend
    }
    /// Maximum residual-regression lag.
    pub fn max_lag(&self) -> Option<usize> {
        self.max_lag
    }
    /// Lag-selection rule.
    pub fn lag_selection(&self) -> LagSelection {
        self.lag_selection
    }
}

/// Result of an [`engle_granger`] test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CointegrationResult {
    /// The ADF t-statistic on the residuals of the cointegrating
    /// regression. More negative is stronger evidence of cointegration.
    pub statistic: f64,
    /// p-value from MacKinnon's (1994) response surface for the number
    /// of series in the regression.
    pub p_value: f64,
    /// Lagged differences used in the unit-root regression.
    pub lags_used: usize,
    /// Critical value at the 1% level, from MacKinnon (2010). `NaN`
    /// when the regression has no constant, for which none exist.
    pub critical_1pct: f64,
    /// Critical value at the 5% level.
    pub critical_5pct: f64,
    /// Critical value at the 10% level.
    pub critical_10pct: f64,
    /// True when "no cointegration" is rejected at the 5% level
    /// (`p_value < 0.05`).
    pub cointegrated: bool,
}

impl CointegrationResult {
    fn undefined() -> Self {
        CointegrationResult {
            statistic: f64::NAN,
            p_value: f64::NAN,
            lags_used: 0,
            critical_1pct: f64::NAN,
            critical_5pct: f64::NAN,
            critical_10pct: f64::NAN,
            cointegrated: false,
        }
    }
}

/// Engle-Granger two-step test for cointegration.
///
/// Step one regresses `y` on the series in `x` (plus the deterministic
/// terms in [`EngleGrangerOpts::trend`]). Step two runs an ADF test,
/// with no constant, on that regression's residuals. If the series are
/// cointegrated the residuals are stationary and the unit root is
/// rejected. The null hypothesis is **no cointegration**.
///
/// The residuals come from a fitted regression, which makes them look
/// more stationary than they are, so the ordinary ADF critical values
/// are too lenient. The p-value and critical values here are
/// MacKinnon's for the number of series involved. They exist for up to
/// six series: `y` and five columns of `x`.
///
/// The result depends on which series is `y`. With more than two
/// series, or when you need the cointegrating vectors, use
/// [`johansen`].
///
/// Matches statsmodels' `coint(y, x)`.
///
/// Every number in the result is `NaN` when `x` is empty or has more
/// than five columns, the series are too short, the regression can't be
/// solved, or the input holds a non-finite value. If `y` is an exact
/// combination of the columns of `x`, the statistic is negative
/// infinity and the p-value is 0.
///
/// # Panics
///
/// Panics if a column of `x` differs in length from `y`.
///
/// ```
/// use gannet::diagnostics::{engle_granger, EngleGrangerOpts};
///
/// // Two series riding the same random-looking walk.
/// let mut walk = vec![0.0; 300];
/// for t in 1..300 {
///     walk[t] = walk[t - 1] + ((t * 37) % 11) as f64 - 5.0;
/// }
/// let a: Vec<f64> = (0..300).map(|t| walk[t] + ((t * 13) % 7) as f64).collect();
/// let b: Vec<f64> = (0..300).map(|t| 0.5 * walk[t] + ((t * 29) % 5) as f64).collect();
/// assert!(engle_granger(&a, &[&b], EngleGrangerOpts::default()).cointegrated);
/// ```
pub fn engle_granger(y: &[f64], x: &[&[f64]], opts: EngleGrangerOpts) -> CointegrationResult {
    for (i, c) in x.iter().enumerate() {
        assert_eq!(c.len(), y.len(), "x column {i} must be as long as y");
    }
    let n = y.len();
    let series = x.len() + 1;
    if x.is_empty()
        || series > 6
        || n < 4
        || !all_finite(y)
        || !all_finite_columns(x.iter().copied())
    {
        return CointegrationResult::undefined();
    }
    let trend = opts.trend;
    let mut cols: Vec<Vec<f64>> = x.iter().map(|c| c.to_vec()).collect();
    if trend != UnitRootRegression::None {
        cols.push(vec![1.0; n]);
    }
    if trend == UnitRootRegression::ConstantTrend {
        cols.push((1..=n).map(|t| t as f64).collect());
    }
    let q = basis(&cols);
    if q.len() != cols.len() || n <= q.len() {
        return CointegrationResult::undefined();
    }
    let resid = residual(y, &q);
    let ssr: f64 = resid.iter().map(|e| e * e).sum();
    let tss: f64 = if trend == UnitRootRegression::None {
        y.iter().map(|v| v * v).sum()
    } else {
        let mean = y.iter().sum::<f64>() / n as f64;
        y.iter().map(|v| (v - mean) * (v - mean)).sum()
    };
    if !(tss > 0.0) {
        return CointegrationResult::undefined();
    }

    let surface = match trend {
        UnitRootRegression::None => &SURFACE_NONE,
        UnitRootRegression::Constant => &SURFACE_CONSTANT,
        UnitRootRegression::ConstantTrend => &SURFACE_CONSTANT_TREND,
    };
    let idx = series - 1;
    let [critical_1pct, critical_5pct, critical_10pct] = match &surface.crit {
        Some(crit) => {
            let inv = 1.0 / (n - 1) as f64;
            crit[idx].map(|c| c.iter().rev().fold(0.0, |acc, &b| acc * inv + b))
        }
        None => [f64::NAN; 3],
    };

    // A (near) perfect fit leaves residuals that are rounding noise.
    let (statistic, lags_used) = if ssr / tss <= 100.0 * f64::EPSILON.sqrt() {
        (f64::NEG_INFINITY, 0)
    } else {
        let adf_opts = AdfOpts::default()
            .with_regression(UnitRootRegression::None)
            .with_max_lag(opts.max_lag)
            .with_lag_selection(opts.lag_selection);
        match adf_core(&resid, adf_opts) {
            Some((stat, lags, _)) => (stat, lags),
            None => return CointegrationResult::undefined(),
        }
    };

    let p_value = if statistic > surface.max[idx] {
        1.0
    } else if statistic < surface.min[idx] {
        0.0
    } else {
        let poly = |c: &[f64]| c.iter().rev().fold(0.0, |acc, &b| acc * statistic + b);
        let z = if statistic <= surface.star[idx] {
            poly(&surface.small_p[idx])
        } else {
            poly(&surface.large_p[idx])
        };
        super::autocorrelation::phi_cdf(z)
    };
    CointegrationResult {
        statistic,
        p_value,
        lags_used,
        critical_1pct,
        critical_5pct,
        critical_10pct,
        cointegrated: p_value < 0.05,
    }
}

/// Deterministic terms assumed by [`johansen`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum JohansenTrend {
    /// No constant and no trend. Rarely right for real data.
    None,
    /// A constant: the series have nonzero means but no drift. The
    /// usual choice.
    #[default]
    Constant,
    /// A constant and a linear trend: the series drift.
    Trend,
}

/// Result of a [`johansen`] test on `k` series.
///
/// Every vector has `k` entries, ordered from the largest eigenvalue to
/// the smallest. Entry `r` of the statistics tests the null hypothesis
/// that there are at most `r` cointegrating relationships.
#[derive(Debug, Clone, PartialEq)]
pub struct JohansenResult {
    /// Eigenvalues, largest first. Each is the squared canonical
    /// correlation between the differences and the lagged levels.
    pub eigenvalues: Vec<f64>,
    /// Trace statistics. Entry `r` tests "at most `r` relationships"
    /// against "more than `r`".
    pub trace_statistics: Vec<f64>,
    /// Critical values for the trace statistics at the 90%, 95%, and
    /// 99% levels.
    pub trace_critical_values: Vec<[f64; 3]>,
    /// Maximum-eigenvalue statistics. Entry `r` tests "exactly `r`
    /// relationships" against "exactly `r + 1`".
    pub max_eigen_statistics: Vec<f64>,
    /// Critical values for the maximum-eigenvalue statistics at the
    /// 90%, 95%, and 99% levels.
    pub max_eigen_critical_values: Vec<[f64; 3]>,
    /// Eigenvectors, one per eigenvalue. The first [`rank`](Self::rank)
    /// of them are the estimated cointegrating vectors: the weights `β`
    /// that make `β · y_t` stationary. Each is scaled as statsmodels
    /// does and signed so its first entry isn't negative.
    pub eigenvectors: Vec<Vec<f64>>,
    /// The number of cointegrating relationships chosen by the trace
    /// test at the 95% level: the first `r` whose trace statistic falls
    /// below its critical value.
    pub rank: usize,
}

/// Johansen's test for cointegration among several series.
///
/// Fits a vector error-correction model to the series and tests how
/// many independent stationary combinations of them exist: the
/// cointegration rank. A rank of 0 means no cointegration. A rank of
/// `r` between 1 and `k − 1` means `r` long-run relationships. A rank
/// of `k` means the series were stationary to begin with.
///
/// `series` holds one slice per series, all the same length. `lags` is
/// the number of lagged differences in the model (a VAR of order
/// `lags + 1` in levels); `1` is a common starting point. Up to 12
/// series are supported.
///
/// Read the result from the top: compare `trace_statistics[0]` with
/// its critical value to test "no cointegration", then move down while
/// the null is rejected. [`JohansenResult::rank`] does this at the 95%
/// level.
///
/// Matches statsmodels' `coint_johansen(data, det_order, k_ar_diff)`,
/// with `det_order` of −1, 0, and 1 for [`JohansenTrend::None`],
/// [`Constant`](JohansenTrend::Constant), and
/// [`Trend`](JohansenTrend::Trend).
///
/// Returns `None` when there are fewer than 2 or more than 12 series,
/// too few observations, a non-finite value, or series that are exact
/// combinations of each other.
///
/// # Panics
///
/// Panics if the series differ in length.
///
/// ```
/// use gannet::diagnostics::{johansen, JohansenTrend};
///
/// let mut walk = vec![0.0; 300];
/// for t in 1..300 {
///     walk[t] = walk[t - 1] + ((t * 37) % 11) as f64 - 5.0;
/// }
/// let a: Vec<f64> = (0..300).map(|t| walk[t] + ((t * 13) % 7) as f64).collect();
/// let b: Vec<f64> = (0..300).map(|t| 0.5 * walk[t] + ((t * 29) % 5) as f64).collect();
/// let r = johansen(&[&a, &b], JohansenTrend::Constant, 1).unwrap();
/// // "No cointegration" is rejected at the 95% level.
/// assert!(r.trace_statistics[0] > r.trace_critical_values[0][1]);
/// assert!(r.rank >= 1);
/// ```
pub fn johansen(series: &[&[f64]], trend: JohansenTrend, lags: usize) -> Option<JohansenResult> {
    let k = series.len();
    let n = series.first().map_or(0, |s| s.len());
    for (i, s) in series.iter().enumerate() {
        assert_eq!(s.len(), n, "series {i} differs in length from series 0");
    }
    if !(2..=12).contains(&k) || !all_finite_columns(series.iter().copied()) {
        return None;
    }
    // Rows left after differencing and lagging, and enough of them to
    // estimate the lag coefficients and k × k covariances.
    let rows = n.checked_sub(lags + 1)?;
    if rows <= k * (lags + 1) + 2 {
        return None;
    }

    // Remove the deterministic part from the levels.
    let ones = vec![1.0; n];
    let time: Vec<f64> = (0..n).map(|t| t as f64).collect();
    let deterministic = match trend {
        JohansenTrend::None => basis(&[]),
        JohansenTrend::Constant => basis(&[ones]),
        JohansenTrend::Trend => basis(&[ones, time]),
    };
    let levels: Vec<Vec<f64>> = series.iter().map(|s| residual(s, &deterministic)).collect();
    let diffs: Vec<Vec<f64>> = levels
        .iter()
        .map(|l| l.windows(2).map(|w| w[1] - w[0]).collect())
        .collect();

    // With deterministic terms in the model, the regressions below also
    // carry a constant.
    let demean = |mut v: Vec<f64>| -> Vec<f64> {
        if trend != JohansenTrend::None {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            for x in &mut v {
                *x -= m;
            }
        }
        v
    };
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(k * lags);
    for l in 1..=lags {
        for d in &diffs {
            z.push(demean(d[lags - l..lags - l + rows].to_vec()));
        }
    }
    let zq = basis(&z);
    // Differences and lagged levels, each with the short-run dynamics
    // (the lagged differences) partialled out.
    let r0: Vec<Vec<f64>> = diffs
        .iter()
        .map(|d| residual(&demean(d[lags..].to_vec()), &zq))
        .collect();
    let rk: Vec<Vec<f64>> = levels
        .iter()
        .map(|l| residual(&demean(l[1..1 + rows].to_vec()), &zq))
        .collect();

    let cross = |a: &[Vec<f64>], b: &[Vec<f64>]| -> Vec<f64> {
        let mut m = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                m[i * k + j] =
                    a[i].iter().zip(&b[j]).map(|(x, y)| x * y).sum::<f64>() / rows as f64;
            }
        }
        m
    };
    let skk = cross(&rk, &rk);
    let sk0 = cross(&rk, &r0);
    let s00 = cross(&r0, &r0);

    // Eigenvalues of Skk⁻¹·Sk0·S00⁻¹·S0k, as a symmetric problem:
    // with Skk = C·C' and S00 = G·G', M = (C⁻¹·Sk0·G⁻ᵀ)·(…)'.
    let c = cholesky(&skk, k)?;
    let g = cholesky(&s00, k)?;
    // W = G⁻¹·S0k (so W'W = Sk0·S00⁻¹·S0k), then B = W·C⁻ᵀ.
    let s0k = transpose(&sk0, k);
    let w = solve_lower(&g, &s0k, k);
    let b = transpose(&solve_lower(&c, &transpose(&w, k), k), k);
    let mut m = vec![0.0; k * k];
    for i in 0..k {
        for j in 0..k {
            m[i * k + j] = (0..k).map(|r| b[r * k + i] * b[r * k + j]).sum();
        }
    }
    let (values, vectors) = symmetric_eigen(&m, k);

    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let eigenvalues: Vec<f64> = order.iter().map(|&i| values[i]).collect();
    // Back to the original coordinates: β = C⁻ᵀ·v, which has β'·Skk·β = 1.
    let eigenvectors: Vec<Vec<f64>> = order
        .iter()
        .map(|&i| {
            let v: Vec<f64> = (0..k).map(|r| vectors[r * k + i]).collect();
            let mut beta = solve_upper_transposed(&c, &v, k);
            if beta.iter().find(|x| **x != 0.0).is_some_and(|x| *x < 0.0) {
                for x in &mut beta {
                    *x = -*x;
                }
            }
            beta
        })
        .collect();

    let t = rows as f64;
    let logs: Vec<f64> = eigenvalues.iter().map(|a| (1.0 - a).ln()).collect();
    let trace_statistics: Vec<f64> = (0..k).map(|i| -t * logs[i..].iter().sum::<f64>()).collect();
    let max_eigen_statistics: Vec<f64> = logs.iter().map(|l| -t * l).collect();
    let det = match trend {
        JohansenTrend::None => 0,
        JohansenTrend::Constant => 1,
        JohansenTrend::Trend => 2,
    };
    // Row i of the tables is for (k − i) common trends.
    let trace_critical_values: Vec<[f64; 3]> =
        (0..k).map(|i| JOHANSEN_TRACE[det][k - i - 1]).collect();
    let max_eigen_critical_values: Vec<[f64; 3]> =
        (0..k).map(|i| JOHANSEN_MAX_EIGEN[det][k - i - 1]).collect();
    let rank = (0..k)
        .find(|&i| !(trace_statistics[i] > trace_critical_values[i][1]))
        .unwrap_or(k);

    Some(JohansenResult {
        eigenvalues,
        trace_statistics,
        trace_critical_values,
        max_eigen_statistics,
        max_eigen_critical_values,
        eigenvectors,
        rank,
    })
}

/// An orthonormal basis for the span of `cols`, by Gram-Schmidt.
/// Columns that add nothing to the ones before them are left out, so
/// the basis can be shorter than `cols`.
fn basis(cols: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for c in cols {
        let size = dot(c, c).sqrt();
        let mut v = c.clone();
        // Two passes keep the basis orthogonal to rounding.
        for _ in 0..2 {
            for b in &q {
                let proj = dot(&v, b);
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= proj * y;
                }
            }
        }
        let norm = dot(&v, &v).sqrt();
        if norm > 1e-10 * size {
            for x in &mut v {
                *x /= norm;
            }
            q.push(v);
        }
    }
    q
}

/// What is left of `y` after projecting out the span of the basis `q`.
fn residual(y: &[f64], q: &[Vec<f64>]) -> Vec<f64> {
    let mut r = y.to_vec();
    for _ in 0..2 {
        for b in q {
            let proj: f64 = r.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in r.iter_mut().zip(b) {
                *x -= proj * y;
            }
        }
    }
    r
}

/// Lower-triangular `L` with `a = L·L'`, row-major. `None` if `a` isn't
/// positive definite to working precision.
fn cholesky(a: &[f64], p: usize) -> Option<Vec<f64>> {
    let scale = (0..p).map(|i| a[i * p + i]).fold(0.0, f64::max);
    if !(scale > 0.0) {
        return None;
    }
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut s = a[i * p + j];
            for r in 0..j {
                s -= l[i * p + r] * l[j * p + r];
            }
            if i == j {
                if !(s > scale * 1e-13) {
                    return None;
                }
                l[i * p + i] = s.sqrt();
            } else {
                l[i * p + j] = s / l[j * p + j];
            }
        }
    }
    Some(l)
}

fn transpose(a: &[f64], p: usize) -> Vec<f64> {
    let mut t = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            t[j * p + i] = a[i * p + j];
        }
    }
    t
}

/// Solve `L·X = B` for the matrix `X`, with `L` lower triangular.
fn solve_lower(l: &[f64], b: &[f64], p: usize) -> Vec<f64> {
    let mut x = vec![0.0; p * p];
    for col in 0..p {
        for i in 0..p {
            let mut s = b[i * p + col];
            for r in 0..i {
                s -= l[i * p + r] * x[r * p + col];
            }
            x[i * p + col] = s / l[i * p + i];
        }
    }
    x
}

/// Solve `L'·x = v` for the vector `x`, with `L` lower triangular.
fn solve_upper_transposed(l: &[f64], v: &[f64], p: usize) -> Vec<f64> {
    let mut x = vec![0.0; p];
    for i in (0..p).rev() {
        let mut s = v[i];
        for r in i + 1..p {
            s -= l[r * p + i] * x[r];
        }
        x[i] = s / l[i * p + i];
    }
    x
}

/// Eigenvalues and eigenvectors of a symmetric matrix by cyclic Jacobi
/// rotations. Eigenvector `i` is column `i` of the returned matrix.
fn symmetric_eigen(a: &[f64], p: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a.to_vec();
    let mut v = vec![0.0; p * p];
    for i in 0..p {
        v[i * p + i] = 1.0;
    }
    for _ in 0..100 {
        let off: f64 = (0..p)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * p + j] * a[i * p + j])
            .sum();
        let diag: f64 = (0..p).map(|i| a[i * p + i] * a[i * p + i]).sum();
        if off <= 1e-30 * diag.max(f64::MIN_POSITIVE) {
            break;
        }
        for i in 0..p {
            for j in i + 1..p {
                let aij = a[i * p + j];
                if aij == 0.0 {
                    continue;
                }
                let theta = (a[j * p + j] - a[i * p + i]) / (2.0 * aij);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let cs = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * cs;
                for r in 0..p {
                    let (ari, arj) = (a[r * p + i], a[r * p + j]);
                    a[r * p + i] = cs * ari - sn * arj;
                    a[r * p + j] = sn * ari + cs * arj;
                }
                for r in 0..p {
                    let (air, ajr) = (a[i * p + r], a[j * p + r]);
                    a[i * p + r] = cs * air - sn * ajr;
                    a[j * p + r] = sn * air + cs * ajr;
                }
                for r in 0..p {
                    let (vri, vrj) = (v[r * p + i], v[r * p + j]);
                    v[r * p + i] = cs * vri - sn * vrj;
                    v[r * p + j] = sn * vri + cs * vrj;
                }
            }
        }
    }
    ((0..p).map(|i| a[i * p + i]).collect(), v)
}

/// MacKinnon response surfaces for the residual-based cointegration
/// test, indexed by the number of series less one (1 to 6 series).
struct CointSurface {
    min: [f64; 6],
    max: [f64; 6],
    star: [f64; 6],
    small_p: [[f64; 3]; 6],
    large_p: [[f64; 4]; 6],
    /// Critical values at 1%, 5%, 10%: coefficients of `1, 1/n, 1/n², 1/n³`.
    /// `None` where none were tabulated.
    crit: Option<[[[f64; 4]; 3]; 6]>,
}

#[rustfmt::skip]
const SURFACE_NONE: CointSurface = CointSurface {
    min: [-19.04, -19.62, -21.21, -23.25, -21.63, -25.74],
    max: [f64::INFINITY, 1.51, 0.86, 0.88, 1.05, 1.24],
    star: [-1.04, -1.53, -2.68, -3.09, -3.07, -3.77],
    small_p: [
        [0.6344, 1.2378, 0.032496000000000004],
        [1.9129, 1.3857, 0.035322],
        [2.7648, 1.4502, 0.034186],
        [3.4336, 1.4835, 0.0319],
        [4.0999, 1.5533, 0.0359],
        [4.5388, 1.5344, 0.029807],
    ],
    large_p: [
        [0.4797, 0.9355700000000001, -0.06999, 0.033066],
        [1.5578, 0.8558, -0.20830000000000004, -0.033549],
        [2.2268, 0.68093, -0.32362, -0.054447999999999996],
        [2.7654, 0.64502, -0.30811000000000005, -0.044946],
        [3.2684, 0.6805100000000001, -0.26778, -0.034971999999999996],
        [3.7268, 0.7167, -0.23648, -0.028288000000000004],
    ],
    crit: None,
};

#[rustfmt::skip]
const SURFACE_CONSTANT: CointSurface = CointSurface {
    min: [-18.83, -18.86, -23.48, -28.07, -25.96, -23.27],
    max: [2.74, 0.92, 0.55, 0.61, 0.79, 1.0],
    star: [-1.61, -2.62, -3.13, -3.47, -3.78, -3.93],
    small_p: [
        [2.1659, 1.4412, 0.038269000000000004],
        [2.92, 1.5012, 0.039796],
        [3.4699, 1.4856, 0.03164],
        [3.9673, 1.4777, 0.026315],
        [4.5509, 1.5338, 0.029545],
        [5.1399, 1.6036, 0.034445],
    ],
    large_p: [
        [1.7339, 0.9320200000000001, -0.12745, -0.010368],
        [2.1945, 0.64695, -0.29198, -0.042377000000000005],
        [2.5893, 0.45168, -0.36529, -0.050074],
        [3.0387, 0.45452000000000004, -0.33666, -0.041921],
        [3.5049, 0.5209800000000001, -0.29158, -0.033468],
        [3.9489, 0.58933, -0.25359, -0.02721],
    ],
    crit: Some([
        [[-3.43035, -6.5393, -16.786, -79.433], [-2.86154, -2.8903, -4.234, -40.04], [-2.56677, -1.5384, -2.809, 0.0]],
        [[-3.89644, -10.9519, -33.527, 0.0], [-3.33613, -6.1101, -6.823, 0.0], [-3.04445, -4.2412, -2.72, 0.0]],
        [[-4.29374, -14.4354, -33.195, 47.433], [-3.74066, -8.5632, -10.852, 27.982], [-3.45218, -6.2143, -3.718, 0.0]],
        [[-4.64332, -18.1031, -37.972, 0.0], [-4.096, -11.2349, -11.175, 0.0], [-3.8102, -8.3931, -4.137, 0.0]],
        [[-4.95756, -21.8883, -45.142, 0.0], [-4.41519, -14.0405, -12.575, 0.0], [-4.13157, -10.7417, -3.784, 0.0]],
        [[-5.24568, -25.6688, -57.737, 88.639], [-4.70693, -16.9178, -17.492, 60.007], [-4.42501, -13.1875, -5.104, 27.877]],
    ]),
};

#[rustfmt::skip]
const SURFACE_CONSTANT_TREND: CointSurface = CointSurface {
    min: [-16.18, -21.15, -25.37, -26.63, -26.53, -26.18],
    max: [0.7, 0.63, 0.71, 0.93, 1.19, 1.42],
    star: [-2.89, -3.19, -3.5, -3.65, -3.8, -4.36],
    small_p: [
        [3.2512, 1.6047, 0.049588],
        [3.6646, 1.5419, 0.036448],
        [4.0983, 1.5173, 0.029897999999999997],
        [4.5844, 1.5338, 0.028796],
        [5.0722, 1.5634, 0.029472],
        [5.53, 1.5914, 0.030392000000000002],
    ],
    large_p: [
        [2.5261, 0.6165400000000001, -0.37956, -0.060285000000000005],
        [2.85, 0.5272, -0.36622, -0.051695000000000005],
        [3.221, 0.5255, -0.32685000000000003, -0.041501],
        [3.652, 0.59758, -0.27483, -0.032081],
        [4.0712, 0.6642800000000001, -0.23464000000000002, -0.02546],
        [4.4735, 0.71757, -0.20681, -0.021196000000000003],
    ],
    crit: Some([
        [[-3.95877, -9.0531, -28.428, -134.155], [-3.41049, -4.3904, -9.036, -45.374], [-3.12705, -2.5856, -3.925, -22.38]],
        [[-4.32762, -15.4387, -35.679, 0.0], [-3.78057, -9.5106, -12.074, 0.0], [-3.49631, -7.0815, -7.538, 21.892]],
        [[-4.66305, -18.7688, -49.793, 104.244], [-4.1189, -11.8922, -19.031, 77.332], [-3.83511, -9.0723, -8.504, 35.403]],
        [[-4.9694, -22.4694, -52.599, 51.314], [-4.42871, -14.5876, -18.228, 39.647], [-4.14633, -11.25, -9.873, 54.109]],
        [[-5.25276, -26.2183, -59.631, 50.646], [-4.71537, -17.3569, -22.66, 91.359], [-4.43422, -13.6078, -10.238, 76.781]],
        [[-5.51727, -29.976, -75.222, 202.253], [-4.98228, -20.305, -25.224, 132.03], [-4.70233, -16.1253, -9.836, 94.272]],
    ]),
};

/// Johansen critical values at 90%, 95%, 99% for 1 to 12 common
/// trends, by deterministic order (none, constant, trend). From
/// MacKinnon, Haug & Michelis (1999), as shipped with statsmodels.
#[rustfmt::skip]
const JOHANSEN_TRACE: [[[f64; 3]; 12]; 3] = [
    [
        [2.9762, 4.1296, 6.9406],
        [10.4741, 12.3212, 16.364],
        [21.7781, 24.2761, 29.5147],
        [37.0339, 40.1749, 46.5716],
        [56.2839, 60.0627, 67.6367],
        [79.5329, 83.9383, 92.7136],
        [106.7351, 111.7797, 121.7375],
        [137.9954, 143.6691, 154.7977],
        [173.2292, 179.5199, 191.8122],
        [212.4721, 219.4051, 232.8291],
        [255.6732, 263.2603, 277.9962],
        [302.9054, 311.1288, 326.9716],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [13.4294, 15.4943, 19.9349],
        [27.0669, 29.7961, 35.4628],
        [44.4929, 47.8545, 54.6815],
        [65.8202, 69.8189, 77.8202],
        [91.109, 95.7542, 104.9637],
        [120.3673, 125.6185, 135.9825],
        [153.6341, 159.529, 171.0905],
        [190.8714, 197.3772, 210.0366],
        [232.103, 239.2468, 253.2526],
        [277.374, 285.1402, 300.2821],
        [326.5354, 334.9795, 351.215],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [16.1619, 18.3985, 23.1485],
        [32.0645, 35.0116, 41.0815],
        [51.6492, 55.2459, 62.5202],
        [75.1027, 79.3422, 87.7748],
        [102.4674, 107.3429, 116.9829],
        [133.7852, 139.278, 150.0778],
        [169.0618, 175.1584, 187.1891],
        [208.3582, 215.1268, 228.2226],
        [251.6293, 259.0267, 273.3838],
        [298.8836, 306.8988, 322.4264],
        [350.1125, 358.719, 375.3203],
    ],
];

#[rustfmt::skip]
const JOHANSEN_MAX_EIGEN: [[[f64; 3]; 12]; 3] = [
    [
        [2.9762, 4.1296, 6.9406],
        [9.4748, 11.2246, 15.0923],
        [15.7175, 17.7961, 22.2519],
        [21.837, 24.1592, 29.0609],
        [27.916, 30.4428, 35.7359],
        [33.9271, 36.6301, 42.2333],
        [39.9085, 42.7679, 48.6606],
        [45.893, 48.8795, 55.0335],
        [51.8528, 54.9629, 61.3449],
        [57.7954, 61.0404, 67.6415],
        [63.7248, 67.0756, 73.8856],
        [69.6513, 73.0946, 80.0937],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [12.2971, 14.2639, 18.52],
        [18.8928, 21.1314, 25.865],
        [25.1236, 27.5858, 32.7172],
        [31.2379, 33.8777, 39.3693],
        [37.2786, 40.0763, 45.8662],
        [43.2947, 46.2299, 52.3069],
        [49.2855, 52.3622, 58.6634],
        [55.2412, 58.4332, 64.996],
        [61.2041, 64.504, 71.2525],
        [67.1307, 70.5392, 77.4877],
        [73.0563, 76.5734, 83.7105],
    ],
    [
        [2.7055, 3.8415, 6.6349],
        [15.0006, 17.1481, 21.7465],
        [21.8731, 24.2522, 29.2631],
        [28.2398, 30.8151, 36.193],
        [34.4202, 37.1646, 42.8612],
        [40.5244, 43.4183, 49.4095],
        [46.5583, 49.5875, 55.8171],
        [52.5858, 55.7302, 62.1741],
        [58.5316, 61.8051, 68.503],
        [64.5292, 67.904, 74.7434],
        [70.463, 73.9355, 81.0678],
        [76.4081, 79.9878, 87.2395],
    ],
];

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

    const N: usize = 220;

    fn walk(seed: u64) -> Vec<f64> {
        let u = noise(N, seed);
        let mut y = vec![0.0; N];
        for t in 1..N {
            y[t] = y[t - 1] + u[t];
        }
        y
    }

    /// Three series sharing one random walk (`a`, `b`, `c`; `c` also has
    /// a trend) and two walks of their own (`ind`, `ind2`).
    struct Data {
        a: Vec<f64>,
        b: Vec<f64>,
        c: Vec<f64>,
        ind: Vec<f64>,
        ind2: Vec<f64>,
    }

    fn data() -> Data {
        let w = walk(5);
        let (e1, e2, e3) = (noise(N, 6), noise(N, 7), noise(N, 8));
        Data {
            a: (0..N).map(|t| w[t] + 0.5 * e1[t]).collect(),
            b: (0..N).map(|t| 0.5 * w[t] + 0.5 * e2[t] + 1.0).collect(),
            c: (0..N)
                .map(|t| -w[t] + 0.3 * e3[t] + 0.01 * t as f64)
                .collect(),
            ind: walk(9),
            ind2: walk(10),
        }
    }

    /// `x` is an AR(1); `y` depends on its own past and on `x`'s.
    fn granger_pair() -> (Vec<f64>, Vec<f64>) {
        let (ux, uy) = (noise(N, 11), noise(N, 12));
        let (mut x, mut y) = (vec![0.0; N], vec![0.0; N]);
        for t in 1..N {
            x[t] = 0.5 * x[t - 1] + ux[t];
            y[t] = 0.4 * y[t - 1] + 0.3 * x[t - 1] + uy[t];
        }
        (y, x)
    }

    fn close(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "got {got}, want {want}"
        );
    }

    // References throughout: statsmodels 0.14.6.
    #[test]
    fn granger_matches_statsmodels() {
        let (y, x) = granger_pair();
        let cases: [(&[f64], &[f64], usize); 5] = [
            (&y, &x, 1),
            (&y, &x, 3),
            (&x, &y, 1),
            (&x, &y, 4),
            (&y, &x, 8),
        ];
        for ((effect, cause, lags), want) in cases.into_iter().zip(GRANGER_REF) {
            let r = granger_causality(effect, cause, lags);
            close(r.f_statistic, want.0, 1e-9);
            close(r.f_p_value, want.1, 1e-10);
            assert_eq!(r.df_num, lags);
            assert_eq!(r.df_denom, want.2);
            close(r.chi2_statistic, want.3, 1e-9);
            close(r.chi2_p_value, want.4, 1e-10);
            close(r.lr_statistic, want.5, 1e-9);
            close(r.lr_p_value, want.6, 1e-10);
            assert_eq!(r.causes, want.1 < 0.05);
        }
        // x drives y, and not the other way round.
        assert!(granger_causality(&y, &x, 2).causes);
        assert!(!granger_causality(&x, &y, 2).causes);
    }

    #[test]
    fn engle_granger_matches_statsmodels() {
        let d = data();
        use UnitRootRegression::{Constant, ConstantTrend, None as NoTrend};
        let opts = |trend| EngleGrangerOpts {
            trend,
            ..EngleGrangerOpts::default()
        };
        let results = [
            engle_granger(&d.a, &[&d.b], opts(Constant)),
            engle_granger(&d.a, &[&d.ind], opts(Constant)),
            engle_granger(&d.a, &[&d.b], opts(ConstantTrend)),
            engle_granger(&d.a, &[&d.b], opts(NoTrend)),
            engle_granger(&d.a, &[&d.b, &d.c], opts(Constant)),
            engle_granger(&d.ind, &[&d.ind2, &d.a], opts(ConstantTrend)),
            engle_granger(
                &d.b,
                &[&d.a],
                EngleGrangerOpts {
                    max_lag: Some(3),
                    lag_selection: LagSelection::Fixed,
                    ..EngleGrangerOpts::default()
                },
            ),
            engle_granger(
                &d.a,
                &[&d.b, &d.c, &d.ind, &d.ind2],
                EngleGrangerOpts {
                    lag_selection: LagSelection::Bic,
                    ..EngleGrangerOpts::default()
                },
            ),
        ];
        for (i, (r, (stat, p, crit))) in results.iter().zip(EG_REF).enumerate() {
            assert!(
                (r.statistic - stat).abs() < 1e-7,
                "case {i}: {} vs {stat}",
                r.statistic
            );
            assert!(
                (r.p_value - p).abs() < 2e-6,
                "case {i}: p {} vs {p}",
                r.p_value
            );
            for (g, w) in [r.critical_1pct, r.critical_5pct, r.critical_10pct]
                .iter()
                .zip(crit)
            {
                assert!(
                    g.is_nan() == w.is_nan() && (w.is_nan() || (g - w).abs() < 1e-12),
                    "case {i}"
                );
            }
            assert_eq!(r.cointegrated, p < 0.05, "case {i}");
        }
        assert_eq!(results[6].lags_used, 3);
        // Sharing a walk is cointegration. Two separate walks are not.
        assert!(results[0].cointegrated);
        assert!(!results[1].cointegrated);
    }

    fn check_johansen(
        r: &JohansenResult,
        eig: &[f64],
        trace: &[f64],
        max: &[f64],
        cvt: &[[f64; 3]],
        cvm: &[[f64; 3]],
        vec: &[&[f64]],
    ) {
        let k = eig.len();
        for i in 0..k {
            close(r.eigenvalues[i], eig[i], 1e-9);
            close(r.trace_statistics[i], trace[i], 1e-8);
            close(r.max_eigen_statistics[i], max[i], 1e-8);
            assert_eq!(r.trace_critical_values[i], cvt[i]);
            assert_eq!(r.max_eigen_critical_values[i], cvm[i]);
            // Eigenvectors are defined up to sign.
            let sign = if vec[i][0] < 0.0 { -1.0 } else { 1.0 };
            for j in 0..k {
                close(r.eigenvectors[i][j], sign * vec[i][j], 1e-7);
            }
            assert!(r.eigenvectors[i][0] >= 0.0);
        }
        // The rank is read off the reference numbers the same way.
        let want = (0..k).find(|&i| trace[i] <= cvt[i][1]).unwrap_or(k);
        assert_eq!(r.rank, want);
    }

    fn rows<const K: usize>(m: &[[f64; K]; K]) -> Vec<&[f64]> {
        m.iter().map(|r| r.as_slice()).collect()
    }

    #[test]
    fn johansen_matches_statsmodels() {
        let d = data();
        let r = johansen(&[&d.a, &d.b], JohansenTrend::Constant, 1).unwrap();
        check_johansen(
            &r,
            &J2_EIG,
            &J2_TRACE,
            &J2_MAX,
            &J2_CVT,
            &J2_CVM,
            &rows(&J2_VEC),
        );
        assert_eq!(r.rank, 1);

        let r = johansen(&[&d.a, &d.b, &d.ind], JohansenTrend::Constant, 2).unwrap();
        check_johansen(
            &r,
            &J3_EIG,
            &J3_TRACE,
            &J3_MAX,
            &J3_CVT,
            &J3_CVM,
            &rows(&J3_VEC),
        );
        assert_eq!(r.rank, 1);

        let r = johansen(&[&d.a, &d.b, &d.c], JohansenTrend::Trend, 1).unwrap();
        check_johansen(
            &r,
            &J3T_EIG,
            &J3T_TRACE,
            &J3T_MAX,
            &J3T_CVT,
            &J3T_CVM,
            &rows(&J3T_VEC),
        );

        let r = johansen(&[&d.a, &d.ind, &d.ind2], JohansenTrend::None, 0).unwrap();
        check_johansen(
            &r,
            &J3N_EIG,
            &J3N_TRACE,
            &J3N_MAX,
            &J3N_CVT,
            &J3N_CVM,
            &rows(&J3N_VEC),
        );

        let r = johansen(&[&d.a, &d.b, &d.c, &d.ind], JohansenTrend::Constant, 3).unwrap();
        check_johansen(
            &r,
            &J4_EIG,
            &J4_TRACE,
            &J4_MAX,
            &J4_CVT,
            &J4_CVM,
            &rows(&J4_VEC),
        );
    }

    #[test]
    fn johansen_vector_recovers_the_relationship() {
        // a − 2b is stationary by construction, so the first vector is
        // proportional to (1, −2).
        let d = data();
        let r = johansen(&[&d.a, &d.b], JohansenTrend::Constant, 1).unwrap();
        let beta = &r.eigenvectors[0];
        assert!((beta[1] / beta[0] + 2.0).abs() < 0.1, "{beta:?}");
        // Trace statistics fall as the hypothesised rank rises, and the
        // last trace statistic equals the last max-eigenvalue one.
        assert!(r.trace_statistics[0] > r.trace_statistics[1]);
        assert_eq!(r.trace_statistics[1], r.max_eigen_statistics[1]);
        assert!(r.eigenvalues.iter().all(|&e| (0.0..1.0).contains(&e)));
    }

    #[test]
    fn symmetric_eigen_diagonalises() {
        let a = [4.0, 1.0, -2.0, 1.0, 3.0, 0.5, -2.0, 0.5, 5.0];
        let (vals, vecs) = symmetric_eigen(&a, 3);
        for i in 0..3 {
            for r in 0..3 {
                let av: f64 = (0..3).map(|c| a[r * 3 + c] * vecs[c * 3 + i]).sum();
                assert!((av - vals[i] * vecs[r * 3 + i]).abs() < 1e-12);
            }
        }
        assert!((vals.iter().sum::<f64>() - 12.0).abs() < 1e-12);
    }

    #[test]
    fn undefined_cases() {
        let d = data();
        let (y, x) = granger_pair();
        let nan_g = |r: GrangerResult| r.f_statistic.is_nan() && r.f_p_value.is_nan() && !r.causes;
        assert!(nan_g(granger_causality(&y, &x, 0)));
        assert!(nan_g(granger_causality(&y[..7], &x[..7], 2)));
        assert!(!nan_g(granger_causality(&y[..8], &x[..8], 2)));
        assert!(nan_g(granger_causality(&y, &vec![3.0; N], 2)));
        assert!(nan_g(granger_causality(&[], &[], 1)));
        let mut holed = x.clone();
        holed[30] = f64::NAN;
        assert!(nan_g(granger_causality(&y, &holed, 2)));

        let nan_c =
            |r: CointegrationResult| r.statistic.is_nan() && r.p_value.is_nan() && !r.cointegrated;
        let opts = EngleGrangerOpts::default();
        assert!(nan_c(engle_granger(&d.a, &[], opts)));
        assert!(nan_c(engle_granger(&d.a, &[&holed], opts)));
        assert!(nan_c(engle_granger(&d.a, &[&vec![2.0; N]], opts)));
        assert!(nan_c(engle_granger(
            &d.a,
            &[&d.b, &d.c, &d.ind, &d.ind2, &x, &y],
            opts
        )));
        assert!(nan_c(engle_granger(&d.a[..3], &[&d.b[..3]], opts)));
        // y is an exact combination of x: the edge statsmodels warns on.
        let twice: Vec<f64> = d.a.iter().map(|v| 2.0 * v + 1.0).collect();
        let exact = engle_granger(&twice, &[&d.a], opts);
        assert_eq!(exact.statistic, f64::NEG_INFINITY);
        assert_eq!(exact.p_value, 0.0);

        assert!(johansen(&[&d.a], JohansenTrend::Constant, 1).is_none());
        assert!(johansen(&[], JohansenTrend::Constant, 1).is_none());
        assert!(johansen(&[&d.a, &holed], JohansenTrend::Constant, 1).is_none());
        assert!(johansen(&[&d.a, &twice], JohansenTrend::Constant, 1).is_none());
        assert!(johansen(&[&d.a[..8], &d.b[..8]], JohansenTrend::Constant, 2).is_none());
        let many: Vec<&[f64]> = vec![&d.a; 13];
        assert!(johansen(&many, JohansenTrend::Constant, 1).is_none());
    }

    #[test]
    #[should_panic(expected = "y and x must be the same length")]
    fn granger_rejects_unequal_lengths() {
        granger_causality(&[1.0, 2.0, 3.0], &[1.0, 2.0], 1);
    }

    #[test]
    #[should_panic(expected = "x column 0 must be as long as y")]
    fn engle_granger_rejects_unequal_lengths() {
        engle_granger(&[1.0; 20], &[&[1.0; 19]], EngleGrangerOpts::default());
    }

    #[test]
    #[should_panic(expected = "series 1 differs in length")]
    fn johansen_rejects_unequal_lengths() {
        johansen(&[&[1.0; 50], &[1.0; 49]], JohansenTrend::Constant, 1);
    }

    // (F, p, df_denom, chi2, p, LR, p)
    const GRANGER_REF: [(f64, f64, usize, f64, f64, f64, f64); 5] = [
        (
            15.862578401454732,
            9.30875906812124e-05,
            216,
            16.082891990363827,
            6.0629292092826744e-05,
            15.519753427376372,
            8.164757754812352e-05,
        ),
        (
            5.248307392739165,
            0.001639152225119134,
            210,
            16.269752917491413,
            0.000998339782695764,
            15.688702500898955,
            0.001313394439155049,
        ),
        (
            0.17107335035633586,
            0.679570001632644,
            216,
            0.17344936911128497,
            0.6770642636593573,
            0.17338071886422313,
            0.677124568502089,
        ),
        (
            0.27030086910633677,
            0.8968678985061351,
            207,
            1.1282123232264492,
            0.8897705633098645,
            1.1252761008796597,
            0.8902414157091685,
        ),
        (
            3.40126902130588,
            0.0011108544950512679,
            195,
            29.582319282742425,
            0.00025048598371296216,
            27.69228947000846,
            0.0005364370103387601,
        ),
    ];
    // (statistic, p, [1%, 5%, 10%])
    const EG_REF: [(f64, f64, [f64; 3]); 8] = [
        (
            -14.544078885260934,
            4.529159828780504e-26,
            [
                -3.9471477229415566,
                -3.3641722614207374,
                -3.0638729227914347,
            ],
        ),
        (
            -2.225543024868125,
            0.4112332564994938,
            [
                -3.9471477229415566,
                -3.3641722614207374,
                -3.0638729227914347,
            ],
        ),
        (
            -14.448706177479536,
            1.8118096499036638e-28,
            [-4.398860263964471, -3.8242491434707366, -3.5288007015393688],
        ),
        (
            -1.3086682228063906,
            0.5621001301832201,
            [f64::NAN, f64::NAN, f64::NAN],
        ),
        (
            -2.1156974928250847,
            0.681819198431578,
            [-4.3603426774037, -3.7799849729636685, -3.480633320406163],
        ),
        (
            -2.142974036360083,
            0.841896706537827,
            [-4.7497805560768125, -4.173591722146009, -3.8767099675249836],
        ),
        (
            -9.16350093703022,
            3.325360481164595e-14,
            [
                -3.9471477229415566,
                -3.3641722614207374,
                -3.0638729227914347,
            ],
        ),
        (
            -10.706678810810502,
            1.0862932341011668e-17,
            [-5.058447798419549, -4.479564064343946, -4.18069775588499],
        ),
    ];
    const J2_EIG: [f64; 2] = [0.3529877539887098, 0.012444762959298417];
    const J2_TRACE: [f64; 2] = [97.64501324931238, 2.7299807609917353];
    const J2_MAX: [f64; 2] = [94.91503248832065, 2.7299807609917353];
    const J2_CVT: [[f64; 3]; 2] = [[13.4294, 15.4943, 19.9349], [2.7055, 3.8415, 6.6349]];
    const J2_CVM: [[f64; 3]; 2] = [[12.2971, 14.2639, 18.52], [2.7055, 3.8415, 6.6349]];
    const J2_VEC: [[f64; 2]; 2] = [
        [4.518675440896503, -9.099676202334592],
        [-0.5935762574897534, -0.23784355696144702],
    ];
    const J3_EIG: [f64; 3] = [
        0.3249670159579728,
        0.04455052123234115,
        0.0028031364610916825,
    ];
    const J3_TRACE: [f64; 3] = [95.7781986858558, 10.498560565697993, 0.6091347553983185];
    const J3_MAX: [f64; 3] = [85.2796381201578, 9.889425810299674, 0.6091347553983185];
    const J3_CVT: [[f64; 3]; 3] = [
        [27.0669, 29.7961, 35.4628],
        [13.4294, 15.4943, 19.9349],
        [2.7055, 3.8415, 6.6349],
    ];
    const J3_CVM: [[f64; 3]; 3] = [
        [18.8928, 21.1314, 25.865],
        [12.2971, 14.2639, 18.52],
        [2.7055, 3.8415, 6.6349],
    ];
    const J3_VEC: [[f64; 3]; 3] = [
        [5.616702772465522, -11.418045055040723, 0.020969326175739725],
        [
            -1.0119409657683063,
            0.11014810278406367,
            0.29192196638495654,
        ],
        [
            -0.12637337975868704,
            -0.20352190321153554,
            -0.19423865008579227,
        ],
    ];
    const J3T_EIG: [f64; 3] = [0.4065035199527753, 0.3569098881593519, 0.01874153262117889];
    const J3T_TRACE: [f64; 3] = [214.1008080223611, 100.36497694042158, 4.124425002820121];
    const J3T_MAX: [f64; 3] = [113.73583108193952, 96.24055193760147, 4.124425002820121];
    const J3T_CVT: [[f64; 3]; 3] = [
        [32.0645, 35.0116, 41.0815],
        [16.1619, 18.3985, 23.1485],
        [2.7055, 3.8415, 6.6349],
    ];
    const J3T_CVM: [[f64; 3]; 3] = [
        [21.8731, 24.2522, 29.2631],
        [15.0006, 17.1481, 21.7465],
        [2.7055, 3.8415, 6.6349],
    ];
    const J3T_VEC: [[f64; 3]; 3] = [
        [7.301113299395432, 4.381508450670283, 9.475904507283621],
        [-4.975097450970973, 8.842679378538742, -0.6028180790842074],
        [-0.2891765246963365, 0.14563610466787438, 0.5906295728634833],
    ];
    const J3N_EIG: [f64; 3] = [
        0.0806558034398509,
        0.021425435482492473,
        0.009120411552852611,
    ];
    const J3N_TRACE: [f64; 3] = [25.166438053203915, 6.749700297382382, 2.0065343121779913];
    const J3N_MAX: [f64; 3] = [18.416737755821533, 4.7431659852043895, 2.0065343121779913];
    const J3N_CVT: [[f64; 3]; 3] = [
        [21.7781, 24.2761, 29.5147],
        [10.4741, 12.3212, 16.364],
        [2.9762, 4.1296, 6.9406],
    ];
    const J3N_CVM: [[f64; 3]; 3] = [
        [15.7175, 17.7961, 22.2519],
        [9.4748, 11.2246, 15.0923],
        [2.9762, 4.1296, 6.9406],
    ];
    const J3N_VEC: [[f64; 3]; 3] = [
        [0.5988521709121124, 0.18745106552329355, 1.376079162761022],
        [
            0.6681904562289004,
            0.014357860231870925,
            -0.01740047777841593,
        ],
        [-0.2047270646234429, 0.18815558918737785, 0.2227616412499879],
    ];
    const J4_EIG: [f64; 4] = [
        0.2879789930053578,
        0.05993530247458018,
        0.03298709361834262,
        0.0005368081916361023,
    ];
    const J4_TRACE: [f64; 4] = [
        94.07552367895421,
        20.711585098274384,
        7.361364048991458,
        0.11598170214318823,
    ];
    const J4_MAX: [f64; 4] = [
        73.36393858067981,
        13.350221049282927,
        7.24538234684827,
        0.11598170214318823,
    ];
    const J4_CVT: [[f64; 3]; 4] = [
        [44.4929, 47.8545, 54.6815],
        [27.0669, 29.7961, 35.4628],
        [13.4294, 15.4943, 19.9349],
        [2.7055, 3.8415, 6.6349],
    ];
    const J4_CVM: [[f64; 3]; 4] = [
        [25.1236, 27.5858, 32.7172],
        [18.8928, 21.1314, 25.865],
        [12.2971, 14.2639, 18.52],
        [2.7055, 3.8415, 6.6349],
    ];
    const J4_VEC: [[f64; 4]; 4] = [
        [
            6.707597098327018,
            -14.147612576846821,
            -0.2315857705497003,
            -0.0026800940083286273,
        ],
        [
            -1.9004396907294496,
            -1.0820130522641669,
            -3.5961002366301953,
            -0.8752360780435089,
        ],
        [
            4.058773665203577,
            0.0358096168042733,
            3.8508455793759664,
            0.5537511420008642,
        ],
        [
            -1.4223562059507753,
            0.06726394496454878,
            -1.6498907756575805,
            -0.06108707618316129,
        ],
    ];
}
