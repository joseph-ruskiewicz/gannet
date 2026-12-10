//! Seasonality tests: is there a seasonal pattern, and is it stable?
//!
//! Three tests ask whether a series is seasonal at all. Their null
//! hypothesis is **no seasonality**, so a small p-value means a seasonal
//! pattern was found:
//!
//! - [`qs_test`] looks for positive autocorrelation at the seasonal
//!   lags.
//! - [`friedman_test`] ranks the seasons within each full cycle and
//!   asks whether some seasons rank consistently high or low.
//! - [`kruskal_wallis_test`] ranks all observations together and asks
//!   whether the seasons differ in rank.
//!
//! All three assume the series has no trend. Difference a trending
//! series first, or a trend will be mistaken for (or will hide) the
//! seasonal pattern.
//!
//! [`canova_hansen`] asks a different question about a series that is
//! already known to be seasonal: is the pattern fixed, or does it drift
//! over time? Its null is a **stable** pattern, and rejecting it says
//! the series needs seasonal differencing.
//!
//! [`ocsb`] asks the same question from the other side. Its null is a
//! **seasonal unit root**, so failing to reject it says the series
//! needs seasonal differencing.
//!
//! `seasonal_strength` is a measure, not a test: Hyndman's
//! strength of seasonality, from 0 (none) to 1 (strong). It decomposes
//! the series, so it needs the `models` Cargo feature.

use super::dist::chi2_sf;
use super::stationarity::LagSelection;
#[cfg(feature = "models")]
use crate::models::seasonal;
use crate::validation::has_non_finite;

/// Result of a test for the presence of seasonality ([`qs_test`],
/// [`friedman_test`], or [`kruskal_wallis_test`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeasonalityTest {
    /// The test statistic. Larger means stronger evidence of
    /// seasonality.
    pub statistic: f64,
    /// p-value from the chi-squared distribution with `df` degrees of
    /// freedom.
    pub p_value: f64,
    /// Degrees of freedom of the reference distribution.
    pub df: usize,
    /// True when "no seasonality" is rejected at the 5% level
    /// (`p_value < 0.05`): the series looks seasonal.
    pub seasonal: bool,
}

impl SeasonalityTest {
    fn new(statistic: f64, df: usize) -> Self {
        let p_value = chi2_sf(statistic, df as f64);
        SeasonalityTest {
            statistic,
            p_value,
            df,
            seasonal: p_value < 0.05,
        }
    }

    fn undefined(df: usize) -> Self {
        SeasonalityTest {
            statistic: f64::NAN,
            p_value: f64::NAN,
            df,
            seasonal: false,
        }
    }
}

/// QS test for seasonality (Maravall's modified Ljung-Box statistic).
///
/// Looks at the autocorrelation `r` of the series at the first two
/// seasonal lags, `period` and `2 · period`:
///
/// ```text
/// QS = n(n + 2) · [ r_m² / (n − m) + max(0, r_2m)² / (n − 2m) ]
/// ```
///
/// and `QS = 0` when `r_m` isn't positive. Only positive seasonal
/// autocorrelation counts, because a seasonal pattern repeats: this year
/// looks like last year. The statistic is compared with a chi-squared
/// distribution with 2 degrees of freedom.
///
/// This is the statistic used by TRAMO-SEATS and JDemetra+, and by
/// `seastests::qs` in R. Unlike those tools, this function tests the
/// series exactly as given. Remove any trend first, usually by
/// differencing.
///
/// The result is `NaN` when the series has fewer than `2 · period + 1`
/// points, `period` is less than 2, or the series has no variance.
///
/// ```
/// use gannet::diagnostics::qs_test;
///
/// // A repeating four-season pattern.
/// let y: Vec<f64> = (0..80).map(|t| [3.0, -1.0, 0.5, -2.5][t % 4] + (t % 7) as f64 * 0.1).collect();
/// assert!(qs_test(&y, 4).seasonal);
/// ```
pub fn qs_test(y: &[f64], period: usize) -> SeasonalityTest {
    let n = y.len();
    if period < 2 || n < 2 * period + 1 {
        return SeasonalityTest::undefined(2);
    }
    let r = crate::stats::acf(y, 2 * period);
    let (r1, r2) = (r[period], r[2 * period]);
    if r1.is_nan() {
        return SeasonalityTest::undefined(2);
    }
    let nf = n as f64;
    let statistic = if r1 <= 0.0 {
        0.0
    } else {
        let r2 = r2.max(0.0);
        nf * (nf + 2.0) * (r1 * r1 / (n - period) as f64 + r2 * r2 / (n - 2 * period) as f64)
    };
    SeasonalityTest::new(statistic, 2)
}

/// Friedman test for seasonality.
///
/// Splits the series into full cycles of `period` observations, ranks
/// the observations within each cycle, and tests whether the average
/// rank differs between seasons. With no seasonality every season is
/// equally likely to hold any rank.
///
/// The statistic is Friedman's chi-squared with a correction for ties,
/// compared with a chi-squared distribution with `period − 1` degrees
/// of freedom. It matches `scipy.stats.friedmanchisquare` with one
/// argument per season.
///
/// Ranking inside each cycle makes the test blind to slow changes in
/// level from one cycle to the next. A trend within a cycle still looks
/// like seasonality, so difference a trending series first. Points left
/// over after the last full cycle are dropped.
///
/// The result is `NaN` when there are fewer than two full cycles,
/// `period` is less than 2, the series holds a `NaN`, or every cycle is
/// constant.
///
/// ```
/// use gannet::diagnostics::friedman_test;
///
/// let y: Vec<f64> = (0..80).map(|t| [3.0, -1.0, 0.5, -2.5][t % 4] + (t % 7) as f64 * 0.1).collect();
/// let r = friedman_test(&y, 4);
/// assert_eq!(r.df, 3);
/// assert!(r.seasonal);
/// ```
pub fn friedman_test(y: &[f64], period: usize) -> SeasonalityTest {
    let df = period.saturating_sub(1);
    let cycles = if period >= 2 { y.len() / period } else { 0 };
    if cycles < 2 || y.iter().any(|v| v.is_nan()) {
        return SeasonalityTest::undefined(df);
    }
    let (k, b) = (period as f64, cycles as f64);

    let mut rank_sums = vec![0.0; period];
    let mut tie_term = 0.0;
    for cycle in y.chunks_exact(period) {
        let (ranks, ties) = rank(cycle);
        for (sum, r) in rank_sums.iter_mut().zip(&ranks) {
            *sum += r;
        }
        tie_term += ties;
    }
    let sum_sq: f64 = rank_sums.iter().map(|r| r * r).sum();
    let correction = 1.0 - tie_term / (k * (k * k - 1.0) * b);
    let statistic = (12.0 / (k * b * (k + 1.0)) * sum_sq - 3.0 * b * (k + 1.0)) / correction;
    if !statistic.is_finite() {
        return SeasonalityTest::undefined(df);
    }
    SeasonalityTest::new(statistic.max(0.0), df)
}

/// Kruskal-Wallis test for seasonality.
///
/// Ranks every observation in the series together, groups the ranks by
/// season, and tests whether the seasons differ in average rank. It is
/// the rank-based version of a one-way analysis of variance across
/// seasons.
///
/// The statistic is Kruskal and Wallis' `H` with a correction for ties,
/// compared with a chi-squared distribution with `period − 1` degrees
/// of freedom. It matches `scipy.stats.kruskal` with one argument per
/// season.
///
/// It uses every observation, including a partial last cycle. Because
/// the ranking is over the whole series, a trend adds noise that can
/// hide the seasonal pattern, so difference a trending series first.
///
/// The result is `NaN` when the series has fewer than `period + 1`
/// points, `period` is less than 2, the series holds a `NaN`, or every
/// value is the same.
///
/// ```
/// use gannet::diagnostics::kruskal_wallis_test;
///
/// let y: Vec<f64> = (0..80).map(|t| [3.0, -1.0, 0.5, -2.5][t % 4] + (t % 7) as f64 * 0.1).collect();
/// assert!(kruskal_wallis_test(&y, 4).seasonal);
/// ```
pub fn kruskal_wallis_test(y: &[f64], period: usize) -> SeasonalityTest {
    let df = period.saturating_sub(1);
    let n = y.len();
    if period < 2 || n <= period || y.iter().any(|v| v.is_nan()) {
        return SeasonalityTest::undefined(df);
    }
    let nf = n as f64;
    let (ranks, ties) = rank(y);

    let mut h = 0.0;
    for season in 0..period {
        let (sum, count) = ranks
            .iter()
            .skip(season)
            .step_by(period)
            .fold((0.0, 0.0), |(s, c), r| (s + r, c + 1.0));
        h += sum * sum / count;
    }
    let h = 12.0 / (nf * (nf + 1.0)) * h - 3.0 * (nf + 1.0);
    let statistic = h / (1.0 - ties / (nf * nf * nf - nf));
    if !statistic.is_finite() {
        return SeasonalityTest::undefined(df);
    }
    SeasonalityTest::new(statistic.max(0.0), df)
}

/// Ranks of `v` (1-based, ties share their average rank), and the tie
/// term `Σ (t³ − t)` over groups of `t` tied values.
fn rank(v: &[f64]) -> (Vec<f64>, f64) {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_unstable_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut ranks = vec![0.0; v.len()];
    let mut ties = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i + 1;
        while j < order.len() && v[order[j]] == v[order[i]] {
            j += 1;
        }
        // Positions i..j (0-based) share the average of ranks i+1..=j.
        let avg = (i + 1 + j) as f64 / 2.0;
        for &idx in &order[i..j] {
            ranks[idx] = avg;
        }
        let t = (j - i) as f64;
        ties += t * t * t - t;
        i = j;
    }
    (ranks, ties)
}

/// Options for [`ocsb`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OcsbOpts {
    /// Largest number of lagged differences to consider.
    max_lag: usize,
    /// How to choose the lag count up to `max_lag`.
    lag_selection: LagSelection,
}

impl Default for OcsbOpts {
    /// Up to 3 lags chosen by AIC, as R's `nsdiffs(test = "ocsb")` runs
    /// the test.
    fn default() -> Self {
        Self {
            max_lag: 3,
            lag_selection: LagSelection::Aic,
        }
    }
}

impl OcsbOpts {
    /// The defaults: up to 3 lags, chosen by AIC.
    pub fn new() -> Self {
        Self::default()
    }
    /// Set the largest lag count.
    ///
    /// Largest number of lagged differences to consider. With
    /// [`LagSelection::Fixed`] exactly this many are used.
    pub fn with_max_lag(mut self, value: usize) -> Self {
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
    /// Maximum lag count.
    pub fn max_lag(&self) -> usize {
        self.max_lag
    }
    /// Lag-selection rule.
    pub fn lag_selection(&self) -> LagSelection {
        self.lag_selection
    }
}

/// Result of an [`ocsb`] test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OcsbResult {
    /// The OCSB statistic: the t-ratio on the seasonal term of the test
    /// regression. More negative is stronger evidence against a
    /// seasonal unit root.
    pub statistic: f64,
    /// Critical value at the 5% level for this period.
    pub critical_5pct: f64,
    /// Number of lagged differences used in the test regression.
    pub lags_used: usize,
    /// True when a seasonal unit root is **not** rejected at the 5%
    /// level (`statistic > critical_5pct`): the series needs a seasonal
    /// difference.
    pub seasonal_unit_root: bool,
}

/// OCSB test for a seasonal unit root (Osborn, Chui, Smith, and
/// Birchenhall 1988).
///
/// Asks whether the seasonal pattern is stochastic, wandering from one
/// cycle to the next, or deterministic. The null hypothesis is a
/// seasonal unit root. The test regresses the series, differenced both
/// ordinarily and seasonally, on lags of itself and on two terms built
/// from the once-differenced series. The statistic is the t-ratio on
/// the seasonal one.
///
/// It runs the opposite way to [`canova_hansen`], whose null is a
/// stable pattern. Here a statistic **above** the critical value means
/// the unit root stands, and the series needs a seasonal difference.
///
/// The method is that of R's `forecast::ocsb.test`, and the 5% critical
/// value is R's smoothed fit to simulated values. Only the 5% level is
/// available, and there is no p-value. The default options are those
/// R's `nsdiffs(test = "ocsb")` uses: up to 3 lags, chosen by AIC.
///
/// The numbers are `NaN`, with `seasonal_unit_root` false, when
/// `period` is less than 2, the series holds a non-finite value, it is
/// too short for the regression (`period + max_lag + 5` points or
/// fewer), or the regression can't be solved.
///
/// ```
/// use gannet::diagnostics::{ocsb, OcsbOpts};
///
/// // Each quarter adds a shock to the same quarter a year before.
/// let mut y = vec![0.0; 120];
/// let mut x: u64 = 1;
/// for t in 0..120 {
///     x = (x * 1103515245 + 12345) % 2147483648;
///     let shock = x as f64 / 2147483648.0 - 0.5;
///     y[t] = if t >= 4 { y[t - 4] } else { 0.0 } + shock;
/// }
/// let r = ocsb(&y, 4, OcsbOpts::new());
/// assert!(r.seasonal_unit_root);
/// ```
pub fn ocsb(y: &[f64], period: usize, opts: OcsbOpts) -> OcsbResult {
    let nan = OcsbResult {
        statistic: f64::NAN,
        critical_5pct: f64::NAN,
        lags_used: 0,
        seasonal_unit_root: false,
    };
    if period < 2 || has_non_finite(y) || y.len() <= period + opts.max_lag + 5 {
        return nan;
    }
    let critical_5pct = ocsb_critical_value(period);
    let mut lag = opts.max_lag;
    if opts.max_lag > 0 && opts.lag_selection != LagSelection::Fixed {
        // Every candidate is fitted on the same rows so the criteria
        // compare like with like.
        let mut best: Option<(f64, usize)> = None;
        for l in 0..=opts.max_lag {
            let Some(fit) = ocsb_fit(y, period, l, opts.max_lag) else {
                continue;
            };
            let nobs = fit.nobs as f64;
            let penalty = match opts.lag_selection {
                LagSelection::Bic => nobs.ln(),
                _ => 2.0,
            };
            let ic = nobs * (fit.ssr / nobs).ln() + penalty * (l + 2) as f64;
            if ic.is_finite() && best.map_or(true, |(b, _)| ic < b) {
                best = Some((ic, l));
            }
        }
        match best {
            Some((_, l)) => lag = l,
            None => return nan,
        }
    }
    match ocsb_fit(y, period, lag, lag) {
        Some(fit) if fit.t_seasonal.is_finite() => OcsbResult {
            statistic: fit.t_seasonal,
            critical_5pct,
            lags_used: lag,
            seasonal_unit_root: fit.t_seasonal > critical_5pct,
        },
        _ => nan,
    }
}

/// 5% critical value for the OCSB statistic: R's smoothed fit to
/// simulated values (`forecast:::calcOCSBCritVal`).
fn ocsb_critical_value(period: usize) -> f64 {
    let u = (period as f64).ln() - 0.7656451;
    -0.2937411 * (-0.2850853 * u - 0.05983644 * u * u).exp() - 1.652202
}

struct OcsbFit {
    /// t-ratio on the seasonal term.
    t_seasonal: f64,
    ssr: f64,
    nobs: usize,
}

/// The OCSB test regression with `lag` lagged differences, fitted on the
/// rows that `max_lag` lags would leave.
///
/// With `w = (1 − B)(1 − Bᵐ)y`, first fit `w` on its own lags to get the
/// filter `λ(B)`. Then regress `w_t` on those lags, on
/// `λ(B)(1 − Bᵐ)y_{t−1}`, and on `λ(B)(1 − B)y_{t−m}`, with no intercept.
fn ocsb_fit(x: &[f64], m: usize, lag: usize, max_lag: usize) -> Option<OcsbFit> {
    let n = x.len();
    let start = m + 1 + max_lag;
    let p = lag + 2;
    if lag > max_lag || n <= start + p {
        return None;
    }
    let dm = |t: usize| x[t] - x[t - m];
    let dx = |t: usize| x[t] - x[t - 1];
    let w = |t: usize| dm(t) - dm(t - 1);
    let rows = n - start;

    // λ: w_t on w_{t−1..t−lag}.
    let lambda = if lag == 0 {
        Vec::new()
    } else {
        let mut xtx = vec![0.0; lag * lag];
        let mut xty = vec![0.0; lag];
        for t in start..n {
            for i in 0..lag {
                let wi = w(t - 1 - i);
                xty[i] += wi * w(t);
                for j in 0..=i {
                    xtx[i * lag + j] += wi * w(t - 1 - j);
                }
            }
        }
        for i in 0..lag {
            for j in 0..i {
                xtx[j * lag + i] = xtx[i * lag + j];
            }
        }
        let inv = invert_spd(&xtx, lag)?;
        (0..lag)
            .map(|i| (0..lag).map(|j| inv[i * lag + j] * xty[j]).sum())
            .collect::<Vec<f64>>()
    };

    // Design: the lags, then the two filtered terms.
    let mut design = vec![0.0; rows * p];
    let mut target = vec![0.0; rows];
    for (r, t) in (start..n).enumerate() {
        target[r] = w(t);
        let row = &mut design[r * p..(r + 1) * p];
        for i in 0..lag {
            row[i] = w(t - 1 - i);
        }
        let mut z4 = dm(t - 1);
        let mut z5 = dx(t - m);
        for (k, lam) in lambda.iter().enumerate() {
            z4 -= lam * dm(t - 2 - k);
            z5 -= lam * dx(t - m - 1 - k);
        }
        row[lag] = z4;
        row[lag + 1] = z5;
    }
    let mut xtx = vec![0.0; p * p];
    let mut xty = vec![0.0; p];
    for r in 0..rows {
        let row = &design[r * p..(r + 1) * p];
        for i in 0..p {
            xty[i] += row[i] * target[r];
            for j in 0..=i {
                xtx[i * p + j] += row[i] * row[j];
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            xtx[j * p + i] = xtx[i * p + j];
        }
    }
    let inv = invert_spd(&xtx, p)?;
    let beta: Vec<f64> = (0..p)
        .map(|i| (0..p).map(|j| inv[i * p + j] * xty[j]).sum())
        .collect();
    let ssr: f64 = (0..rows)
        .map(|r| {
            let fitted: f64 = (0..p).map(|i| design[r * p + i] * beta[i]).sum();
            (target[r] - fitted).powi(2)
        })
        .sum();
    let s2 = ssr / (rows - p) as f64;
    let se = (s2 * inv[(p - 1) * p + (p - 1)]).sqrt();
    Some(OcsbFit {
        t_seasonal: beta[p - 1] / se,
        ssr,
        nobs: rows,
    })
}

/// Result of a [`canova_hansen`] test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanovaHansenResult {
    /// The joint Canova-Hansen statistic. Larger means the seasonal
    /// pattern moves more over the sample.
    pub statistic: f64,
    /// Critical value at the 5% level for this period.
    pub critical_5pct: f64,
    /// True when a stable seasonal pattern is rejected at the 5% level
    /// (`statistic > critical_5pct`): the series needs a seasonal
    /// difference.
    pub reject_stable_seasonality: bool,
}

/// Canova-Hansen test for the stability of a seasonal pattern.
///
/// Regresses the series on a constant and a set of seasonal sine and
/// cosine terms, then checks whether the regression's scores wander the
/// way they would if the seasonal coefficients were changing over time.
/// The null hypothesis is a fixed (deterministic) seasonal pattern. The
/// alternative is a seasonal unit root: a pattern that drifts.
///
/// It is the seasonal counterpart of [`kpss`](crate::diagnostics::kpss),
/// and is used the same way: reject, and the series needs a seasonal
/// difference. Run it on a series without a trend.
///
/// The statistic and the 5% critical values are those of R's
/// `forecast::nsdiffs(test = "ch")` and pmdarima's `CHTest`, which this
/// follows term for term. No p-value is available: only the 5% critical
/// values were ever tabulated for this form of the test. For periods
/// above 12 other than 24, 52, and 365 the critical value comes from
/// the rule `0.269 · period^0.928`.
///
/// The test has little power for long periods on short series. With
/// monthly data it can take several hundred observations before a
/// drifting pattern is rejected, so a non-rejection there is weak
/// evidence of stability.
///
/// Both numbers are `NaN` when `period` is less than 2, the series has
/// fewer than `2 · period + 5` points, or it holds a non-finite value.
/// A statistic of `0` is returned when the long-run covariance of the
/// scores can't be inverted, as the reference implementations do.
///
/// ```
/// use gannet::diagnostics::canova_hansen;
///
/// // The same four-season pattern every year: stable.
/// let y: Vec<f64> = (0..120).map(|t| [3.0, -1.0, 0.5, -2.5][t % 4] + (t * 37 % 11) as f64 * 0.1).collect();
/// assert!(!canova_hansen(&y, 4).reject_stable_seasonality);
/// ```
pub fn canova_hansen(y: &[f64], period: usize) -> CanovaHansenResult {
    let n = y.len();
    if period < 2 || n < 2 * period + 5 || has_non_finite(y) {
        return CanovaHansenResult {
            statistic: f64::NAN,
            critical_5pct: f64::NAN,
            reject_stable_seasonality: false,
        };
    }
    let critical_5pct = ch_critical_value(period);
    let statistic = ch_statistic(y, period);
    CanovaHansenResult {
        statistic,
        critical_5pct,
        reject_stable_seasonality: statistic > critical_5pct,
    }
}

fn ch_critical_value(period: usize) -> f64 {
    const TABLE: [f64; 11] = [
        0.4617146, 0.7479655, 1.0007818, 1.2375350, 1.4625240, 1.6920200, 1.9043096, 2.1169602,
        2.3268562, 2.5406922, 2.7391007,
    ];
    match period {
        2..=12 => TABLE[period - 2],
        24 => 5.098624,
        52 => 10.341416,
        365 => 65.44445,
        m => 0.269 * (m as f64).powf(0.928),
    }
}

fn ch_statistic(y: &[f64], m: usize) -> f64 {
    let n = y.len();
    let nf = n as f64;

    // Seasonal regressors: cos and sin at each seasonal frequency, the
    // first m − 1 of them. For even m the last is cos(πt) = ±1.
    let p = m - 1;
    let cols: Vec<Vec<f64>> = (0..p)
        .map(|c| {
            let harmonic = (c / 2 + 1) as f64;
            (1..=n)
                .map(|t| {
                    let angle = std::f64::consts::TAU * harmonic * t as f64 / m as f64;
                    if c % 2 == 0 {
                        angle.cos()
                    } else {
                        angle.sin()
                    }
                })
                .collect()
        })
        .collect();

    let Some(resid) = residuals_with_const(&cols, y) else {
        return 0.0;
    };

    // The reference implementations test every seasonal frequency, but
    // for an odd period their bookkeeping leaves out the sine term of
    // the highest one. Follow that, since the critical values were
    // simulated for the statistic as coded.
    let q = if m % 2 == 0 { p } else { p - 1 };
    if q == 0 {
        return 0.0;
    }

    // Scores f_t = x_t · e_t, their long-run covariance (Bartlett
    // kernel), and the cross-products of their running sums.
    let scores: Vec<Vec<f64>> = cols[..q]
        .iter()
        .map(|c| c.iter().zip(&resid).map(|(x, e)| x * e).collect())
        .collect();
    let ltrunc = (m as f64 * (nf / 100.0).powf(0.25)).round_ties_even() as usize;
    let ltrunc = ltrunc.min(n - 1);

    let mut omega = vec![0.0; q * q];
    let mut cum = vec![0.0; q * q];
    for i in 0..q {
        for j in 0..q {
            let (fi, fj) = (&scores[i], &scores[j]);
            let mut o: f64 = fi.iter().zip(fj).map(|(a, b)| a * b).sum();
            for k in 1..=ltrunc {
                let w = 1.0 - k as f64 / (ltrunc + 1) as f64;
                let a: f64 = fi[k..].iter().zip(fj).map(|(a, b)| a * b).sum();
                let b: f64 = fj[k..].iter().zip(fi).map(|(a, b)| a * b).sum();
                o += w * (a + b);
            }
            omega[i * q + j] = o / nf;

            if j >= i {
                let (mut si, mut sj, mut acc) = (0.0, 0.0, 0.0);
                for t in 0..n {
                    si += fi[t];
                    sj += fj[t];
                    acc += si * sj;
                }
                cum[i * q + j] = acc;
                cum[j * q + i] = acc;
            }
        }
    }

    // trace(Ω⁻¹ · ΣF_t F_t') / n².
    let Some(inv) = invert_spd(&omega, q) else {
        return 0.0;
    };
    let trace: f64 = (0..q)
        .map(|i| (0..q).map(|j| inv[i * q + j] * cum[j * q + i]).sum::<f64>())
        .sum();
    trace / (nf * nf)
}

/// Residuals of `y` regressed on a constant and `cols`. `None` if the
/// regressors are collinear.
fn residuals_with_const(cols: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let n = y.len() as f64;
    let p = cols.len();
    let centre = |v: &[f64]| -> Vec<f64> {
        let m = v.iter().sum::<f64>() / n;
        v.iter().map(|x| x - m).collect()
    };
    let mut resid = centre(y);
    let x: Vec<Vec<f64>> = cols.iter().map(|c| centre(c)).collect();
    let mut gram = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let dot: f64 = x[i].iter().zip(&x[j]).map(|(a, b)| a * b).sum();
            gram[i * p + j] = dot;
            gram[j * p + i] = dot;
        }
    }
    let inv = invert_spd(&gram, p)?;
    let xty: Vec<f64> = x
        .iter()
        .map(|c| c.iter().zip(&resid).map(|(a, b)| a * b).sum())
        .collect();
    for i in 0..p {
        let beta: f64 = (0..p).map(|j| inv[i * p + j] * xty[j]).sum();
        for (r, v) in resid.iter_mut().zip(&x[i]) {
            *r -= beta * v;
        }
    }
    Some(resid)
}

/// Inverse of a symmetric positive-definite `p × p` matrix by Cholesky.
/// `None` if it isn't positive definite to working precision.
fn invert_spd(a: &[f64], p: usize) -> Option<Vec<f64>> {
    let scale = (0..p).map(|i| a[i * p + i]).fold(0.0, f64::max);
    if !(scale > 0.0) {
        return None;
    }
    // Lower-triangular L with a = L·L'.
    let mut l = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..=i {
            let mut s = a[i * p + j];
            for k in 0..j {
                s -= l[i * p + k] * l[j * p + k];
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
    // Solve L·L'·X = I one column at a time.
    let mut inv = vec![0.0; p * p];
    let mut col = vec![0.0; p];
    for c in 0..p {
        for i in 0..p {
            let mut s = if i == c { 1.0 } else { 0.0 };
            for k in 0..i {
                s -= l[i * p + k] * col[k];
            }
            col[i] = s / l[i * p + i];
        }
        for i in (0..p).rev() {
            let mut s = col[i];
            for k in i + 1..p {
                s -= l[k * p + i] * col[k];
            }
            col[i] = s / l[i * p + i];
        }
        for i in 0..p {
            inv[i * p + c] = col[i];
        }
    }
    Some(inv)
}

#[cfg(feature = "models")]
/// Hyndman's strength-of-seasonality measure (Forecasting: Principles
/// and Practice, §6.7). Decomposes `y` into trend + seasonal + remainder
/// via classical additive decomposition, then returns
///
/// ```text
/// max(0, 1 − Var(remainder) / Var(remainder + seasonal)).
/// ```
///
/// A value near 1 indicates strong seasonality. `auto_arima` typically
/// applies seasonal differencing (`D = 1`) when this is above ~0.64.
///
/// Returns `0.0` (no seasonality) when `period < 2` or the series is
/// too short for a classical decomposition.
pub fn seasonal_strength(y: &[f64], period: u32) -> f64 {
    if period < 2 {
        return 0.0;
    }
    let opts = seasonal::SeasonalDecomposeOpts::new(period);
    let dec = match seasonal::seasonal_decompose(y, opts) {
        Ok(d) => d,
        Err(_) => return 0.0,
    };
    let mut sum_r = 0.0;
    let mut sum_r2 = 0.0;
    let mut sum_rs = 0.0;
    let mut sum_rs2 = 0.0;
    let mut n_finite = 0usize;
    for (r, s) in dec.residual.iter().zip(dec.seasonal.iter()) {
        if r.is_finite() && s.is_finite() {
            sum_r += r;
            sum_r2 += r * r;
            let rs = r + s;
            sum_rs += rs;
            sum_rs2 += rs * rs;
            n_finite += 1;
        }
    }
    if n_finite < 2 {
        return 0.0;
    }
    let nf = n_finite as f64;
    let var_r = sum_r2 / nf - (sum_r / nf).powi(2);
    let var_rs = sum_rs2 / nf - (sum_rs / nf).powi(2);
    if var_rs <= 0.0 {
        return 0.0;
    }
    (1.0 - var_r / var_rs).max(0.0).min(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Reference: tests/golden/ocsb_reference.py, a reading of R's
    // forecast::ocsb.test in NumPy / statsmodels.
    fn ocsb_series(kind: &str, m: usize, n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed;
        let e: Vec<f64> = (0..n)
            .map(|_| {
                x = (x * 1103515245 + 12345) % 2147483648;
                x as f64 / 2147483648.0 - 0.5
            })
            .collect();
        let wave = |t: usize| 3.0 * (2.0 * std::f64::consts::PI * t as f64 / m as f64).sin();
        let mut y = vec![0.0; n];
        for t in 0..n {
            let back = if t >= m { y[t - m] } else { 0.0 };
            y[t] = match kind {
                "srw" => back + e[t],
                "stable" => {
                    let prev = if t > 0 { y[t - 1] - wave(t - 1) } else { 0.0 };
                    wave(t) + 0.5 * prev + e[t]
                }
                _ => back + 0.05 + e[t] + 0.4 * if t > 0 { e[t - 1] } else { 0.0 },
            };
        }
        y
    }

    #[test]
    fn ocsb_matches_reference() {
        use LagSelection::{Aic, Bic, Fixed};
        #[rustfmt::skip]
        let cases: &[(&str, usize, usize, u64, LagSelection, usize, f64, f64, usize)] = &[
            ("srw", 4, 120, 1, Aic, 3, 0.2881153889220932, -1.8926999246557656, 0),
            ("srw", 4, 120, 1, Fixed, 2, -0.3719303199108463, -1.8926999246557656, 2),
            ("stable", 4, 120, 2, Aic, 3, -0.6400554582920812, -1.8926999246557656, 3),
            ("stable", 4, 120, 2, Bic, 3, -0.6400554582920812, -1.8926999246557656, 3),
            ("stable", 4, 120, 2, Fixed, 0, -0.9584808386429109, -1.8926999246557656, 0),
            ("stable", 4, 120, 2, Fixed, 2, -0.8698254504938362, -1.8926999246557656, 2),
            ("stable", 4, 120, 2, Aic, 5, -0.6158488176749496, -1.8926999246557656, 4),
            ("srw_trend", 12, 240, 3, Aic, 3, -1.5870106307418281, -1.8029627911815704, 2),
            ("srw_trend", 12, 240, 3, Bic, 3, -1.7882364096494994, -1.8029627911815704, 0),
            ("srw_trend", 12, 240, 3, Aic, 5, -1.5870106307418281, -1.8029627911815704, 2),
            ("stable", 12, 240, 4, Aic, 3, -2.817762038324698, -1.8029627911815704, 0),
            ("stable", 12, 240, 4, Fixed, 2, -1.9808792103900796, -1.8029627911815704, 2),
            ("srw", 7, 90, 5, Aic, 3, -1.217456197896134, -1.8452364865328739, 0),
            ("srw", 7, 90, 5, Fixed, 2, -0.9984590492401132, -1.8452364865328739, 2),
        ];
        for &(kind, m, n, seed, sel, max_lag, stat, crit, lags) in cases {
            let y = ocsb_series(kind, m, n, seed);
            let opts = OcsbOpts::new()
                .with_max_lag(max_lag)
                .with_lag_selection(sel);
            let r = ocsb(&y, m, opts);
            let label = format!("{kind} m={m} {sel:?} max_lag={max_lag}");
            assert!(
                (r.statistic - stat).abs() < 1e-8,
                "{label}: {} vs {stat}",
                r.statistic
            );
            assert!((r.critical_5pct - crit).abs() < 1e-12, "{label}: critical");
            assert_eq!(r.lags_used, lags, "{label}: lags");
            assert_eq!(r.seasonal_unit_root, stat > crit, "{label}: decision");
        }
    }

    #[test]
    fn ocsb_degenerate_inputs_are_nan() {
        let y = ocsb_series("srw", 4, 120, 1);
        let bad = |r: OcsbResult| r.statistic.is_nan() && !r.seasonal_unit_root;
        assert!(bad(ocsb(&y, 1, OcsbOpts::new())));
        assert!(bad(ocsb(&y[..12], 4, OcsbOpts::new())));
        assert!(bad(ocsb(&[1.0; 120], 4, OcsbOpts::new())));
        let mut with_nan = y.clone();
        with_nan[7] = f64::NAN;
        assert!(bad(ocsb(&with_nan, 4, OcsbOpts::new())));
    }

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

    const PATTERN12: [f64; 12] = [
        0.8, 0.3, -0.2, -0.6, -0.9, -0.4, 0.1, 0.5, 0.9, 0.6, 0.0, -0.5,
    ];
    const PATTERN7: [f64; 7] = [0.9, 0.4, -0.3, -0.8, -0.5, 0.1, 0.6];

    /// A fixed seasonal pattern plus noise.
    fn seasonal(n: usize, pattern: &[f64], seed: u64) -> Vec<f64> {
        let u = noise(n, seed);
        (0..n).map(|t| pattern[t % pattern.len()] + u[t]).collect()
    }

    /// A seasonal random walk: each season follows its own random walk.
    fn seasonal_walk(n: usize, m: usize, seed: u64) -> Vec<f64> {
        let u = noise(n, seed);
        let mut y = vec![0.0; n];
        for t in 0..n {
            y[t] = if t >= m { y[t - m] } else { 0.0 } + u[t];
        }
        y
    }

    fn close(got: f64, want: f64, tol: f64) {
        assert!(
            (got - want).abs() <= tol * want.abs().max(1.0),
            "got {got}, want {want}"
        );
    }

    #[test]
    fn chi2_sf_matches_scipy() {
        // `scipy.stats.chi2.sf(x, df)`.
        for (x, df, want) in CHI2_REF {
            close(chi2_sf(x, df), want, 1e-12);
        }
        assert_eq!(chi2_sf(0.0, 3.0), 1.0);
        assert_eq!(chi2_sf(-1.0, 3.0), 1.0);
        assert_eq!(chi2_sf(f64::INFINITY, 3.0), 0.0);
        assert!(chi2_sf(f64::NAN, 3.0).is_nan());
    }

    #[test]
    fn friedman_and_kruskal_match_scipy() {
        for (i, y) in test_series().iter().enumerate() {
            let m = PERIODS[i];
            let (f_stat, f_p, k_stat, k_p) = RANK_REF[i];
            let f = friedman_test(y, m);
            close(f.statistic, f_stat, 1e-11);
            close(f.p_value, f_p, 1e-10);
            assert_eq!(f.df, m - 1);
            let k = kruskal_wallis_test(y, m);
            close(k.statistic, k_stat, 1e-11);
            close(k.p_value, k_p, 1e-10);
            assert_eq!(k.df, m - 1);
        }
    }

    #[test]
    fn qs_matches_the_reference_formula() {
        for (i, y) in test_series().iter().enumerate() {
            let (stat, p) = QS_REF[i];
            let r = qs_test(y, PERIODS[i]);
            close(r.statistic, stat, 1e-10);
            close(r.p_value, p, 1e-10);
            assert_eq!(r.df, 2);
        }
    }

    #[test]
    fn canova_hansen_matches_pmdarima() {
        for (i, y) in test_series().iter().enumerate() {
            let r = canova_hansen(y, PERIODS[i]);
            close(r.statistic, CH_REF[i], 1e-8);
        }
    }

    #[test]
    fn canova_hansen_critical_values() {
        assert_eq!(ch_critical_value(2), 0.4617146);
        assert_eq!(ch_critical_value(4), 1.0007818);
        assert_eq!(ch_critical_value(12), 2.7391007);
        assert_eq!(ch_critical_value(24), 5.098624);
        assert_eq!(ch_critical_value(52), 10.341416);
        assert_eq!(ch_critical_value(365), 65.44445);
        close(ch_critical_value(30), 0.269 * 30f64.powf(0.928), 1e-15);
    }

    #[test]
    fn tests_tell_seasonal_from_not() {
        let seasonal12 = seasonal(240, &PATTERN12, 11);
        let white = noise(240, 4);
        for test in [qs_test, friedman_test, kruskal_wallis_test] {
            assert!(test(&seasonal12, 12).seasonal);
            assert!(!test(&white, 12).seasonal);
        }
        // A fixed pattern is stable. A seasonal random walk is not.
        assert!(!canova_hansen(&seasonal12, 12).reject_stable_seasonality);
        assert!(!canova_hansen(&seasonal(200, &PATTERN12[..4], 8), 4).reject_stable_seasonality);
        assert!(canova_hansen(&seasonal_walk(200, 4, 21), 4).reject_stable_seasonality);
        // With 12 seasons the test needs a long series to see the drift.
        assert!(!canova_hansen(&seasonal_walk(240, 12, 21), 12).reject_stable_seasonality);
        assert!(canova_hansen(&seasonal_walk(600, 12, 21), 12).reject_stable_seasonality);
    }

    #[test]
    fn qs_ignores_negative_seasonal_autocorrelation() {
        // Alternating sign from one cycle to the next: r at the seasonal
        // lag is strongly negative, which is not seasonality.
        let y: Vec<f64> = (0..96)
            .map(|t| if (t / 4) % 2 == 0 { 1.0 } else { -1.0 } * [2.0, -1.0, 0.5, -1.5][t % 4])
            .collect();
        let r = qs_test(&y, 4);
        assert_eq!(r.statistic, 0.0);
        assert_eq!(r.p_value, 1.0);
        assert!(!r.seasonal);
    }

    #[test]
    fn ranks_average_ties() {
        let (r, ties) = rank(&[10.0, 20.0, 10.0, 30.0, 20.0, 20.0]);
        assert_eq!(r, vec![1.5, 4.0, 1.5, 6.0, 4.0, 4.0]);
        assert_eq!(ties, (8.0 - 2.0) + (27.0 - 3.0));
    }

    #[test]
    fn rank_tests_handle_ties_like_scipy() {
        // Heavily tied integers. `friedmanchisquare` and `kruskal` with
        // one argument per season, period 4.
        let y: Vec<f64> = (0..48)
            .map(|t| ((t * 5 + t / 4) % 4 + (t % 4) / 2) as f64)
            .collect();
        let f = friedman_test(&y, 4);
        close(f.statistic, TIES_REF.0, 1e-11);
        close(f.p_value, TIES_REF.1, 1e-10);
        let k = kruskal_wallis_test(&y, 4);
        close(k.statistic, TIES_REF.2, 1e-11);
        close(k.p_value, TIES_REF.3, 1e-10);
    }

    #[test]
    fn leftover_points() {
        let y = seasonal(100, &PATTERN12, 11);
        // Friedman drops the 4 points past the last full cycle.
        assert_eq!(friedman_test(&y, 12), friedman_test(&y[..96], 12));
        // Kruskal-Wallis uses them.
        assert_ne!(
            kruskal_wallis_test(&y, 12),
            kruskal_wallis_test(&y[..96], 12)
        );
    }

    #[test]
    fn undefined_cases_are_nan() {
        let y = seasonal(60, &PATTERN12, 11);
        let nan = |r: SeasonalityTest| r.statistic.is_nan() && r.p_value.is_nan() && !r.seasonal;
        for test in [qs_test, friedman_test, kruskal_wallis_test] {
            assert!(nan(test(&y, 1)));
            assert!(nan(test(&y, 0)));
            assert!(nan(test(&[], 4)));
            assert!(nan(test(&[3.0; 40], 4)));
        }
        assert!(nan(qs_test(&y[..24], 12)));
        assert!(!nan(qs_test(&y[..25], 12)));
        assert!(nan(friedman_test(&y[..23], 12)));
        assert!(!nan(friedman_test(&y[..24], 12)));
        assert!(nan(kruskal_wallis_test(&y[..12], 12)));
        let mut holed = y.clone();
        holed[7] = f64::NAN;
        assert!(nan(friedman_test(&holed, 12)));
        assert!(nan(kruskal_wallis_test(&holed, 12)));
        assert!(nan(qs_test(&holed, 12)));

        let ch_nan = |r: CanovaHansenResult| r.statistic.is_nan() && !r.reject_stable_seasonality;
        assert!(ch_nan(canova_hansen(&y, 1)));
        assert!(ch_nan(canova_hansen(&y[..28], 12)));
        assert!(!ch_nan(canova_hansen(&y[..29], 12)));
        assert!(ch_nan(canova_hansen(&holed, 12)));
    }

    const PERIODS: [usize; 5] = [12, 12, 4, 7, 12];

    fn test_series() -> [Vec<f64>; 5] {
        [
            seasonal(144, &PATTERN12, 11),
            noise(150, 4),
            seasonal(90, &PATTERN12[..4], 8),
            seasonal(140, &PATTERN7, 13),
            seasonal_walk(180, 12, 21),
        ]
    }

    const RANK_REF: [(f64, f64, f64, f64); 5] = [
        (
            107.11538461538464,
            6.892369545138604e-18,
            116.73151340996174,
            8.224821965786574e-20,
        ),
        (
            17.243589743589723,
            0.10087390305466262,
            16.83095262353544,
            0.11297636982162906,
        ),
        (
            59.290909090909054,
            8.331528652838163e-13,
            69.09705367096666,
            6.661767340005056e-15,
        ),
        (
            96.51428571428573,
            1.3374468847831948e-18,
            108.70364741641345,
            3.807838155553069e-21,
        ),
        (
            133.56410256410254,
            3.302520693589856e-23,
            139.88658072437067,
            1.717728340178697e-24,
        ),
    ];
    const QS_REF: [(f64, f64); 5] = [
        (152.7892295167559, 6.641105253120148e-34),
        (0.015544946264983959, 0.992257654431049),
        (110.29791896506762, 1.1197245855667861e-24),
        (147.53249925721184, 9.198665693280675e-33),
        (292.56798041841864, 2.948969367647121e-64),
    ];
    const TIES_REF: (f64, f64, f64, f64) = (
        2.1891891891891953,
        0.5340809017609252,
        7.1080246913580245,
        0.06853320960647609,
    );
    const CHI2_REF: [(f64, f64, f64); 8] = [
        (0.5, 1.0, 0.47950012218695337),
        (3.841, 1.0, 0.05001368376395669),
        (5.0, 2.0, 0.0820849986238988),
        (23.21, 10.0, 0.009997418959605039),
        (0.01, 11.0, 0.9999999999999992),
        (150.0, 11.0, 1.4904699581360082e-26),
        (40.0, 3.0, 1.0655090334255846e-08),
        (7.3, 6.0, 0.29399215539869644),
    ];
    const CH_REF: [f64; 5] = [
        1.3166489869068467,
        1.632828011487552,
        1.2421704497370312,
        0.6743083778235163,
        2.0547333970524218,
    ];

    #[cfg(feature = "models")]
    #[test]
    fn seasonal_strength_high_for_seasonal_series() {
        let period = 12;
        let n_cycles = 30;
        let mut y = Vec::with_capacity(period * n_cycles);
        for c in 0..n_cycles {
            for i in 0..period {
                let phase = 2.0 * std::f64::consts::PI * i as f64 / period as f64;
                // Strong seasonal signal, weak noise.
                y.push(10.0 + 0.05 * c as f64 + 3.0 * phase.sin());
            }
        }
        let s = seasonal_strength(&y, period as u32);
        assert!(s > 0.6, "expected strong seasonality (>0.6), got {s}");
    }

    #[cfg(feature = "models")]
    #[test]
    fn seasonal_strength_low_for_noise() {
        let mut s_rng = 1u64;
        let n = 240usize;
        let y: Vec<f64> = (0..n)
            .map(|_| {
                s_rng ^= s_rng << 13;
                s_rng ^= s_rng >> 7;
                s_rng ^= s_rng << 17;
                let u1 = (s_rng as f64 / u64::MAX as f64).max(1e-300);
                s_rng ^= s_rng << 13;
                s_rng ^= s_rng >> 7;
                s_rng ^= s_rng << 17;
                let u2 = s_rng as f64 / u64::MAX as f64;
                10.0 + (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            })
            .collect();
        let strength = seasonal_strength(&y, 12);
        assert!(
            strength < 0.4,
            "expected weak seasonality (<0.4), got {strength}"
        );
    }
}
