//! Heteroskedasticity tests: does the variance of the residuals change?
//!
//! A model's standard errors and prediction intervals assume the error
//! variance is constant. These tests look for the two common ways that
//! fails. The null hypothesis of all three is **constant variance**
//! (homoskedasticity), so a small p-value says the variance moves.
//!
//! - [`arch_lm`] asks whether the variance depends on its own recent
//!   past: quiet spells and noisy spells that cluster in time. It needs
//!   only the residuals, which makes it the one to run on ARIMA or
//!   Holt-Winters residuals.
//! - [`breusch_pagan`] asks whether the variance rises or falls with
//!   some explanatory variables, such as the regressors of an ARIMAX
//!   model, the fitted values, or time itself.
//! - [`white`] is like Breusch-Pagan but also tries the squares and
//!   cross-products of the variables, so it catches variance that is
//!   curved in them. It spends more degrees of freedom to do it.
//!
//! Each one regresses the squared residuals on something and asks
//! whether that regression explains anything, using an `n · R²`
//! Lagrange-multiplier statistic.

use super::dist::chi2_sf;
use crate::validation::{all_finite, all_finite_columns, has_non_finite};

/// Result of a heteroskedasticity test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeteroskedasticityTest {
    /// The Lagrange-multiplier statistic. Larger means stronger
    /// evidence that the variance changes.
    pub statistic: f64,
    /// p-value from the chi-squared distribution with `df` degrees of
    /// freedom.
    pub p_value: f64,
    /// Degrees of freedom: the number of terms the squared residuals
    /// were regressed on, not counting the constant.
    pub df: usize,
    /// True when constant variance is rejected at the 5% level
    /// (`p_value < 0.05`).
    pub reject_homoskedasticity: bool,
}

impl HeteroskedasticityTest {
    fn new(statistic: f64, df: usize) -> Self {
        let p_value = chi2_sf(statistic, df as f64);
        HeteroskedasticityTest {
            statistic,
            p_value,
            df,
            reject_homoskedasticity: p_value < 0.05,
        }
    }

    fn undefined(df: usize) -> Self {
        HeteroskedasticityTest {
            statistic: f64::NAN,
            p_value: f64::NAN,
            df,
            reject_homoskedasticity: false,
        }
    }
}

/// Engle's ARCH-LM test for autoregressive conditional
/// heteroskedasticity.
///
/// Regresses the squared residuals on a constant and their own first
/// `lags` values:
///
/// ```text
/// e_t² = a₀ + a₁·e²_{t−1} + … + a_q·e²_{t−q} + v_t
/// ```
///
/// and returns `(n − q) · R²`, which is chi-squared with `q` degrees of
/// freedom when the variance is constant. A rejection means volatility
/// clusters: large residuals tend to follow large residuals. That is
/// the case for a GARCH-type model, or at least for not trusting
/// fixed-width prediction intervals.
///
/// `lags` of `None` uses `min(10, n / 5)`. Matches statsmodels'
/// `het_arch(resid, nlags)`.
///
/// The result is `NaN` when `lags` is zero, there are too few residuals
/// to fit the regression, the squared residuals are constant, or the
/// input holds a non-finite value.
///
/// ```
/// use gannet::diagnostics::arch_lm;
///
/// // Calm for 20 steps, wild for 20, and so on.
/// let e: Vec<f64> = (0..400)
///     .map(|t| {
///         let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
///         let scale = if (t / 20) % 2 == 0 { 0.1 } else { 3.0 };
///         sign * scale * (1.0 + (t % 7) as f64 / 7.0)
///     })
///     .collect();
/// assert!(arch_lm(&e, Some(4)).reject_homoskedasticity);
/// ```
pub fn arch_lm(resid: &[f64], lags: Option<usize>) -> HeteroskedasticityTest {
    let n = resid.len();
    let lags = lags.unwrap_or_else(|| 10.min(n / 5));
    if lags == 0 || n <= 2 * lags + 1 || has_non_finite(resid) {
        return HeteroskedasticityTest::undefined(lags);
    }
    let sq: Vec<f64> = resid.iter().map(|e| e * e).collect();
    let rows = n - lags;
    let cols: Vec<Vec<f64>> = (1..=lags)
        .map(|l| sq[lags - l..lags - l + rows].to_vec())
        .collect();
    match fit(&cols, &sq[lags..]) {
        Some(f) if f.rank == lags => HeteroskedasticityTest::new(rows as f64 * f.r_squared(), lags),
        _ => HeteroskedasticityTest::undefined(lags),
    }
}

/// Which form of the [`breusch_pagan`] statistic to compute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BreuschPaganForm {
    /// Koenker's studentized version, `n · R²`. It stays valid when the
    /// errors aren't normal, and is what R's `lmtest::bptest` and
    /// statsmodels compute by default.
    #[default]
    Koenker,
    /// Breusch and Pagan's original statistic: half the explained sum
    /// of squares of the regression of `e² / mean(e²)`. Correct only
    /// for normal errors, and oversensitive to heavy tails.
    Original,
}

/// Breusch-Pagan test for variance that depends on explanatory
/// variables.
///
/// Regresses the squared residuals on a constant and the columns of
/// `predictors`, and tests whether those columns explain any of the
/// variation. A rejection says the error variance changes with at least
/// one of them.
///
/// `predictors` holds one slice per variable, each as long as `resid`. Leave
/// the constant out; it is added for you. Good choices are the model's
/// regressors, its fitted values, or a time index to test for variance
/// that grows over the sample.
///
/// The degrees of freedom are the number of columns, less any that are
/// exact combinations of the others. With [`BreuschPaganForm::Koenker`]
/// this matches statsmodels' `het_breuschpagan(resid, X)`, and with
/// [`BreuschPaganForm::Original`] its `robust=False` form, where `X` is
/// `predictors` with a constant column added.
///
/// The result is `NaN` when `predictors` is empty or holds only constants,
/// there are too few observations, the squared residuals are constant,
/// or the input holds a non-finite value.
///
/// # Panics
///
/// Panics if a column of `predictors` differs in length from `resid`.
///
/// ```
/// use gannet::diagnostics::{breusch_pagan, BreuschPaganForm};
///
/// // Residuals that fan out over time.
/// let n = 200;
/// let time: Vec<f64> = (0..n).map(|t| t as f64).collect();
/// let e: Vec<f64> = (0..n)
///     .map(|t| (((t * 37) % 11) as f64 - 5.0) * (1.0 + t as f64 / 20.0))
///     .collect();
/// let r = breusch_pagan(&e, &[&time], BreuschPaganForm::Koenker);
/// assert_eq!(r.df, 1);
/// assert!(r.reject_homoskedasticity);
/// ```
pub fn breusch_pagan(
    resid: &[f64],
    predictors: &[&[f64]],
    form: BreuschPaganForm,
) -> HeteroskedasticityTest {
    check_lengths(resid, predictors);
    let n = resid.len();
    if !all_finite_inputs(resid, predictors) {
        return HeteroskedasticityTest::undefined(predictors.len());
    }
    let mut sq: Vec<f64> = resid.iter().map(|e| e * e).collect();
    if form == BreuschPaganForm::Original {
        let mean = sq.iter().sum::<f64>() / n as f64;
        for v in &mut sq {
            *v /= mean;
        }
    }
    let cols: Vec<Vec<f64>> = predictors.iter().map(|c| c.to_vec()).collect();
    let Some(f) = fit(&cols, &sq) else {
        return HeteroskedasticityTest::undefined(predictors.len());
    };
    let statistic = match form {
        BreuschPaganForm::Koenker => n as f64 * f.r_squared(),
        BreuschPaganForm::Original => f.ess / 2.0,
    };
    HeteroskedasticityTest::new(statistic, f.rank)
}

/// White's general test for heteroskedasticity.
///
/// Regresses the squared residuals on a constant, the columns of
/// `predictors`, their squares, and every pairwise product, and returns
/// `n · R²`. Because of the squares and products it detects variance
/// that depends on the variables in a curved or interacting way, with
/// no need to guess the form in advance.
///
/// `predictors` holds one slice per variable, each as long as `resid`,
/// without a constant. With `k` variables the regression has
/// `k(k + 3) / 2` terms, so the test needs plenty of data when `k` is
/// more than a few, and loses power as terms are added. Terms that
/// duplicate others, such as the square of a 0/1 dummy, are dropped and
/// don't count toward the degrees of freedom.
///
/// Matches statsmodels' `het_white(resid, X)`, where `X` is `predictors` with
/// a constant column added.
///
/// The result is `NaN` when `predictors` is empty or holds only constants,
/// there are too few observations for the regression, the squared
/// residuals are constant, or the input holds a non-finite value.
///
/// # Panics
///
/// Panics if a column of `predictors` differs in length from `resid`.
///
/// ```
/// use gannet::diagnostics::white;
///
/// // Variance is smallest in the middle of x's range and grows toward
/// // both ends: a shape Breusch-Pagan on x alone would miss.
/// let n = 300;
/// let x: Vec<f64> = (0..n).map(|t| t as f64 / n as f64 - 0.5).collect();
/// let e: Vec<f64> = (0..n)
///     .map(|t| (((t * 37) % 11) as f64 - 5.0) * (0.2 + 8.0 * x[t] * x[t]))
///     .collect();
/// assert!(white(&e, &[&x]).reject_homoskedasticity);
/// ```
pub fn white(resid: &[f64], predictors: &[&[f64]]) -> HeteroskedasticityTest {
    check_lengths(resid, predictors);
    let n = resid.len();
    let k = predictors.len();
    let terms = k * (k + 3) / 2;
    if !all_finite_inputs(resid, predictors) {
        return HeteroskedasticityTest::undefined(terms);
    }
    let sq: Vec<f64> = resid.iter().map(|e| e * e).collect();
    let mut cols: Vec<Vec<f64>> = predictors.iter().map(|c| c.to_vec()).collect();
    for i in 0..k {
        for j in i..k {
            cols.push(
                predictors[i]
                    .iter()
                    .zip(predictors[j])
                    .map(|(a, b)| a * b)
                    .collect(),
            );
        }
    }
    match fit(&cols, &sq) {
        Some(f) => HeteroskedasticityTest::new(n as f64 * f.r_squared(), f.rank),
        None => HeteroskedasticityTest::undefined(terms),
    }
}

#[track_caller]
fn check_lengths(resid: &[f64], predictors: &[&[f64]]) {
    for (i, c) in predictors.iter().enumerate() {
        assert_eq!(
            c.len(),
            resid.len(),
            "predictor column {i} must be as long as resid"
        );
    }
}

fn all_finite_inputs(resid: &[f64], predictors: &[&[f64]]) -> bool {
    all_finite(resid) && all_finite_columns(predictors.iter().copied())
}

/// What the tests need from a regression of `y` on a constant and some
/// columns.
struct Fit {
    /// Explained sum of squares.
    ess: f64,
    /// Total sum of squares about the mean.
    tss: f64,
    /// Linearly independent columns, not counting the constant.
    rank: usize,
}

impl Fit {
    fn r_squared(&self) -> f64 {
        self.ess / self.tss
    }
}

/// Regress `y` on a constant and `cols` by Gram-Schmidt on the centred
/// columns. Columns that add nothing (constant, or a combination of
/// earlier ones) are skipped. `None` if nothing is left to regress on,
/// `y` has no variance, or there are no degrees of freedom to spare.
fn fit(cols: &[Vec<f64>], y: &[f64]) -> Option<Fit> {
    let n = y.len();
    if n < 3 {
        return None;
    }
    let centre = |v: &[f64]| -> Vec<f64> {
        let m = v.iter().sum::<f64>() / n as f64;
        v.iter().map(|x| x - m).collect()
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    let yc = centre(y);
    let tss = dot(&yc, &yc);
    if tss <= 0.0 || tss.is_nan() {
        return None;
    }

    let mut basis: Vec<Vec<f64>> = Vec::new();
    for c in cols {
        let mut v = centre(c);
        // How big the raw column is, to judge what counts as zero.
        let size = dot(c, c).sqrt();
        // Two passes keep the basis orthogonal to rounding.
        for _ in 0..2 {
            for q in &basis {
                let proj = dot(&v, q);
                for (x, b) in v.iter_mut().zip(q) {
                    *x -= proj * b;
                }
            }
        }
        let norm = dot(&v, &v).sqrt();
        if norm.partial_cmp(&(1e-10 * size)) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        for x in &mut v {
            *x /= norm;
        }
        basis.push(v);
    }
    let rank = basis.len();
    if rank == 0 || n <= rank + 1 {
        return None;
    }
    let ess = basis
        .iter()
        .map(|q| dot(q, &yc).powi(2))
        .sum::<f64>()
        .min(tss);
    Some(Fit { ess, tss, rank })
}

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

    const N: usize = 160;

    /// Regressors: a time index on [0, 1), noise, and a 0/1 dummy.
    fn regressors() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let time: Vec<f64> = (0..N).map(|t| t as f64 / N as f64).collect();
        let x2 = noise(N, 31);
        let dummy: Vec<f64> = (0..N).map(|t| if t % 3 == 0 { 1.0 } else { 0.0 }).collect();
        (time, x2, dummy)
    }

    /// Constant variance.
    fn flat() -> Vec<f64> {
        noise(N, 12)
    }

    /// Variance that grows over the sample.
    fn fanning() -> Vec<f64> {
        let (time, _, _) = regressors();
        noise(N, 12)
            .iter()
            .zip(&time)
            .map(|(e, t)| e * (0.2 + 3.0 * t))
            .collect()
    }

    /// Volatility that clusters: an ARCH(1) recursion.
    fn clustered() -> Vec<f64> {
        let u = noise(N, 44);
        let mut e = vec![0.0f64; N];
        for t in 1..N {
            e[t] = u[t] * (0.05 + 6.0 * e[t - 1] * e[t - 1]).sqrt();
        }
        e
    }

    fn check(r: HeteroskedasticityTest, reference: (f64, f64), df: usize) {
        let (stat, p) = reference;
        assert!(
            (r.statistic - stat).abs() < 1e-9 * stat.abs().max(1.0),
            "stat {} vs {stat}",
            r.statistic
        );
        assert!((r.p_value - p).abs() < 1e-10, "p {} vs {p}", r.p_value);
        assert_eq!(r.df, df);
        assert_eq!(r.reject_homoskedasticity, p < 0.05);
    }

    // References: statsmodels 0.14.6 `het_arch`, `het_breuschpagan`, and
    // `het_white`, with a constant column added to the regressors.
    #[test]
    fn arch_lm_matches_statsmodels() {
        check(arch_lm(&flat(), None), ARCH_REF[0], 10);
        check(arch_lm(&flat(), Some(3)), ARCH_REF[1], 3);
        check(arch_lm(&clustered(), None), ARCH_REF[2], 10);
        check(arch_lm(&clustered(), Some(1)), ARCH_REF[3], 1);
        check(arch_lm(&fanning(), Some(5)), ARCH_REF[4], 5);
    }

    #[test]
    fn breusch_pagan_matches_statsmodels() {
        let (time, x2, dummy) = regressors();
        use BreuschPaganForm::{Koenker, Original};
        check(breusch_pagan(&flat(), &[&time], Koenker), BP_REF[0], 1);
        check(breusch_pagan(&fanning(), &[&time], Koenker), BP_REF[1], 1);
        check(breusch_pagan(&fanning(), &[&time], Original), BP_REF[2], 1);
        check(
            breusch_pagan(&fanning(), &[&time, &x2, &dummy], Koenker),
            BP_REF[3],
            3,
        );
        check(
            breusch_pagan(&fanning(), &[&time, &x2, &dummy], Original),
            BP_REF[4],
            3,
        );
        check(
            breusch_pagan(&clustered(), &[&x2, &dummy], Koenker),
            BP_REF[5],
            2,
        );
    }

    #[test]
    fn white_matches_statsmodels() {
        let (time, x2, dummy) = regressors();
        check(white(&flat(), &[&time]), WHITE_REF[0], 2);
        check(white(&fanning(), &[&time]), WHITE_REF[1], 2);
        check(white(&fanning(), &[&time, &x2]), WHITE_REF[2], 5);
        // The dummy's square is the dummy: one term drops out.
        check(white(&fanning(), &[&time, &x2, &dummy]), WHITE_REF[3], 8);
        check(white(&clustered(), &[&x2, &dummy]), WHITE_REF[4], 4);
    }

    #[test]
    fn each_test_finds_its_own_kind_of_trouble() {
        let (time, _, _) = regressors();
        assert!(!arch_lm(&flat(), None).reject_homoskedasticity);
        assert!(arch_lm(&clustered(), None).reject_homoskedasticity);
        assert!(
            !breusch_pagan(&flat(), &[&time], BreuschPaganForm::Koenker).reject_homoskedasticity
        );
        assert!(
            breusch_pagan(&fanning(), &[&time], BreuschPaganForm::Koenker).reject_homoskedasticity
        );
        assert!(!white(&flat(), &[&time]).reject_homoskedasticity);
        assert!(white(&fanning(), &[&time]).reject_homoskedasticity);
    }

    #[test]
    fn redundant_columns_do_not_count() {
        let (time, x2, _) = regressors();
        let doubled: Vec<f64> = time.iter().map(|t| 2.0 * t + 1.0).collect();
        let ones = vec![1.0; N];
        let base = breusch_pagan(&fanning(), &[&time, &x2], BreuschPaganForm::Koenker);
        let padded = breusch_pagan(
            &fanning(),
            &[&time, &doubled, &ones, &x2],
            BreuschPaganForm::Koenker,
        );
        assert_eq!(padded.df, 2);
        assert!((padded.statistic - base.statistic).abs() < 1e-9);
    }

    #[test]
    fn tests_ignore_the_scale_of_the_residuals() {
        let (time, x2, _) = regressors();
        let e = fanning();
        let scaled: Vec<f64> = e.iter().map(|v| 1e4 * v).collect();
        let pairs = [
            (arch_lm(&e, None), arch_lm(&scaled, None)),
            (
                breusch_pagan(&e, &[&time, &x2], BreuschPaganForm::Original),
                breusch_pagan(&scaled, &[&time, &x2], BreuschPaganForm::Original),
            ),
            (white(&e, &[&time, &x2]), white(&scaled, &[&time, &x2])),
        ];
        for (a, b) in pairs {
            assert!(
                (a.statistic - b.statistic).abs() < 1e-8,
                "{} {}",
                a.statistic,
                b.statistic
            );
        }
    }

    #[test]
    fn undefined_cases_are_nan() {
        let nan = |r: HeteroskedasticityTest| {
            r.statistic.is_nan() && r.p_value.is_nan() && !r.reject_homoskedasticity
        };
        let (time, _, _) = regressors();
        let mut holed = flat();
        holed[9] = f64::NAN;
        let ones = vec![1.0; N];
        let signs: Vec<f64> = (0..N)
            .map(|t| if t % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        assert!(nan(arch_lm(&[], None)));
        assert!(nan(arch_lm(&flat(), Some(0))));
        assert!(nan(arch_lm(&flat()[..7], Some(3))));
        assert!(!nan(arch_lm(&flat()[..8], Some(3))));
        assert!(nan(arch_lm(&holed, None)));
        // Squared residuals are all 1: nothing to explain.
        assert!(nan(arch_lm(&signs, Some(2))));

        use BreuschPaganForm::Koenker;
        assert!(nan(breusch_pagan(&flat(), &[], Koenker)));
        assert!(nan(breusch_pagan(&flat(), &[&ones], Koenker)));
        assert!(nan(breusch_pagan(&holed, &[&time], Koenker)));
        assert!(nan(breusch_pagan(&signs, &[&time], Koenker)));
        assert!(nan(breusch_pagan(&[], &[&[]], Koenker)));
        assert!(nan(white(&flat(), &[])));
        assert!(nan(white(&holed, &[&time])));
        // Too few points for 1 variable's 2 terms.
        assert!(nan(white(&flat()[..3], &[&time[..3]])));
    }

    #[test]
    #[should_panic(expected = "predictor column 1 must be as long as resid")]
    fn breusch_pagan_rejects_ragged_columns() {
        let (time, x2, _) = regressors();
        breusch_pagan(&flat(), &[&time, &x2[..10]], BreuschPaganForm::Koenker);
    }

    #[test]
    #[should_panic(expected = "predictor column 0 must be as long as resid")]
    fn white_rejects_ragged_columns() {
        let (time, _, _) = regressors();
        white(&flat()[..50], &[&time]);
    }

    const ARCH_REF: [(f64, f64); 5] = [
        (12.800045625084417, 0.2350673840031558),
        (4.376090193435941, 0.2236126479035425),
        (48.12737017570615, 5.883009162918042e-07),
        (41.75364567202062, 1.0352902886458095e-10),
        (49.88404819817629, 1.4636092993385569e-09),
    ];
    const BP_REF: [(f64, f64); 6] = [
        (1.4172967040276774, 0.23384886525394116),
        (46.57058368373914, 8.837702362000813e-12),
        (45.76987306177607, 1.3299325790687722e-11),
        (46.97436444033343, 3.519521408794427e-10),
        (46.16671142007564, 5.226963071753878e-10),
        (0.4393963755147645, 0.8027610445152832),
    ];
    const WHITE_REF: [(f64, f64); 5] = [
        (1.4336697363269302, 0.4882953317527562),
        (47.399203458162695, 5.0979285668107424e-11),
        (48.207681300635116, 3.2215449644784987e-09),
        (49.70687956051993, 4.652505869078648e-08),
        (0.9295428387762072, 0.920284684792305),
    ];
}
