//! MSTL — STL for series with more than one seasonal period
//! (Bandara, Hyndman & Bergmeir 2021).
//!
//! The seasonal components are estimated one at a time, shortest period
//! first. Each is fitted with [`stl()`] on the series with every *other*
//! seasonal component removed, and the cycle repeats so each estimate is
//! refined against the latest version of the others:
//!
//! ```text
//! deseas = y,  S_k = 0 for every period k
//! repeat `iterations` times:
//!     for each period k, ascending:
//!         deseas += S_k
//!         S_k     = stl(deseas, period_k, window_k).seasonal
//!         deseas -= S_k
//! trend    = trend of the last stl fit
//! residual = deseas − trend
//! ```

use crate::error::{MstlError, StlError};
use crate::transforms::decomposition::{stl, DecomposeMode, Missing, SeasonalWindow, StlOpts};
use crate::transforms::impute::try_linear_interpolate;
use crate::validation::{check_positive, has_non_finite, InputIssue};

/// Output of [`mstl`]: one trend, one seasonal component per period,
/// and a residual. The components reconstruct the input:
///
/// ```text
/// additive:        y[i] = trend[i] + Σ_k seasonal[k][i] + residual[i]
/// multiplicative:  y[i] = trend[i] · Π_k seasonal[k][i] · residual[i]
/// ```
#[derive(Debug, Clone)]
pub struct MstlDecomposition {
    /// The estimated trend, same length as the input.
    pub trend: Vec<f64>,
    /// The seasonal periods, ascending. `seasonal[k]` belongs to
    /// `periods[k]`.
    pub periods: Vec<u32>,
    /// One seasonal component per period, each the length of the input.
    pub seasonal: Vec<Vec<f64>>,
    /// What is left after removing the trend and every seasonal
    /// component, same length as the input.
    pub residual: Vec<f64>,
}

/// Options for [`mstl`]. Construct with `MstlOpts::new(&periods)` and
/// override values with the `with_*` methods.
#[derive(Debug, Clone)]
pub struct MstlOpts {
    periods: Vec<u32>,
    windows: Option<Vec<u32>>,
    iterations: u32,
    inner_iters: u32,
    outer_iters: u32,
    mode: DecomposeMode,
    missing: Missing,
}

impl MstlOpts {
    /// Build options for the given seasonal `periods`, in any order.
    ///
    /// Defaults: seasonal windows `11, 15, 19, …` for the periods in
    /// ascending order, 2 refinement iterations, and the [`StlOpts`]
    /// defaults for everything else.
    pub fn new(periods: &[u32]) -> Self {
        Self {
            periods: periods.to_vec(),
            windows: None,
            iterations: 2,
            inner_iters: 2,
            outer_iters: 0,
            mode: DecomposeMode::Additive,
            missing: Missing::Error,
        }
    }

    /// Return the seasonal periods as given.
    pub fn periods(&self) -> &[u32] {
        &self.periods
    }
    /// Return the seasonal windows, if explicitly set.
    pub fn windows(&self) -> Option<&[u32]> {
        self.windows.as_deref()
    }
    /// Return the number of refinement iterations.
    pub fn iterations(&self) -> u32 {
        self.iterations
    }
    /// Return the number of STL inner iterations.
    pub fn inner_iters(&self) -> u32 {
        self.inner_iters
    }
    /// Return the number of STL robust outer iterations.
    pub fn outer_iters(&self) -> u32 {
        self.outer_iters
    }
    /// Return the decomposition mode.
    pub fn mode(&self) -> DecomposeMode {
        self.mode
    }
    /// Return the non-finite input policy.
    pub fn missing(&self) -> Missing {
        self.missing
    }

    /// Set the STL seasonal window for each period, in the same order
    /// as the periods were given. Each must be odd and `>= 7`.
    ///
    /// The default for the `k`-th shortest period is `7 + 4·(k + 1)`:
    /// longer periods get smoother seasonal components.
    pub fn with_windows(mut self, value: &[u32]) -> Self {
        self.windows = Some(value.to_vec());
        self
    }
    /// Set how many times to cycle through the periods. Ignored when
    /// there is one period, where a single pass is exact. Default 2.
    pub fn with_iterations(mut self, value: u32) -> Self {
        self.iterations = value;
        self
    }
    /// Set the number of inner iterations for each STL fit. Default 2.
    pub fn with_inner_iters(mut self, value: u32) -> Self {
        self.inner_iters = value;
        self
    }
    /// Set the number of robust outer iterations for each STL fit.
    /// Default 0 (not robust); 15 matches R's `robust = TRUE`.
    pub fn with_outer_iters(mut self, value: u32) -> Self {
        self.outer_iters = value;
        self
    }
    /// Set the decomposition mode. Multiplicative runs the additive
    /// algorithm on `ln(y)` and exponentiates every component, as
    /// [`stl()`] does, and needs strictly positive input.
    pub fn with_mode(mut self, value: DecomposeMode) -> Self {
        self.mode = value;
        self
    }
    /// Set the non-finite input policy. `Interpolate` fills the gaps
    /// once, before the first STL fit, and puts `NaN` back into the
    /// residual at those positions.
    pub fn with_missing(mut self, value: Missing) -> Self {
        self.missing = value;
        self
    }
}

/// MSTL: decompose a series with several seasonal periods into a trend,
/// one seasonal component per period, and a residual.
///
/// ```ignore
/// use gannet::{mstl, MstlOpts};
///
/// // Hourly data with daily and weekly cycles.
/// let d = mstl(&y, MstlOpts::new(&[24, 168]))?;
/// let daily = &d.seasonal[0];
/// let weekly = &d.seasonal[1];
/// ```
///
/// Follows `statsmodels.tsa.seasonal.MSTL` and R `forecast::mstl`, with
/// one difference: a period too long for the series (`2·period > n`) is
/// an error here, where both of those drop it and carry on.
pub fn mstl(y: &[f64], opts: MstlOpts) -> Result<MstlDecomposition, MstlError> {
    let k = opts.periods.len();
    if k == 0 {
        return Err(MstlError::NoPeriods);
    }
    if opts.iterations == 0 {
        return Err(MstlError::InvalidIterations);
    }
    let windows: Vec<u32> = match &opts.windows {
        Some(w) if w.len() != k => {
            return Err(MstlError::WindowCountMismatch {
                periods: k,
                windows: w.len(),
            });
        }
        Some(w) => w.clone(),
        None => Vec::new(),
    };

    // Sort periods ascending, carrying any explicit windows along.
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by_key(|&i| opts.periods[i]);
    let periods: Vec<u32> = order.iter().map(|&i| opts.periods[i]).collect();
    if let Some(pair) = periods.windows(2).find(|w| w[0] == w[1]) {
        return Err(MstlError::DuplicatePeriod(pair[0]));
    }
    let windows: Vec<u32> = if windows.is_empty() {
        (1..=k as u32).map(|i| 7 + 4 * i).collect()
    } else {
        order.iter().map(|&i| windows[i]).collect()
    };

    let mut missing_mask: Option<Vec<bool>> = None;
    let raw: Vec<f64> = match opts.missing {
        Missing::Interpolate if has_non_finite(y) => {
            let filled = try_linear_interpolate(y).ok_or(StlError::NonFinite)?;
            missing_mask = Some(y.iter().map(|v| !v.is_finite()).collect());
            filled
        }
        // `Missing::Error` is enforced by the first STL fit below.
        _ => y.to_vec(),
    };
    let n = raw.len();

    let multiplicative = matches!(opts.mode, DecomposeMode::Multiplicative);
    let mut deseas: Vec<f64> = if multiplicative {
        check_positive(&raw).map_err(|issue| match issue {
            InputIssue::NonFinite => StlError::NonFinite,
            InputIssue::NonPositive { min } => StlError::NonPositiveForMultiplicative { min },
        })?;
        raw.iter().map(|v| v.ln()).collect()
    } else {
        raw
    };

    let iterations = if k == 1 { 1 } else { opts.iterations };
    let mut seasonal: Vec<Vec<f64>> = vec![vec![0.0; n]; k];
    let mut trend: Vec<f64> = Vec::new();
    for _ in 0..iterations {
        for i in 0..k {
            for (d, s) in deseas.iter_mut().zip(&seasonal[i]) {
                *d += s;
            }
            let fit = stl(
                &deseas,
                StlOpts::new(periods[i])
                    .with_seasonal_window(SeasonalWindow::Window(windows[i]))
                    .with_inner_iters(opts.inner_iters)
                    .with_outer_iters(opts.outer_iters),
            )?;
            for (d, s) in deseas.iter_mut().zip(&fit.seasonal) {
                *d -= s;
            }
            seasonal[i] = fit.seasonal;
            trend = fit.trend;
        }
    }
    let mut residual: Vec<f64> = deseas.iter().zip(&trend).map(|(d, t)| d - t).collect();

    if multiplicative {
        let exp = |v: &mut Vec<f64>| v.iter_mut().for_each(|x| *x = x.exp());
        exp(&mut trend);
        exp(&mut residual);
        seasonal.iter_mut().for_each(exp);
    }
    if let Some(mask) = missing_mask {
        for (r, &missing) in residual.iter_mut().zip(&mask) {
            if missing {
                *r = f64::NAN;
            }
        }
    }

    Ok(MstlDecomposition {
        trend,
        periods,
        seasonal,
        residual,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Trend plus a period-12 and a period-30 cycle plus small
    /// deterministic noise. Shared with the statsmodels reference.
    fn two_season_fixture(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let tau = 2.0 * std::f64::consts::PI;
        let s12: Vec<f64> = (0..n)
            .map(|i| 3.0 * (tau * i as f64 / 12.0).sin())
            .collect();
        let s30: Vec<f64> = (0..n)
            .map(|i| 5.0 * (tau * i as f64 / 30.0).cos())
            .collect();
        let y = (0..n)
            .map(|i| {
                let t = i as f64;
                20.0 + 0.05 * t + s12[i] + s30[i] + 0.3 * (t * 1.3).sin() * (t * 0.7).cos()
            })
            .collect();
        (y, s12, s30)
    }

    #[test]
    fn components_reconstruct_the_input() {
        let (y, _, _) = two_season_fixture(360);
        let d = mstl(&y, MstlOpts::new(&[12, 30])).unwrap();
        assert_eq!(d.periods, vec![12, 30]);
        assert_eq!(d.seasonal.len(), 2);
        for i in 0..y.len() {
            let sum = d.trend[i] + d.seasonal[0][i] + d.seasonal[1][i] + d.residual[i];
            assert_relative_eq!(sum, y[i], max_relative = 1e-12);
        }
    }

    #[test]
    fn recovers_both_seasonal_components() {
        let (y, s12, s30) = two_season_fixture(360);
        let d = mstl(&y, MstlOpts::new(&[30, 12])).unwrap();
        // Periods come back ascending whatever order they went in.
        assert_eq!(d.periods, vec![12, 30]);
        let rmse = |a: &[f64], b: &[f64]| {
            (a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
        };
        // Amplitudes are 3 and 5; the estimates should sit well inside that.
        assert!(
            rmse(&d.seasonal[0], &s12) < 0.3,
            "{}",
            rmse(&d.seasonal[0], &s12)
        );
        assert!(
            rmse(&d.seasonal[1], &s30) < 0.5,
            "{}",
            rmse(&d.seasonal[1], &s30)
        );
        let resid_sd = (d.residual.iter().map(|r| r * r).sum::<f64>() / 360.0).sqrt();
        assert!(resid_sd < 0.5, "residual sd = {resid_sd}");
    }

    #[test]
    fn close_to_statsmodels_mstl() {
        // statsmodels 0.14.6:
        //   MSTL(y, periods=(12, 30),
        //        stl_kwargs={"inner_iter": 2, "outer_iter": 0}).fit()
        // gannet's STL differs from statsmodels' in LOESS and low-pass
        // details (see tests/stl_golden.rs), so components agree to
        // about 1% of the seasonal amplitude, not to rounding. The
        // largest gap over the whole series is 0.03.
        let (y, _, _) = two_season_fixture(360);
        let d = mstl(&y, MstlOpts::new(&[12, 30])).unwrap();
        let idx = [0usize, 57, 180, 359];
        let trend = [
            20.041380445883025,
            22.84995292256471,
            28.99918546415546,
            37.97737726285529,
        ];
        let s12 = [
            -0.030349082479408505,
            -3.000977878431827,
            0.0038148972705962817,
            -1.467186395481761,
        ];
        let s30 = [
            4.967236332930607,
            4.072884654221593,
            5.009992602181664,
            4.920498335489436,
        ];
        for (j, &i) in idx.iter().enumerate() {
            assert!(
                (d.trend[i] - trend[j]).abs() < 0.01,
                "trend[{i}] = {}",
                d.trend[i]
            );
            assert!(
                (d.seasonal[0][i] - s12[j]).abs() < 0.05,
                "s12[{i}] = {}",
                d.seasonal[0][i]
            );
            assert!(
                (d.seasonal[1][i] - s30[j]).abs() < 0.05,
                "s30[{i}] = {}",
                d.seasonal[1][i]
            );
        }
    }

    #[test]
    fn one_period_equals_stl() {
        let (y, _, _) = two_season_fixture(240);
        let d = mstl(&y, MstlOpts::new(&[12]).with_windows(&[13])).unwrap();
        let s = stl(
            &y,
            StlOpts::new(12).with_seasonal_window(SeasonalWindow::Window(13)),
        )
        .unwrap();
        assert_eq!(d.trend, s.trend);
        assert_eq!(d.seasonal[0], s.seasonal);
        for (a, b) in d.residual.iter().zip(&s.residual) {
            assert_relative_eq!(a, b, max_relative = 1e-9, epsilon = 1e-12);
        }
    }

    #[test]
    fn windows_follow_their_periods_through_the_sort() {
        let (y, _, _) = two_season_fixture(360);
        let a = mstl(&y, MstlOpts::new(&[30, 12]).with_windows(&[21, 9])).unwrap();
        let b = mstl(&y, MstlOpts::new(&[12, 30]).with_windows(&[9, 21])).unwrap();
        assert_eq!(a.trend, b.trend);
        assert_eq!(a.seasonal, b.seasonal);
    }

    #[test]
    fn multiplicative_components_multiply_back() {
        let (y, _, _) = two_season_fixture(360);
        let y: Vec<f64> = y.iter().map(|v| (v / 10.0).exp()).collect();
        let d = mstl(
            &y,
            MstlOpts::new(&[12, 30]).with_mode(DecomposeMode::Multiplicative),
        )
        .unwrap();
        for i in 0..y.len() {
            let prod = d.trend[i] * d.seasonal[0][i] * d.seasonal[1][i] * d.residual[i];
            assert_relative_eq!(prod, y[i], max_relative = 1e-10);
        }
        let err = mstl(
            &[1.0, -1.0, 2.0],
            MstlOpts::new(&[12]).with_mode(DecomposeMode::Multiplicative),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            MstlError::Stl(StlError::NonPositiveForMultiplicative { .. })
        ));
    }

    #[test]
    fn missing_values_error_or_interpolate() {
        let (mut y, _, _) = two_season_fixture(360);
        y[100] = f64::NAN;
        let err = mstl(&y, MstlOpts::new(&[12, 30])).unwrap_err();
        assert_eq!(err, MstlError::Stl(StlError::NonFinite));
        let d = mstl(
            &y,
            MstlOpts::new(&[12, 30]).with_missing(Missing::Interpolate),
        )
        .unwrap();
        assert!(d.residual[100].is_nan());
        assert!(d.trend[100].is_finite() && d.seasonal[1][100].is_finite());
        assert!(d.residual[99].is_finite());
    }

    #[test]
    fn rejects_bad_options() {
        let (y, _, _) = two_season_fixture(120);
        assert_eq!(
            mstl(&y, MstlOpts::new(&[])).unwrap_err(),
            MstlError::NoPeriods
        );
        assert_eq!(
            mstl(&y, MstlOpts::new(&[12, 12])).unwrap_err(),
            MstlError::DuplicatePeriod(12)
        );
        assert_eq!(
            mstl(&y, MstlOpts::new(&[12, 30]).with_windows(&[11])).unwrap_err(),
            MstlError::WindowCountMismatch {
                periods: 2,
                windows: 1
            }
        );
        assert_eq!(
            mstl(&y, MstlOpts::new(&[12]).with_iterations(0)).unwrap_err(),
            MstlError::InvalidIterations
        );
        // A period too long for the series is an error, not dropped.
        assert_eq!(
            mstl(&y, MstlOpts::new(&[12, 100])).unwrap_err(),
            MstlError::Stl(StlError::SeriesTooShort { n: 120, min: 200 })
        );
        assert_eq!(
            mstl(&y, MstlOpts::new(&[12]).with_windows(&[8])).unwrap_err(),
            MstlError::Stl(StlError::InvalidSeasonalWindow(8))
        );
    }
}
