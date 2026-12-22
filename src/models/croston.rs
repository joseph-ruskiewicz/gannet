//! Croston's method for intermittent demand: series that are mostly
//! zero, with an occasional positive value.
//!
//! Exponential smoothing does badly on such a series, because every
//! zero drags the level down and every demand jerks it back up.
//! Croston (1972) splits the series in two and smooths each part on
//! its own: the *size* of the non-zero demands, and the *interval*
//! between them. The forecast is a rate, size over interval, the same
//! for every horizon.
//!
//! [`croston`] fits one of three variants, chosen by
//! [`CrostonVariant`]:
//!
//! - `Classic`: size / interval, as Croston proposed.
//! - `Sba`: the Syntetos-Boylan approximation, which multiplies the
//!   classic rate by `1 − interval_alpha / 2` to remove its upward
//!   bias.
//! - `Tsb`: Teunter, Syntetos & Babai (2011). It smooths the
//!   *probability* of a demand in place of the interval, and updates
//!   it every period, so the forecast decays through a long run of
//!   zeros. Use it when an item may be going obsolete.
//!
//! ```
//! use gannet::models::croston::{croston, CrostonOpts, CrostonVariant};
//!
//! let y = [0.0, 3.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0];
//! let fit = croston(&y, CrostonOpts::new().with_variant(CrostonVariant::Sba)).unwrap();
//! let rate = fit.forecast(6);
//! assert!(rate.iter().all(|&v| v == fit.rate));
//! ```
//!
//! The forecast is a demand rate per period, not a prediction of when
//! the next demand will land. The method has no error model behind it,
//! so there are no prediction intervals and the fit is not a
//! [`Forecaster`](crate::models::Forecaster).

use crate::error::CrostonError;

/// Which form of Croston's method to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CrostonVariant {
    /// Croston (1972): smoothed size over smoothed interval.
    #[default]
    Classic,
    /// Syntetos-Boylan approximation: the classic rate times
    /// `1 − interval_alpha / 2`.
    Sba,
    /// Teunter-Syntetos-Babai: smoothed size times smoothed demand
    /// probability, with the probability updated every period.
    Tsb,
}

/// Options for [`croston`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrostonOpts {
    variant: CrostonVariant,
    alpha: f64,
    interval_alpha: f64,
}

impl Default for CrostonOpts {
    fn default() -> Self {
        Self::new()
    }
}

impl CrostonOpts {
    /// Classic Croston with both smoothing weights at 0.1.
    pub fn new() -> Self {
        Self {
            variant: CrostonVariant::Classic,
            alpha: 0.1,
            interval_alpha: 0.1,
        }
    }

    /// Choose the variant.
    pub fn with_variant(mut self, variant: CrostonVariant) -> Self {
        self.variant = variant;
        self
    }

    /// Set both smoothing weights to `alpha`, in `(0, 1]`. Intermittent
    /// series are short on information, so small values (0.05 to 0.3)
    /// are usual.
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self.interval_alpha = alpha;
        self
    }

    /// Set the weight for the demand sizes and, separately, the weight
    /// for the intervals (or, for `Tsb`, the demand probability).
    pub fn with_alphas(mut self, size_alpha: f64, interval_alpha: f64) -> Self {
        self.alpha = size_alpha;
        self.interval_alpha = interval_alpha;
        self
    }
}

/// A fitted Croston model, from [`croston`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrostonFit {
    /// The variant fitted.
    pub variant: CrostonVariant,
    /// Smoothing weight for the demand sizes.
    pub alpha: f64,
    /// Smoothing weight for the intervals, or for the demand
    /// probability under `Tsb`.
    pub interval_alpha: f64,
    /// Smoothed demand size at the end of the series. `NaN` if the
    /// series has no demand.
    pub demand_size: f64,
    /// Smoothed interval between demands at the end of the series, in
    /// periods. `NaN` under `Tsb`, or if the series has no demand.
    pub interval: f64,
    /// Smoothed probability of a demand in a period, under `Tsb`.
    /// `NaN` for the other variants.
    pub probability: f64,
    /// Forecast demand per period. Zero if the series has no demand.
    pub rate: f64,
    /// One-step-ahead forecasts: `fitted[t]` is the rate the model
    /// would have forecast for period `t` from `y[..t]`. `NaN` up to
    /// and including the period of the first demand, where there is
    /// nothing to forecast from yet.
    pub fitted: Vec<f64>,
    /// `y − fitted`.
    pub residuals: Vec<f64>,
    /// Number of observations.
    pub n: usize,
}

impl CrostonFit {
    /// Forecast demand per period for the next `steps` periods. Every
    /// value is [`rate`](Self::rate).
    pub fn forecast(&self, steps: usize) -> Vec<f64> {
        vec![self.rate; steps]
    }
}

/// Fit Croston's method to an intermittent series.
///
/// `y` holds one value per period: zero for no demand, positive for a
/// demand of that size. Both smoothers start at their first value: the
/// first demand's size, and the number of periods up to and including
/// it. This is the convention of R's `forecast::croston`.
///
/// A series with no demand at all fits, with a rate of zero.
///
/// # Errors
///
/// - [`CrostonError::Empty`] if `y` is empty.
/// - [`CrostonError::NonFinite`] if `y` has a `NaN` or an infinity.
/// - [`CrostonError::Negative`] if `y` has a negative value.
/// - [`CrostonError::InvalidAlpha`] if a weight is outside `(0, 1]`.
pub fn croston(y: &[f64], opts: CrostonOpts) -> Result<CrostonFit, CrostonError> {
    if y.is_empty() {
        return Err(CrostonError::Empty);
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(CrostonError::NonFinite);
    }
    if y.iter().any(|&v| v < 0.0) {
        return Err(CrostonError::Negative);
    }
    for a in [opts.alpha, opts.interval_alpha] {
        if !(a > 0.0 && a <= 1.0) {
            return Err(CrostonError::InvalidAlpha(a));
        }
    }
    let (a, b) = (opts.alpha, opts.interval_alpha);
    let tsb = opts.variant == CrostonVariant::Tsb;
    let debias = match opts.variant {
        CrostonVariant::Sba => 1.0 - b / 2.0,
        _ => 1.0,
    };

    // `size` and `interval` stay NaN until the first demand, which
    // makes the rate NaN there too. `probability` runs from period 0.
    let mut size = f64::NAN;
    let mut interval = f64::NAN;
    let mut probability = f64::NAN;
    let mut since_demand = 0usize;
    let mut fitted = Vec::with_capacity(y.len());
    let rate = |size: f64, interval: f64, probability: f64| {
        if tsb {
            size * probability
        } else {
            debias * size / interval
        }
    };
    for (t, &v) in y.iter().enumerate() {
        fitted.push(rate(size, interval, probability));
        since_demand += 1;
        let hit = v > 0.0;
        let indicator = if hit { 1.0 } else { 0.0 };
        probability = if t == 0 {
            indicator
        } else {
            b * indicator + (1.0 - b) * probability
        };
        if hit {
            let gap = since_demand as f64;
            (size, interval) = if size.is_nan() {
                (v, gap)
            } else {
                (a * v + (1.0 - a) * size, b * gap + (1.0 - b) * interval)
            };
            since_demand = 0;
        }
    }
    let final_rate = if size.is_nan() {
        0.0
    } else {
        rate(size, interval, probability)
    };
    let residuals = y.iter().zip(&fitted).map(|(v, f)| v - f).collect();
    Ok(CrostonFit {
        variant: opts.variant,
        alpha: a,
        interval_alpha: b,
        demand_size: size,
        interval: if tsb { f64::NAN } else { interval },
        probability: if tsb { probability } else { f64::NAN },
        rate: final_rate,
        fitted,
        residuals,
        n: y.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::ewma;

    const Y: [f64; 16] = [
        0.0, 3.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0, 0.0, 0.0, 6.0, 0.0,
    ];

    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    }

    #[test]
    fn classic_matches_reference() {
        // Independent Python implementation of forecast::croston's rule.
        let fit = croston(&Y, CrostonOpts::new()).unwrap();
        close(fit.demand_size, 3.2811900000000005);
        close(fit.interval, 2.25471);
        close(fit.rate, 1.4552603217265192);
        assert!(fit.probability.is_nan());
        assert_eq!(fit.forecast(3), [fit.rate; 3]);
        let want = [
            f64::NAN,
            f64::NAN,
            1.5,
            1.5,
            1.5,
            1.3809523809523812,
            1.5628140703517588,
            1.5628140703517588,
            1.5628140703517588,
            1.5628140703517588,
            1.4600638977635783,
            1.4600638977635783,
            1.371656153598232,
            1.371656153598232,
            1.371656153598232,
            1.4552603217265192,
        ];
        assert_eq!(fit.fitted.len(), Y.len());
        for (t, (g, w)) in fit.fitted.iter().zip(want).enumerate() {
            if w.is_nan() {
                assert!(g.is_nan(), "t={t}");
                assert!(fit.residuals[t].is_nan());
            } else {
                close(*g, w);
                close(fit.residuals[t], Y[t] - w);
            }
        }
    }

    #[test]
    fn the_two_parts_are_exponential_smooths() {
        let (a, b) = (0.3, 0.2);
        let fit = croston(&Y, CrostonOpts::new().with_alphas(a, b)).unwrap();
        let sizes = [3.0, 2.0, 5.0, 4.0, 1.0, 6.0];
        let gaps = [2.0, 3.0, 1.0, 4.0, 2.0, 3.0];
        close(fit.demand_size, *ewma(&sizes, a).last().unwrap());
        close(fit.interval, *ewma(&gaps, b).last().unwrap());
        close(fit.rate, 1.5441343121797393);
    }

    #[test]
    fn sba_shrinks_the_classic_rate() {
        let opts = CrostonOpts::new().with_alphas(0.3, 0.2);
        let classic = croston(&Y, opts).unwrap();
        let sba = croston(&Y, opts.with_variant(CrostonVariant::Sba)).unwrap();
        close(sba.rate, 1.3897208809617654);
        close(sba.rate, 0.9 * classic.rate);
        close(sba.fitted[5], 0.9 * classic.fitted[5]);
        assert_eq!(sba.demand_size, classic.demand_size);
    }

    #[test]
    fn tsb_matches_reference_and_decays_through_zeros() {
        let opts = CrostonOpts::new()
            .with_variant(CrostonVariant::Tsb)
            .with_alphas(0.2, 0.1);
        let fit = croston(&Y, opts).unwrap();
        close(fit.demand_size, 3.5308800000000007);
        close(fit.probability, 0.297879796073961);
        close(fit.rate, 1.0517778143616276);
        assert!(fit.interval.is_nan());

        // Ten more empty periods: TSB's rate falls by 0.9 each period,
        // while classic Croston doesn't move at all.
        let mut longer = Y.to_vec();
        longer.extend([0.0; 10]);
        let later = croston(&longer, opts).unwrap();
        close(later.rate, fit.rate * 0.9f64.powi(10));
        let classic = croston(&Y, CrostonOpts::new()).unwrap();
        assert_eq!(
            croston(&longer, CrostonOpts::new()).unwrap().rate,
            classic.rate
        );
    }

    #[test]
    fn demand_every_period_is_simple_exponential_smoothing() {
        let y = [4.0, 6.0, 5.0, 7.0, 3.0];
        let fit = croston(&y, CrostonOpts::new().with_alpha(0.4)).unwrap();
        assert_eq!(fit.interval, 1.0);
        close(fit.rate, *ewma(&y, 0.4).last().unwrap());
    }

    #[test]
    fn no_demand_forecasts_zero() {
        for variant in [
            CrostonVariant::Classic,
            CrostonVariant::Sba,
            CrostonVariant::Tsb,
        ] {
            let fit = croston(&[0.0; 8], CrostonOpts::new().with_variant(variant)).unwrap();
            assert_eq!(fit.rate, 0.0);
            assert_eq!(fit.forecast(2), [0.0, 0.0]);
            assert!(fit.demand_size.is_nan());
            assert!(fit.fitted.iter().all(|v| v.is_nan()));
        }
    }

    #[test]
    fn rejects_bad_input() {
        let o = CrostonOpts::new();
        assert_eq!(croston(&[], o).unwrap_err(), CrostonError::Empty);
        assert_eq!(
            croston(&[1.0, f64::NAN], o).unwrap_err(),
            CrostonError::NonFinite
        );
        assert_eq!(
            croston(&[1.0, -2.0], o).unwrap_err(),
            CrostonError::Negative
        );
        for bad in [0.0, 1.5, -0.1, f64::NAN] {
            assert!(matches!(
                croston(&Y, o.with_alpha(bad)).unwrap_err(),
                CrostonError::InvalidAlpha(_)
            ));
            assert!(matches!(
                croston(&Y, o.with_alphas(0.1, bad)).unwrap_err(),
                CrostonError::InvalidAlpha(_)
            ));
        }
    }
}
