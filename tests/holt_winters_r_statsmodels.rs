//! Holt-Winters tests inspired by R and statsmodels:
//!
//!   - R: `stats::HoltWinters(x, alpha, beta, gamma, seasonal = "additive"|"multiplicative")`
//!   - statsmodels: `statsmodels.tsa.holtwinters.SimpleExpSmoothing`,
//!                  `Holt`, and `ExponentialSmoothing`
//!                  with `.fit(smoothing_level=α, smoothing_trend=β,
//!                              smoothing_seasonal=γ, optimized=False)`.
//!
//! Exact-value parity with either reference is not portable: R's
//! `HoltWinters` seeds level/trend via least-squares regression on the
//! first two seasons, while statsmodels uses heuristic initial states
//! that have changed between releases. Our implementation uses the
//! textbook recipe (level = y[0], trend = y[1] - y[0], seasonal indices
//! from the first-period deviations). The tests below therefore focus on
//! the *invariant* behaviours that any correct Holt-Winters implementation
//! must reproduce — naive/no-update extremes, perfect recovery on
//! noise-free seasonal/linear data, and error conditions documented by
//! both upstream APIs.
//!
//! Tests that depend on boxcox preprocessing, damped trend, or
//! `forecast()` extrapolation beyond the sample are not ported.
//!
//! The estimation tests at the end are the exception to the no-parity
//! rule: statsmodels lets the starting state be pinned to ours, and then
//! its estimates of (α, β) are directly comparable.

#![cfg(feature = "models")]

use approx::assert_relative_eq;
use gannet::error::HoltWintersError;
use gannet::models::{
    auto_holt_winters, holt_winters, AutoHoltWintersOpts, DecomposeMode, HoltWintersFit,
    HoltWintersOpts,
};

// ============================================================================
// Simple exponential smoothing  —  statsmodels SimpleExpSmoothing
// ============================================================================

/// statsmodels: with `initial_level=y[0]` and `optimized=False`,
/// `SimpleExpSmoothing(y).fit(smoothing_level=0.0).fittedvalues` is a
/// constant series equal to `y[0]` (no update ever moves level).
#[test]
fn ses_alpha_zero_freezes_at_initial() {
    let y = [3.0, 7.0, 5.0, 9.0, 8.0];
    let fit = holt_winters(&y, HoltWintersOpts::new(0.0)).unwrap();
    assert_eq!(fit.fitted, vec![3.0; 5]);
}

/// statsmodels: with `smoothing_level=1.0`, SES reduces to the naive
/// (random-walk) one-step forecast: `ŷ[t] = y[t-1]` for `t ≥ 1`, and
/// `ŷ[0] = y[0]` because the initial level is seeded to `y[0]`.
#[test]
fn ses_alpha_one_is_naive_forecast() {
    let y = [3.0, 7.0, 5.0, 9.0, 8.0];
    let fit = holt_winters(&y, HoltWintersOpts::new(1.0)).unwrap();
    assert_eq!(fit.fitted, vec![3.0, 3.0, 7.0, 5.0, 9.0]);
}

/// Hand-computed SES recursion (α = 0.5, y = [1, 2, 3, 4]):
///
/// ```text
/// level₀ = 1
/// ŷ₀ = 1.00 ; level₁ = 0.5·1 + 0.5·1 = 1.00
/// ŷ₁ = 1.00 ; level₂ = 0.5·2 + 0.5·1 = 1.50
/// ŷ₂ = 1.50 ; level₃ = 0.5·3 + 0.5·1.5 = 2.25
/// ŷ₃ = 2.25
/// ```
///
/// Matches `SimpleExpSmoothing([1,2,3,4]).fit(smoothing_level=0.5,
/// initial_level=1.0, optimized=False).fittedvalues`.
#[test]
fn ses_alpha_half_matches_hand_computation() {
    let fit = holt_winters(&[1.0, 2.0, 3.0, 4.0], HoltWintersOpts::new(0.5)).unwrap();
    for (i, (&a, &e)) in fit.fitted.iter().zip(&[1.0, 1.0, 1.5, 2.25]).enumerate() {
        assert_relative_eq!(a, e, max_relative = 1e-12, epsilon = 1e-12);
        let _ = i;
    }
}

/// On a constant series, SES (and any Holt-Winters specialisation) must
/// return the same constant — there is no error to absorb.
#[test]
fn ses_constant_series_is_constant() {
    let fit = holt_winters(&[4.2; 10], HoltWintersOpts::new(0.3)).unwrap();
    for v in fit.fitted {
        assert_relative_eq!(v, 4.2, max_relative = 1e-12);
    }
}

// ============================================================================
// Holt's linear method  —  statsmodels Holt; R HoltWinters(gamma = FALSE)
// ============================================================================

/// With `α = β = 1` and a perfectly linear series, after the two-step
/// initialisation transient the fitted values should match `y[t]` exactly:
/// the level absorbs `y[t-1]` and the trend recovers the per-step slope.
#[test]
fn holt_alpha_beta_one_recovers_linear_after_transient() {
    let y: Vec<f64> = (10..20).map(|i| i as f64).collect();
    let opts = HoltWintersOpts {
        alpha: 1.0,
        beta: 1.0,
        ..HoltWintersOpts::new(1.0)
    };
    let fit = holt_winters(&y, opts).unwrap();
    // Transient at t=0 (yhat = level₀ + trend₀ = 11) and t=1 (yhat = 10).
    // From t = 2 onward, fitted == y exactly.
    for t in 2..y.len() {
        assert_relative_eq!(fit.fitted[t], y[t], max_relative = 1e-12);
    }
}

/// statsmodels behaviour: with `smoothing_trend=0.0` the trend term is
/// pinned to its initial value forever (no β update). Our implementation
/// treats β = 0 as "no trend term"; the fitted values must still be
/// finite and match SES at α — i.e., dropping β does not crash.
#[test]
fn holt_beta_zero_reduces_to_ses() {
    let y = [3.0, 7.0, 5.0, 9.0, 8.0];
    let ses = holt_winters(&y, HoltWintersOpts::new(0.5)).unwrap();
    let holt = holt_winters(
        &y,
        HoltWintersOpts {
            beta: 0.0,
            ..HoltWintersOpts::new(0.5)
        },
    )
    .unwrap();
    for (a, b) in ses.fitted.iter().zip(holt.fitted.iter()) {
        assert_relative_eq!(*a, *b, max_relative = 1e-12);
    }
}

// ============================================================================
// Seasonal Holt-Winters  —  statsmodels ExponentialSmoothing; R HoltWinters
// ============================================================================

/// Additive seasonal with a perfectly seasonal noise-free series should
/// reproduce the input exactly: the initial seasonal indices already
/// encode the [10, 20] pattern, and every update is a no-op fixed point.
///
/// Hand trace (m = 2, α = γ = 0.5, β = 0):
/// `level₀ = 15, s_buf = [-5, +5]` →
/// `ŷ₀ = 15 + (-5) = 10 = y₀`, `ŷ₁ = 15 + 5 = 20 = y₁`, etc.
#[test]
fn additive_seasonal_recovers_perfect_seasonal_series() {
    let y = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
    let opts = HoltWintersOpts {
        alpha: 0.5,
        beta: 0.0,
        gamma: 0.5,
        seasonal_periods: 2,
        mode: DecomposeMode::Additive,
    };
    let fit = holt_winters(&y, opts).unwrap();
    for (i, (&a, &e)) in fit.fitted.iter().zip(y.iter()).enumerate() {
        assert_relative_eq!(a, e, max_relative = 1e-12, epsilon = 1e-12);
        let _ = i;
    }
}

/// Multiplicative seasonal with the same noise-free series and
/// `mode = Multiplicative`. Initial seasonals are `[2/3, 4/3]`; one-step
/// fitted values are `level * s` = `15 * 2/3 = 10` and `15 * 4/3 = 20`,
/// matching `y` exactly across the whole series.
#[test]
fn multiplicative_seasonal_recovers_perfect_seasonal_series() {
    let y = [10.0, 20.0, 10.0, 20.0, 10.0, 20.0, 10.0, 20.0];
    let opts = HoltWintersOpts {
        alpha: 0.5,
        beta: 0.0,
        gamma: 0.5,
        seasonal_periods: 2,
        mode: DecomposeMode::Multiplicative,
    };
    let fit = holt_winters(&y, opts).unwrap();
    for (&a, &e) in fit.fitted.iter().zip(y.iter()) {
        assert_relative_eq!(a, e, max_relative = 1e-12, epsilon = 1e-12);
    }
}

/// Constant series with full additive Holt-Winters: every state is at
/// equilibrium (level = const, trend = 0, seasonals = 0), so fitted
/// values must equal the constant. R and statsmodels agree.
#[test]
fn seasonal_constant_series_is_constant() {
    let y = [5.0; 12];
    let opts = HoltWintersOpts {
        alpha: 0.5,
        beta: 0.3,
        gamma: 0.4,
        seasonal_periods: 4,
        mode: DecomposeMode::Additive,
    };
    let fit = holt_winters(&y, opts).unwrap();
    for v in fit.fitted {
        assert_relative_eq!(v, 5.0, max_relative = 1e-12);
    }
}

// ============================================================================
// Error conditions  —  matches statsmodels validation and R argument checks
// ============================================================================

/// statsmodels and R both reject smoothing parameters outside [0, 1].
#[test]
fn alpha_out_of_range_errors() {
    let err = holt_winters(&[1.0, 2.0], HoltWintersOpts::new(1.5)).unwrap_err();
    assert_eq!(err, HoltWintersError::InvalidAlpha(1.5));
    let err = holt_winters(&[1.0, 2.0], HoltWintersOpts::new(-0.1)).unwrap_err();
    assert_eq!(err, HoltWintersError::InvalidAlpha(-0.1));
}

#[test]
fn beta_out_of_range_errors() {
    let opts = HoltWintersOpts {
        beta: 2.0,
        ..HoltWintersOpts::new(0.5)
    };
    let err = holt_winters(&[1.0, 2.0], opts).unwrap_err();
    assert_eq!(err, HoltWintersError::InvalidBeta(2.0));
}

#[test]
fn gamma_out_of_range_errors() {
    let opts = HoltWintersOpts {
        gamma: -0.5,
        seasonal_periods: 2,
        ..HoltWintersOpts::new(0.5)
    };
    let err = holt_winters(&[1.0, 2.0, 3.0, 4.0], opts).unwrap_err();
    assert_eq!(err, HoltWintersError::InvalidGamma(-0.5));
}

/// statsmodels raises `ValueError("Cannot fit ... with fewer than 2 *
/// seasonal_periods observations")`. We surface a typed error with the
/// same threshold.
#[test]
fn seasonal_series_too_short_errors() {
    let opts = HoltWintersOpts {
        beta: 0.1,
        gamma: 0.3,
        seasonal_periods: 4,
        ..HoltWintersOpts::new(0.5)
    };
    let err = holt_winters(&[1.0, 2.0, 3.0, 4.0, 5.0], opts).unwrap_err();
    assert_eq!(err, HoltWintersError::SeriesTooShort { n: 5, min: 8 });
}

/// Holt's linear method needs at least two observations to seed the
/// trend (we use `y[1] - y[0]`). statsmodels' `Holt` likewise raises on
/// `n < 2`.
#[test]
fn holt_linear_needs_two_observations() {
    let opts = HoltWintersOpts {
        beta: 0.3,
        ..HoltWintersOpts::new(0.5)
    };
    let err = holt_winters(&[1.0], opts).unwrap_err();
    assert_eq!(err, HoltWintersError::SeriesTooShort { n: 1, min: 2 });
}

/// statsmodels' multiplicative seasonal model rejects non-positive
/// values (you cannot divide by zero seasonals): `ValueError`.
#[test]
fn multiplicative_rejects_zero_and_negative() {
    let opts = HoltWintersOpts {
        beta: 0.1,
        gamma: 0.3,
        seasonal_periods: 2,
        mode: DecomposeMode::Multiplicative,
        ..HoltWintersOpts::new(0.5)
    };
    let err = holt_winters(&[1.0, 0.0, 2.0, 3.0], opts.clone()).unwrap_err();
    assert!(matches!(
        err,
        HoltWintersError::NonPositiveForMultiplicative { .. }
    ));

    let err = holt_winters(&[1.0, -2.0, 2.0, 3.0], opts).unwrap_err();
    assert!(matches!(
        err,
        HoltWintersError::NonPositiveForMultiplicative { .. }
    ));
}

/// R's `HoltWinters` errors on `NA` input (after `na.action`); statsmodels
/// rejects non-finite. We do the same.
#[test]
fn rejects_non_finite_input() {
    let err = holt_winters(&[1.0, f64::NAN, 3.0], HoltWintersOpts::new(0.5)).unwrap_err();
    assert_eq!(err, HoltWintersError::NonFinite);

    let err = holt_winters(
        &[1.0, f64::INFINITY, 3.0],
        HoltWintersOpts::new(0.5),
    )
    .unwrap_err();
    assert_eq!(err, HoltWintersError::NonFinite);
}

/// Empty input returns empty output without erroring — consistent with
/// our other slice transforms and with `ExponentialSmoothing` accepting
/// length-0 numpy arrays.
#[test]
fn empty_input_returns_empty() {
    let fit = holt_winters(&[], HoltWintersOpts::new(0.5)).unwrap();
    assert!(fit.fitted.is_empty());

    let fit = holt_winters(
        &[],
        HoltWintersOpts {
            beta: 0.3,
            gamma: 0.3,
            seasonal_periods: 4,
            ..HoltWintersOpts::new(0.5)
        },
    )
    .unwrap();
    assert!(fit.fitted.is_empty());
}

/// Fitted-value length always equals input length — a hard invariant of
/// both R and statsmodels' in-sample fits.
#[test]
fn fitted_length_matches_input_length() {
    let y: Vec<f64> = (0..50).map(|i| 100.0 + (i as f64) + 5.0 * ((i as f64) * 0.5).sin()).collect();
    let opts = HoltWintersOpts {
        alpha: 0.3,
        beta: 0.1,
        gamma: 0.2,
        seasonal_periods: 4,
        mode: DecomposeMode::Additive,
    };
    let fit = holt_winters(&y, opts).unwrap();
    assert_eq!(fit.fitted.len(), y.len());
    for v in &fit.fitted {
        assert!(v.is_finite(), "fitted value is not finite: {v}");
    }
}

// ============================================================================
// Parameter estimation  —  auto_holt_winters
// ============================================================================
//
// Reference estimates come from statsmodels 0.14.6 with the starting state
// pinned to ours (`initialization_method="known"`), and from a direct
// scipy L-BFGS-B minimisation of the same sum of squared errors. With the
// starting state pinned, only the smoothing parameters are estimated, so
// the answers are comparable.

/// xorshift64 with a Box-Muller transform. The reference script uses the
/// same generator, so both sides see the same series.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let a = self.uniform().max(1e-300);
        let b = self.uniform();
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }
}

/// A local linear trend: the level and slope both wander, plus noise.
fn local_linear_trend(n: usize, seed: u64, sd_level: f64, sd_slope: f64, sd_obs: f64) -> Vec<f64> {
    let mut rng = Rng(seed);
    let (mut level, mut slope) = (10.0, 0.2);
    (0..n)
        .map(|_| {
            slope += sd_slope * rng.gauss();
            level += slope + sd_level * rng.gauss();
            level + sd_obs * rng.gauss()
        })
        .collect()
}

/// A wandering level and slope with a slowly changing cycle of length `m`.
fn seasonal_series(n: usize, seed: u64, m: usize) -> Vec<f64> {
    let mut rng = Rng(seed);
    let (mut level, mut slope) = (20.0, 0.1);
    let mut cycle: Vec<f64> = (0..m)
        .map(|k| 3.0 * (std::f64::consts::TAU * k as f64 / m as f64).sin())
        .collect();
    (0..n)
        .map(|i| {
            slope += 0.02 * rng.gauss();
            level += slope + 0.3 * rng.gauss();
            cycle[i % m] += 0.15 * rng.gauss();
            level + cycle[i % m] + 0.5 * rng.gauss()
        })
        .collect()
}

/// The estimates must do at least as well as every point on a grid.
fn assert_beats_grid(y: &[f64], fit: &HoltWintersFit, steps: usize, trend: bool, seasonal: bool) {
    let axis = |on: bool| -> Vec<f64> {
        if on {
            (1..steps).map(|k| k as f64 / steps as f64).collect()
        } else {
            vec![0.0]
        }
    };
    for alpha in axis(true) {
        for &beta in &axis(trend) {
            for &gamma in &axis(seasonal) {
                // Zero would drop the component and change the starting
                // state, so the grid stays strictly inside (0, 1).
                let opts = HoltWintersOpts {
                    alpha,
                    beta,
                    gamma,
                    ..fit.opts.clone()
                };
                let sse = holt_winters(y, opts).unwrap().sse;
                assert!(
                    fit.sse <= sse * (1.0 + 1e-9),
                    "grid point ({alpha}, {beta}, {gamma}) has sse {sse}, below the fit's {}",
                    fit.sse
                );
            }
        }
    }
}

#[test]
fn auto_ses_matches_statsmodels() {
    let y = local_linear_trend(120, 0xD1B5_4A32_D192_ED03, 0.6, 0.0, 1.5);
    assert_relative_eq!(y[0], 12.684959133972413, max_relative = 1e-12);
    assert_relative_eq!(y[119], 49.54276010968101, max_relative = 1e-12);

    let fit = auto_holt_winters(&y, AutoHoltWintersOpts::ses()).unwrap();
    assert_relative_eq!(fit.opts.alpha, 0.531_141_886, epsilon = 1e-5);
    assert_relative_eq!(fit.sse, 525.072_206_298_716_1, max_relative = 1e-9);
    assert_eq!(fit.opts.beta, 0.0);
    assert_eq!(fit.opts.gamma, 0.0);
    assert_beats_grid(&y, &fit, 200, false, false);
}

#[test]
fn auto_holt_matches_statsmodels_and_scipy() {
    let y = local_linear_trend(150, 0x9E37_79B9_7F4A_7C15, 0.5, 0.05, 1.0);
    assert_relative_eq!(y[0], 8.83022783356921, max_relative = 1e-12);
    assert_relative_eq!(y[149], 32.28407906231655, max_relative = 1e-12);

    let fit = auto_holt_winters(&y, AutoHoltWintersOpts::holt()).unwrap();
    // statsmodels: 0.6050358013, 0.1990777183. scipy: 0.6050357800, 0.1990777305.
    assert_relative_eq!(fit.opts.alpha, 0.605_035_79, epsilon = 1e-5);
    assert_relative_eq!(fit.opts.beta, 0.199_077_72, epsilon = 1e-5);
    assert_relative_eq!(fit.sse, 310.184_038_794_897_4, max_relative = 1e-9);
    assert_beats_grid(&y, &fit, 50, true, false);
}

#[test]
fn auto_seasonal_matches_scipy() {
    let y = seasonal_series(144, 0x2545_F491_4F6C_DD1D, 12);
    assert_relative_eq!(y[0], 20.608382373210883, max_relative = 1e-12);
    assert_relative_eq!(y[143], 41.700065798923305, max_relative = 1e-12);

    let fit = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12)).unwrap();
    // scipy puts beta on the boundary at 0, where the minimum is
    // 113.33756874. Ours stops at the 0.0001 floor, just above it.
    assert_relative_eq!(fit.opts.alpha, 0.375_862_13, epsilon = 2e-3);
    assert_relative_eq!(fit.opts.gamma, 0.515_681_95, epsilon = 2e-3);
    assert!(fit.opts.beta <= 2e-4, "beta = {}", fit.opts.beta);
    assert!(fit.sse >= 113.337_568_74 * (1.0 - 1e-9));
    assert_relative_eq!(fit.sse, 113.337_568_74, max_relative = 1e-3);
    assert_beats_grid(&y, &fit, 12, true, true);
    assert_eq!(fit.forecast(24).len(), 24);
}

#[test]
fn auto_multiplicative_beats_grid() {
    let y: Vec<f64> = seasonal_series(96, 0xABCD_EF01_2345_6789, 4)
        .iter()
        .map(|v| (v / 10.0).exp())
        .collect();
    let opts = AutoHoltWintersOpts {
        mode: DecomposeMode::Multiplicative,
        ..AutoHoltWintersOpts::seasonal(4)
    };
    let fit = auto_holt_winters(&y, opts).unwrap();
    assert!(fit.sse.is_finite());
    assert_beats_grid(&y, &fit, 12, true, true);
}

#[test]
fn auto_result_is_the_plain_fit_at_the_estimates() {
    let y = seasonal_series(100, 42, 7);
    let fit = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(7)).unwrap();
    let plain = holt_winters(&y, fit.opts.clone()).unwrap();
    assert_eq!(fit.fitted, plain.fitted);
    assert_eq!(fit.forecast(10), plain.forecast(10));
    let sse: f64 = y.iter().zip(&fit.fitted).map(|(a, b)| (a - b) * (a - b)).sum();
    assert_relative_eq!(fit.sse, sse, max_relative = 1e-12);
    for p in [fit.opts.alpha, fit.opts.beta, fit.opts.gamma] {
        assert!((1e-4..=1.0 - 1e-4).contains(&p), "estimate {p} outside the bounds");
    }
}

#[test]
fn auto_estimates_sit_at_the_limits_when_the_data_wants_them() {
    // A random walk is best forecast by its last value: alpha -> 1.
    let mut rng = Rng(5);
    let mut level = 0.0;
    let walk: Vec<f64> = (0..400)
        .map(|_| {
            level += rng.gauss();
            level
        })
        .collect();
    let fit = auto_holt_winters(&walk, AutoHoltWintersOpts::ses()).unwrap();
    assert!(fit.opts.alpha > 0.9, "alpha = {}", fit.opts.alpha);

    // Noise around a fixed mean is best forecast by a long average: alpha -> 0.
    let noise: Vec<f64> = (0..400).map(|_| 50.0 + rng.gauss()).collect();
    let fit = auto_holt_winters(&noise, AutoHoltWintersOpts::ses()).unwrap();
    assert!(fit.opts.alpha < 0.1, "alpha = {}", fit.opts.alpha);
}

#[test]
fn auto_holds_given_parameters_fixed() {
    let y = seasonal_series(120, 9, 12);
    let opts = AutoHoltWintersOpts {
        alpha: Some(0.3),
        gamma: Some(1.0),
        ..AutoHoltWintersOpts::seasonal(12)
    };
    let fit = auto_holt_winters(&y, opts).unwrap();
    assert_eq!(fit.opts.alpha, 0.3);
    assert_eq!(fit.opts.gamma, 1.0);
    assert!(fit.opts.beta > 0.0 && fit.opts.beta < 1.0);
    let free = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12)).unwrap();
    assert!(free.sse <= fit.sse);

    // Everything fixed: nothing to estimate, same as the plain call.
    let opts = AutoHoltWintersOpts {
        alpha: Some(0.4),
        beta: Some(0.2),
        ..AutoHoltWintersOpts::holt()
    };
    let fit = auto_holt_winters(&y, opts).unwrap();
    let plain = holt_winters(
        &y,
        HoltWintersOpts {
            beta: 0.2,
            ..HoltWintersOpts::new(0.4)
        },
    )
    .unwrap();
    assert_eq!(fit.fitted, plain.fitted);

    // A component fixed at zero is left out.
    let opts = AutoHoltWintersOpts {
        beta: Some(0.0),
        ..AutoHoltWintersOpts::holt()
    };
    let fit = auto_holt_winters(&y, opts).unwrap();
    let ses = auto_holt_winters(&y, AutoHoltWintersOpts::ses()).unwrap();
    assert_eq!(fit.opts.beta, 0.0);
    assert_eq!(fit.fitted, ses.fitted);
}

#[test]
fn auto_does_not_depend_on_the_units_of_y() {
    let y = local_linear_trend(150, 77, 0.5, 0.05, 1.0);
    let base = auto_holt_winters(&y, AutoHoltWintersOpts::holt()).unwrap();
    for scale in [1e-6, 1e6] {
        let scaled: Vec<f64> = y.iter().map(|v| v * scale).collect();
        let fit = auto_holt_winters(&scaled, AutoHoltWintersOpts::holt()).unwrap();
        assert_relative_eq!(fit.opts.alpha, base.opts.alpha, epsilon = 1e-4);
        assert_relative_eq!(fit.opts.beta, base.opts.beta, epsilon = 1e-4);
    }
}

#[test]
fn auto_errors() {
    let ses = AutoHoltWintersOpts::ses;
    assert_eq!(
        auto_holt_winters(&[1.0, 2.0], ses()).unwrap_err(),
        HoltWintersError::SeriesTooShort { n: 2, min: 3 }
    );
    assert_eq!(
        auto_holt_winters(&[], ses()).unwrap_err(),
        HoltWintersError::SeriesTooShort { n: 0, min: 3 }
    );
    let y: Vec<f64> = (0..8).map(|i| i as f64).collect();
    assert_eq!(
        auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(4)).unwrap_err(),
        HoltWintersError::SeriesTooShort { n: 8, min: 9 }
    );
    assert_eq!(
        auto_holt_winters(&[1.0, f64::NAN, 3.0], ses()).unwrap_err(),
        HoltWintersError::NonFinite
    );
    let bad = AutoHoltWintersOpts {
        alpha: Some(1.5),
        ..ses()
    };
    assert_eq!(
        auto_holt_winters(&[1.0, 2.0, 3.0], bad).unwrap_err(),
        HoltWintersError::InvalidAlpha(1.5)
    );
    let bad = AutoHoltWintersOpts {
        beta: Some(-0.1),
        ..AutoHoltWintersOpts::holt()
    };
    assert_eq!(
        auto_holt_winters(&[1.0, 2.0, 3.0], bad).unwrap_err(),
        HoltWintersError::InvalidBeta(-0.1)
    );
    let mult = AutoHoltWintersOpts {
        mode: DecomposeMode::Multiplicative,
        ..AutoHoltWintersOpts::seasonal(2)
    };
    assert!(matches!(
        auto_holt_winters(&[1.0, 0.0, 2.0, 3.0, 4.0], mult).unwrap_err(),
        HoltWintersError::NonPositiveForMultiplicative { .. }
    ));

    // A constant series fits perfectly at any parameters.
    let fit = auto_holt_winters(&[4.0; 20], ses()).unwrap();
    assert_eq!(fit.sse, 0.0);
    assert_eq!(fit.forecast(3), vec![4.0; 3]);
}
