//! Unit tests for `gannet::models::seasonal::stl`.

#![cfg(feature = "models")]

use approx::assert_relative_eq;
use gannet::error::StlError;
use gannet::models::{stl, DecomposeMode, Missing, SeasonalWindow, StlOpts};

#[test]
fn pure_linear_trend_recovered_everywhere() {
    let n = 24usize;
    let period = 4u32;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let d = stl(&y, StlOpts::new(period)).unwrap();
    for i in 0..n {
        assert_relative_eq!(d.trend[i], i as f64, epsilon = 1e-9);
        assert_relative_eq!(d.seasonal[i], 0.0, epsilon = 1e-9);
        assert_relative_eq!(d.residual[i], 0.0, epsilon = 1e-9);
    }
}

#[test]
fn pure_seasonal_pattern_recovered_everywhere() {
    let period = 4u32;
    let pattern = [1.0, 2.0, 3.0, 2.0];
    let pattern_mean = pattern.iter().sum::<f64>() / pattern.len() as f64;
    let n = pattern.len() * 6;
    let y: Vec<f64> = (0..n).map(|i| pattern[i % pattern.len()]).collect();
    let d = stl(&y, StlOpts::new(period)).unwrap();
    for i in 0..n {
        assert_relative_eq!(d.trend[i], pattern_mean, epsilon = 1e-9);
        assert_relative_eq!(d.seasonal[i], pattern[i % 4] - pattern_mean, epsilon = 1e-9);
        assert_relative_eq!(d.residual[i], 0.0, epsilon = 1e-9);
    }
}

#[test]
fn additive_reconstruction_exact_everywhere() {
    let period = 4u32;
    let pattern = [1.0, 2.0, 3.0, 2.0];
    let n = 24usize;
    let y: Vec<f64> = (0..n).map(|i| i as f64 + pattern[i % 4]).collect();
    let d = stl(&y, StlOpts::new(period)).unwrap();
    for i in 0..n {
        let recon = d.trend[i] + d.seasonal[i] + d.residual[i];
        assert_relative_eq!(recon, y[i], epsilon = 1e-9);
    }
}

#[test]
fn multiplicative_reconstruction_exact_everywhere() {
    let period = 4u32;
    let pattern = [1.0, 2.0, 0.5, 1.5];
    let y: Vec<f64> = (0..24)
        .map(|i| (1.0 + 0.05 * i as f64) * pattern[i % 4])
        .collect();
    let d = stl(
        &y,
        StlOpts {
            mode: DecomposeMode::Multiplicative,
            ..StlOpts::new(period)
        },
    )
    .unwrap();
    for i in 0..y.len() {
        let recon = d.trend[i] * d.seasonal[i] * d.residual[i];
        assert_relative_eq!(recon, y[i], max_relative = 1e-9);
    }
}

#[test]
fn additive_seasonal_pattern_sums_to_zero() {
    let period = 4u32;
    let pattern = [1.0, 2.0, 3.0, 2.0];
    let n = pattern.len() * 6;
    let y: Vec<f64> = (0..n).map(|i| pattern[i % 4]).collect();
    let d = stl(&y, StlOpts::new(period)).unwrap();
    let inner: f64 = (8..12).map(|i| d.seasonal[i]).sum();
    assert_relative_eq!(inner, 0.0, epsilon = 1e-9);
}

#[test]
fn multiplicative_seasonal_pattern_products_to_one() {
    let period = 4u32;
    let pattern = [1.0, 2.0, 0.5, 1.5];
    let n = pattern.len() * 6;
    let y: Vec<f64> = (0..n).map(|i| pattern[i % 4]).collect();
    let d = stl(
        &y,
        StlOpts {
            mode: DecomposeMode::Multiplicative,
            ..StlOpts::new(period)
        },
    )
    .unwrap();
    let prod: f64 = (8..12).map(|i| d.seasonal[i]).product();
    assert_relative_eq!(prod, 1.0, max_relative = 1e-9);
}

#[test]
fn validation_paths() {
    let y = vec![1.0; 24];
    assert!(matches!(
        stl(&y, StlOpts::new(1)),
        Err(StlError::InvalidPeriod(1))
    ));
    assert!(matches!(
        stl(
            &y,
            StlOpts {
                seasonal_window: SeasonalWindow::Window(8),
                ..StlOpts::new(4)
            }
        ),
        Err(StlError::InvalidSeasonalWindow(8))
    ));
    assert!(matches!(
        stl(
            &y,
            StlOpts {
                trend_window: Some(10),
                ..StlOpts::new(4)
            }
        ),
        Err(StlError::InvalidTrendWindow(10))
    ));
    assert!(matches!(
        stl(
            &y,
            StlOpts {
                inner_iters: 0,
                ..StlOpts::new(4)
            }
        ),
        Err(StlError::InvalidInnerIters)
    ));
    let short = vec![1.0, 2.0, 3.0];
    assert!(matches!(
        stl(&short, StlOpts::new(4)),
        Err(StlError::SeriesTooShort { .. })
    ));
}

#[test]
fn multiplicative_rejects_non_positive() {
    let y = [1.0, 2.0, 0.0, 1.5].repeat(6);
    let err = stl(
        &y,
        StlOpts {
            mode: DecomposeMode::Multiplicative,
            ..StlOpts::new(4)
        },
    )
    .unwrap_err();
    assert!(matches!(err, StlError::NonPositiveForMultiplicative { .. }));
}

#[test]
fn rejects_non_finite() {
    let mut v = vec![1.0; 24];
    v[5] = f64::NAN;
    assert!(matches!(
        stl(&v, StlOpts::new(4)),
        Err(StlError::NonFinite)
    ));
}

// ── Jump-parameter tests ─────────────────────────────────────────────────

fn airpassengers_like(n: usize, period: usize) -> Vec<f64> {
    let mut state = 1u64;
    (0..n)
        .map(|i| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let noise = (state as f64 / u64::MAX as f64) - 0.5;
            let phase = 2.0 * std::f64::consts::PI * (i % period) as f64 / period as f64;
            100.0 + 0.5 * i as f64 + 30.0 * phase.sin() + 5.0 * noise
        })
        .collect()
}

#[test]
fn jump_one_matches_default() {
    let y = airpassengers_like(144, 12);
    let default = stl(&y, StlOpts::new(12)).unwrap();
    let explicit_one = stl(
        &y,
        StlOpts {
            seasonal_jump: 1,
            trend_jump:    1,
            low_pass_jump: 1,
            ..StlOpts::new(12)
        },
    )
    .unwrap();
    for i in 0..y.len() {
        assert_relative_eq!(default.trend[i],    explicit_one.trend[i],    epsilon = 1e-12);
        assert_relative_eq!(default.seasonal[i], explicit_one.seasonal[i], epsilon = 1e-12);
        assert_relative_eq!(default.residual[i], explicit_one.residual[i], epsilon = 1e-12);
    }
}

#[test]
fn jump_two_close_to_exact_and_reconstructs() {
    let y = airpassengers_like(144, 12);
    let exact = stl(&y, StlOpts::new(12)).unwrap();
    let jumped = stl(
        &y,
        StlOpts {
            seasonal_jump: 2,
            trend_jump:    2,
            low_pass_jump: 2,
            ..StlOpts::new(12)
        },
    )
    .unwrap();
    // Reconstruction identity still holds (T + S + R = y) regardless of jumps.
    for i in 0..y.len() {
        assert_relative_eq!(
            jumped.trend[i] + jumped.seasonal[i] + jumped.residual[i],
            y[i],
            epsilon = 1e-10
        );
    }
    // Jumped components should be close to exact — the linear interpolation
    // introduces error proportional to the curvature of the LOESS surface;
    // on a smooth seasonal pattern with period=12 the drift is small.
    for i in 0..y.len() {
        assert!(
            (jumped.trend[i] - exact.trend[i]).abs() < 3.0,
            "trend drift at i={i}: {} vs {}", jumped.trend[i], exact.trend[i]
        );
        assert!(
            (jumped.seasonal[i] - exact.seasonal[i]).abs() < 3.0,
            "seasonal drift at i={i}: {} vs {}", jumped.seasonal[i], exact.seasonal[i]
        );
    }
}

#[test]
fn zero_jumps_error() {
    let y = airpassengers_like(48, 4);
    assert!(matches!(
        stl(&y, StlOpts { seasonal_jump: 0, ..StlOpts::new(4) }),
        Err(StlError::InvalidJump { which: "seasonal" })
    ));
    assert!(matches!(
        stl(&y, StlOpts { trend_jump: 0, ..StlOpts::new(4) }),
        Err(StlError::InvalidJump { which: "trend" })
    ));
    assert!(matches!(
        stl(&y, StlOpts { low_pass_jump: 0, ..StlOpts::new(4) }),
        Err(StlError::InvalidJump { which: "low_pass" })
    ));
}

// ── Robust outer-loop tests ──────────────────────────────────────────────

#[test]
fn outer_iters_zero_matches_default() {
    // outer_iters = 0 must be bitwise-identical to the previous non-robust
    // behaviour (i.e. the default before this field existed).
    let y = airpassengers_like(144, 12);
    let default = stl(&y, StlOpts::new(12)).unwrap();
    let explicit = stl(
        &y,
        StlOpts { outer_iters: 0, ..StlOpts::new(12) },
    )
    .unwrap();
    for i in 0..y.len() {
        assert_relative_eq!(default.trend[i],    explicit.trend[i],    epsilon = 1e-12);
        assert_relative_eq!(default.seasonal[i], explicit.seasonal[i], epsilon = 1e-12);
        assert_relative_eq!(default.residual[i], explicit.residual[i], epsilon = 1e-12);
    }
}

#[test]
fn robust_outer_loop_downweights_outliers() {
    // Build a clean series, then inject extreme outliers at a few points.
    // The non-robust decomposition should be pulled toward the outliers
    // (large local residual + contaminated seasonal); the robust
    // decomposition should recover something much closer to clean.
    let n = 144;
    let period = 12;
    let mut y = airpassengers_like(n, period);
    let clean = y.clone();
    let outlier_indices = [30, 60, 90, 120];
    for &i in &outlier_indices {
        y[i] += 200.0; // ~10× the signal amplitude
    }

    let clean_d  = stl(&clean, StlOpts::new(period as u32)).unwrap();
    let nonrob_d = stl(&y,     StlOpts::new(period as u32)).unwrap();
    let robust_d = stl(
        &y,
        StlOpts { outer_iters: 15, ..StlOpts::new(period as u32) },
    )
    .unwrap();

    // Reconstruction holds either way.
    for i in 0..n {
        assert_relative_eq!(
            robust_d.trend[i] + robust_d.seasonal[i] + robust_d.residual[i],
            y[i],
            epsilon = 1e-10
        );
    }

    // Compare the trend recovered at non-outlier points. The robust trend
    // should be closer to the clean trend than the non-robust one.
    let mut rob_err = 0.0f64;
    let mut non_err = 0.0f64;
    for i in 0..n {
        if outlier_indices.contains(&i) {
            continue;
        }
        rob_err += (robust_d.trend[i] - clean_d.trend[i]).powi(2);
        non_err += (nonrob_d.trend[i] - clean_d.trend[i]).powi(2);
    }
    assert!(
        rob_err < non_err,
        "robust trend should be closer to clean trend; rob={rob_err} non={non_err}"
    );

    // At the outlier positions the robust residual should absorb most of
    // the contamination (the seasonal/trend should NOT be pulled toward
    // the outlier).
    for &i in &outlier_indices {
        assert!(
            robust_d.residual[i].abs() > 50.0,
            "robust residual at outlier i={i} should be large, got {}", robust_d.residual[i]
        );
    }
}

// ── Missing handling ─────────────────────────────────────────────────────

#[test]
fn missing_interpolate_fills_residual_nan() {
    let period = 12;
    let n = 144;
    let mut y = airpassengers_like(n, period);
    y[20] = f64::NAN;
    y[21] = f64::NAN;
    y[80] = f64::INFINITY;

    let opts = StlOpts {
        missing: Missing::Interpolate,
        ..StlOpts::new(period as u32)
    };
    let d = stl(&y, opts).unwrap();

    for i in 0..n {
        // STL produces finite trend/seasonal everywhere — even at imputed
        // positions, they're the model's estimates.
        assert!(d.trend[i].is_finite(), "trend at i={i} should be finite");
        assert!(d.seasonal[i].is_finite(), "seasonal at i={i} should be finite");
        let was_missing = !y[i].is_finite();
        if was_missing {
            assert!(d.residual[i].is_nan(), "residual at originally-missing i={i} should be NaN");
        } else {
            assert!(d.residual[i].is_finite(), "residual at i={i} should be finite");
            // Reconstruction holds at non-missing positions.
            assert_relative_eq!(
                d.trend[i] + d.seasonal[i] + d.residual[i],
                y[i],
                epsilon = 1e-10
            );
        }
    }
}

#[test]
fn missing_error_still_default() {
    let mut y = airpassengers_like(48, 4);
    y[10] = f64::NAN;
    assert!(matches!(stl(&y, StlOpts::new(4)), Err(StlError::NonFinite)));
}

#[test]
fn missing_interpolate_all_nan_errors() {
    let y = vec![f64::NAN; 48];
    let opts = StlOpts {
        missing: Missing::Interpolate,
        ..StlOpts::new(4)
    };
    assert!(matches!(stl(&y, opts), Err(StlError::NonFinite)));
}

// ── Periodic seasonal ────────────────────────────────────────────────────

#[test]
fn periodic_seasonal_repeats_exactly() {
    // Build a series with a stationary seasonal pattern + linear trend +
    // noise. SeasonalWindow::Periodic should produce a seasonal component
    // that's identical across every cycle.
    let period: u32 = 12;
    let n = 144usize;
    let y = airpassengers_like(n, period as usize);

    let d = stl(
        &y,
        StlOpts {
            seasonal_window: SeasonalWindow::Periodic,
            ..StlOpts::new(period)
        },
    )
    .unwrap();

    // The seasonal value at phase p should be the same in every cycle.
    for phase in 0..(period as usize) {
        let first = d.seasonal[phase];
        for cycle in 1..(n / period as usize) {
            let i = phase + cycle * period as usize;
            assert_relative_eq!(d.seasonal[i], first, epsilon = 1e-10);
        }
    }

    // Reconstruction still holds.
    for i in 0..n {
        assert_relative_eq!(
            d.trend[i] + d.seasonal[i] + d.residual[i],
            y[i],
            epsilon = 1e-10
        );
    }
}

#[test]
fn periodic_default_trend_window_is_finite() {
    // With Periodic seasonal, the trend-window auto-formula takes the
    // n_s -> infinity limit (= next_odd(1.5 * period)). Should produce
    // a sensible decomposition rather than panicking or NaN-ing out.
    let y = airpassengers_like(96, 12);
    let d = stl(
        &y,
        StlOpts {
            seasonal_window: SeasonalWindow::Periodic,
            ..StlOpts::new(12)
        },
    )
    .unwrap();
    for i in 0..y.len() {
        assert!(d.trend[i].is_finite() && d.seasonal[i].is_finite() && d.residual[i].is_finite());
    }
}
