//! Generated checks of public API contracts. Run with cargo test --test properties.
use gannet::metrics::{coverage, mae, rmse, smape};
use gannet::splitters::{ExpandingWindowSplit, SlidingWindowSplit};
use gannet::{DecomposeMode, MinMaxScaler, SeasonalDifferencer, StandardScaler, StlOpts, stl};
use proptest::prelude::*;
use proptest::test_runner::FileFailurePersistence;

// Small integers keep differencing exact, even after repeated integration.
fn series(lengths: std::ops::Range<usize>) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec((-1000i32..=1000).prop_map(f64::from), lengths)
}

proptest! {
    #![proptest_config(ProptestConfig {
        failure_persistence: Some(Box::new(FileFailurePersistence::WithSource("regressions"))),
        ..ProptestConfig::default()
    })]

    #[test]
    fn errors_are_symmetric_and_rmse_dominates_mae(
        pairs in prop::collection::vec((-1000i32..=1000, -1000i32..=1000), 1..100)
    ) {
        let (a, b): (Vec<_>, Vec<_>) = pairs.into_iter()
            .map(|(x, y)| (f64::from(x), f64::from(y))).unzip();
        prop_assert_eq!(mae(&a, &b), mae(&b, &a));
        prop_assert_eq!(rmse(&a, &b), rmse(&b, &a));
        prop_assert!(rmse(&a, &b) + 1e-10 >= mae(&a, &b));
        prop_assert_eq!(smape(&a, &a), 0.0);
    }

    #[test]
    fn finite_extremes_keep_percentage_and_coverage_in_range(
        a in any::<f64>(), b in any::<f64>()
    ) {
        prop_assume!(a.is_finite() && b.is_finite());
        let error = smape(&[a], &[b]);
        prop_assert!((0.0..=200.0).contains(&error));
        prop_assert_eq!(error, smape(&[b], &[a]));
        prop_assert_eq!(coverage(&[a], &[a.min(b)], &[a.max(b)]), 1.0);
    }

    #[test]
    fn fitted_scalers_restore_the_training_series(y in series(2..129)) {
        let standard = StandardScaler::fit(&y);
        let minmax = MinMaxScaler::fit(&y);
        for restored in [
            standard.inverse_transform(&standard.transform(&y)),
            minmax.inverse_transform(&minmax.transform(&y)),
        ] {
            prop_assert_eq!(restored.len(), y.len());
            for (actual, expected) in restored.iter().zip(&y) {
                prop_assert!((actual - expected).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn seasonal_differences_restore_history_and_future(
        y in series(60..128), period in 1usize..=12, order in 0usize..=3, horizon in 1usize..=24
    ) {
        let cutoff = y.len() - horizon;
        let diff = SeasonalDifferencer::fit(&y[..cutoff], period, order).unwrap();
        let z = diff.transform(&y);
        prop_assert_eq!(z.len(), y.len() - period * order);
        let (history, future) = z.split_at(z.len() - horizon);
        prop_assert_eq!(diff.inverse_transform(history), &y[..cutoff]);
        prop_assert_eq!(diff.inverse_forecast(future), &y[cutoff..]);
    }

    #[test]
    fn stl_components_reconstruct_each_observation(
        (period, samples) in (2u32..=24).prop_flat_map(|period| {
            (Just(period), series(2 * period as usize..145))
        }),
    ) {
        for mode in [DecomposeMode::Additive, DecomposeMode::Multiplicative] {
            let y = match mode {
                DecomposeMode::Additive => samples.clone(),
                // Multiplicative STL works on the log scale and needs positive data.
                DecomposeMode::Multiplicative => samples.iter().map(|x| (x / 500.0).exp()).collect(),
            };
            let d = stl(&y, StlOpts::new(period).with_mode(mode)).unwrap();
            prop_assert_eq!(d.trend.len(), y.len());
            prop_assert_eq!(d.seasonal.len(), y.len());
            prop_assert_eq!(d.residual.len(), y.len());
            for (i, &sample) in y.iter().enumerate() {
                let restored = match mode {
                    DecomposeMode::Additive => d.trend[i] + d.seasonal[i] + d.residual[i],
                    DecomposeMode::Multiplicative => d.trend[i] * d.seasonal[i] * d.residual[i],
                };
                prop_assert!((restored - sample).abs() <= 1e-10 * sample.abs().max(1.0),
                    "{:?}, period {}, index {}: {} vs {}", mode, period, i, restored, sample);
            }
        }
    }

    #[cfg(feature = "spectral")]
    #[test]
    fn real_fft_round_trip_preserves_length_and_samples(y in series(1..514)) {
        use gannet::stats::{irfft, rfft};
        let bins = rfft(&y);
        prop_assert_eq!(bins.len(), y.len() / 2 + 1);
        let restored = irfft(&bins, y.len());
        prop_assert_eq!(restored.len(), y.len());
        for (i, (&actual, &expected)) in restored.iter().zip(&y).enumerate() {
            prop_assert!((actual - expected).abs() < 1e-9,
                "length {}, index {}: {} vs {}", y.len(), i, actual, expected);
        }
    }

    #[test]
    fn window_splits_cover_every_complete_fold(
        n in 0usize..256, train in 1usize..64, horizon in 1usize..32,
        step in 1usize..32, gap in 0usize..20
    ) {
        let expanding = ExpandingWindowSplit::new(train, horizon).with_step(step).with_gap(gap);
        let sliding = SlidingWindowSplit::new(train, horizon).with_step(step).with_gap(gap);
        let count = n.checked_sub(train + gap + horizon).map_or(0, |extra| extra / step + 1);
        for (fixed, folds) in [(false, expanding.split(n)), (true, sliding.split(n))] {
            prop_assert_eq!(folds.len(), count);
            for (i, fold) in folds.iter().enumerate() {
                let end = train + i * step;
                prop_assert_eq!(fold.train.start, if fixed { i * step } else { 0 });
                prop_assert_eq!(fold.train.end, end);
                prop_assert_eq!(&fold.test, &(end + gap..end + gap + horizon));
                prop_assert!(fold.test.end <= n);
            }
        }
    }

    #[cfg(feature = "models")]
    #[test]
    fn lag_predictors_follow_the_training_permutation(
        future in prop::collection::vec((-10i32..=10, -10i32..=10), 1..20)
    ) {
        use gannet::{LagRegressionOpts, TryForecaster, lag_regression_with_predictors};
        let a: Vec<_> = (0..48).map(|i| f64::from(i % 5)).collect();
        let b: Vec<_> = (0..48).map(|i| f64::from(i % 7)).collect();
        let y: Vec<_> = (0..48).map(|i| 3. * a[i] - 2. * b[i] + (i as f64).sin()).collect();
        let fit = |x: &[&[f64]]| lag_regression_with_predictors(&y, x, LagRegressionOpts::ar(2)).unwrap();
        let (x, z): (Vec<_>, Vec<_>) = future.iter().map(|&(u, v)| (f64::from(u), f64::from(v))).unzip();
        let first = fit(&[&a, &b]).forecast_checked(x.len(), &[&x, &z]).unwrap();
        let second = fit(&[&b, &a]).forecast_checked(x.len(), &[&z, &x]).unwrap();
        for (left, right) in first.iter().zip(second) {
            prop_assert!((left - right).abs() < 1e-9);
        }
    }

    #[cfg(feature = "models")]
    #[test]
    fn seasonal_forecasts_repeat_and_intervals_nest(
        y in series(13..100), period in 1usize..=12, steps in 0usize..80
    ) {
        let fit = gannet::seasonal_naive(&y, period as u32).unwrap();
        let wide = fit.forecast_with_intervals(steps, 0.01);
        let narrow = fit.forecast_with_intervals(steps, 0.2);
        let expected: Vec<_> = y[y.len() - period..].iter().copied().cycle().take(steps).collect();
        prop_assert_eq!(fit.forecast(steps), expected.as_slice());
        for f in [&wide, &narrow] {
            prop_assert_eq!(&f.mean, &expected);
            prop_assert_eq!(f.lower.len(), steps);
            prop_assert_eq!(f.upper.len(), steps);
            prop_assert_eq!(f.variance.len(), steps);
        }
        for (i, &mean) in expected.iter().enumerate() {
            prop_assert!(wide.lower[i] <= narrow.lower[i] && narrow.lower[i] <= mean);
            prop_assert!(wide.upper[i] >= narrow.upper[i] && narrow.upper[i] >= mean);
            prop_assert!(wide.variance[i] >= 0.0 && wide.variance[i].is_finite());
            prop_assert_eq!(wide.variance[i], narrow.variance[i]);
        }
    }

    #[cfg(feature = "models")]
    #[test]
    fn drift_backtests_recover_a_line_across_gaps(
        slope in -30i32..=30, intercept in -100i32..=100, gap in 0usize..24,
        horizon in 1usize..16, step in 1usize..16
    ) {
        let y: Vec<_> = (0..64).map(|i| f64::from(intercept + slope * i)).collect();
        let cv = SlidingWindowSplit::new(12, horizon).with_gap(gap).with_step(step);
        let bt = gannet::backtest(&y, cv.split_iter(y.len()), gannet::drift).unwrap();
        prop_assert!(!bt.folds.is_empty());
        for fold in &bt.folds {
            prop_assert_eq!(&fold.forecast, &y[fold.split.test.clone()]);
        }
        let scores = bt.scores_by_lead(mae);
        prop_assert_eq!(scores.len(), horizon);
        for (index, score) in scores.into_iter().enumerate() {
            prop_assert_eq!(score, (gap + index + 1, 0.0));
        }
    }
}
