#![cfg(feature = "models")]

use gannet::{
    BacktestError, ForecastInputError, ForecastResult, LagRegressionOpts, TryForecaster, backtest,
    backtest_with_intervals, backtest_with_predictors, compare_models, lag_regression,
    lag_regression_with_predictors, metrics::mae, naive, splitters::SlidingWindowSplit,
};

fn series() -> (Vec<f64>, Vec<f64>) {
    let x: Vec<_> = (0..60).map(|i| f64::from(i * 17 % 13)).collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, v)| 1.5 * v + (i as f64 * 0.3).sin())
        .collect();
    (y, x)
}

#[test]
fn lag_backtests_match_independent_recursive_fits() {
    let (y, x) = series();
    let splits = SlidingWindowSplit::new(24, 4).with_gap(3).split(y.len());
    let opts = || {
        LagRegressionOpts::ar(2)
            .with_rolling_means(&[4])
            .with_ridge(0.2)
    };
    let plain = backtest(&y, splits.clone(), |train| lag_regression(train, opts())).unwrap();
    let intervals = backtest_with_intervals(&y, splits.clone(), 0.1, |train| {
        lag_regression(train, opts())
    })
    .unwrap();
    for (fold, bounds) in plain.folds.iter().zip(&intervals.folds) {
        let fit = lag_regression(&y[fold.split.train.clone()], opts()).unwrap();
        let expected = fit.forecast_with_intervals(7, 0.1).unwrap();
        assert_eq!(fold.forecast, expected.mean[3..]);
        assert_eq!(bounds.forecast, fold.forecast);
        assert_eq!(bounds.lower, expected.lower[3..]);
        assert_eq!(bounds.upper, expected.upper[3..]);
    }
    for alpha in [None, Some(0.1)] {
        let bt = backtest_with_predictors(&y, &[&x], splits.clone(), alpha, |train, cols| {
            lag_regression_with_predictors(train, cols, opts())
        })
        .unwrap();
        assert_eq!(bt.folds.len(), splits.len());
        for fold in bt.folds {
            let train = fold.split.train;
            let future = train.end..fold.split.test.end;
            let fit =
                lag_regression_with_predictors(&y[train.clone()], &[&x[train]], opts()).unwrap();
            let expected = fit
                .forecast_intervals_with_predictors(&[&x[future]], 0.1)
                .unwrap();
            assert_eq!(fold.forecast, expected.mean[3..]);
            if alpha.is_some() {
                assert_eq!(fold.lower, expected.lower[3..]);
                assert_eq!(fold.upper, expected.upper[3..]);
            } else {
                assert!(fold.lower.is_empty() && fold.upper.is_empty());
            }
        }
    }
}

#[test]
fn checked_lag_inputs_and_gap_errors() {
    let (y, mut x) = series();
    let fit = lag_regression_with_predictors(&y, &[&x], LagRegressionOpts::ar(1)).unwrap();
    assert_eq!(
        fit.forecast_checked(2, &[]),
        Err(ForecastInputError::ColumnCount {
            expected: 1,
            actual: 0
        })
    );
    assert_eq!(
        fit.forecast_checked(2, &[&[1.]]),
        Err(ForecastInputError::ColumnLength {
            column: 0,
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        fit.forecast_with_intervals_checked(2, &[&[1., 2.]], f64::NAN)
            .unwrap_err(),
        ForecastInputError::InvalidAlpha
    );
    assert!(fit.forecast_checked(0, &[&[]]).unwrap().is_empty());
    x[24] = f64::NAN;
    let splits = SlidingWindowSplit::new(24, 4).with_gap(3).split(y.len());
    for level in [None, Some(0.05)] {
        let out = backtest_with_predictors(&y, &[&x], splits.clone(), level, |train, cols| {
            lag_regression_with_predictors(train, cols, LagRegressionOpts::ar(1))
        });
        assert!(matches!(
            out,
            Err(BacktestError::Predictors(ForecastInputError::NonFinite {
                column: 0
            }))
        ));
    }
}

#[test]
fn compare_lag_candidates_and_mix_old_and_new_models() {
    let (y, _) = series();
    let folds = SlidingWindowSplit::new(24, 4).split(y.len());
    let comparison = compare_models(
        &y,
        &folds,
        &[1, 2],
        |&p, y| lag_regression(y, LagRegressionOpts::ar(p)).map_err(|e| e.to_string()),
        |_, fold| Ok(vec![mae(&fold.actual, &fold.forecast)]),
        false,
    )
    .unwrap();
    assert_eq!(comparison.scores.len(), 2);
    let fits: Vec<Box<dyn TryForecaster>> = vec![
        Box::new(naive(&y).unwrap()),
        Box::new(gannet::WorkflowFit::Search(comparison)),
    ];
    for fit in fits {
        assert_eq!(fit.forecast_checked(3, &[]).unwrap().len(), 3);
    }
}

#[test]
fn forecast_errors_stop_at_the_failing_fold() {
    struct Fails(bool);
    impl TryForecaster for Fails {
        fn forecast_checked(&self, n: usize, _: &[&[f64]]) -> Result<Vec<f64>, ForecastInputError> {
            if self.0 {
                Err(ForecastInputError::Workflow("failed".into()))
            } else {
                Ok(vec![0.; n])
            }
        }
        fn forecast_with_intervals_checked(
            &self,
            _: usize,
            _: &[&[f64]],
            _: f64,
        ) -> Result<ForecastResult, ForecastInputError> {
            Err(ForecastInputError::Workflow("intervals failed".into()))
        }
    }
    let (y, _) = series();
    let err = backtest_with_intervals(
        &y,
        SlidingWindowSplit::new(24, 4).split_iter(y.len()),
        0.1,
        |_| Ok::<Box<dyn TryForecaster>, ()>(Box::new(Fails(false))),
    )
    .unwrap_err();
    assert_eq!(
        err,
        BacktestError::Forecast {
            fold: 0,
            source: ForecastInputError::Workflow("intervals failed".into())
        }
    );
    let mut calls = 0;
    let result = backtest(
        &y,
        SlidingWindowSplit::new(24, 4).split_iter(y.len()),
        |_| {
            calls += 1;
            Ok::<_, ()>(Fails(calls == 2))
        },
    );
    assert_eq!(calls, 2);
    assert_eq!(
        result.unwrap_err(),
        BacktestError::Forecast {
            fold: 1,
            source: ForecastInputError::Workflow("failed".into())
        }
    );
}

#[test]
fn nonfinite_predictors_are_rejected_before_lag_trimming_or_splitting() {
    let (y, mut x) = series();
    x[0] = f64::NAN;
    assert_eq!(
        lag_regression_with_predictors(&y, &[&x], LagRegressionOpts::ar(2)).unwrap_err(),
        gannet::RegressionError::NonFinite
    );
    let splits = SlidingWindowSplit::new(24, 4).split(y.len());
    let run = backtest_with_predictors(&y, &[&y, &x], splits, None, |train, _| naive(train));
    assert!(matches!(
        run,
        Err(BacktestError::Predictors(ForecastInputError::NonFinite {
            column: 1
        }))
    ));
}
