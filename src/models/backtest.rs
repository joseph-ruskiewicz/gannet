//! Backtesting: refit a model on each cross-validation fold and
//! collect its forecasts next to what happened.
//!
//! [`backtest`] joins the three pieces the crate already has. A
//! [splitter](crate::splitters) says where each fold trains and tests,
//! a closure fits any [`TryForecaster`] on the training part, and the
//! [metrics](crate::metrics) score the result.
//!
//! ```
//! use gannet::metrics::mae;
//! use gannet::models::backtest::backtest;
//! use gannet::models::drift;
//! use gannet::splitters::ExpandingWindowSplit;
//!
//! let y: Vec<f64> = (0..40).map(|t| 10.0 + 0.5 * t as f64).collect();
//! let folds = ExpandingWindowSplit::new(20, 5).split_iter(y.len());
//! let bt = backtest(&y, folds, drift).unwrap();
//!
//! assert_eq!(bt.folds.len(), 4);
//! assert!(bt.mean_score(mae) < 1e-9); // drift is exact on a line
//! ```

use crate::models::forecaster::{
    ForecastInputError, TryForecaster, validate_alpha, validate_columns,
};
use crate::splitters::Split;
use std::collections::BTreeMap;

/// A model fit failed or the backtest inputs were invalid.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum BacktestError<E> {
    /// Ranges must be nonempty, ordered, disjoint and within the series.
    #[error(
        "fold {fold}: expected nonempty training and test ranges in time order within {len} observations, got {split:?}"
    )]
    InvalidSplit {
        /// Zero-based fold index.
        fold: usize,
        /// Ranges supplied by the caller.
        split: Split,
        /// Length of the input series.
        len: usize,
    },
    /// A forecaster returned the wrong number of values.
    #[error("fold {fold}: expected {expected} values for {field} including the gap, got {actual}")]
    ForecastLength {
        /// Zero-based fold index.
        fold: usize,
        /// Point forecast or interval field with the wrong length.
        field: &'static str,
        /// Number of steps from the training cutoff through the test end.
        expected: usize,
        /// Number of values returned by the model.
        actual: usize,
    },
    /// The requested interval has an invalid tail probability.
    #[error("alpha must be strictly between 0 and 1")]
    InvalidAlpha,
    /// Error returned by the fitting closure.
    #[error("{0}")]
    Fit(E),
    /// The fitted model failed to generate a forecast.
    #[error("fold {fold}: forecast failed: {source}")]
    Forecast {
        /// Zero-based index of the failed fold.
        fold: usize,
        /// Failure reported by the model.
        source: ForecastInputError,
    },
    /// Predictor validation error from the input data or fitted model.
    #[error(transparent)]
    Predictors(ForecastInputError),
}

impl<E> From<ForecastInputError> for BacktestError<E> {
    fn from(error: ForecastInputError) -> Self {
        match error {
            ForecastInputError::InvalidAlpha => Self::InvalidAlpha,
            other => Self::Predictors(other),
        }
    }
}

/// One fold of a [`Backtest`].
#[derive(Debug, Clone, PartialEq)]
pub struct BacktestFold {
    /// Where the fold trained and tested.
    pub split: Split,
    /// The observed test values, `y[split.test]`.
    pub actual: Vec<f64>,
    /// The model's forecasts for the same periods.
    pub forecast: Vec<f64>,
    /// Lower interval bounds. Empty unless the backtest was run by
    /// [`backtest_with_intervals`].
    pub lower: Vec<f64>,
    /// Upper interval bounds. Empty unless the backtest was run by
    /// [`backtest_with_intervals`].
    pub upper: Vec<f64>,
}

/// The forecasts of every fold, from [`backtest`] or
/// [`backtest_with_intervals`].
#[derive(Debug, Clone, PartialEq)]
pub struct Backtest {
    /// One entry per fold, in the order the splitter produced them.
    pub folds: Vec<BacktestFold>,
    /// The `alpha` the intervals were built with, if any.
    pub alpha: Option<f64>,
}

impl Backtest {
    /// Score each fold with a metric that takes `(actual, forecast)`,
    /// such as [`mae`](crate::metrics::mae) or
    /// [`rmse`](crate::metrics::rmse). For a metric with more
    /// arguments, pass a closure.
    pub fn scores(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Vec<f64> {
        self.folds
            .iter()
            .map(|f| metric(&f.actual, &f.forecast))
            .collect()
    }

    /// The mean of [`scores`](Self::scores) across folds. `NaN` if
    /// there are no folds.
    pub fn mean_score(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> f64 {
        self.folds
            .iter()
            .map(|f| metric(&f.actual, &f.forecast))
            .sum::<f64>()
            / self.folds.len() as f64
    }

    /// Score by position within the test window. For forecast leads that include
    /// the gap, use [`Self::scores_by_lead`].
    /// Entry `h` scores every fold's forecast for its `h + 1`-th test
    /// period, which shows how accuracy falls off with the horizon.
    /// Folds with a shorter test range don't contribute past their end.
    pub fn scores_by_horizon(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Vec<f64> {
        self.score_positions(|_, actual, forecast| metric(actual, forecast))
    }

    fn score_positions<T>(&self, mut score: impl FnMut(usize, &[f64], &[f64]) -> T) -> Vec<T> {
        let longest = self.folds.iter().map(|f| f.actual.len()).max().unwrap_or(0);
        let mut actual = Vec::with_capacity(self.folds.len());
        let mut forecast = Vec::with_capacity(self.folds.len());
        (0..longest)
            .map(|h| {
                actual.clear();
                forecast.clear();
                for f in &self.folds {
                    if h < f.actual.len() {
                        actual.push(f.actual[h]);
                        forecast.push(f.forecast[h]);
                    }
                }
                score(h, &actual, &forecast)
            })
            .collect()
    }

    /// Pool forecasts at the same distance from the end of training.
    /// Returns observed (one-based lead, score) pairs in ascending lead order.
    pub fn scores_by_lead(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Vec<(usize, f64)> {
        // With a fixed gap each lead corresponds to one test position.
        let gap = |f: &BacktestFold| f.split.test.start - f.split.train.end;
        if let Some(first) = self.folds.first() {
            let offset = gap(first);
            if self.folds.iter().all(|f| gap(f) == offset) {
                return self.score_positions(|h, actual, forecast| {
                    (offset + h + 1, metric(actual, forecast))
                });
            }
        }
        let mut buckets = BTreeMap::<usize, (Vec<f64>, Vec<f64>)>::new();
        for fold in &self.folds {
            let first = fold.split.test.start - fold.split.train.end + 1;
            for (i, (&actual, &forecast)) in fold.actual.iter().zip(&fold.forecast).enumerate() {
                let (actuals, forecasts) = buckets.entry(first + i).or_default();
                actuals.push(actual);
                forecasts.push(forecast);
            }
        }
        buckets
            .into_iter()
            .map(|(lead, (actual, forecast))| (lead, metric(&actual, &forecast)))
            .collect()
    }

    /// Share of all test observations that fell inside their interval,
    /// pooled across folds. `NaN` unless the backtest was run by
    /// [`backtest_with_intervals`].
    pub fn coverage(&self) -> f64 {
        if self.alpha.is_none() {
            return f64::NAN;
        }
        let mut count = 0;
        let mut hits = 0;
        for fold in &self.folds {
            let Some(n) = crate::metrics::coverage_hits(&fold.actual, &fold.lower, &fold.upper)
            else {
                return f64::NAN;
            };
            hits += n;
            count += fold.actual.len();
        }
        hits as f64 / count as f64
    }

    /// Winkler score of the intervals, pooled across folds. `NaN`
    /// unless the backtest was run by [`backtest_with_intervals`].
    pub fn winkler_score(&self) -> f64 {
        let Some(alpha) = self.alpha else {
            return f64::NAN;
        };
        if !(0.0 < alpha && alpha < 1.0) {
            return f64::NAN;
        }
        // Preserve the pooled metric's eight-lane summation order even
        // when folds have different lengths.
        let fine = 2.0 / alpha;
        let n = self.folds.iter().map(|f| f.actual.len()).sum::<usize>();
        let mut losses = Vec::with_capacity(n);
        for f in &self.folds {
            assert_eq!(f.actual.len(), f.lower.len());
            assert_eq!(f.actual.len(), f.upper.len());
            losses.extend(
                f.actual
                    .iter()
                    .zip(&f.lower)
                    .zip(&f.upper)
                    .map(|((&a, &l), &u)| crate::metrics::winkler_loss(a, l, u, fine)),
            );
        }
        crate::linalg::sum_map(&losses, |x| x) / n as f64
    }
}

/// Refit a model on each fold and forecast its test range.
///
/// For each [`Split`], `fit_model` is called with the training slice
/// and its fitted model forecasts through the end of the test range.
/// When the splitter has a gap, the forecasts for the gap periods are
/// made and thrown away, so every kept forecast is a true
/// `gap + 1 ..= gap + horizon` steps ahead.
///
/// `splits` is anything that yields `Split`s: `split_iter(n)` or
/// `split(n)` from a splitter, or a hand-built `Vec`. `fit_model` is a
/// function or closure, such as `drift` or
/// `|train| arima(train, opts.clone())`.
///
/// # Errors
///
/// Returns [`BacktestError::Fit`] if fitting fails, or [`BacktestError::Predictors`]
/// if the fit needs external predictors. Use [`backtest_with_predictors`] to supply them.
/// Each fold must satisfy `train.start < train.end <= test.start < test.end <= y.len()`
/// or the run returns [`BacktestError::InvalidSplit`] before fitting that fold.
/// [`BacktestError::ForecastLength`] reports short or long forecasts, including
/// any interval field whose length differs from the gap plus the test length.
pub fn backtest<F, E, M>(
    y: &[f64],
    splits: impl IntoIterator<Item = Split>,
    mut fit_model: M,
) -> Result<Backtest, BacktestError<E>>
where
    F: TryForecaster,
    M: FnMut(&[f64]) -> Result<F, E>,
{
    backtest_with_predictors(y, &[], splits, None, |train, _| fit_model(train))
}

/// Like [`backtest`], and also keep each fold's `(1 − alpha)`
/// prediction intervals, so [`Backtest::coverage`] and
/// [`Backtest::winkler_score`] can check them.
/// Returns [`BacktestError::InvalidAlpha`] unless `0 < alpha < 1`.
pub fn backtest_with_intervals<F, E, M>(
    y: &[f64],
    splits: impl IntoIterator<Item = Split>,
    alpha: f64,
    mut fit_model: M,
) -> Result<Backtest, BacktestError<E>>
where
    F: TryForecaster,
    M: FnMut(&[f64]) -> Result<F, E>,
{
    backtest_with_predictors(y, &[], splits, Some(alpha), |train, _| fit_model(train))
}

/// Backtest using finite predictor columns aligned with `y`. Training receives only
/// the training rows. Forecasting receives rows from the training cutoff
/// through the test end, including the gap. Only pass predictors that would
/// have been known at each cutoff. Set `alpha` strictly between 0 and 1 to request intervals.
///
/// ```
/// use gannet::{lag_regression_with_predictors, backtest_with_predictors, LagRegressionOpts};
/// use gannet::splitters::SlidingWindowSplit;
///
/// let x: Vec<_> = (0..48).map(|i| f64::from(i % 7)).collect();
/// let y: Vec<_> = x.iter().enumerate().map(|(i, v)| 2.0 * v + (i as f64).sin()).collect();
/// let folds = SlidingWindowSplit::new(24, 4).with_gap(2).split_iter(y.len());
/// let bt = backtest_with_predictors(&y, &[&x], folds, Some(0.05), |train, cols| {
///     lag_regression_with_predictors(train, cols, LagRegressionOpts::ar(2))
/// }).unwrap();
/// assert_eq!(bt.folds[0].lower.len(), 4);
/// ```
///
/// Fixed-order ARIMA uses the same predictor layout.
///
/// ```
/// use gannet::{arima_with_predictors, backtest_with_predictors, ArimaOpts};
/// use gannet::splitters::SlidingWindowSplit;
/// use gannet::metrics::mae;
///
/// let x: Vec<_> = (0..48).map(|i| (i % 7) as f64).collect();
/// let y: Vec<_> = x.iter().enumerate().map(|(i, v)| 2.0*v + (i%3) as f64 * 0.1).collect();
/// let folds = SlidingWindowSplit::new(24, 4).with_gap(2).split_iter(y.len());
/// let bt = backtest_with_predictors(&y, &[&x], folds, Some(0.05), |train, predictors| {
///     arima_with_predictors(train, predictors, ArimaOpts::new(0, 0, 0))
/// })?;
/// assert_eq!(bt.scores_by_lead(mae)[0].0, 3);
/// # Ok::<(), gannet::BacktestError<gannet::ArimaError>>(())
/// ```
pub fn backtest_with_predictors<F, E, M>(
    y: &[f64],
    predictors: &[&[f64]],
    splits: impl IntoIterator<Item = Split>,
    alpha: Option<f64>,
    mut fit_model: M,
) -> Result<Backtest, BacktestError<E>>
where
    F: TryForecaster,
    M: FnMut(&[f64], &[&[f64]]) -> Result<F, E>,
{
    if let Some(alpha) = alpha {
        validate_alpha(alpha)?;
    }
    validate_columns(predictors, y.len()).map_err(ForecastInputError::from)?;
    let splits = splits.into_iter();
    // A custom iterator can be unbounded or fail on its first split.
    let mut folds = Vec::with_capacity(splits.size_hint().0.min(4096));
    let mut columns = Vec::with_capacity(predictors.len());
    for (fold, split) in splits.enumerate() {
        if split.train.is_empty()
            || split.test.is_empty()
            || split.train.end > split.test.start
            || split.test.end > y.len()
        {
            return Err(BacktestError::InvalidSplit {
                fold,
                split,
                len: y.len(),
            });
        }
        let (train, actual) = split.slices(y);
        columns.clear();
        columns.extend(predictors.iter().map(|col| &col[split.train.clone()]));
        let model = fit_model(train, &columns).map_err(BacktestError::Fit)?;
        columns.clear();
        columns.extend(
            predictors
                .iter()
                .map(|col| &col[split.train.end..split.test.end]),
        );
        let skip = split.test.start - split.train.end;
        let steps = split.test.end - split.train.end;
        let check_length = |field, actual| {
            if actual != steps {
                return Err(BacktestError::ForecastLength {
                    fold,
                    field,
                    expected: steps,
                    actual,
                });
            }
            Ok(())
        };
        let forecast_error = |source| match source {
            ForecastInputError::Workflow(_) => BacktestError::Forecast { fold, source },
            other => other.into(),
        };
        // Move exact-sized outputs directly into the fold. Copy trimmed
        // slices so a large gap or model workspace isn't retained per fold.
        let keep = |values: Vec<f64>| {
            if skip == 0 && values.capacity() == values.len() {
                values
            } else {
                values[skip..].to_vec()
            }
        };
        let (actual, forecast, lower, upper) = match alpha {
            None => {
                let forecast = model
                    .forecast_checked(steps, &columns)
                    .map_err(forecast_error)?;
                check_length("forecast", forecast.len())?;
                (actual.to_vec(), keep(forecast), Vec::new(), Vec::new())
            }
            Some(alpha) => {
                let f = model
                    .forecast_with_intervals_checked(steps, &columns, alpha)
                    .map_err(forecast_error)?;
                check_length("mean", f.mean.len())?;
                check_length("variance", f.variance.len())?;
                check_length("lower", f.lower.len())?;
                check_length("upper", f.upper.len())?;
                // BacktestFold does not store variance. Reuse its buffer
                // for the observations when the sizes match.
                let observed = if f.variance.capacity() == actual.len() {
                    let mut buffer = f.variance;
                    buffer.copy_from_slice(actual);
                    buffer
                } else {
                    actual.to_vec()
                };
                (observed, keep(f.mean), keep(f.lower), keep(f.upper))
            }
        };
        folds.push(BacktestFold {
            actual,
            split,
            forecast,
            lower,
            upper,
        });
    }
    Ok(Backtest { folds, alpha })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Forecaster;
    use crate::metrics::{mae, rmse};
    use crate::models::baselines::{drift, naive};
    use crate::splitters::{ExpandingWindowSplit, SlidingWindowSplit};
    use std::convert::Infallible;

    fn line(n: usize) -> Vec<f64> {
        (0..n).map(|t| 10.0 + 0.5 * t as f64).collect()
    }

    fn wiggly(n: usize) -> Vec<f64> {
        (0..n)
            .map(|t| 20.0 + 0.1 * t as f64 + ((t * 37 % 11) as f64 - 5.0))
            .collect()
    }

    #[test]
    fn invalid_splits_stop_before_fitting_the_bad_fold() {
        let y = line(8);
        let valid = Split {
            train: 0..3,
            test: 3..5,
        };
        let reversed = std::ops::Range { start: 4, end: 2 };
        for (train, test) in [
            (0..4, 3..6),
            (0..4, 5..9),
            (2..2, 3..6),
            (0..3, 4..4),
            (reversed.clone(), 5..7),
            (0..2, reversed),
            (0..usize::MAX, 6..8),
        ] {
            let split = Split { train, test };
            let mut fits = 0;
            let err = backtest(&y, [valid.clone(), split.clone()], |train| {
                fits += 1;
                naive(train)
            })
            .unwrap_err();
            assert_eq!(fits, 1);
            assert_eq!(
                err,
                BacktestError::InvalidSplit {
                    fold: 1,
                    split,
                    len: y.len()
                }
            );
        }
    }

    struct WrongLength {
        field: &'static str,
        len: usize,
    }

    impl Forecaster for WrongLength {
        fn forecast(&self, _: usize) -> Vec<f64> {
            vec![0.0; self.len]
        }

        fn forecast_with_intervals(&self, steps: usize, _: f64) -> crate::ForecastResult {
            let values = |name| vec![0.0; if self.field == name { self.len } else { steps }];
            crate::ForecastResult {
                mean: values("mean"),
                variance: values("variance"),
                lower: values("lower"),
                upper: values("upper"),
            }
        }
    }

    #[test]
    fn forecast_lengths_include_the_gap_and_all_interval_fields() {
        let y = line(8);
        let split = Split {
            train: 0..3,
            test: 6..8,
        };
        for field in ["forecast", "mean", "variance", "lower", "upper"] {
            for len in [2, 4, 6] {
                let fit = |_: &[f64]| Ok::<_, Infallible>(WrongLength { field, len });
                let result = if field == "forecast" {
                    backtest(&y, [split.clone()], fit)
                } else {
                    backtest_with_intervals(&y, [split.clone()], 0.05, fit)
                };
                assert_eq!(
                    result.unwrap_err(),
                    BacktestError::ForecastLength {
                        fold: 0,
                        field,
                        expected: 5,
                        actual: len
                    }
                );
            }
        }
    }

    #[test]
    fn invalid_alpha_is_rejected_even_without_folds() {
        assert_eq!(
            backtest_with_intervals(&[], [], 1.5, naive).unwrap_err(),
            BacktestError::InvalidAlpha
        );
    }

    #[test]
    fn arimax_backtest_checks_future_inputs_and_keeps_the_correct_rows() {
        use crate::{ArimaOpts, arima_with_predictors};
        let x: Vec<_> = (0..80).map(|i| ((i * 17) % 23) as f64).collect();
        let y: Vec<_> = x
            .iter()
            .enumerate()
            .map(|(i, v)| 10.0 + 2.0 * v + (i % 3) as f64 / 10.0)
            .collect();
        let opts = ArimaOpts::new(0, 0, 0);
        let fold = Split {
            train: 5..45,
            test: 48..53,
        };
        let model = arima_with_predictors(&y[5..45], &[&x[5..45]], opts).unwrap();
        let wanted = model
            .try_forecast_with_intervals(8, &[&x[45..53]], 0.1)
            .unwrap();

        for alpha in [None, Some(0.1)] {
            let result =
                backtest_with_predictors(&y, &[&x], [fold.clone()], alpha, |train, cols| {
                    assert_eq!(cols[0], &x[5..45]);
                    arima_with_predictors(train, cols, opts)
                })
                .unwrap();
            assert_eq!(result.folds[0].forecast, wanted.mean[3..]);
            if alpha.is_some() {
                assert_eq!(result.folds[0].lower, wanted.lower[3..]);
                assert_eq!(result.folds[0].upper, wanted.upper[3..]);
            }
        }
        let boxed = |train: &[f64]| {
            arima_with_predictors(train, &[&x[5..45]], opts)
                .map(|f| Box::new(f) as Box<dyn Forecaster>)
        };
        for error in [
            backtest(&y, [fold.clone()], boxed).unwrap_err(),
            backtest_with_intervals(&y, [fold.clone()], 0.1, boxed).unwrap_err(),
        ] {
            assert_eq!(
                error,
                BacktestError::Predictors(ForecastInputError::ColumnCount {
                    expected: 1,
                    actual: 0
                })
            );
        }
        let mut bad = x.clone();
        bad[45] = f64::INFINITY; // A gap row still needs valid predictors.
        assert!(matches!(
            backtest_with_predictors(&y, &[&bad], [fold.clone()], None, |train, cols| {
                arima_with_predictors(train, cols, opts)
            }),
            Err(BacktestError::Predictors(ForecastInputError::NonFinite {
                column: 0
            }))
        ));
        assert!(matches!(
            backtest_with_predictors(&y, &[&x[1..]], [fold], None, |train, cols| {
                arima_with_predictors(train, cols, opts)
            }),
            Err(BacktestError::Predictors(
                ForecastInputError::ColumnLength {
                    expected: 80,
                    actual: 79,
                    ..
                }
            ))
        ));
    }

    #[test]
    fn score_by_lead_pools_different_test_positions() {
        let y = line(20);
        let splits = [
            Split {
                train: 0..8,
                test: 8..12,
            },
            Split {
                train: 0..9,
                test: 12..14,
            },
        ];
        let bt = backtest(&y, splits, naive).unwrap();
        let scores = bt.scores_by_lead(|actual, forecast| {
            assert_eq!(actual.len(), forecast.len());
            actual.iter().sum::<f64>()
        });
        assert_eq!(
            scores,
            [
                (1, y[8]),
                (2, y[9]),
                (3, y[10]),
                (4, y[11] + y[12]),
                (5, y[13])
            ]
        );
    }

    #[test]
    fn folds_line_up_with_the_splitter() {
        let y = wiggly(40);
        let splitter = ExpandingWindowSplit::new(20, 5);
        let bt = backtest(&y, splitter.split_iter(y.len()), naive).unwrap();
        let splits = splitter.split(y.len());
        assert_eq!(bt.folds.len(), splits.len());
        assert_eq!(bt.alpha, None);
        for (fold, split) in bt.folds.iter().zip(&splits) {
            assert_eq!(&fold.split, split);
            assert_eq!(fold.actual, &y[split.test.clone()]);
            // Naive repeats the last training value.
            assert_eq!(fold.forecast, vec![y[split.train.end - 1]; 5]);
            assert!(fold.lower.is_empty() && fold.upper.is_empty());
        }
    }

    #[test]
    fn scores_match_the_metrics_called_by_hand() {
        let y = wiggly(48);
        let folds = SlidingWindowSplit::new(24, 6).split(y.len());
        let bt = backtest(&y, folds, drift).unwrap();
        let scores = bt.scores(mae);
        assert_eq!(scores.len(), 4);
        for (score, fold) in scores.iter().zip(&bt.folds) {
            assert_eq!(*score, mae(&fold.actual, &fold.forecast));
        }
        assert!((bt.mean_score(mae) - scores.iter().sum::<f64>() / 4.0).abs() < 1e-15);
        assert!(bt.mean_score(rmse) >= bt.mean_score(mae));
    }

    #[test]
    fn a_gap_skips_the_embargoed_steps() {
        // On a line, drift is exact at any lead, so the kept forecasts
        // must be the ones for the test range, not the gap.
        let y = line(40);
        let folds = ExpandingWindowSplit::new(20, 4).with_gap(3).split(y.len());
        assert_eq!(folds[0].test.start, 23);
        let bt = backtest(&y, folds, drift).unwrap();
        for fold in &bt.folds {
            assert_eq!(fold.forecast.len(), 4);
            for (f, a) in fold.forecast.iter().zip(&fold.actual) {
                assert!((f - a).abs() < 1e-9);
            }
        }
        // Naive can't follow the slope: its error grows with the gap.
        let near = backtest(&y, ExpandingWindowSplit::new(20, 4).split(40), naive).unwrap();
        let far = backtest(
            &y,
            ExpandingWindowSplit::new(20, 4).with_gap(3).split(40),
            naive,
        )
        .unwrap();
        assert!((far.mean_score(mae) - near.mean_score(mae) - 1.5).abs() < 1e-9);
    }

    #[test]
    fn scores_by_horizon_pool_across_folds() {
        let y = line(40);
        let bt = backtest(&y, ExpandingWindowSplit::new(20, 5).split(40), naive).unwrap();
        // Naive on a slope of 0.5 misses by 0.5 per step ahead.
        let by_h = bt.scores_by_horizon(mae);
        assert_eq!(by_h.len(), 5);
        for (h, score) in by_h.iter().enumerate() {
            assert!((score - 0.5 * (h + 1) as f64).abs() < 1e-9);
        }
    }

    #[test]
    fn pooled_scores_match_flat_metrics_across_unequal_windows() {
        let y = wiggly(65);
        for gap in [0, 3, 17] {
            let folds = [5, 1, 8, 13].into_iter().enumerate().map(|(i, len)| {
                let end = 20 + i;
                Split {
                    train: i..end,
                    test: end + gap..end + gap + len,
                }
            });
            let mut bt = backtest_with_intervals(&y, folds, 0.13, naive).unwrap();
            let mut actual = Vec::new();
            let mut lower = Vec::new();
            let mut upper = Vec::new();
            for fold in &bt.folds {
                let expected = naive(&y[fold.split.train.clone()])
                    .unwrap()
                    .forecast_with_intervals(gap + fold.actual.len(), 0.13);
                assert_eq!(fold.actual, y[fold.split.test.clone()]);
                assert_eq!(fold.forecast, expected.mean[gap..]);
                assert_eq!(fold.lower, expected.lower[gap..]);
                assert_eq!(fold.upper, expected.upper[gap..]);
                actual.extend_from_slice(&fold.actual);
                lower.extend_from_slice(&fold.lower);
                upper.extend_from_slice(&fold.upper);
            }
            assert_eq!(
                bt.coverage(),
                crate::metrics::coverage(&actual, &lower, &upper)
            );
            assert_eq!(
                bt.winkler_score(),
                crate::metrics::winkler_score(&actual, &lower, &upper, 0.13)
            );
            let horizon = bt.scores_by_horizon(mae);
            let leads = bt.scores_by_lead(mae);
            assert_eq!(horizon.len(), 13);
            for h in 0..13 {
                let (a, f): (Vec<_>, Vec<_>) = bt
                    .folds
                    .iter()
                    .filter(|fold| h < fold.actual.len())
                    .map(|fold| (fold.actual[h], fold.forecast[h]))
                    .unzip();
                assert_eq!(horizon[h], mae(&a, &f));
                assert_eq!(leads[h], (gap + h + 1, horizon[h]));
            }
            bt.folds[1].actual[0] = f64::NAN;
            assert!(bt.coverage().is_nan());
            assert!(bt.winkler_score().is_nan());
        }
    }

    #[test]
    fn intervals_are_kept_and_scored() {
        let y = wiggly(60);
        let folds = ExpandingWindowSplit::new(30, 5).split(y.len());
        let bt = backtest_with_intervals(&y, folds.clone(), 0.2, naive).unwrap();
        assert_eq!(bt.alpha, Some(0.2));
        let plain = backtest(&y, folds, naive).unwrap();
        for (fold, p) in bt.folds.iter().zip(&plain.folds) {
            assert_eq!(fold.forecast, p.forecast);
            assert_eq!(fold.lower.len(), 5);
            assert!(fold.lower.iter().zip(&fold.upper).all(|(l, u)| l < u));
        }
        let cover = bt.coverage();
        assert!((0.0..=1.0).contains(&cover));
        // Pooled coverage is the hit count over all 30 test points.
        let hits = bt
            .folds
            .iter()
            .flat_map(|f| f.actual.iter().zip(&f.lower).zip(&f.upper))
            .filter(|((a, l), u)| l <= a && a <= u)
            .count();
        assert!((cover - hits as f64 / 30.0).abs() < 1e-15);
        assert!(bt.winkler_score() > 0.0);
        assert!(plain.coverage().is_nan() && plain.winkler_score().is_nan());
    }

    #[test]
    fn a_fit_error_stops_the_run() {
        let y = wiggly(40);
        let mut calls = 0;
        let out = backtest(&y, ExpandingWindowSplit::new(20, 5).split(40), |train| {
            calls += 1;
            if train.len() > 25 {
                Err("too long")
            } else {
                Ok::<_, &str>(naive(train).unwrap())
            }
        });
        assert_eq!(out.unwrap_err(), BacktestError::Fit("too long"));
        assert_eq!(calls, 3);
    }

    #[test]
    fn no_folds_is_an_empty_backtest() {
        let fit = |train: &[f64]| Ok::<_, Infallible>(naive(train).unwrap());
        let bt = backtest(&line(5), Vec::new(), fit).unwrap();
        assert!(bt.folds.is_empty());
        assert!(bt.mean_score(mae).is_nan());
        assert!(bt.scores_by_horizon(mae).is_empty());
        assert!(bt.scores_by_lead(mae).is_empty());
        let empty = backtest_with_intervals(&line(5), [], 0.05, naive).unwrap();
        assert!(empty.coverage().is_nan());
        assert!(empty.winkler_score().is_nan());
    }
}
