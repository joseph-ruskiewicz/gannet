//! Backtesting: refit a model on each cross-validation fold and
//! collect its forecasts next to what happened.
//!
//! [`backtest`] joins the three pieces the crate already has. A
//! [splitter](crate::splitters) says where each fold trains and tests,
//! a closure fits any [`Forecaster`] on the training part, and the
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

use crate::models::forecaster::Forecaster;
use crate::splitters::Split;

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
        let scores = self.scores(metric);
        scores.iter().sum::<f64>() / scores.len() as f64
    }

    /// Score the pooled forecasts by how far ahead they were made.
    /// Entry `h` scores every fold's forecast for its `h + 1`-th test
    /// period, which shows how accuracy falls off with the horizon.
    /// Folds with a shorter test range don't contribute past their end.
    pub fn scores_by_horizon(&self, metric: impl Fn(&[f64], &[f64]) -> f64) -> Vec<f64> {
        let longest = self.folds.iter().map(|f| f.actual.len()).max().unwrap_or(0);
        (0..longest)
            .map(|h| {
                let (actual, forecast): (Vec<f64>, Vec<f64>) = self
                    .folds
                    .iter()
                    .filter(|f| h < f.actual.len())
                    .map(|f| (f.actual[h], f.forecast[h]))
                    .unzip();
                metric(&actual, &forecast)
            })
            .collect()
    }

    /// Share of all test observations that fell inside their interval,
    /// pooled across folds. `NaN` unless the backtest was run by
    /// [`backtest_with_intervals`].
    pub fn coverage(&self) -> f64 {
        if self.alpha.is_none() {
            return f64::NAN;
        }
        let (actual, lower, upper) = self.pooled();
        crate::metrics::coverage(&actual, &lower, &upper)
    }

    /// Winkler score of the intervals, pooled across folds. `NaN`
    /// unless the backtest was run by [`backtest_with_intervals`].
    pub fn winkler_score(&self) -> f64 {
        let Some(alpha) = self.alpha else {
            return f64::NAN;
        };
        let (actual, lower, upper) = self.pooled();
        crate::metrics::winkler_score(&actual, &lower, &upper, alpha)
    }

    fn pooled(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let pool = |pick: fn(&BacktestFold) -> &Vec<f64>| -> Vec<f64> {
            self.folds
                .iter()
                .flat_map(|f| pick(f).iter().copied())
                .collect()
        };
        (pool(|f| &f.actual), pool(|f| &f.lower), pool(|f| &f.upper))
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
/// Returns the first error `fit_model` gives, and stops there.
///
/// # Panics
///
/// Panics if a split reaches past the end of `y`, or its test range
/// starts before its training range ends.
pub fn backtest<F, E, M>(
    y: &[f64],
    splits: impl IntoIterator<Item = Split>,
    fit_model: M,
) -> Result<Backtest, E>
where
    F: Forecaster,
    M: FnMut(&[f64]) -> Result<F, E>,
{
    run(y, splits, None, fit_model)
}

/// Like [`backtest`], and also keep each fold's `(1 − alpha)`
/// prediction intervals, so [`Backtest::coverage`] and
/// [`Backtest::winkler_score`] can check them.
pub fn backtest_with_intervals<F, E, M>(
    y: &[f64],
    splits: impl IntoIterator<Item = Split>,
    alpha: f64,
    fit_model: M,
) -> Result<Backtest, E>
where
    F: Forecaster,
    M: FnMut(&[f64]) -> Result<F, E>,
{
    run(y, splits, Some(alpha), fit_model)
}

fn run<F, E, M>(
    y: &[f64],
    splits: impl IntoIterator<Item = Split>,
    alpha: Option<f64>,
    mut fit_model: M,
) -> Result<Backtest, E>
where
    F: Forecaster,
    M: FnMut(&[f64]) -> Result<F, E>,
{
    let mut folds = Vec::new();
    for split in splits {
        assert!(
            split.train.end <= split.test.start,
            "a fold must train before it tests"
        );
        let (train, actual) = split.slices(y);
        let model = fit_model(train)?;
        let skip = split.test.start - split.train.end;
        let steps = skip + actual.len();
        let (forecast, lower, upper) = match alpha {
            None => (
                model.forecast(steps)[skip..].to_vec(),
                Vec::new(),
                Vec::new(),
            ),
            Some(alpha) => {
                let f = model.forecast_with_intervals(steps, alpha);
                (
                    f.mean[skip..].to_vec(),
                    f.lower[skip..].to_vec(),
                    f.upper[skip..].to_vec(),
                )
            }
        };
        folds.push(BacktestFold {
            actual: actual.to_vec(),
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
        assert_eq!(out.unwrap_err(), "too long");
        assert_eq!(calls, 3);
    }

    #[test]
    fn no_folds_is_an_empty_backtest() {
        let fit = |train: &[f64]| Ok::<_, Infallible>(naive(train).unwrap());
        let bt = backtest(&line(5), Vec::new(), fit).unwrap();
        assert!(bt.folds.is_empty());
        assert!(bt.mean_score(mae).is_nan());
        assert!(bt.scores_by_horizon(mae).is_empty());
    }
}
