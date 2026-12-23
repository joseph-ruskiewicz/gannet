//! Time-series cross-validation splitters.
//!
//! Ordinary k-fold cross-validation shuffles rows, which lets a model
//! train on the future and test on the past. These splitters keep time
//! order: every fold trains on one stretch of the series and tests on
//! the stretch right after it. Rolling the split point forward gives
//! several folds from one series.
//!
//! - [`ExpandingWindowSplit`] grows the training set at each fold. It
//!   always starts at the first observation.
//! - [`SlidingWindowSplit`] keeps the training set a fixed length and
//!   slides it forward, dropping the oldest points.
//!
//! Both hand back [`Split`]s: a pair of index ranges into the series.
//! Use `split_iter` to consume folds lazily, or `split` to collect them
//! into a `Vec`. [`expanding_window_split`] and [`sliding_window_split`]
//! are one-call shorthands for the default step and no gap.

use crate::error::SplitError;
use std::ops::Range;

/// One cross-validation fold: the index ranges to train and test on.
///
/// `train` always ends at or before the start of `test`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    /// Indices of the training observations.
    pub train: Range<usize>,
    /// Indices of the test observations.
    pub test: Range<usize>,
}

impl Split {
    /// The training and test slices of `y` for this fold.
    ///
    /// # Panics
    ///
    /// Panics if `y` is shorter than the series the split was made for.
    ///
    /// ```
    /// use gannet::splitters::ExpandingWindowSplit;
    ///
    /// let y = [10.0, 11.0, 12.0, 13.0, 14.0];
    /// let folds = ExpandingWindowSplit::new(3, 1).split(y.len());
    /// let (train, test) = folds[0].slices(&y);
    /// assert_eq!(train, &[10.0, 11.0, 12.0]);
    /// assert_eq!(test, &[13.0]);
    /// ```
    pub fn slices<'a, T>(&self, y: &'a [T]) -> (&'a [T], &'a [T]) {
        (&y[self.train.clone()], &y[self.test.clone()])
    }
}

/// Lazy iterator over time-ordered cross-validation folds.
///
/// Created by [`ExpandingWindowSplit::split_iter`] or
/// [`SlidingWindowSplit::split_iter`]. Each call to [`Iterator::next`]
/// creates only the next pair of index ranges.
#[derive(Debug, Clone)]
pub struct SplitIter {
    n: usize,
    train_end: usize,
    train_len: Option<usize>,
    horizon: usize,
    step: usize,
    gap: usize,
    done: bool,
}

impl SplitIter {
    fn new(
        n: usize,
        train_end: usize,
        train_len: Option<usize>,
        horizon: usize,
        step: usize,
        gap: usize,
    ) -> Self {
        Self {
            n,
            train_end,
            train_len,
            horizon,
            step,
            gap,
            done: false,
        }
    }
}

impl ExactSizeIterator for SplitIter {}

impl Iterator for SplitIter {
    type Item = Split;

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = if self.done {
            0
        } else {
            self.n
                .checked_sub(self.train_end)
                .and_then(|n| n.checked_sub(self.gap))
                .and_then(|n| n.checked_sub(self.horizon))
                .map_or(0, |spare| 1 + spare / self.step)
        };
        (remaining, Some(remaining))
    }

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let Some(test_start) = self.train_end.checked_add(self.gap) else {
            self.done = true;
            return None;
        };
        let Some(test_end) = test_start.checked_add(self.horizon) else {
            self.done = true;
            return None;
        };
        if test_end > self.n {
            self.done = true;
            return None;
        }

        let train_end = self.train_end;
        let split = Split {
            train: self.train_len.map_or(0, |len| train_end - len)..train_end,
            test: test_start..test_end,
        };
        if let Some(next) = self.train_end.checked_add(self.step) {
            self.train_end = next;
        } else {
            self.done = true;
        }
        Some(split)
    }
}

impl std::iter::FusedIterator for SplitIter {}

fn validate_split(train_size: usize, horizon: usize, step: usize) -> Result<(), SplitError> {
    if train_size == 0 {
        return Err(SplitError::EmptyTrainingWindow);
    }
    if horizon == 0 {
        return Err(SplitError::EmptyHorizon);
    }
    if step == 0 {
        return Err(SplitError::EmptyStep);
    }
    Ok(())
}

/// Expanding-window cross-validation: the training set starts at the
/// first observation and grows at each fold.
///
/// ```text
/// initial_train = 4, horizon = 2, step = 2, n = 10
///
/// fold 0   T T T T x x . . . .
/// fold 1   T T T T T T x x . .
/// fold 2   T T T T T T T T x x        T = train, x = test
/// ```
///
/// This is how a forecaster is used in practice: refit on everything
/// seen so far, then forecast ahead. It is also called rolling-origin
/// evaluation.
///
/// ```
/// use gannet::metrics::mae;
/// use gannet::splitters::ExpandingWindowSplit;
///
/// let y: Vec<f64> = (0..20).map(|t| t as f64).collect();
/// let cv = ExpandingWindowSplit::new(12, 4);
///
/// let mut errors = Vec::new();
/// for fold in cv.split(y.len()) {
///     let (train, test) = fold.slices(&y);
///     // A naive forecast: repeat the last training value.
///     let forecast = vec![train[train.len() - 1]; test.len()];
///     errors.push(mae(test, &forecast));
/// }
/// assert_eq!(errors.len(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpandingWindowSplit {
    /// Training points in the first fold.
    pub initial_train: usize,
    /// Test points in every fold: the forecast horizon.
    pub horizon: usize,
    /// How far the split point moves between folds.
    pub step: usize,
    /// Points skipped between the end of training and the start of
    /// testing.
    pub gap: usize,
}

impl ExpandingWindowSplit {
    /// A splitter whose first fold trains on `initial_train` points and
    /// whose every fold tests on the next `horizon`.
    ///
    /// The step defaults to `horizon`, so the test windows sit end to
    /// end without overlapping, and the gap to 0.
    pub fn new(initial_train: usize, horizon: usize) -> Self {
        ExpandingWindowSplit {
            initial_train,
            horizon,
            step: horizon,
            gap: 0,
        }
    }

    /// Sets how far the split point moves between folds. A step shorter
    /// than the horizon gives more folds, with overlapping test windows.
    pub fn with_step(mut self, step: usize) -> Self {
        self.step = step;
        self
    }

    /// Sets the number of points skipped between training and testing.
    /// Use it when the newest observations aren't available at forecast
    /// time.
    pub fn with_gap(mut self, gap: usize) -> Self {
        self.gap = gap;
        self
    }

    /// The folds for a series of `n` observations, earliest first.
    ///
    /// Only folds with a full `horizon` of test points are returned, so
    /// up to `step − 1` observations at the end may go unused. A series
    /// too short for one fold gives an empty list.
    ///
    /// # Panics
    ///
    /// Panics if `initial_train`, `horizon`, or `step` is zero.
    pub fn split(&self, n: usize) -> Vec<Split> {
        assert!(
            self.initial_train > 0,
            "the training window must hold at least 1 point"
        );
        assert!(self.horizon > 0, "horizon must be at least 1");
        assert!(self.step > 0, "step must be at least 1");
        self.try_split(n).expect("validated split settings")
    }

    /// Lazily iterate over folds, creating each fold only when requested.
    ///
    /// # Panics
    ///
    /// Panics if `initial_train`, `horizon`, or `step` is zero.
    pub fn split_iter(&self, n: usize) -> SplitIter {
        self.try_split_iter(n)
            .expect("split settings must be positive")
    }

    /// Checked lazy iterator creation. Returns an error if a required size is zero.
    pub fn try_split_iter(&self, n: usize) -> Result<SplitIter, SplitError> {
        validate_split(self.initial_train, self.horizon, self.step)?;
        Ok(SplitIter::new(
            n,
            self.initial_train,
            None,
            self.horizon,
            self.step,
            self.gap,
        ))
    }

    /// Checked split that collects all folds into a vector.
    pub fn try_split(&self, n: usize) -> Result<Vec<Split>, SplitError> {
        Ok(self.try_split_iter(n)?.collect())
    }
}

/// Sliding-window cross-validation: the training set keeps a fixed
/// length and moves forward at each fold.
///
/// ```text
/// train_size = 4, horizon = 2, step = 2, n = 10
///
/// fold 0   T T T T x x . . . .
/// fold 1   . . T T T T x x . .
/// fold 2   . . . . T T T T x x        T = train, x = test
/// ```
///
/// Use it when old data stops being relevant, or to keep the fitting
/// cost the same at every fold.
///
/// ```
/// use gannet::splitters::SlidingWindowSplit;
///
/// let folds = SlidingWindowSplit::new(4, 2).split(10);
/// assert_eq!(folds.len(), 3);
/// assert_eq!(folds[1].train, 2..6);
/// assert_eq!(folds[1].test, 6..8);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlidingWindowSplit {
    /// Training points in every fold.
    pub train_size: usize,
    /// Test points in every fold: the forecast horizon.
    pub horizon: usize,
    /// How far the window moves between folds.
    pub step: usize,
    /// Points skipped between the end of training and the start of
    /// testing.
    pub gap: usize,
}

impl SlidingWindowSplit {
    /// A splitter whose every fold trains on `train_size` points and
    /// tests on the next `horizon`.
    ///
    /// The step defaults to `horizon`, so the test windows sit end to
    /// end without overlapping, and the gap to 0.
    pub fn new(train_size: usize, horizon: usize) -> Self {
        SlidingWindowSplit {
            train_size,
            horizon,
            step: horizon,
            gap: 0,
        }
    }

    /// Sets how far the window moves between folds. A step shorter than
    /// the horizon gives more folds, with overlapping test windows.
    pub fn with_step(mut self, step: usize) -> Self {
        self.step = step;
        self
    }

    /// Sets the number of points skipped between training and testing.
    /// Use it when the newest observations aren't available at forecast
    /// time.
    pub fn with_gap(mut self, gap: usize) -> Self {
        self.gap = gap;
        self
    }

    /// The folds for a series of `n` observations, earliest first.
    ///
    /// Only folds with a full `horizon` of test points are returned, so
    /// up to `step − 1` observations at the end may go unused. A series
    /// too short for one fold gives an empty list.
    ///
    /// # Panics
    ///
    /// Panics if `train_size`, `horizon`, or `step` is zero.
    pub fn split(&self, n: usize) -> Vec<Split> {
        assert!(
            self.train_size > 0,
            "the training window must hold at least 1 point"
        );
        assert!(self.horizon > 0, "horizon must be at least 1");
        assert!(self.step > 0, "step must be at least 1");
        self.try_split(n).expect("validated split settings")
    }

    /// Lazily iterate over folds, creating each fold only when requested.
    ///
    /// # Panics
    ///
    /// Panics if `train_size`, `horizon`, or `step` is zero.
    pub fn split_iter(&self, n: usize) -> SplitIter {
        self.try_split_iter(n)
            .expect("split settings must be positive")
    }

    /// Checked lazy iterator creation. Returns an error if a required size is zero.
    pub fn try_split_iter(&self, n: usize) -> Result<SplitIter, SplitError> {
        validate_split(self.train_size, self.horizon, self.step)?;
        Ok(SplitIter::new(
            n,
            self.train_size,
            Some(self.train_size),
            self.horizon,
            self.step,
            self.gap,
        ))
    }

    /// Checked split that collects all folds into a vector.
    pub fn try_split(&self, n: usize) -> Result<Vec<Split>, SplitError> {
        Ok(self.try_split_iter(n)?.collect())
    }
}

/// Expanding-window folds for a series of `n` observations, in one call.
///
/// The first fold trains on `initial_train` points, every fold tests on
/// the next `horizon`, and the split point moves `horizon` points
/// between folds. Shorthand for
/// `ExpandingWindowSplit::new(initial_train, horizon).split(n)`. Use
/// [`ExpandingWindowSplit`] to set a different step or a gap.
///
/// # Panics
///
/// Panics if `initial_train` or `horizon` is zero.
///
/// ```
/// use gannet::splitters::expanding_window_split;
///
/// let y: Vec<f64> = (0..10).map(|t| t as f64).collect();
/// let folds = expanding_window_split(y.len(), 4, 2);
/// assert_eq!(folds.len(), 3);
/// assert_eq!(folds[2].train, 0..8);
/// assert_eq!(folds[2].test, 8..10);
/// ```
pub fn expanding_window_split(n: usize, initial_train: usize, horizon: usize) -> Vec<Split> {
    ExpandingWindowSplit::new(initial_train, horizon).split(n)
}

/// Lazily generate expanding-window folds for a series of `n` points.
pub fn expanding_window_split_iter(n: usize, initial_train: usize, horizon: usize) -> SplitIter {
    ExpandingWindowSplit::new(initial_train, horizon).split_iter(n)
}

/// Checked lazy expanding-window folds.
pub fn try_expanding_window_split_iter(
    n: usize,
    initial_train: usize,
    horizon: usize,
) -> Result<SplitIter, SplitError> {
    ExpandingWindowSplit::new(initial_train, horizon).try_split_iter(n)
}

/// Checked expanding-window split. Returns an error for a zero training size or horizon.
pub fn try_expanding_window_split(
    n: usize,
    initial_train: usize,
    horizon: usize,
) -> Result<Vec<Split>, SplitError> {
    ExpandingWindowSplit::new(initial_train, horizon).try_split(n)
}

/// Sliding-window folds for a series of `n` observations, in one call.
///
/// Every fold trains on `train_size` points and tests on the next
/// `horizon`, and the window moves `horizon` points between folds.
/// Shorthand for `SlidingWindowSplit::new(train_size, horizon).split(n)`.
/// Use [`SlidingWindowSplit`] to set a different step or a gap.
///
/// # Panics
///
/// Panics if `train_size` or `horizon` is zero.
///
/// ```
/// use gannet::splitters::sliding_window_split;
///
/// let y: Vec<f64> = (0..10).map(|t| t as f64).collect();
/// let folds = sliding_window_split(y.len(), 4, 2);
/// assert_eq!(folds.len(), 3);
/// assert_eq!(folds[2].train, 4..8);
/// assert_eq!(folds[2].test, 8..10);
/// ```
pub fn sliding_window_split(n: usize, train_size: usize, horizon: usize) -> Vec<Split> {
    SlidingWindowSplit::new(train_size, horizon).split(n)
}

/// Lazily generate sliding-window folds for a series of `n` points.
pub fn sliding_window_split_iter(n: usize, train_size: usize, horizon: usize) -> SplitIter {
    SlidingWindowSplit::new(train_size, horizon).split_iter(n)
}

/// Checked lazy sliding-window folds.
pub fn try_sliding_window_split_iter(
    n: usize,
    train_size: usize,
    horizon: usize,
) -> Result<SplitIter, SplitError> {
    SlidingWindowSplit::new(train_size, horizon).try_split_iter(n)
}

/// Checked sliding-window split. Returns an error for a zero training size or horizon.
pub fn try_sliding_window_split(
    n: usize,
    train_size: usize,
    horizon: usize,
) -> Result<Vec<Split>, SplitError> {
    SlidingWindowSplit::new(train_size, horizon).try_split(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remaining_folds_include_the_last_full_window() {
        for mut splits in [
            SlidingWindowSplit::new(5, 3)
                .with_gap(2)
                .with_step(2)
                .split_iter(14),
            ExpandingWindowSplit::new(5, 3)
                .with_gap(2)
                .with_step(2)
                .split_iter(15),
        ] {
            for left in (1..=3).rev() {
                assert_eq!(splits.len(), left);
                splits.next().unwrap();
            }
            assert_eq!(splits.len(), 0);
            assert!(splits.next().is_none());
            assert_eq!(splits.len(), 0);
        }
        let huge = ExpandingWindowSplit::new(1, 1).with_gap(usize::MAX);
        assert_eq!(huge.split_iter(usize::MAX).len(), 0);
        let mut last = SlidingWindowSplit::new(1, 1)
            .with_step(usize::MAX)
            .split_iter(usize::MAX);
        assert_eq!(last.len(), 1);
        last.next().unwrap();
        assert_eq!(last.len(), 0);
    }

    fn pairs(folds: &[Split]) -> Vec<(Range<usize>, Range<usize>)> {
        folds
            .iter()
            .map(|s| (s.train.clone(), s.test.clone()))
            .collect()
    }

    #[test]
    fn expanding_matches_the_diagram() {
        let folds = ExpandingWindowSplit::new(4, 2).split(10);
        assert_eq!(
            pairs(&folds),
            vec![(0..4, 4..6), (0..6, 6..8), (0..8, 8..10)]
        );
    }

    #[test]
    fn sliding_matches_the_diagram() {
        let folds = SlidingWindowSplit::new(4, 2).split(10);
        assert_eq!(
            pairs(&folds),
            vec![(0..4, 4..6), (2..6, 6..8), (4..8, 8..10)]
        );
    }

    #[test]
    fn free_functions_match_the_structs() {
        for n in [0, 5, 6, 10, 11, 57] {
            assert_eq!(
                expanding_window_split(n, 4, 2),
                ExpandingWindowSplit::new(4, 2).split(n)
            );
            assert_eq!(
                sliding_window_split(n, 4, 2),
                SlidingWindowSplit::new(4, 2).split(n)
            );
        }
        assert_eq!(
            pairs(&sliding_window_split(10, 4, 2)),
            vec![(0..4, 4..6), (2..6, 6..8), (4..8, 8..10)]
        );
    }

    #[test]
    #[should_panic(expected = "horizon must be at least 1")]
    fn free_function_rejects_zero_horizon() {
        expanding_window_split(10, 4, 0);
    }

    #[test]
    fn step_and_gap() {
        // Step 1 with horizon 3: overlapping test windows.
        let folds = ExpandingWindowSplit::new(5, 3).with_step(1).split(10);
        assert_eq!(
            pairs(&folds),
            vec![(0..5, 5..8), (0..6, 6..9), (0..7, 7..10)]
        );
        // A gap pushes the test window out and costs folds.
        let folds = SlidingWindowSplit::new(3, 2)
            .with_gap(2)
            .with_step(3)
            .split(12);
        assert_eq!(pairs(&folds), vec![(0..3, 5..7), (3..6, 8..10)]);
        let folds = ExpandingWindowSplit::new(3, 2).with_gap(1).split(8);
        assert_eq!(pairs(&folds), vec![(0..3, 4..6), (0..5, 6..8)]);
    }

    #[test]
    fn leftover_points_are_dropped() {
        // 11 points: the last one can't fill a horizon of 2.
        let folds = ExpandingWindowSplit::new(4, 2).split(11);
        assert_eq!(folds.len(), 3);
        assert_eq!(folds.last().unwrap().test, 8..10);
    }

    #[test]
    fn short_series_give_no_folds() {
        assert!(ExpandingWindowSplit::new(4, 2).split(5).is_empty());
        assert!(ExpandingWindowSplit::new(4, 2).split(0).is_empty());
        assert!(
            SlidingWindowSplit::new(4, 2)
                .with_gap(1)
                .split(6)
                .is_empty()
        );
        // Exactly enough for one.
        assert_eq!(SlidingWindowSplit::new(4, 2).split(6).len(), 1);
        // Huge settings don't overflow.
        assert!(
            ExpandingWindowSplit::new(usize::MAX, 1)
                .split(10)
                .is_empty()
        );
        assert!(
            ExpandingWindowSplit::new(1, 1)
                .with_gap(usize::MAX)
                .split(10)
                .is_empty()
        );
        assert_eq!(
            SlidingWindowSplit::new(2, 1)
                .with_step(usize::MAX)
                .split(10)
                .len(),
            1
        );
    }

    #[test]
    fn folds_never_look_ahead() {
        for n in [0, 1, 7, 30, 101] {
            for (first, horizon, step, gap) in
                [(1, 1, 1, 0), (5, 3, 2, 1), (10, 7, 7, 0), (4, 2, 5, 3)]
            {
                let exp = ExpandingWindowSplit::new(first, horizon)
                    .with_step(step)
                    .with_gap(gap)
                    .split(n);
                let sld = SlidingWindowSplit::new(first, horizon)
                    .with_step(step)
                    .with_gap(gap)
                    .split(n);
                assert_eq!(exp.len(), sld.len());
                let want = (n + step).saturating_sub(first + gap + horizon) / step;
                assert_eq!(exp.len(), want, "n {n}");
                for (k, (e, s)) in exp.iter().zip(&sld).enumerate() {
                    assert_eq!(e.train.start, 0);
                    assert_eq!(e.train.end, first + k * step);
                    assert_eq!(s.train.len(), first);
                    assert_eq!(s.train.end, e.train.end);
                    for f in [e, s] {
                        assert_eq!(f.test.start, f.train.end + gap);
                        assert_eq!(f.test.len(), horizon);
                        assert!(f.test.end <= n);
                    }
                }
            }
        }
    }

    #[test]
    fn slices_pick_out_the_data() {
        let y: Vec<u32> = (0..10).collect();
        let folds = SlidingWindowSplit::new(3, 2).with_gap(1).split(y.len());
        let (train, test) = folds[1].slices(&y);
        assert_eq!(train, &[2, 3, 4]);
        assert_eq!(test, &[6, 7]);
    }

    #[test]
    #[should_panic(expected = "step must be at least 1")]
    fn zero_step_panics() {
        ExpandingWindowSplit::new(4, 2).with_step(0).split(10);
    }

    #[test]
    #[should_panic(expected = "horizon must be at least 1")]
    fn zero_horizon_panics() {
        SlidingWindowSplit::new(4, 0).with_step(1).split(10);
    }

    #[test]
    #[should_panic(expected = "at least 1 point")]
    fn zero_training_window_panics() {
        SlidingWindowSplit::new(0, 2).split(10);
    }
}
