//! Evaluation: scoring forecasts against what happened, and splitting a
//! series for cross-validation.
//!
//! - [`mae`], [`mse`], and [`rmse`] measure error in the units of the
//!   series.
//! - [`mape`] and [`smape`] measure it in percent.
//! - [`mase`] and [`rmsse`] scale it by a naive forecast's error on the
//!   training data.
//! - [`pinball_loss`] scores quantile forecasts.
//!
//! All take `(actual, forecast)` in that order and return a number where
//! lower is better.
//!
//! For cross-validation that respects time order,
//! [`ExpandingWindowSplit`] and [`SlidingWindowSplit`] cut a series into
//! train / test folds.

mod metrics;
mod splitters;

pub use metrics::{mae, mape, mase, mse, pinball_loss, rmse, rmsse, smape};
pub use splitters::{ExpandingWindowSplit, SlidingWindowSplit, Split};
