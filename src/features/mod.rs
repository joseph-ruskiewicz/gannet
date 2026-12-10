//! Feature extraction: summaries that turn a whole series into a fixed
//! set of numbers, for classification, clustering, or screening many
//! series at once.
//!
//! - [`catch22`] computes the 22 canonical time-series features of Lubba
//!   et al. 2019, plus the two catch24 extras. Needs the `catch22` Cargo
//!   feature, which is on by default.
//!
//! It also holds builders for regressor columns made from the time
//! index: [`linear_trend`], [`seasonal_dummies`], and
//! [`fourier_terms`].

mod regressors;
pub use regressors::{fourier_terms, linear_trend, seasonal_dummies};

#[cfg(feature = "catch22")]
#[cfg_attr(docsrs, doc(cfg(feature = "catch22")))]
pub mod catch22;
