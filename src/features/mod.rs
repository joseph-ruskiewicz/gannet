//! Feature extraction: summaries that turn a whole series into a fixed
//! set of numbers, for classification, clustering, or screening many
//! series at once.
//!
//! - [`catch22`] computes the 22 canonical time-series features of Lubba
//!   et al. 2019, plus the two catch24 extras. Needs the `catch22` Cargo
//!   feature, which is on by default.

#[cfg(feature = "catch22")]
#[cfg_attr(docsrs, doc(cfg(feature = "catch22")))]
pub mod catch22;
