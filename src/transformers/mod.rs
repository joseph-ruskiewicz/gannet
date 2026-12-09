//! Transformers: types that hold state for a series or learn it from one.
//!
//! - [`StandardScaler`], [`MinMaxScaler`], and [`BoxCox`] fit their
//!   parameters on one series, apply them to others, and invert the
//!   result.
//! - [`catch22`] turns a series into the 22 canonical time-series
//!   features of Lubba et al. 2019, plus the two catch24 extras. Needs
//!   the `catch22` Cargo feature.
//!
//! The stateless counterparts (`z_score`, `min_max_scale`, `box_cox`, and
//! friends) live in [`crate::transforms`].

#[cfg(feature = "catch22")]
#[cfg_attr(docsrs, doc(cfg(feature = "catch22")))]
pub mod catch22;
mod scalers;

pub use scalers::{BoxCox, MinMaxScaler, StandardScaler};
