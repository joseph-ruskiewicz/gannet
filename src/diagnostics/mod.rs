//! Diagnostics: statistical tests and checks on a series or on a model's
//! residuals.
//!
//! - [`ljung_box`] tests residuals for leftover autocorrelation.
//! - [`kpss`] tests a series for level or trend stationarity.
//! - [`ndiffs`] counts the differences needed to make a series
//!   stationary, by repeating the KPSS test.
//! - [`nsdiffs`] and [`seasonal_strength`] do the same job for seasonal
//!   differencing. They decompose the series, so they need the `models`
//!   Cargo feature.

mod autocorrelation;
mod stationarity;

pub use autocorrelation::{ljung_box, LjungBox};
pub use stationarity::{kpss, ndiffs, KpssRegression, KpssResult};
#[cfg(feature = "models")]
#[cfg_attr(docsrs, doc(cfg(feature = "models")))]
pub use stationarity::{nsdiffs, seasonal_strength};
