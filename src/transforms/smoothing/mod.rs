//! Smoothing: [`loess()`] local-polynomial regression and the [`sma`]
//! centred moving average.
//!
//! Both return a series the same length as the input. STL builds on the
//! LOESS kernels here, and `seasonal_decompose` takes its trend from
//! `sma`.

pub mod loess;
mod sma;

#[cfg(feature = "arrow")]
pub(crate) mod loess_batch;

pub use loess::{loess, loess_at};
pub use sma::sma;
