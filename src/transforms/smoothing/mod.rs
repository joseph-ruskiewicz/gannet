//! Smoothing: [`loess()`] local-polynomial regression, the [`sma`]
//! centred moving average, and the [`ewma`] exponentially weighted
//! moving average.
//!
//! All return a series the same length as the input. STL builds on the
//! LOESS kernels here, and `seasonal_decompose` takes its trend from
//! `sma`.

mod ewma;
pub mod loess;
mod sma;

#[cfg(feature = "arrow")]
pub(crate) mod loess_batch;

pub use ewma::{alpha_from_half_life, alpha_from_span, ewma};
pub use loess::{loess, loess_at, loess_timed, loess_timed_at};
pub use sma::sma;
