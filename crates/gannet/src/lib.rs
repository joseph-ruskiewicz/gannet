//! `gannet` is the front door to the gannet crates. It holds no logic of
//! its own and re-exports each member crate as a module behind a Cargo
//! feature of the same name.
//!
//! | Feature | Module | Crate |
//! | --- | --- | --- |
//! | `stats` (default) | [`stats`] | [`gannet-stats`](https://docs.rs/gannet-stats) |
//!
//! The `arrow` and `polars` features forward to `gannet-stats`.
//!
//! ```
//! # #[cfg(feature = "stats")] {
//! use gannet::stats::{stl, StlOpts};
//!
//! // Four years of monthly data: a linear trend plus a 12-month cycle.
//! let y: Vec<f64> = (0..48).map(|i| 0.1 * i as f64 + (i % 12) as f64).collect();
//!
//! let d = stl(&y, StlOpts::new(12)).unwrap();
//! assert_eq!(d.trend.len(), y.len());
//! # }
//! ```
//!
//! Depending on `gannet-stats` directly gives you the same items at
//! `gannet_stats::`.

#![deny(missing_docs)]

#[cfg(feature = "stats")]
#[doc(inline)]
pub use gannet_stats as stats;
