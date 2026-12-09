//! Fast time-series analysis and feature extraction in pure Rust,
//! statsmodels-inspired.
//!
//! `gannet` implements time-series smoothing, seasonal-trend
//! decomposition, ARIMA / SARIMA / ARIMAX with automatic order
//! selection, Holt-Winters exponential smoothing, and the canonical
//! catch22 feature set — all on stable Rust with no Python or BLAS
//! dependency.
//!
//! # Modules
//!
//! - [`smoothing`] — LOESS local-polynomial smoother
//!   ([`fn@loess`], [`fn@loess_at`]).
//! - [`transforms`] — stateless z-score / min-max / Box-Cox functions.
//! - [`transformers`] — fitted types: the sklearn-style [`StandardScaler`],
//!   [`MinMaxScaler`], and [`BoxCox`] fit/transform scalers, and
//!   [`transformers::catch22`], 22 canonical time-series features (Lubba
//!   et al. 2019) verified against the canonical C kernel.
//! - [`tsa`] — time-series analysis:
//!   - [`tsa::seasonal`] — [`fn@stl`] (Cleveland 1990) and the classical
//!     [`fn@seasonal_decompose`].
//!   - [`mod@tsa::arima`] — [`fn@arima`], [`fn@arima_with_exog`],
//!     [`fn@auto_arima`], with
//!     [`ArimaFit::forecast`](tsa::arima::ArimaFit::forecast) and
//!     prediction intervals.
//!   - [`mod@tsa::holt_winters`] — [`fn@holt_winters`] with multi-step
//!     [`HoltWintersFit::forecast`](tsa::holt_winters::HoltWintersFit::forecast).
//!   - [`tsa::diagnostics`] — Ljung-Box test on model residuals.
//!   - [`tsa::stationarity`] — KPSS test, `ndiffs`/`nsdiffs`,
//!     `seasonal_strength`.
//!
//! # Cargo features
//!
//! [`smoothing`], [`transforms`], and the [`transformers`] namespace are
//! always built. Features choose the
//! rest:
//!
//! | Feature | Default | Enables |
//! | --- | --- | --- |
//! | `tsa` | yes | [`tsa`] and its re-exports at the crate root |
//! | `catch22` | yes | [`transformers::catch22`], and the `realfft` dependency |
//! | `arrow` | no | [`arrow_compat`]: Apache Arrow `Float64Array` / `RecordBatch` in, same out. Turns on `tsa`. |
//! | `polars` | no | [`polars_compat`]: Polars `Series` / `DataFrame` adapters. Turns on `tsa`. With `arrow`, batched LOESS routes through a shared SIMD kernel. |
//!
//! ```toml
//! gannet = { version = "0.1", default-features = false, features = ["catch22"] }
//! ```
//!
//! # Quick start
//!
//! ```no_run
//! # #[cfg(feature = "tsa")] {
//! use gannet::{stl, StlOpts};
//!
//! let y: Vec<f64> = vec![/* monthly observations, period 12 */];
//! let d = stl(&y, StlOpts::new(12)).unwrap();
//! // y[i] ≈ d.trend[i] + d.seasonal[i] + d.residual[i]
//! # }
//! ```
//!
//! ```no_run
//! # #[cfg(feature = "tsa")] {
//! use gannet::{arima, ArimaOpts};
//!
//! let y: Vec<f64> = vec![/* ... */];
//! let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
//! let forecast = fit.forecast(12);
//! # }
//! ```
//!
//! See the [user guide](https://joseph-ruskiewicz.github.io/gannet/) for
//! longer worked examples.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]

pub mod error;
pub mod smoothing;
pub mod transformers;
pub mod transforms;
#[cfg(feature = "tsa")]
#[cfg_attr(docsrs, doc(cfg(feature = "tsa")))]
pub mod tsa;

#[cfg(feature = "arrow")]
#[cfg_attr(docsrs, doc(cfg(feature = "arrow")))]
pub mod arrow_compat;

#[cfg(feature = "polars")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars")))]
pub mod polars_compat;

pub use error::{
    ArimaError, BoxCoxError, HoltWintersError, LoessError, SeasonalDecomposeError, StlError,
};
pub use smoothing::{loess, loess_at};
pub use transformers::{BoxCox, MinMaxScaler, StandardScaler};
pub use transforms::{box_cox, center, inv_box_cox, min_max_scale, z_score, BoxCoxOutput, Lambda};
#[cfg(feature = "tsa")]
pub use tsa::{
    arima, arima_with_exog, auto_arima, holt_winters, seasonal_decompose, stl, ArimaFit,
    ArimaMethod, ArimaOpts, AutoArimaOpts, DecomposeMode, Decomposition, ForecastResult,
    HoltWintersFit, HoltWintersOpts, Missing, SeasonalDecomposeOpts, SeasonalWindow, StlOpts,
};
