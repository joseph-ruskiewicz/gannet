//! Pure-Rust statistical modeling, statsmodels-inspired.
//!
//! `gannet-stats` implements time-series smoothing, seasonal-trend
//! decomposition, ARIMA / SARIMA / ARIMAX with automatic order
//! selection, Holt-Winters exponential smoothing, and the canonical
//! catch22 feature set — all on stable Rust with no Python or BLAS
//! dependency.
//!
//! # Modules
//!
//! - [`smoothing`] — LOESS local-polynomial smoother
//!   ([`fn@loess`], [`fn@loess_at`]).
//! - [`transforms`] — z-score / min-max / Box-Cox transforms, with
//!   sklearn-style [`StandardScaler`] and [`MinMaxScaler`] fit/transform
//!   types.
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
//! - [`catch22`] — 22 canonical time-series features (Lubba et al. 2019),
//!   verified bit-for-bit against the canonical C kernel.
//!
//! # Optional adapters
//!
//! - [`arrow_compat`] — Apache Arrow `Float64Array` / `RecordBatch` in,
//!   same out. Enable with `--features arrow`.
//! - [`polars_compat`] — Polars `Series` / `DataFrame` adapters. Enable
//!   with `--features polars`. When combined with `arrow`, batched LOESS
//!   routes through a shared SIMD kernel.
//!
//! # Quick start
//!
//! ```no_run
//! use gannet_stats::{stl, StlOpts};
//!
//! let y: Vec<f64> = vec![/* monthly observations, period 12 */];
//! let d = stl(&y, StlOpts::new(12)).unwrap();
//! // y[i] ≈ d.trend[i] + d.seasonal[i] + d.residual[i]
//! ```
//!
//! ```no_run
//! use gannet_stats::{arima, ArimaOpts};
//!
//! let y: Vec<f64> = vec![/* ... */];
//! let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
//! let forecast = fit.forecast(12);
//! ```
//!
//! See the [user guide](https://joseph-ruskiewicz.github.io/gannet/) for
//! longer worked examples.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]

pub mod catch22;
pub mod error;
pub mod smoothing;
pub mod transforms;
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
pub use transforms::{
    box_cox, center, inv_box_cox, min_max_scale, z_score, BoxCox, BoxCoxOutput, Lambda,
    MinMaxScaler, StandardScaler,
};
pub use tsa::{
    arima, arima_with_exog, auto_arima, holt_winters, seasonal_decompose, stl, ArimaFit,
    ArimaMethod, ArimaOpts, AutoArimaOpts, DecomposeMode, Decomposition, ForecastResult,
    HoltWintersFit, HoltWintersOpts, Missing, SeasonalDecomposeOpts, SeasonalWindow, StlOpts,
};
