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
//! - [`transforms`] — standardize, min-max, Box-Cox, Yeo-Johnson, and
//!   differencing, as stateless functions and as the sklearn-style
//!   fit/transform types [`StandardScaler`], [`MinMaxScaler`], [`BoxCox`],
//!   [`YeoJohnson`], [`Differencer`], and [`SeasonalDifferencer`].
//! - [`features`] — feature extraction: [`features::catch22`], 22
//!   canonical time-series features (Lubba et al. 2019) verified against
//!   the canonical C kernel.
//! - [`models`] — time-series analysis:
//!   - [`models::seasonal`] — [`fn@stl`] (Cleveland 1990) and the classical
//!     [`fn@seasonal_decompose`].
//!   - [`mod@models::arima`] — [`fn@arima`], [`fn@arima_with_exog`],
//!     [`fn@auto_arima`], with
//!     [`ArimaFit::forecast`](models::arima::ArimaFit::forecast) and
//!     prediction intervals.
//!   - [`mod@models::holt_winters`] — [`fn@holt_winters`] and
//!     [`fn@auto_holt_winters`], which estimates the smoothing parameters, with multi-step
//!     [`HoltWintersFit::forecast`](models::holt_winters::HoltWintersFit::forecast).
//!   - [`models::baselines`] — the baselines [`fn@naive`],
//!     [`fn@seasonal_naive`], [`fn@drift`], and [`fn@historic_average`].
//!   - [`models::regression`] — [`fn@linear_regression`] (OLS),
//!     [`fn@ridge`], and [`fn@lasso`].
//!   - [`mod@models::lag_regression`] — [`fn@lag_regression`], which
//!     regresses a series on its own lags, rolling means, and seasonal
//!     terms and forecasts recursively, and the [`fn@lag_matrix`]
//!     builder.
//! - [`stats`] — moments, quantiles, and rolling windows; `acf`, `pacf`,
//!   and `ccf`; the periodogram and Welch PSD.
//! - [`metrics`] — forecast accuracy: MAE, RMSE, MAPE, sMAPE, MASE,
//!   RMSSE, and pinball loss.
//! - [`splitters`] — expanding- and sliding-window cross-validation
//!   splits that keep time order.
//! - [`diagnostics`] — residual checks (Ljung-Box, Jarque-Bera,
//!   Shapiro-Wilk, Kolmogorov-Smirnov, ARCH-LM, Breusch-Pagan, White);
//!   KPSS, ADF,
//!   Phillips-Perron, and Zivot-Andrews stationarity tests; QS,
//!   Friedman, Kruskal-Wallis, Canova-Hansen, and OCSB seasonality
//!   tests; period detection; Granger causality and Engle-Granger and
//!   Johansen cointegration; `ndiffs`/`nsdiffs`, `seasonal_strength`.
//!
//! # Cargo features
//!
//! [`smoothing`], [`transforms`], [`stats`], [`metrics`], [`splitters`],
//! [`diagnostics`], and the
//! [`features`] namespace are always built. Features choose the
//! rest:
//!
//! | Feature | Default | Enables |
//! | --- | --- | --- |
//! | `models` | yes | [`models`] and its re-exports at the crate root |
//! | `catch22` | yes | [`features::catch22`], and the `realfft` dependency |
//! | `spectral` | yes | The periodogram, Welch PSD, and FFT helpers in [`stats`], and the `realfft` dependency |
//! | `arrow` | no | [`arrow_compat`]: Apache Arrow `Float64Array` / `RecordBatch` in, same out. Turns on `models`. |
//! | `polars` | no | [`polars_compat`]: Polars `Series` / `DataFrame` adapters. Turns on `models`. With `arrow`, batched LOESS routes through a shared SIMD kernel. |
//!
//! ```toml
//! gannet = { version = "0.1", default-features = false, features = ["catch22"] }
//! ```
//!
//! # Quick start
//!
//! ```no_run
//! # #[cfg(feature = "models")] {
//! use gannet::{stl, StlOpts};
//!
//! let y: Vec<f64> = vec![/* monthly observations, period 12 */];
//! let d = stl(&y, StlOpts::new(12)).unwrap();
//! // y[i] ≈ d.trend[i] + d.seasonal[i] + d.residual[i]
//! # }
//! ```
//!
//! ```no_run
//! # #[cfg(feature = "models")] {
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

pub mod diagnostics;
pub mod error;
pub mod features;
pub mod metrics;
#[cfg(feature = "models")]
#[cfg_attr(docsrs, doc(cfg(feature = "models")))]
pub mod models;
pub mod smoothing;
pub mod splitters;
pub mod stats;
pub mod transforms;

mod validation;

#[cfg(feature = "arrow")]
#[cfg_attr(docsrs, doc(cfg(feature = "arrow")))]
pub mod arrow_compat;

#[cfg(feature = "polars")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars")))]
pub mod polars_compat;

pub use error::{
    ArimaError, BaselineError, BoxCoxError, DescriptiveError, DifferenceError, HoltWintersError,
    LoessError, MetricError, RegressionError, SeasonalDecomposeError, SplitError, StlError,
    YeoJohnsonError,
};
#[cfg(feature = "models")]
pub use models::{
    arima, arima_with_exog, auto_arima, auto_holt_winters, drift, historic_average, holt_winters,
    lag_matrix, lag_regression, lag_regression_with_exog, lasso, linear_regression, naive, ridge,
    seasonal_decompose, seasonal_naive, stl, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts,
    AutoHoltWintersOpts, Baseline, BaselineFit, DecomposeMode, Decomposition, ForecastResult,
    HoltWintersFit, HoltWintersOpts, LagMatrix, LagRegressionFit, LagRegressionOpts, Missing,
    Penalty, RegressionFit, RegressionOpts, SeasonalDecomposeOpts, SeasonalWindow, StlOpts,
};
pub use smoothing::{loess, loess_at};
pub use transforms::{
    box_cox, center, difference, inv_box_cox, inv_yeo_johnson, min_max_scale, seasonal_difference,
    standardize, yeo_johnson, BoxCox, BoxCoxOutput, Differencer, Lambda, MinMaxScaler,
    SeasonalDifferencer, StandardScaler, YeoJohnson, YeoJohnsonOutput,
};
