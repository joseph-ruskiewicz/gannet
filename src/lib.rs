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
//! - [`transforms`] — everything that reshapes a series:
//!   - scaling and power transforms: standardize, min-max, robust,
//!     quantile, Box-Cox, and Yeo-Johnson, as stateless functions and
//!     as the sklearn-style fit/transform types [`StandardScaler`],
//!     [`MinMaxScaler`], [`RobustScaler`], [`QuantileTransformer`],
//!     [`BoxCox`], and [`YeoJohnson`].
//!   - differencing: [`Differencer`] and [`SeasonalDifferencer`].
//!   - gap filling: [`fn@forward_fill`], [`fn@backward_fill`], and
//!     [`fn@linear_interpolate`].
//!   - [`transforms::smoothing`] — the LOESS local-polynomial smoother
//!     ([`fn@loess`], [`fn@loess_at`]), the centred moving average
//!     [`fn@sma`], and the exponentially weighted [`fn@ewma`].
//!   - [`transforms::decomposition`] — [`fn@stl`] (Cleveland 1990), the
//!     multi-seasonal [`fn@mstl`], the classical
//!     [`fn@seasonal_decompose`], and the [`Deseasonalizer`] and
//!     [`Detrender`] that remove one component and put it back.
//!   - [`transforms::features`] — feature extraction:
//!     [`transforms::features::catch22`], 22 canonical time-series
//!     features (Lubba et al. 2019) verified against the canonical C
//!     kernel, and builders for trend, seasonal-dummy, Fourier, and
//!     lag ([`fn@lag_matrix`]) regressor columns.
//! - [`models`] — forecasting models:
//!   - [`mod@models::arima`] — [`fn@arima`], [`fn@arima_with_predictors`],
//!     [`fn@auto_arima`], with
//!     [`ArimaFit::forecast`](models::arima::ArimaFit::forecast) and
//!     prediction intervals.
//!   - [`mod@models::holt_winters`] — [`fn@holt_winters`] and
//!     [`fn@auto_holt_winters`], which estimates the smoothing parameters, with multi-step
//!     [`HoltWintersFit::forecast`](models::holt_winters::HoltWintersFit::forecast).
//!   - [`mod@models::theta`] — [`fn@theta`] and [`fn@dynamic_theta`], the
//!     Theta method and its dynamic variant.
//!   - [`mod@models::croston`] — [`fn@croston`] for intermittent demand,
//!     in the classic, SBA, and TSB forms.
//!   - [`models::composite`] — [`fn@stl_forecast`], which pairs an STL
//!     decomposition with any [`Forecaster`].
//!   - [`mod@models::backtest`] — [`fn@backtest`], which refits a model on
//!     each cross-validation fold and scores the forecasts.
//!   - [`models::baselines`] — the baselines [`fn@naive`],
//!     [`fn@seasonal_naive`], [`fn@drift`], and [`fn@historic_average`].
//!   - [`models::regressors`] — [`fn@linear_regression`] (OLS),
//!     [`fn@ridge`], and [`fn@lasso`], and [`fn@lag_regression`],
//!     which regresses a series on its own lags, rolling means, and
//!     seasonal terms and forecasts recursively.
//!   - [`models::clustering`] — time-series clustering: [`fn@kmeans`]
//!     under Euclidean, DTW (with DTW barycenter averaging), or
//!     soft-DTW, [`fn@kshape`], and [`fn@kmedoids`], with silhouette
//!     and adjusted Rand scores.
//! - [`stats`] — moments, quantiles, and rolling windows; `acf`, `pacf`,
//!   and `ccf`; the periodogram and Welch PSD; and the elastic
//!   distances DTW, soft-DTW, and the shape-based distance.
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
//! [`transforms`], [`stats`], [`metrics`], [`splitters`],
//! and [`diagnostics`] are always built. Features choose the
//! rest:
//!
//! | Feature | Default | Enables |
//! | --- | --- | --- |
//! | `models` | yes | [`models`] and its re-exports at the crate root |
//! | `catch22` | yes | [`transforms::features::catch22`], and the `realfft` dependency |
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

#[cfg(feature = "datasets")]
#[cfg_attr(docsrs, doc(cfg(feature = "datasets")))]
pub mod datasets;
pub mod diagnostics;
pub mod error;
pub mod metrics;
#[cfg(feature = "models")]
#[cfg_attr(docsrs, doc(cfg(feature = "models")))]
pub mod models;
pub mod splitters;
pub mod stats;
pub mod transforms;

mod linalg;
mod validation;

#[cfg(feature = "arrow")]
#[cfg_attr(docsrs, doc(cfg(feature = "arrow")))]
pub mod arrow_compat;

#[cfg(feature = "polars")]
#[cfg_attr(docsrs, doc(cfg(feature = "polars")))]
pub mod polars_compat;

pub use error::{
    ArimaError, BaselineError, BoxCoxError, ClusteringError, CrostonError, DescriptiveError,
    DetrendError, DifferenceError, DistanceError, HoltWintersError, LoessError, MetricError,
    MstlError, RegressionError, SeasonalDecomposeError, SplitError, StlError, StlForecastError,
    ThetaError, YeoJohnsonError,
};
#[cfg(feature = "models")]
pub use models::{
    arima, arima_with_predictors, auto_arima, auto_holt_winters, backtest, backtest_with_intervals,
    backtest_with_predictors, croston, drift, dynamic_theta, historic_average, holt_winters,
    kmeans, kmedoids, kshape, lag_regression, lag_regression_with_predictors, lasso,
    linear_regression, naive, ridge, seasonal_naive, stl_forecast, theta, ArimaFit, ArimaMethod,
    ArimaOpts, AutoArimaOpts, AutoHoltWintersOpts, Backtest, BacktestError, BacktestFold, Baseline,
    BaselineFit, CrostonFit, CrostonOpts, CrostonVariant, ForecastInputError, ForecastResult,
    Forecaster, HoltWintersFit, HoltWintersOpts, KMeansFit, KMeansOpts, KMedoidsFit, KMedoidsInit,
    KMedoidsOpts, KShapeFit, KShapeOpts, LagRegressionFit, LagRegressionOpts, Penalty,
    RegressionFit, RegressionOpts, StlForecast, ThetaFit, ThetaOpts,
};
#[cfg(feature = "models")]
#[allow(deprecated)]
pub use models::{arima_with_exog, lag_regression_with_exog};
pub use transforms::{
    backward_fill, box_cox, center, deseasonalize, detrend, difference, ewma,
    features::{lag_matrix, LagMatrix},
    forward_fill, inv_box_cox, inv_yeo_johnson, linear_interpolate, loess, loess_at, min_max_scale,
    mstl, quantile_transform, robust_scale, seasonal_decompose, seasonal_difference, sma,
    standardize, stl, yeo_johnson, BoxCox, BoxCoxOutput, DecomposeMode, Decomposition,
    Deseasonalizer, Detrender, Differencer, Lambda, MinMaxScaler, Missing, MstlDecomposition,
    MstlOpts, OutputDistribution, QuantileTransformer, RobustScaler, SeasonalDecomposeOpts,
    SeasonalDifferencer, SeasonalWindow, StandardScaler, StlOpts, YeoJohnson, YeoJohnsonOutput,
};
