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
//!   - [`transforms::features`] — trend, seasonal-dummy, Fourier, and
//!     lag ([`fn@lag_matrix`]) regressor columns. The `catch22` feature
//!     adds canonical catch22 and catch24 signal summaries.
//! - `models` — forecasting, regression, backtesting and clustering.
//!   Enable the `models` feature for these APIs.
//! - [`stats`] — moments, quantiles, and rolling windows; `acf`, `pacf`,
//!   and `ccf`; optional spectra (`spectral`); and the elastic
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
//! | `models` | yes | Forecasting and clustering in `gannet::models`, also re-exported at the crate root |
//! | `catch22` | yes | `transforms::features::catch22` and the `realfft` dependency |
//! | `spectral` | yes | Periodogram, Welch PSD and FFT helpers in [`stats`] via `realfft` and native kernels |
//! | `datasets` | no | Bundled series, labeled data and seeded generators in `gannet::datasets` |
//! | `serde` | no | Serialization of supported fitted transforms and models for trusted, version-matched snapshots. Does not enable `models`. |
//! | `neural` | no | DLinear and N-BEATS on CPU in `models::neural` via Burn. Enables `models`. |
//! | `arrow` | no | `arrow_compat` for Arrow 59 arrays and record batches. Enables `models`. |
//! | `polars` | no | `polars_compat` for Polars 0.54 series and frames. Enables `models`. |
//! | `polars-lazy` | no | `polars_compat::GannetExpr` for transforms, smoothing, gap filling, forecast metrics, decomposition and ARIMA forecasts. Enables `polars`. |
//!
//! To use only the core modules and spectrum analysis, add this dependency
//! to your `Cargo.toml` under `[dependencies]`.
//!
//! ```toml
//! gannet = { version = "0.1", default-features = false, features = ["spectral"] }
//! ```
//!
//! # Quick start
//!
//! STL works with all default features disabled. This example decomposes
//! six years of monthly observations and checks the first month.
//!
//! ```
//! use gannet::{stl, StlOpts};
//!
//! let y: Vec<_> = (0..72).map(|i| 10.0 + i as f64 * 0.2 + (i % 12) as f64).collect();
//! let d = stl(&y, StlOpts::new(12)).unwrap();
//! let first = d.trend[0] + d.seasonal[0] + d.residual[0];
//! assert!((first - y[0]).abs() < 1e-10);
//! ```
//!
//! See the [user guide](https://gannet-ts.dev/) for
//! longer worked examples.

#![cfg_attr(docsrs, feature(doc_cfg))]
#![deny(missing_docs)]

#[cfg(feature = "datasets")]
#[cfg_attr(docsrs, doc(cfg(feature = "datasets")))]
pub mod datasets;
pub mod detection;
pub use detection::{AnomalyMethod, ChangeMethod, anomaly_scores, change_points, detect_anomalies};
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

#[cfg(all(feature = "models", feature = "catch22"))]
pub use models::Catch22Classifier;
#[cfg(feature = "models")]
pub use models::MiniRocketClassifier;

pub use error::{
    ArimaError, BaselineError, BoxCoxError, ClusteringError, CrostonError, DescriptiveError,
    DetrendError, DifferenceError, DistanceError, HoltWintersError, LoessError, MetricError,
    MstlError, RegressionError, SeasonalDecomposeError, SplitError, StlError, StlForecastError,
    ThetaError, YeoJohnsonError,
};
#[cfg(feature = "models")]
pub use models::{
    Aggregation, ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts, AutoHoltWintersOpts, Backtest,
    BacktestError, BacktestFold, Baseline, BaselineFit, Calibration, Comparison, CrostonFit,
    CrostonOpts, CrostonVariant, DtwKnn, DtwKnnRegressor, EtsFit, ForecastInputError,
    ForecastResult, Forecaster, HoltWintersFit, HoltWintersOpts, KMeansFit, KMeansOpts,
    KMedoidsFit, KMedoidsInit, KMedoidsOpts, KShapeFit, KShapeOpts, LagRegressionFit,
    LagRegressionOpts, MultiStepFit, Penalty, Pipeline, RegressionFit, RegressionOpts, StlForecast,
    Strategy, ThetaFit, ThetaOpts, Transform, TryForecaster, WorkflowFit, arima,
    arima_with_predictors, auto_arima, auto_ets, auto_holt_winters, backtest,
    backtest_with_intervals, backtest_with_predictors, compare_models, conformal_radii, croston,
    drift, dynamic_theta, historic_average, holt_winters, kmeans, kmedoids, kshape, lag_regression,
    lag_regression_with_predictors, lasso, linear_regression, multi_step, naive, parameter_grid,
    ridge, seasonal_naive, stl_forecast, theta,
};
#[cfg(feature = "models")]
#[allow(deprecated)]
pub use models::{arima_with_exog, lag_regression_with_exog};
pub use transforms::{
    BoxCox, BoxCoxOutput, DecomposeMode, Decomposition, Deseasonalizer, Detrender, Differencer,
    Lambda, MinMaxScaler, Missing, MstlDecomposition, MstlOpts, OutputDistribution,
    QuantileTransformer, RobustScaler, SeasonalDecomposeOpts, SeasonalDifferencer, SeasonalWindow,
    StandardScaler, StlOpts, YeoJohnson, YeoJohnsonOutput, backward_fill, box_cox, center,
    deseasonalize, detrend, difference, ewma,
    features::{LagMatrix, lag_matrix},
    forward_fill, inv_box_cox, inv_yeo_johnson, linear_interpolate, loess, loess_at, loess_timed,
    loess_timed_at, min_max_scale, mstl, quantile_transform, robust_scale, seasonal_decompose,
    seasonal_difference, sma, standardize, stl, yeo_johnson,
};
