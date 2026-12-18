//! Error types for gannet.

use thiserror::Error;

/// Errors returned by [`loess`](crate::transforms::smoothing::loess()) and related smoothers.
#[derive(Debug, Error, PartialEq)]
pub enum LoessError {
    /// One timestamp is required per observation.
    #[error("timestamps and observations must have equal length")]
    LengthMismatch,
    /// The numeric time axis must have a representable range.
    #[error("timestamps must be finite, strictly increasing and have finite range")]
    InvalidTimestamps,
    /// The smoothing span fell outside the valid `(0, 1]` range.
    #[error("span must be in (0, 1]; got {0}")]
    InvalidSpan(f64),
    /// The local-polynomial degree was not one of 0, 1, or 2.
    #[error("degree must be 0, 1, or 2; got {0}")]
    InvalidDegree(u8),
    /// The input series had no observations.
    #[error("input is empty")]
    Empty,
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
}

/// Errors returned by STL seasonal-trend decomposition.
#[derive(Debug, Error, PartialEq)]
pub enum StlError {
    /// The seasonal period was less than 2.
    #[error("period must be >= 2; got {0}")]
    InvalidPeriod(u32),
    /// The seasonal smoothing window was even or smaller than 7.
    #[error("seasonal_window must be odd and >= 7; got {0}")]
    InvalidSeasonalWindow(u32),
    /// The trend smoothing window was even.
    #[error("trend_window must be odd; got {0}")]
    InvalidTrendWindow(u32),
    /// The number of inner loop iterations was zero.
    #[error("inner_iters must be >= 1; got 0")]
    InvalidInnerIters,
    /// One of the jump step sizes was zero.
    #[error("{which}_jump must be >= 1; got 0")]
    InvalidJump {
        /// Name of the offending jump parameter (e.g. `"seasonal"`, `"trend"`).
        which: &'static str,
    },
    /// The series had fewer than `2*period` samples.
    #[error("series too short: needs >= 2*period samples, got {n} < {min}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// Multiplicative decomposition was requested on non-positive data.
    #[error("multiplicative mode requires strictly positive values; got {min}")]
    NonPositiveForMultiplicative {
        /// Smallest observed value, which was not strictly positive.
        min: f64,
    },
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// A LOESS error surfaced during STL smoothing.
    #[error(transparent)]
    Loess(#[from] LoessError),
}

/// Errors returned by MSTL, the multi-seasonal STL decomposition.
#[derive(Debug, Error, PartialEq)]
pub enum MstlError {
    /// No seasonal period was supplied.
    #[error("MSTL needs at least one seasonal period")]
    NoPeriods,
    /// The same seasonal period was supplied twice.
    #[error("MSTL periods must be distinct; got {0} more than once")]
    DuplicatePeriod(u32),
    /// The number of seasonal windows differed from the number of periods.
    #[error(
        "MSTL needs one seasonal window per period; got {windows} windows for {periods} periods"
    )]
    WindowCountMismatch {
        /// Number of seasonal periods supplied.
        periods: usize,
        /// Number of seasonal windows supplied.
        windows: usize,
    },
    /// The number of refinement iterations was zero.
    #[error("MSTL iterations must be >= 1; got 0")]
    InvalidIterations,
    /// One of the underlying STL fits failed.
    #[error(transparent)]
    Stl(#[from] StlError),
}

/// Errors returned by polynomial detrending.
#[derive(Debug, Error, PartialEq)]
pub enum DetrendError {
    /// Too few finite observations to fit a polynomial of this degree.
    #[error("detrending needs at least {min} finite observations; got {n}")]
    TooFewObservations {
        /// Number of finite observations supplied.
        n: usize,
        /// Minimum number required (`degree + 1`).
        min: usize,
    },
    /// The polynomial fit could not be solved in double precision.
    #[error("polynomial trend of degree {degree} is too ill-conditioned to fit")]
    IllConditioned {
        /// The requested polynomial degree.
        degree: usize,
    },
}

/// Errors returned by classical (moving-average) seasonal decomposition.
#[derive(Debug, Error, PartialEq)]
pub enum SeasonalDecomposeError {
    /// The seasonal period was less than 2.
    #[error("period must be >= 2; got {0}")]
    InvalidPeriod(u32),
    /// The series had fewer than `2*period` samples.
    #[error("series too short: needs >= 2*period samples, got {n} < {min}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// Multiplicative decomposition was requested on non-positive data.
    #[error("multiplicative mode requires strictly positive values; got {min}")]
    NonPositiveForMultiplicative {
        /// Smallest observed value, which was not strictly positive.
        min: f64,
    },
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
}

/// Errors returned by the Box-Cox transform and its lambda estimators.
#[derive(Debug, Error, PartialEq)]
pub enum BoxCoxError {
    /// The transform was applied to non-positive data.
    #[error("Box-Cox requires strictly positive values; got minimum {min}")]
    NonPositive {
        /// Smallest observed value, which was not strictly positive.
        min: f64,
    },
    /// The inverse transform was undefined because `1 + λ·y <= 0`.
    #[error("inverse Box-Cox is undefined: 1 + λ·y must be > 0; got y={value}, λ={lambda}")]
    NonInvertible {
        /// Value being inverted.
        value: f64,
        /// Lambda used for the inverse transform.
        lambda: f64,
    },
    /// Too few observations were supplied to estimate lambda.
    #[error("Box-Cox λ estimation needs at least {min} observations; got {n}")]
    TooFewObservations {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// The Guerrero estimator received a period below 2 or lacked a full cycle.
    #[error("Guerrero λ estimation needs period >= 2 and a full cycle; got period={0}")]
    InvalidPeriod(usize),
}

/// Errors returned by the Yeo-Johnson transform and its lambda estimators.
#[derive(Debug, Error, PartialEq)]
pub enum YeoJohnsonError {
    /// The inverse transform was undefined: the value lies outside the
    /// range the forward transform can produce for this lambda.
    #[error(
        "inverse Yeo-Johnson is undefined: y={value} is outside the transform's range for λ={lambda}"
    )]
    NonInvertible {
        /// Value being inverted.
        value: f64,
        /// Lambda used for the inverse transform.
        lambda: f64,
    },
    /// Too few finite observations were supplied to estimate lambda.
    #[error("Yeo-Johnson λ estimation needs at least {min} observations; got {n}")]
    TooFewObservations {
        /// Number of finite observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// The requested estimator is not defined for Yeo-Johnson
    /// (`Lambda::Guerrero` assumes positive data).
    #[error("Yeo-Johnson λ estimation supports Lambda::Mle and Lambda::Pearsonr, not Guerrero")]
    UnsupportedLambda,
}

/// Errors returned by the differencing transforms.
#[derive(Debug, Error, PartialEq)]
pub enum DifferenceError {
    /// The seasonal period was 0.
    #[error("seasonal differencing needs period >= 1")]
    InvalidPeriod,
    /// The series was too short to store the state the inverse needs.
    #[error("differencing needs at least {min} observations to fit; got {n}")]
    TooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
}

/// Errors returned by ARIMA model fitting and forecasting.
#[derive(Debug, Error, PartialEq)]
pub enum ArimaError {
    /// The requested `(p, d, q)` order was outside the supported ranges.
    #[error("invalid order: p={p}, d={d}, q={q}; need p,q in [0, 10] and d in [0, 2]")]
    InvalidOrder {
        /// Autoregressive order.
        p: u32,
        /// Differencing order.
        d: u32,
        /// Moving-average order.
        q: u32,
    },
    /// The series had too few observations for the requested order.
    #[error("series too short: need >= {min} observations for ARIMA({p},{d},{q}), got {n}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
        /// Autoregressive order.
        p: u32,
        /// Differencing order.
        d: u32,
        /// Moving-average order.
        q: u32,
    },
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// The Nelder-Mead optimizer hit its iteration cap without converging.
    #[error("Nelder-Mead failed to converge within {iters} iterations")]
    OptimizationFailed {
        /// Number of iterations attempted before giving up.
        iters: usize,
    },
    /// The starting-value regression had a singular normal-equations matrix.
    #[error("starting-value regression failed: singular normal-equations matrix")]
    Singular,
}

/// Errors returned by Holt-Winters exponential smoothing.
#[derive(Debug, Error, PartialEq)]
pub enum HoltWintersError {
    /// The level smoothing parameter fell outside `[0, 1]`.
    #[error("alpha must be in [0, 1]; got {0}")]
    InvalidAlpha(f64),
    /// The trend smoothing parameter fell outside `[0, 1]`.
    #[error("beta must be in [0, 1]; got {0}")]
    InvalidBeta(f64),
    /// The seasonal smoothing parameter fell outside `[0, 1]`.
    #[error("gamma must be in [0, 1]; got {0}")]
    InvalidGamma(f64),
    /// The trend damping parameter fell outside `(0, 1]`.
    #[error("phi must be in (0, 1]; got {0}")]
    InvalidPhi(f64),
    /// The series had too few samples to initialize the model.
    #[error("series too short: needs >= {min} samples, got {n}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// Multiplicative mode was requested on non-positive data.
    #[error("multiplicative mode requires strictly positive values; got {min}")]
    NonPositiveForMultiplicative {
        /// Smallest observed value, which was not strictly positive.
        min: f64,
    },
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
}

/// Errors returned by the baseline forecasts in `gannet::models::baselines`.
#[derive(Debug, Error, PartialEq)]
pub enum BaselineError {
    /// The series had too few samples for the method.
    #[error("series too short: needs >= {min} samples, got {n}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// The seasonal period was zero.
    #[error("seasonal period must be at least 1")]
    InvalidPeriod,
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
}

/// Errors returned by `stl_forecast`: either half of the pairing can fail.
///
/// `E` is the error type of the model fitted to the seasonally
/// adjusted series.
#[derive(Debug, Error, PartialEq)]
pub enum StlForecastError<E: std::error::Error> {
    /// The STL decomposition failed.
    #[error("STL decomposition failed: {0}")]
    Stl(StlError),
    /// Fitting the model to the seasonally adjusted series failed.
    #[error("fitting the seasonally adjusted series failed: {0}")]
    Model(E),
}

/// Errors returned by the Theta models.
#[derive(Debug, Error, PartialEq)]
pub enum ThetaError {
    /// The series had too few samples.
    #[error("series too short: needs >= {min} samples, got {n}")]
    SeriesTooShort {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// θ was below 1 or not finite.
    #[error("theta must be finite and >= 1; got {0}")]
    InvalidTheta(f64),
    /// The fixed smoothing weight fell outside `(0, 1]`.
    #[error("alpha must be in (0, 1]; got {0}")]
    InvalidAlpha(f64),
}

/// Errors returned by Croston's method.
#[derive(Debug, Error, PartialEq)]
pub enum CrostonError {
    /// The series was empty.
    #[error("series is empty")]
    Empty,
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// The input contained a negative value.
    #[error("demand must be non-negative")]
    Negative,
    /// A smoothing weight fell outside `(0, 1]`.
    #[error("alpha must be in (0, 1]; got {0}")]
    InvalidAlpha(f64),
}

/// Errors returned by checked forecast accuracy metrics.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum MetricError {
    /// The observed and forecast slices have different lengths.
    #[error("actual and forecast lengths differ: {actual} != {forecast}")]
    LengthMismatch {
        /// Number of observations.
        actual: usize,
        /// Number of forecast values.
        forecast: usize,
    },
}

/// Errors returned by checked time-series cross-validation splitters.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum SplitError {
    /// The initial training window must contain at least one observation.
    #[error("the training window must hold at least 1 point")]
    EmptyTrainingWindow,
    /// The forecast horizon must contain at least one observation.
    #[error("horizon must be at least 1")]
    EmptyHorizon,
    /// The step between split points must be positive.
    #[error("step must be at least 1")]
    EmptyStep,
}

/// Errors returned by checked descriptive statistics.
#[derive(Debug, Error, PartialEq)]
pub enum DescriptiveError {
    /// The input series is empty.
    #[error("input is empty")]
    EmptyInput,
    /// The input contains a NaN or infinite value.
    #[error("input contains a non-finite value")]
    NonFiniteInput,
    /// Too few observations were supplied for the requested statistic.
    #[error("need at least {min} observations, got {n}")]
    InsufficientObservations {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// A standardized moment was requested for a constant series.
    #[error("statistic is undefined for a zero-variance series")]
    ZeroVariance,
    /// The quantile level is outside `[0, 1]` or is not finite.
    #[error("quantile must be in [0, 1]; got {0}")]
    InvalidQuantile(f64),
    /// Finite input values overflowed or otherwise produced a non-finite result.
    #[error("finite input produced a non-finite result")]
    NonFiniteResult,
}

/// Errors returned by the regressions in `gannet::models::regressors`.
#[derive(Debug, Error, PartialEq)]
pub enum RegressionError {
    /// A regressor column's length differed from the others.
    #[error("column length mismatch: expected {expected}, got {got}")]
    LengthMismatch {
        /// Length the column should have had.
        expected: usize,
        /// Length it had.
        got: usize,
    },
    /// `predict` was given a different number of columns than the model
    /// was fitted with.
    #[error("expected {expected} regressor columns, got {got}")]
    ColumnCount {
        /// Number of regressors in the fitted model.
        expected: usize,
        /// Number of columns supplied.
        got: usize,
    },
    /// There were fewer observations than terms to estimate.
    #[error("too few observations: needs >= {min}, got {n}")]
    TooFewObservations {
        /// Number of observations supplied.
        n: usize,
        /// Minimum number of observations required.
        min: usize,
    },
    /// No regressors were given and no intercept was requested.
    #[error("nothing to fit: no regressors and no intercept")]
    NoRegressors,
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// The regressors were linearly dependent.
    #[error("regressors are collinear; drop a column or use ridge")]
    Singular,
    /// The lag list was empty, held a zero, or repeated a lag.
    #[error("lags must be non-empty, each >= 1, with no repeats")]
    InvalidLags,
    /// A rolling window was under 2 or repeated.
    #[error("rolling windows must each be >= 2, with no repeats")]
    InvalidWindow,
    /// A seasonal period or Fourier order was out of range.
    #[error("seasonal period must be >= 2, and Fourier terms need 1 <= k <= period / 2")]
    InvalidPeriod,
    /// The lasso's coordinate descent did not settle.
    #[error("lasso did not converge; rescale the regressors or raise lambda")]
    NotConverged,
    /// The ridge or lasso penalty was negative or not finite.
    #[error("lambda must be finite and >= 0; got {0}")]
    InvalidLambda(f64),
}

/// Errors returned by the distances in [`crate::stats`].
#[derive(Debug, Error, PartialEq)]
pub enum DistanceError {
    /// A series had no observations.
    #[error("series is empty")]
    Empty,
    /// The input contained NaN or infinite values.
    #[error("input contains non-finite values")]
    NonFinite,
    /// Two series had to be the same length and were not.
    #[error("series length mismatch: expected {expected}, got {got}")]
    LengthMismatch {
        /// Length of the first series.
        expected: usize,
        /// Length of the series that differed.
        got: usize,
    },
    /// A value was so large that squaring it could overflow.
    #[error("input values must not exceed 1e140 in magnitude")]
    TooLarge,
    /// The soft-DTW smoothing was zero, negative, not finite, or so
    /// small that its reciprocal overflows.
    #[error("gamma must be finite and > 0; got {0}")]
    InvalidGamma(f64),
}

/// Errors returned by the models in `gannet::models::clustering`.
#[derive(Debug, Error, PartialEq)]
pub enum ClusteringError {
    /// A series was empty, non-finite, or the wrong length, or the
    /// metric's parameters were invalid.
    #[error(transparent)]
    Distance(#[from] DistanceError),
    /// `k` was zero.
    #[error("k must be >= 1")]
    InvalidK,
    /// There were fewer series than clusters.
    #[error("too few series: needs >= {k}, got {n}")]
    TooFewSeries {
        /// Number of series supplied.
        n: usize,
        /// Number of clusters requested.
        k: usize,
    },
    /// Fewer than `k` of the series were distinct, so `k` clusters
    /// cannot each hold something different.
    #[error("fewer than {k} distinct series; lower k or drop the duplicates")]
    TooFewDistinctSeries {
        /// Number of clusters requested.
        k: usize,
    },
    /// The model cannot use this metric.
    #[error("{0}")]
    UnsupportedMetric(&'static str),
    /// A distance matrix was not square, was not symmetric where it has
    /// to be, held a negative or non-finite entry, or had a non-zero
    /// diagonal.
    #[error(
        "distance matrix must be square and symmetric, with finite, non-negative entries and a zero diagonal"
    )]
    InvalidMatrix,
    /// Labels and data disagreed in length, or the labels did not form
    /// at least two clusters where two are needed.
    #[error("{0}")]
    InvalidLabels(&'static str),
    /// Weights were the wrong length, negative, non-finite, or all zero.
    #[error("weights must match the series in number, be finite and >= 0, and not all be zero")]
    InvalidWeights,
}
