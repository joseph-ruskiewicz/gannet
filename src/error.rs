//! Error types for gannet.

use thiserror::Error;

/// Errors returned by [`loess`](crate::smoothing::loess()) and related smoothers.
#[derive(Debug, Error, PartialEq)]
pub enum LoessError {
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

/// Errors returned by the baseline forecasts in [`mod@crate::models::naive`].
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
