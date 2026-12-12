//! Statistics that describe a series: moments and quantiles, rolling
//! windows, correlation functions, and spectra. Rolling statistics also
//! have `*_optional` variants that use `None` for undefined positions.
//!
//! **Descriptive.** [`mean`], [`variance`], [`std_dev`], [`skewness`],
//! [`kurtosis`], [`quantile`], [`quantiles`], and [`median`] summarise a
//! whole series. [`rolling_mean`], [`rolling_sum`], [`rolling_var`],
//! [`rolling_std`], [`rolling_min`], [`rolling_max`], [`rolling_median`], and
//! [`rolling_quantile`] do it over a trailing window.
//!
//! **Correlation.** [`acovf`], [`acf`], and [`pacf`] give the sample
//! autocovariance, autocorrelation, and partial autocorrelation
//! functions. [`acf_confint`] gives confidence intervals for the ACF,
//! and [`ccf`] the cross-correlation between two series.
//!
//! **Distances.** [`euclidean`], [`dtw`], [`dtw_with_window`],
//! [`dtw_path`], [`soft_dtw`], [`soft_dtw_divergence`], and [`sbd`]
//! measure how far apart two series are, and [`lb_keogh`] bounds DTW
//! from below. [`pairwise_distances`] and [`cross_distances`] fill a
//! matrix under a chosen [`Metric`].
//!
//! **Spectral.** `periodogram` and `welch` estimate the power spectral
//! density, and `rfft`, `irfft`, and `rfftfreq` are the FFT helpers
//! under them. These need the `spectral` Cargo feature (on by default),
//! which pulls in `realfft`.
//!
//! Tests built on these, such as Ljung-Box, live in
//! [`diagnostics`](crate::diagnostics).

mod correlation;
mod descriptive;
mod distances;
pub(crate) mod distributions;
#[cfg(feature = "spectral")]
mod spectral;

pub use crate::error::DescriptiveError;
pub use correlation::{acf, acf_confint, acovf, ccf, pacf};
pub use descriptive::{
    kurtosis, mean, median, quantile, quantiles, rolling_max, rolling_max_optional, rolling_mean,
    rolling_mean_optional, rolling_median, rolling_median_optional, rolling_min,
    rolling_min_optional, rolling_quantile, rolling_quantile_optional, rolling_std,
    rolling_std_optional, rolling_sum, rolling_sum_optional, rolling_var, rolling_var_optional,
    skewness, std_dev, try_kurtosis, try_mean, try_median, try_quantile, try_quantiles,
    try_skewness, try_std_dev, try_variance, variance,
};
#[cfg(feature = "models")]
pub(crate) use distances::{
    check_collection, check_values, dtw_sq_bounded, envelope, euclidean_sq, lb_keogh_sq,
    pairwise_unchecked, soft_dtw_grad, soft_dtw_unchecked, Aligner, Prepared, Xcorr,
};
pub use distances::{
    cross_distances, dtw, dtw_path, dtw_with_window, euclidean, lb_keogh, pairwise_distances, sbd,
    sbd_with_shift, soft_dtw, soft_dtw_divergence, DistanceError, Metric,
};
#[cfg(feature = "spectral")]
#[cfg_attr(docsrs, doc(cfg(feature = "spectral")))]
pub use spectral::{
    irfft, periodogram, rfft, rfftfreq, welch, Complex, Detrend, Psd, WelchOpts, Window,
};
