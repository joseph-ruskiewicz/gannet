//! Statistics that describe a series: moments and quantiles, rolling
//! windows, correlation functions, and spectra. Rolling statistics also
//! have `*_optional` variants that use `None` for undefined positions.
//!
//! **Descriptive.** [`mean`], [`variance`], [`std_dev`], [`skewness`],
//! [`kurtosis`], [`quantile`], [`quantiles`], and [`median`] summarise a
//! whole series. [`rolling_mean`], [`rolling_sum`], [`rolling_var`],
//! [`rolling_std`], [`rolling_min`], and [`rolling_max`] do it over a
//! trailing window.
//!
//! **Correlation.** [`acovf`], [`acf`], and [`pacf`] give the sample
//! autocovariance, autocorrelation, and partial autocorrelation
//! functions. [`acf_confint`] gives confidence intervals for the ACF,
//! and [`ccf`] the cross-correlation between two series.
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
pub(crate) mod distributions;
#[cfg(feature = "spectral")]
mod spectral;

pub use crate::error::DescriptiveError;
pub use correlation::{acf, acf_confint, acovf, ccf, pacf};
pub use descriptive::{
    kurtosis, mean, median, quantile, quantiles, rolling_max, rolling_max_optional, rolling_mean,
    rolling_mean_optional, rolling_min, rolling_min_optional, rolling_std, rolling_std_optional,
    rolling_sum, rolling_sum_optional, rolling_var, rolling_var_optional, skewness, std_dev,
    try_kurtosis, try_mean, try_median, try_quantile, try_quantiles, try_skewness, try_std_dev,
    try_variance, variance,
};
#[cfg(feature = "spectral")]
#[cfg_attr(docsrs, doc(cfg(feature = "spectral")))]
pub use spectral::{
    irfft, periodogram, rfft, rfftfreq, welch, Complex, Detrend, Psd, WelchOpts, Window,
};
