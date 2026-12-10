//! Statistics that describe a series: moments and quantiles, rolling
//! windows, correlation functions, and spectra.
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
#[cfg(feature = "spectral")]
mod spectral;

pub use correlation::{acf, acf_confint, acovf, ccf, pacf};
pub use descriptive::{
    kurtosis, mean, median, quantile, quantiles, rolling_max, rolling_mean, rolling_min,
    rolling_std, rolling_sum, rolling_var, skewness, std_dev, variance,
};
#[cfg(feature = "spectral")]
#[cfg_attr(docsrs, doc(cfg(feature = "spectral")))]
pub use spectral::{
    irfft, periodogram, rfft, rfftfreq, welch, Complex, Detrend, Psd, WelchOpts, Window,
};
