//! Diagnostics: statistical tests on a series or on a model's residuals.
//!
//! **Residual autocorrelation.** [`ljung_box`] tests residuals for
//! leftover serial correlation.
//!
//! **Residual normality.** [`jarque_bera`], [`shapiro_wilk`], and
//! [`lilliefors`] test whether residuals look normal.
//! [`kolmogorov_smirnov`] does it against a normal distribution with
//! known parameters.
//!
//! **Residual variance.** [`arch_lm`] tests for volatility that
//! clusters in time. [`breusch_pagan`] and [`white`] test for variance
//! that depends on explanatory variables.
//!
//! **Relationships between series.** [`granger_causality`] tests
//! whether one series helps predict another. [`engle_granger`] and
//! [`johansen`] test for cointegration.
//!
//! **Stationarity.** [`kpss`] tests the null of stationarity. [`adf`],
//! [`phillips_perron`], and [`zivot_andrews`] test the null of a unit
//! root, the last allowing one structural break.
//!
//! **Seasonality.** [`qs_test`], [`friedman_test`], and
//! [`kruskal_wallis_test`] test whether a series is seasonal.
//! [`canova_hansen`] tests whether its seasonal pattern is stable, and
//! [`ocsb`] tests for a seasonal unit root.
//!
//! **Period detection.** [`detect_period`] and [`find_periods`] infer
//! the seasonal period from peaks in the autocorrelation.
//!
//! **Differencing order.** [`ndiffs`] counts the differences needed to
//! make a series stationary, and `nsdiffs` does the same for seasonal
//! differences. [`nsdiffs_with`] picks the seasonal test: seasonal
//! strength, OCSB, or Canova-Hansen.
//!
//! `nsdiffs` and `seasonal_strength` decompose the series, so they need
//! the `models` Cargo feature.

mod autocorrelation;
mod causality;
pub(crate) mod dist;
mod heteroskedasticity;
mod normality;
mod order_selection;
mod period;
mod seasonality;
mod stationarity;

pub use autocorrelation::{ljung_box, LjungBox};
pub use causality::{
    engle_granger, granger_causality, johansen, CointegrationResult, EngleGrangerOpts,
    GrangerResult, JohansenResult, JohansenTrend,
};
pub use heteroskedasticity::{
    arch_lm, breusch_pagan, white, BreuschPaganForm, HeteroskedasticityTest,
};
pub use normality::{jarque_bera, kolmogorov_smirnov, lilliefors, shapiro_wilk, NormalityTest};
#[cfg(feature = "models")]
#[cfg_attr(docsrs, doc(cfg(feature = "models")))]
pub use order_selection::nsdiffs;
pub use order_selection::{ndiffs, nsdiffs_with, SeasonalDiffTest};
pub use period::{detect_period, find_periods, PeriodCandidate};
#[cfg(feature = "models")]
#[cfg_attr(docsrs, doc(cfg(feature = "models")))]
pub use seasonality::seasonal_strength;
pub use seasonality::{
    canova_hansen, friedman_test, kruskal_wallis_test, ocsb, qs_test, CanovaHansenResult, OcsbOpts,
    OcsbResult, SeasonalityTest,
};
pub use stationarity::{
    adf, kpss, phillips_perron, zivot_andrews, AdfOpts, BreakRegression, KpssRegression,
    KpssResult, LagSelection, PhillipsPerronOpts, UnitRootRegression, UnitRootResult,
    ZivotAndrewsOpts, ZivotAndrewsResult,
};
