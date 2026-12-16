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
//! make a series stationary, and [`nsdiffs`] does the same for seasonal
//! differences. [`nsdiffs_with`] picks the seasonal test: seasonal
//! strength, OCSB, or Canova-Hansen.

mod autocorrelation;
mod causality;
pub(crate) mod dist;
mod heteroskedasticity;
mod normality;
mod order_selection;
mod period;
mod seasonality;
mod stationarity;

pub use autocorrelation::{LjungBox, ljung_box};
pub use causality::{
    CointegrationResult, EngleGrangerOpts, GrangerResult, JohansenResult, JohansenTrend,
    engle_granger, granger_causality, johansen,
};
pub use heteroskedasticity::{
    BreuschPaganForm, HeteroskedasticityTest, arch_lm, breusch_pagan, white,
};
pub use normality::{NormalityTest, jarque_bera, kolmogorov_smirnov, lilliefors, shapiro_wilk};
pub use order_selection::nsdiffs;
pub use order_selection::{SeasonalDiffTest, ndiffs, nsdiffs_with};
pub use period::{PeriodCandidate, detect_period, find_periods};
pub use seasonality::seasonal_strength;
pub use seasonality::{
    CanovaHansenResult, OcsbOpts, OcsbResult, SeasonalityTest, canova_hansen, friedman_test,
    kruskal_wallis_test, ocsb, qs_test,
};
pub use stationarity::{
    AdfOpts, BreakRegression, KpssRegression, KpssResult, LagSelection, PhillipsPerronOpts,
    UnitRootRegression, UnitRootResult, ZivotAndrewsOpts, ZivotAndrewsResult, adf, kpss,
    phillips_perron, zivot_andrews,
};
