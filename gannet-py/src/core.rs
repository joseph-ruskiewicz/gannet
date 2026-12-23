//! The calls into gannet, shared by the NumPy functions and the Polars
//! expressions. Errors are plain strings so each side can wrap them in
//! its own exception type.

pub(crate) mod numeric;
pub(crate) mod workflow;
use workflow::TrainedDetails;

use gannet::diagnostics::{
    self, AdfOpts, BreakRegression, BreuschPaganForm, EngleGrangerOpts, JohansenTrend,
    KpssRegression, LagSelection, OcsbOpts, OcsbResult, PhillipsPerronOpts, SeasonalDiffTest,
    UnitRootRegression, UnitRootResult, ZivotAndrewsOpts,
};
use gannet::models::clustering::{
    self, KMeansFit, KMeansOpts, KMedoidsAssignment, KMedoidsFit, KMedoidsInit, KMedoidsOpts,
    KShapeFit, KShapeOpts,
};
use gannet::splitters::{ExpandingWindowSplit, SlidingWindowSplit, Split};
use gannet::stats::Metric;
use gannet::stats::{Detrend, WelchOpts, Window};
use gannet::transforms::features::catch22;
use gannet::transforms::smoothing::{alpha_from_half_life, alpha_from_span};
use gannet::{
    ArimaFit, ArimaMethod, ArimaOpts, AutoArimaOpts, AutoHoltWintersOpts, Backtest, BaselineFit,
    CrostonFit, CrostonOpts, CrostonVariant, DecomposeMode, Decomposition, ForecastResult,
    Forecaster, HoltWintersFit, LagRegressionFit, LagRegressionOpts, Lambda, MstlDecomposition,
    MstlOpts, OutputDistribution, RegressionFit, RegressionOpts, SeasonalDecomposeOpts,
    StlForecast, StlOpts, ThetaFit, ThetaOpts, TryForecaster,
};
use serde::Deserialize;

/// Tail mass for a prediction interval given as a percentage, such as 95.
fn alpha(level: f64) -> Result<f64, String> {
    if level > 0.0 && level < 100.0 {
        Ok(1.0 - level / 100.0)
    } else {
        Err(format!("level must be between 0 and 100, got {level}"))
    }
}

pub fn seasonal_naive_forecast(
    y: &[f64],
    period: u32,
    steps: usize,
    level: f64,
) -> Result<ForecastResult, String> {
    let alpha = alpha(level)?;
    let fit = gannet::seasonal_naive(y, period).map_err(|e| e.to_string())?;
    Ok(fit.forecast_with_intervals(steps, alpha))
}

pub fn stl(
    y: &[f64],
    period: u32,
    settings: &numeric::StlSettings,
) -> Result<Decomposition, String> {
    gannet::stl(y, settings.options(period)?).map_err(|e| e.to_string())
}

pub fn adf(y: &[f64], options: &TestSpec) -> Result<UnitRootResult, String> {
    let opts = AdfOpts::default()
        .with_regression(options.unit_root_regression()?)
        .with_max_lag(options.max_lag)
        .with_lag_selection(options.lag_selection()?);
    Ok(diagnostics::adf(y, opts))
}

/// The strongest seasonal period, or `None` when the series shows no
/// repeating pattern.
pub fn detect_period(y: &[f64], max_period: Option<usize>) -> Option<usize> {
    diagnostics::detect_period(y, max_period)
}

pub fn ocsb(y: &[f64], period: usize) -> Result<OcsbResult, String> {
    if period < 2 {
        return Err(format!("period must be at least 2, got {period}"));
    }
    Ok(diagnostics::ocsb(y, period, OcsbOpts::new()))
}

/// Fit `y` on the columns of `x` by `method`: "ols", "ridge", or "lasso".
pub fn regression(
    y: &[f64],
    x: &[&[f64]],
    method: &str,
    penalty: f64,
    fit_intercept: bool,
) -> Result<RegressionFit, String> {
    let opts = RegressionOpts::new().with_fit_intercept(fit_intercept);
    match method {
        "ols" => gannet::linear_regression(y, x, opts),
        "ridge" => gannet::ridge(y, x, penalty, opts),
        "lasso" => gannet::lasso(y, x, penalty, opts),
        other => return Err(format!("unknown regression method {other:?}")),
    }
    .map_err(|e| e.to_string())
}

/// What a lag regression is built from. Zero switches a term off.
#[derive(Deserialize, Clone, Debug)]
pub struct LagSpec {
    pub lags: Vec<usize>,
    pub rolling_means: Vec<usize>,
    pub trend: bool,
    pub seasonal_dummies: usize,
    pub fourier_period: f64,
    pub fourier_k: usize,
    pub ridge: f64,
    pub lasso: f64,
    pub fit_intercept: bool,
}

impl LagSpec {
    fn opts(&self) -> Result<LagRegressionOpts, String> {
        let mut opts = LagRegressionOpts::new(&self.lags)
            .with_rolling_means(&self.rolling_means)
            .with_trend(self.trend)
            .with_fit_intercept(self.fit_intercept);
        if self.seasonal_dummies != 0 {
            opts = opts.with_seasonal_dummies(self.seasonal_dummies);
        }
        if self.fourier_k != 0 {
            opts = opts.with_fourier(self.fourier_period, self.fourier_k);
        }
        match (self.ridge != 0.0, self.lasso != 0.0) {
            (true, true) => return Err("give `ridge` or `lasso`, not both".into()),
            (true, false) => opts = opts.with_ridge(self.ridge),
            (false, true) => opts = opts.with_lasso(self.lasso),
            (false, false) => {}
        }
        Ok(opts)
    }
}

impl LagSpec {
    /// A name for each coefficient, in the order the fit returns them.
    pub fn term_names(&self, n_predictors: usize) -> Vec<String> {
        let mut names: Vec<String> = self.lags.iter().map(|k| format!("lag_{k}")).collect();
        names.extend(
            self.rolling_means
                .iter()
                .map(|w| format!("rolling_mean_{w}")),
        );
        if self.trend {
            names.push("trend".into());
        }
        names.extend((1..self.seasonal_dummies).map(|s| format!("season_{s}")));
        for j in 1..=self.fourier_k {
            // The sine is left out where it is zero at every row.
            if 2.0 * j as f64 != self.fourier_period {
                names.push(format!("sin_{j}"));
            }
            names.push(format!("cos_{j}"));
        }
        names.extend((0..n_predictors).map(|i| format!("predictor_{i}")));
        names
    }
}

/// Fit a regression on lags.
pub fn lag_regression(
    y: &[f64],
    predictors: &[&[f64]],
    spec: &LagSpec,
) -> Result<LagRegressionFit, String> {
    gannet::lag_regression_with_predictors(y, predictors, spec.opts()?).map_err(|e| e.to_string())
}

/// Forecast from a fitted lag regression. With outside regressors the
/// number of steps is the length of `future_predictors`'s columns.
pub fn lag_forecast(
    fit: &LagRegressionFit,
    future_predictors: &[&[f64]],
    steps: usize,
    level: f64,
) -> Result<ForecastResult, String> {
    fit.forecast_with_intervals_checked(steps, future_predictors, alpha(level)?)
        .map_err(text)
}

// ---- shared helpers ------------------------------------------------------

fn text(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn all_finite(y: &[f64], what: &str) -> Result<(), String> {
    if y.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(format!("{what} has a non-finite value"))
    }
}

fn same_length(a: &[f64], b: &[f64], what: &str) -> Result<(), String> {
    if a.len() == b.len() {
        Ok(())
    } else {
        Err(format!(
            "{what} differ in length: {} and {}",
            a.len(),
            b.len()
        ))
    }
}

/// "additive" or "multiplicative".
pub fn decompose_mode(name: &str) -> Result<DecomposeMode, String> {
    match name {
        "additive" => Ok(DecomposeMode::Additive),
        "multiplicative" => Ok(DecomposeMode::Multiplicative),
        other => Err(format!(
            "mode must be \"additive\" or \"multiplicative\", got {other:?}"
        )),
    }
}

/// "uniform" or "normal".
pub fn output_distribution(name: &str) -> Result<OutputDistribution, String> {
    match name {
        "uniform" => Ok(OutputDistribution::Uniform),
        "normal" => Ok(OutputDistribution::Normal),
        other => Err(format!(
            "output must be \"uniform\" or \"normal\", got {other:?}"
        )),
    }
}

/// How to choose a power transform's lambda: a fixed value, or an
/// estimator by name ("mle", "pearsonr", "guerrero").
pub fn lambda(fixed: Option<f64>, method: &str, period: usize) -> Result<Lambda, String> {
    if let Some(value) = fixed {
        return Ok(Lambda::Fixed(value));
    }
    match method {
        "mle" => Ok(Lambda::Mle),
        "pearsonr" => Ok(Lambda::Pearsonr),
        "guerrero" if period >= 2 => Ok(Lambda::Guerrero { period }),
        "guerrero" => Err("the guerrero method needs `period`, at least 2".into()),
        other => Err(format!(
            "lmbda must be a number, \"mle\", \"pearsonr\", or \"guerrero\", got {other:?}"
        )),
    }
}

// ---- models --------------------------------------------------------------

/// A model chosen at run time: its name and its settings. Both surfaces
/// build one of these and call [`ModelSpec::fit`]. Fields a model does
/// not use are ignored.
#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSpec {
    pub search: numeric::Search,
    pub horizon: usize,
    pub workflow: Option<Box<workflow::Workflow>>,
    /// "arima", "auto_arima", "holt_winters", "theta", "naive",
    /// "seasonal_naive", "drift", "historic_average", "croston",
    /// "lag_regression", or "stl".
    pub model: String,
    /// Seasonal period. Zero or one means no seasonal part.
    pub period: u32,
    /// ARIMA `(p, d, q)`.
    pub order: [u32; 3],
    /// ARIMA `(P, D, Q)`. The seasonal period is `period`.
    pub seasonal_order: [u32; 3],
    pub include_constant: bool,
    /// ARIMA estimation: "css", "mle", or "css-mle".
    pub method: String,
    /// Holt-Winters: include a trend.
    pub trend: bool,
    /// Holt-Winters: damp the trend.
    pub damped: bool,
    /// "additive" or "multiplicative". `None` is the model's default.
    pub seasonal: Option<String>,
    /// Smoothing weights. `None` estimates them (Croston: 0.1).
    pub alpha: Option<f64>,
    pub beta: Option<f64>,
    pub gamma: Option<f64>,
    pub phi: Option<f64>,
    pub theta: f64,
    /// Theta: refit the trend line at every step.
    pub dynamic: bool,
    /// Croston: "classic", "sba", or "tsb".
    pub variant: String,
    /// Croston: weight for the intervals. `None` uses `alpha`.
    pub interval_alpha: Option<f64>,
    /// STL: use the robust fit.
    pub robust: bool,
    /// STL: the model for the seasonally adjusted series.
    pub inner: Option<Box<ModelSpec>>,
    /// The lag regression's terms.
    pub lag: Option<LagSpec>,
}

impl Default for ModelSpec {
    fn default() -> Self {
        ModelSpec {
            search: Default::default(),
            model: String::new(),
            workflow: None,
            horizon: 0,
            period: 0,
            order: [0; 3],
            seasonal_order: [0; 3],
            include_constant: true,
            method: "css".into(),
            trend: true,
            damped: false,
            seasonal: None,
            alpha: None,
            beta: None,
            gamma: None,
            phi: None,
            theta: 2.0,
            dynamic: false,
            variant: "classic".into(),
            interval_alpha: None,
            robust: false,
            inner: None,
            lag: None,
        }
    }
}

/// The error of an inner model, for `gannet::stl_forecast`.
#[derive(Debug)]
struct SpecError(String);

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SpecError {}

/// Point forecasts with no error model behind them. The interval
/// bounds are NaN; callers check [`ModelSpec::point_only`] first.
fn point_only(mean: Vec<f64>) -> ForecastResult {
    let nan = vec![f64::NAN; mean.len()];
    ForecastResult {
        mean,
        variance: nan.clone(),
        lower: nan.clone(),
        upper: nan,
    }
}

/// A fitted model. One type for every model, so both surfaces can
/// forecast from it and read what was estimated.
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Fit {
    Ets(gannet::EtsFit),
    Multi(gannet::MultiStepFit),
    Workflow(Box<workflow::Trained>),
    Arima(ArimaFit),
    HoltWinters(HoltWintersFit),
    Theta(ThetaFit),
    Baseline(BaselineFit),
    Croston(CrostonFit),
    Lagged(LagRegressionFit),
    Stl(Box<StlForecast<Fit>>),
}

impl Forecaster for Fit {
    fn try_forecast(
        &self,
        steps: usize,
        future: &[&[f64]],
    ) -> Result<Vec<f64>, gannet::ForecastInputError> {
        if let Self::Arima(f) = self {
            return f.try_forecast(steps, future);
        }
        if let Self::Lagged(f) = self {
            return f.forecast_checked(steps, future);
        }
        if let Self::Multi(f) = self {
            return f.try_forecast(steps, future);
        }
        if let Self::Workflow(f) = self {
            return f.try_forecast(steps, future);
        }
        if let Self::Stl(f) = self {
            return f.try_forecast(steps, future);
        }
        if !future.is_empty() {
            return Err(gannet::ForecastInputError::ColumnCount {
                expected: 0,
                actual: future.len(),
            });
        }
        Ok(self.forecast(steps))
    }

    fn try_forecast_with_intervals(
        &self,
        steps: usize,
        future: &[&[f64]],
        alpha: f64,
    ) -> Result<ForecastResult, gannet::ForecastInputError> {
        if let Self::Arima(f) = self {
            return f.try_forecast_with_intervals(steps, future, alpha);
        }
        if let Self::Lagged(f) = self {
            return f.forecast_with_intervals_checked(steps, future, alpha);
        }
        if !future.is_empty() {
            return Err(gannet::ForecastInputError::ColumnCount {
                expected: 0,
                actual: future.len(),
            });
        }
        if !(0. < alpha && alpha < 1.) {
            return Err(gannet::ForecastInputError::InvalidAlpha);
        }
        match self {
            Self::Multi(f) => f.try_forecast_with_intervals(steps, future, alpha),
            Self::Workflow(f) => f.try_forecast_with_intervals(steps, future, alpha),
            Self::Stl(f) => f.try_forecast_with_intervals(steps, future, alpha),
            _ => Ok(self.forecast_with_intervals(steps, alpha)),
        }
    }

    fn forecast(&self, steps: usize) -> Vec<f64> {
        match self {
            Fit::Workflow(f) => f.forecast(steps),
            Fit::Ets(f) => f.forecast(steps),
            Fit::Multi(f) => f.forecast(steps),
            Fit::Arima(f) => f.forecast(steps),
            Fit::HoltWinters(f) => f.forecast(steps),
            Fit::Theta(f) => f.forecast(steps),
            Fit::Baseline(f) => f.forecast(steps),
            Fit::Croston(f) => f.forecast(steps),
            Fit::Lagged(f) => f.forecast(steps).unwrap_or_else(|_| vec![f64::NAN; steps]),
            Fit::Stl(f) => f.forecast(steps),
        }
    }

    /// Croston has no error model, so its bounds are NaN.
    fn forecast_with_intervals(&self, steps: usize, alpha: f64) -> ForecastResult {
        match self {
            Fit::Workflow(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Ets(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Multi(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Arima(f) => f.forecast_with_intervals(steps, alpha),
            Fit::HoltWinters(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Theta(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Baseline(f) => f.forecast_with_intervals(steps, alpha),
            Fit::Croston(f) => point_only(f.forecast(steps)),
            Fit::Lagged(f) => f
                .forecast_with_intervals(steps, alpha)
                .unwrap_or_else(|_| point_only(vec![f64::NAN; steps])),
            Fit::Stl(f) => f.forecast_with_intervals(steps, alpha),
        }
    }
}

const ETS_FIT: [(&str, Kind); 10] = [
    ("multiplicative_error", Kind::Bool),
    ("trend", Kind::Bool),
    ("period", Kind::Int),
    ("multiplicative_season", Kind::Bool),
    ("alpha", Kind::Float),
    ("beta", Kind::Float),
    ("gamma", Kind::Float),
    ("phi", Kind::Float),
    ("aicc", Kind::Float),
    ("sigma2", Kind::Float),
];
const MULTI_FIT: [(&str, Kind); 3] = [
    ("horizon", Kind::Int),
    ("intercepts", Kind::Floats),
    ("coefficients", Kind::Floats),
];

const ARIMA_FIT: [(&str, Kind); 19] = [
    ("order", Kind::Ints),
    ("seasonal_order", Kind::Ints),
    ("period", Kind::Int),
    ("ar", Kind::Floats),
    ("ma", Kind::Floats),
    ("seasonal_ar", Kind::Floats),
    ("seasonal_ma", Kind::Floats),
    ("intercept", Kind::Float),
    ("ar_se", Kind::Floats),
    ("ma_se", Kind::Floats),
    ("seasonal_ar_se", Kind::Floats),
    ("seasonal_ma_se", Kind::Floats),
    ("intercept_se", Kind::Float),
    ("sigma2", Kind::Float),
    ("log_likelihood", Kind::Float),
    ("aic", Kind::Float),
    ("aicc", Kind::Float),
    ("bic", Kind::Float),
    ("n_obs", Kind::Int),
];

const HOLT_WINTERS_FIT: [(&str, Kind); 8] = [
    ("alpha", Kind::Float),
    ("beta", Kind::Float),
    ("gamma", Kind::Float),
    ("phi", Kind::Float),
    ("level", Kind::Float),
    ("trend", Kind::Float),
    ("seasonal", Kind::Floats),
    ("sse", Kind::Float),
];

const THETA_FIT: [(&str, Kind); 6] = [
    ("theta", Kind::Float),
    ("alpha", Kind::Float),
    ("initial_level", Kind::Float),
    ("intercept", Kind::Float),
    ("slope", Kind::Float),
    ("sigma", Kind::Float),
];

const BASELINE_FIT: [(&str, Kind); 2] = [("sigma", Kind::Float), ("slope", Kind::Float)];

const CROSTON_FIT: [(&str, Kind); 6] = [
    ("alpha", Kind::Float),
    ("interval_alpha", Kind::Float),
    ("demand_size", Kind::Float),
    ("interval", Kind::Float),
    ("probability", Kind::Float),
    ("rate", Kind::Float),
];

const LAGGED_FIT: [(&str, Kind); 6] = [
    ("intercept", Kind::Float),
    ("coefficients", Kind::Floats),
    ("std_errors", Kind::Floats),
    ("r_squared", Kind::Float),
    ("adj_r_squared", Kind::Float),
    ("sigma2", Kind::Float),
];

impl Fit {
    /// The values behind [`ModelSpec::fit_schema`], in its order.
    fn values(&self) -> Vec<Value> {
        use Value::*;
        match self {
            Fit::Ets(f) => vec![
                Bool(f.multiplicative_error),
                Bool(f.trend),
                Int(f.period),
                Bool(f.multiplicative_season),
                Float(f.alpha),
                Float(f.beta),
                Float(f.gamma),
                Float(f.phi),
                Float(f.aicc),
                Float(f.sigma2),
            ],
            Fit::Multi(f) => vec![
                Int(f.horizon()),
                Floats(f.intercepts.clone()),
                Floats(f.coefficients.concat()),
            ],
            Fit::Workflow(f) => f.values(),
            Fit::Arima(f) => {
                let o = &f.opts;
                let ints = |v: [u32; 3]| Ints(v.iter().map(|&x| x as usize).collect());
                vec![
                    ints([o.p(), o.d(), o.q()]),
                    ints([o.seasonal_p(), o.seasonal_d(), o.seasonal_q()]),
                    Int(o.seasonal_period() as usize),
                    Floats(f.phi.clone()),
                    Floats(f.theta.clone()),
                    Floats(f.seasonal_phi.clone()),
                    Floats(f.seasonal_theta.clone()),
                    Float(f.intercept),
                    Floats(f.phi_se.clone()),
                    Floats(f.theta_se.clone()),
                    Floats(f.seasonal_phi_se.clone()),
                    Floats(f.seasonal_theta_se.clone()),
                    Float(f.intercept_se),
                    Float(f.sigma2),
                    Float(f.log_likelihood),
                    Float(f.aic),
                    Float(f.aicc),
                    Float(f.bic),
                    Int(f.n_obs),
                ]
            }
            Fit::HoltWinters(f) => vec![
                Float(f.opts.alpha()),
                Float(f.opts.beta()),
                Float(f.opts.gamma()),
                Float(f.opts.phi()),
                Float(f.level),
                Float(f.trend),
                Floats(f.seasonal.clone()),
                Float(f.sse),
            ],
            Fit::Theta(f) => vec![
                Float(f.theta),
                Float(f.alpha),
                Float(f.initial_level),
                Float(f.intercept),
                Float(f.slope),
                Float(f.sigma),
            ],
            Fit::Baseline(f) => vec![Float(f.sigma), Float(f.slope)],
            Fit::Croston(f) => vec![
                Float(f.alpha),
                Float(f.interval_alpha),
                Float(f.demand_size),
                Float(f.interval),
                Float(f.probability),
                Float(f.rate),
            ],
            Fit::Lagged(f) => {
                let r = &f.regression;
                vec![
                    Float(r.intercept),
                    Floats(r.coefficients.clone()),
                    Floats(r.std_errors.clone()),
                    Float(r.r_squared),
                    Float(r.adj_r_squared),
                    Float(r.sigma2),
                ]
            }
            Fit::Stl(f) => f.model.values(),
        }
    }

    fn schema(&self) -> Schema {
        match self {
            Fit::Ets(_) => ETS_FIT.to_vec(),
            Fit::Multi(_) => MULTI_FIT.to_vec(),
            Fit::Workflow(f) => f.schema(),
            Fit::Arima(_) => ARIMA_FIT.to_vec(),
            Fit::HoltWinters(_) => HOLT_WINTERS_FIT.to_vec(),
            Fit::Theta(_) => THETA_FIT.to_vec(),
            Fit::Baseline(_) => BASELINE_FIT.to_vec(),
            Fit::Croston(_) => CROSTON_FIT.to_vec(),
            Fit::Lagged(_) => LAGGED_FIT.to_vec(),
            Fit::Stl(f) => f.model.schema(),
        }
    }

    /// What was estimated, by name. An STL model reports its inner
    /// model.
    pub fn details(&self) -> Vec<(&'static str, Value)> {
        let mut details: Vec<_> = self
            .schema()
            .into_iter()
            .map(|(name, _)| name)
            .zip(self.values())
            .collect();
        if let Self::Arima(f) = self
            && !f.beta.is_empty()
        {
            details.push(("beta", Value::Floats(f.beta.clone())));
            details.push(("beta_se", Value::Floats(f.beta_se.clone())));
        }
        details
    }

    /// One-step-ahead fitted values for the `n` points the model was
    /// fitted to. NaN where the model has no value yet.
    pub fn fitted(&self, n: usize) -> Vec<f64> {
        match self {
            Fit::Workflow(f) => f.fitted(n),
            Fit::Ets(f) => f.fitted.clone(),
            Fit::Multi(f) => f.fitted.clone(),
            Fit::Arima(f) => f.fitted.clone(),
            Fit::HoltWinters(f) => f.fitted.clone(),
            Fit::Theta(f) => f.fitted.clone(),
            Fit::Baseline(f) => f.fitted.clone(),
            Fit::Croston(f) => f.fitted.clone(),
            Fit::Lagged(f) => {
                let fitted = &f.regression.fitted;
                padded(n.saturating_sub(fitted.len()), fitted.clone())
            }
            Fit::Stl(f) => f
                .model
                .fitted(n)
                .iter()
                .zip(&f.decomposition.seasonal)
                .map(|(v, s)| match f.mode {
                    DecomposeMode::Additive => v + s,
                    DecomposeMode::Multiplicative => v * s,
                })
                .collect(),
        }
    }

    /// `y − fitted` for the series the model was fitted to.
    pub fn residuals(&self, y: &[f64]) -> Vec<f64> {
        y.iter()
            .zip(self.fitted(y.len()))
            .map(|(y, f)| y - f)
            .collect()
    }

    /// Forecast `steps` ahead with a `level` percent interval.
    pub fn forecast_at(
        &self,
        steps: usize,
        level: f64,
        future: &[&[f64]],
    ) -> Result<ForecastResult, String> {
        self.try_forecast_with_intervals(steps, future, alpha(level)?)
            .map_err(text)
    }
}

impl ModelSpec {
    /// True for a model with no prediction intervals.
    pub fn point_only(&self) -> bool {
        self.model == "croston" || self.workflow.as_ref().is_some_and(|w| w.point_only())
    }

    fn mode(&self, default: DecomposeMode) -> Result<DecomposeMode, String> {
        self.seasonal.as_deref().map_or(Ok(default), decompose_mode)
    }

    pub fn fit_with_predictors(&self, y: &[f64], predictors: &[&[f64]]) -> Result<Fit, String> {
        if predictors.is_empty() {
            return self.fit(y);
        }
        if self.model == "lag_regression" {
            return self.fit_lag(y, predictors);
        }
        if self.model != "arima" {
            return Err("predictors require an arima or lag_regression model".into());
        }
        gannet::arima_with_predictors(y, predictors, self.arima_opts()?)
            .map(Fit::Arima)
            .map_err(text)
    }

    pub fn forecast_with_predictors(
        &self,
        y: &[f64],
        predictors: &[&[f64]],
        future: &[&[f64]],
        steps: usize,
        level: f64,
    ) -> Result<ForecastResult, String> {
        let alpha = alpha(level)?;
        let fit = self.fit_with_predictors(y, predictors)?;
        fit.try_forecast_with_intervals(steps, future, alpha)
            .map_err(text)
    }

    fn fit_lag(&self, y: &[f64], predictors: &[&[f64]]) -> Result<Fit, String> {
        let lag = self
            .lag
            .as_ref()
            .ok_or("the lag regression model needs `lags`")?;
        lag_regression(y, predictors, lag).map(Fit::Lagged)
    }

    fn arima_opts(&self) -> Result<ArimaOpts, String> {
        let method = match self.method.as_str() {
            "css" => ArimaMethod::Css,
            "mle" => ArimaMethod::Mle,
            "css-mle" => ArimaMethod::CssMle,
            other => {
                return Err(format!(
                    "method must be \"css\", \"mle\", or \"css-mle\", got {other:?}"
                ));
            }
        };
        let [p, d, q] = self.order;
        let [sp, sd, sq] = self.seasonal_order;
        if (sp, sd, sq) != (0, 0, 0) && self.period < 2 {
            return Err("a seasonal order needs a period of at least 2".into());
        }
        let period = if self.period >= 2 { self.period } else { 0 };
        Ok(ArimaOpts::seasonal(p, d, q, sp, sd, sq, period)
            .with_include_constant(self.include_constant)
            .with_method(method))
    }

    fn holt_winters_opts(&self) -> Result<AutoHoltWintersOpts, String> {
        let base = if self.period >= 2 {
            AutoHoltWintersOpts::seasonal(self.period)
        } else {
            AutoHoltWintersOpts::holt()
        };
        Ok(base
            .with_trend(self.trend)
            .with_damped(self.damped)
            .with_mode(self.mode(DecomposeMode::Additive)?)
            .with_alpha(self.alpha)
            .with_beta(self.beta)
            .with_gamma(self.gamma)
            .with_phi(self.phi))
    }

    fn theta_opts(&self) -> Result<ThetaOpts, String> {
        Ok(ThetaOpts::new()
            .with_theta(self.theta)
            .with_alpha(self.alpha)
            .with_seasonal_periods(if self.period >= 2 { self.period } else { 0 })
            .with_mode(self.mode(DecomposeMode::Multiplicative)?))
    }

    fn croston_opts(&self) -> Result<CrostonOpts, String> {
        let variant = match self.variant.as_str() {
            "classic" => CrostonVariant::Classic,
            "sba" => CrostonVariant::Sba,
            "tsb" => CrostonVariant::Tsb,
            other => {
                return Err(format!(
                    "variant must be \"classic\", \"sba\", or \"tsb\", got {other:?}"
                ));
            }
        };
        let alpha = self.alpha.unwrap_or(0.1);
        Ok(CrostonOpts::new()
            .with_variant(variant)
            .with_alphas(alpha, self.interval_alpha.unwrap_or(alpha)))
    }

    fn stl_opts(&self) -> Result<StlOpts, String> {
        if self.period < 2 {
            return Err(format!(
                "stl needs a period of at least 2, got {}",
                self.period
            ));
        }
        Ok(StlOpts::new(self.period)
            .with_outer_iters(if self.robust { 15 } else { 0 })
            .with_mode(self.mode(DecomposeMode::Additive)?))
    }

    /// The fields [`Fit::details`] returns for this model, in order.
    pub fn fit_schema(&self) -> Result<Schema, String> {
        if let Some(w) = &self.workflow {
            return w.schema();
        }
        Ok(match self.model.as_str() {
            "auto_ets" => ETS_FIT.to_vec(),
            "direct" | "multi_output" => MULTI_FIT.to_vec(),
            "arima" | "auto_arima" => ARIMA_FIT.to_vec(),
            "holt_winters" => HOLT_WINTERS_FIT.to_vec(),
            "theta" => THETA_FIT.to_vec(),
            "naive" | "seasonal_naive" | "drift" | "historic_average" => BASELINE_FIT.to_vec(),
            "croston" => CROSTON_FIT.to_vec(),
            "lag_regression" => LAGGED_FIT.to_vec(),
            "stl" => self
                .inner
                .as_deref()
                .ok_or("the stl model needs an inner model")?
                .fit_schema()?,
            other => return Err(format!("unknown model {other:?}")),
        })
    }

    /// Fit the model to `y`.
    pub fn fit(&self, y: &[f64]) -> Result<Fit, String> {
        if let Some(w) = &self.workflow {
            return Ok(Fit::Workflow(Box::new(w.fit(y)?)));
        }
        Ok(match self.model.as_str() {
            "auto_ets" => Fit::Ets(gannet::auto_ets(y, self.period as usize)?),
            "direct" | "multi_output" => {
                let lag = self.lag.as_ref().ok_or("expected lags")?;
                let strategy = if self.model == "direct" {
                    gannet::Strategy::Direct
                } else {
                    gannet::Strategy::MultiOutput
                };
                Fit::Multi(gannet::multi_step(
                    y,
                    &lag.lags,
                    self.horizon,
                    strategy,
                    lag.ridge,
                )?)
            }
            "arima" => Fit::Arima(gannet::arima(y, self.arima_opts()?).map_err(text)?),
            "auto_arima" => {
                let opts = self.search.options(self.period)?;
                Fit::Arima(gannet::auto_arima(y, opts).map_err(text)?)
            }
            "holt_winters" => Fit::HoltWinters(
                gannet::auto_holt_winters(y, self.holt_winters_opts()?).map_err(text)?,
            ),
            "theta" if self.dynamic => {
                Fit::Theta(gannet::dynamic_theta(y, self.theta_opts()?).map_err(text)?)
            }
            "theta" => Fit::Theta(gannet::theta(y, self.theta_opts()?).map_err(text)?),
            "naive" => Fit::Baseline(gannet::naive(y).map_err(text)?),
            "seasonal_naive" => {
                Fit::Baseline(gannet::seasonal_naive(y, self.period).map_err(text)?)
            }
            "drift" => Fit::Baseline(gannet::drift(y).map_err(text)?),
            "historic_average" => Fit::Baseline(gannet::historic_average(y).map_err(text)?),
            "croston" => Fit::Croston(gannet::croston(y, self.croston_opts()?).map_err(text)?),
            "lag_regression" => self.fit_lag(y, &[])?,
            "stl" => {
                let inner = self
                    .inner
                    .as_deref()
                    .ok_or("the stl model needs an inner model")?;
                if inner.point_only() {
                    return Err(format!(
                        "{} has no prediction intervals, so it can't be the inner model of stl",
                        inner.model
                    ));
                }
                let fit = gannet::stl_forecast(y, self.stl_opts()?, |adjusted| {
                    inner.fit(adjusted).map_err(SpecError)
                })
                .map_err(text)?;
                Fit::Stl(Box::new(fit))
            }
            other => return Err(format!("unknown model {other:?}")),
        })
    }

    /// Fit and forecast `steps` ahead. `level` is ignored by a
    /// point-only model, whose bounds are NaN.
    pub fn forecast(&self, y: &[f64], steps: usize, level: f64) -> Result<ForecastResult, String> {
        alpha(level)?;
        self.fit(y)?.forecast_at(steps, level, &[])
    }
}

// ---- regressor columns -----------------------------------------------------

/// Seasonal dummy columns, one after another. See
/// `gannet::transforms::features::seasonal_dummies`.
pub fn seasonal_dummies(n: usize, period: usize, start: usize) -> Result<Vec<f64>, String> {
    if period < 2 {
        return Err(format!("period must be at least 2, got {period}"));
    }
    Ok(gannet::transforms::features::seasonal_dummies(n, period, start).concat())
}

/// Fourier columns, one after another, and how many there are.
pub fn fourier_terms(
    n: usize,
    period: f64,
    k: usize,
    start: usize,
) -> Result<(Vec<f64>, usize), String> {
    if !(period.is_finite() && period > 0.0) {
        return Err(format!("period must be finite and positive, got {period}"));
    }
    if 2.0 * k as f64 > period {
        return Err(format!(
            "k must be at most period / 2, got {k} for period {period}"
        ));
    }
    let columns = gannet::transforms::features::fourier_terms(n, period, k, start);
    let count = columns.len();
    Ok((columns.concat(), count))
}

/// Lag columns one after another, the target, and the index of the
/// first row kept.
pub fn lag_matrix(y: &[f64], lags: &[usize]) -> Result<(Vec<f64>, Vec<f64>, usize), String> {
    let m = gannet::lag_matrix(y, lags).map_err(text)?;
    Ok((m.columns.concat(), m.target, m.start))
}

// ---- splitters and backtesting -------------------------------------------

/// Cross-validation folds for a series of `n` points. `window` is
/// "expanding" or "sliding". `step` defaults to `horizon`.
pub fn splits(
    n: usize,
    train: usize,
    horizon: usize,
    step: Option<usize>,
    gap: usize,
    window: &str,
) -> Result<Vec<Split>, String> {
    let step = step.unwrap_or(horizon);
    match window {
        "expanding" => ExpandingWindowSplit::new(train, horizon)
            .with_step(step)
            .with_gap(gap)
            .try_split(n),
        "sliding" => SlidingWindowSplit::new(train, horizon)
            .with_step(step)
            .with_gap(gap)
            .try_split(n),
        other => {
            return Err(format!(
                "window must be \"expanding\" or \"sliding\", got {other:?}"
            ));
        }
    }
    .map_err(text)
}

/// Refit `model` on each fold and forecast its test range. With
/// `level`, the folds carry interval bounds too.
pub fn backtest(
    y: &[f64],
    model: &ModelSpec,
    folds: Vec<Split>,
    level: Option<f64>,
) -> Result<Backtest, String> {
    backtest_with_predictors(y, &[], model, folds, level)
}

pub fn backtest_with_predictors(
    y: &[f64],
    predictors: &[&[f64]],
    model: &ModelSpec,
    folds: Vec<Split>,
    level: Option<f64>,
) -> Result<Backtest, String> {
    if folds.is_empty() {
        return Err(format!(
            "the series has {} values, too few for one fold",
            y.len()
        ));
    }
    if level.is_some() && model.point_only() {
        return Err(format!(
            "{} has no prediction intervals; leave `level` unset",
            model.model
        ));
    }
    gannet::backtest_with_predictors(
        y,
        predictors,
        folds,
        level.map(alpha).transpose()?,
        |train, columns| model.fit_with_predictors(train, columns),
    )
    .map_err(text)
}

// ---- transforms ----------------------------------------------------------

/// A transform chosen at run time. Fields an operation does not use
/// are ignored.
#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct TransformSpec {
    pub op: String,
    /// Differencing order.
    pub d: usize,
    pub period: usize,
    pub window: usize,
    /// EWMA: the smoothing factor, or the span or half-life to derive
    /// it from. Exactly one is set.
    pub alpha: Option<f64>,
    pub ewm_span: Option<f64>,
    pub half_life: Option<f64>,
    /// LOESS: fraction of the points in each local fit.
    pub span: f64,
    pub degree: usize,
    /// Power transforms: a fixed lambda, or `None` to estimate it by
    /// `method`.
    pub lmbda: Option<f64>,
    pub method: String,
    pub mode: String,
    pub output: String,
    /// Differencing: keep the input's length by leading with NaN.
    pub pad: bool,
    /// Robust scaler: the quantile levels the scale spans.
    pub lower: f64,
    pub upper: f64,
    /// Quantile transformer: the most landmarks to keep.
    pub n_quantiles: usize,
}

impl Default for TransformSpec {
    fn default() -> Self {
        TransformSpec {
            op: String::new(),
            d: 1,
            period: 0,
            window: 0,
            alpha: None,
            ewm_span: None,
            half_life: None,
            span: 0.0,
            degree: 1,
            lmbda: None,
            method: "mle".into(),
            mode: "additive".into(),
            output: "uniform".into(),
            pad: false,
            lower: 0.25,
            upper: 0.75,
            n_quantiles: gannet::QuantileTransformer::DEFAULT_QUANTILES,
        }
    }
}

/// A transformed series, and the lambda used if the transform has one
/// (NaN otherwise).
pub struct Transformed {
    pub values: Vec<f64>,
    pub lambda: f64,
}

impl TransformSpec {
    /// True for the gap fills, which take missing values as input.
    pub fn fills(&self) -> bool {
        matches!(
            self.op.as_str(),
            "forward_fill" | "backward_fill" | "linear_interpolate"
        )
    }

    /// How many positions at the start and the end of a padded,
    /// same-length result hold no value.
    pub fn lost(&self, n: usize) -> (usize, usize) {
        match self.op.as_str() {
            "difference" => (self.d.min(n), 0),
            "seasonal_difference" => ((self.d * self.period).min(n), 0),
            "sma" if n < self.window => (n, 0),
            "sma" => (self.window / 2, self.window / 2),
            _ => (0, 0),
        }
    }

    fn ewma_alpha(&self) -> Result<f64, String> {
        let alpha = match (self.alpha, self.ewm_span, self.half_life) {
            (Some(alpha), None, None) => alpha,
            (None, Some(span), None) => alpha_from_span(span),
            (None, None, Some(half_life)) => alpha_from_half_life(half_life),
            _ => return Err("give exactly one of `alpha`, `span`, and `half_life`".into()),
        };
        if alpha > 0.0 && alpha <= 1.0 {
            Ok(alpha)
        } else {
            Err("the smoothing factor must be in (0, 1]: `alpha` in (0, 1], `span` at least 1, or `half_life` above 0".into())
        }
    }
}

fn padded(lead: usize, values: Vec<f64>) -> Vec<f64> {
    let mut out = vec![f64::NAN; lead];
    out.extend(values);
    out
}

/// Apply a transform to `y`.
pub fn transform(spec: &TransformSpec, y: &[f64]) -> Result<Transformed, String> {
    use gannet::transforms as t;
    let mut lambda_used = f64::NAN;
    let values = match spec.op.as_str() {
        "anomaly_scores" => {
            use gannet::AnomalyMethod::*;
            let method = match spec.method.as_str() {
                "hampel" => Hampel(spec.window),
                "mad" => Mad,
                "zscore" => ZScore(spec.window),
                "stl" => Stl(u32::try_from(spec.period).map_err(text)?),
                other => return Err(format!("unknown anomaly method {other:?}")),
            };
            gannet::anomaly_scores(y, method)?
        }
        "center" => t::center(y),
        "standardize" => t::standardize(y),
        "min_max_scale" => t::min_max_scale(y),
        "robust_scale" => t::robust_scale(y),
        "quantile_transform" => t::quantile_transform(y, output_distribution(&spec.output)?),
        "box_cox" => {
            let out =
                t::box_cox(y, lambda(spec.lmbda, &spec.method, spec.period)?).map_err(text)?;
            lambda_used = out.lambda;
            out.transformed
        }
        "yeo_johnson" => {
            let out =
                t::yeo_johnson(y, lambda(spec.lmbda, &spec.method, spec.period)?).map_err(text)?;
            lambda_used = out.lambda;
            out.transformed
        }
        "inv_box_cox" | "inv_yeo_johnson" => {
            let lmbda = spec.lmbda.ok_or("the inverse needs a numeric `lmbda`")?;
            lambda_used = lmbda;
            if spec.op == "inv_box_cox" {
                t::inv_box_cox(y, lmbda).map_err(text)?
            } else {
                t::inv_yeo_johnson(y, lmbda).map_err(text)?
            }
        }
        "difference" => {
            let out = t::difference(y, spec.d);
            if spec.pad {
                padded(spec.lost(y.len()).0, out)
            } else {
                out
            }
        }
        "seasonal_difference" => {
            let out = t::seasonal_difference(y, spec.period, spec.d).map_err(text)?;
            if spec.pad {
                padded(spec.lost(y.len()).0, out)
            } else {
                out
            }
        }
        "forward_fill" => t::forward_fill(y),
        "backward_fill" => t::backward_fill(y),
        "linear_interpolate" => t::linear_interpolate(y),
        "sma" => {
            if spec.window == 0 {
                return Err("window must be at least 1".into());
            }
            t::sma(y, spec.window)
        }
        "ewma" => t::ewma(y, spec.ewma_alpha()?),
        "loess" => {
            let degree = u8::try_from(spec.degree).map_err(|_| "degree must be 0, 1, or 2")?;
            t::loess(y, spec.span, degree).map_err(text)?
        }
        "detrend" => t::detrend(y, spec.degree).map_err(text)?,
        "deseasonalize" => {
            let period = u32::try_from(spec.period).map_err(text)?;
            t::deseasonalize(y, period, decompose_mode(&spec.mode)?).map_err(text)?
        }
        other => return Err(format!("unknown transform {other:?}")),
    };
    Ok(Transformed {
        values,
        lambda: lambda_used,
    })
}

pub use gannet::models::workflow::Transform as Fitted;

pub trait TransformBinding: Sized {
    fn fit(spec: &TransformSpec, y: &[f64]) -> Result<Self, String>;
    fn trend(&self, start: usize, len: usize) -> Result<Vec<f64>, String>;
    fn params(&self) -> Vec<(&'static str, Value)>;
}

impl TransformBinding for Fitted {
    /// Fit the transform that `spec.op` names on `y`.
    fn fit(spec: &TransformSpec, y: &[f64]) -> Result<Fitted, String> {
        use gannet::transforms as t;
        Ok(match spec.op.as_str() {
            "standardize" => Fitted::Standard(t::StandardScaler::fit(y)),
            "min_max_scale" => Fitted::MinMax(t::MinMaxScaler::fit(y)),
            "robust_scale" => {
                if !(0.0 <= spec.lower && spec.lower < spec.upper && spec.upper <= 1.0) {
                    return Err(format!(
                        "quantile_range must satisfy 0 <= lower < upper <= 1, got ({}, {})",
                        spec.lower, spec.upper
                    ));
                }
                Fitted::Robust(t::RobustScaler::fit_with_range(y, spec.lower, spec.upper))
            }
            "quantile_transform" => {
                if spec.n_quantiles < 2 {
                    return Err("n_quantiles must be at least 2".into());
                }
                Fitted::Quantile(t::QuantileTransformer::fit_with_quantiles(
                    y,
                    output_distribution(&spec.output)?,
                    spec.n_quantiles,
                ))
            }
            "box_cox" => {
                let method = lambda(spec.lmbda, &spec.method, spec.period)?;
                Fitted::BoxCox(t::BoxCox::fit(y, method).map_err(text)?)
            }
            "yeo_johnson" => {
                let method = lambda(spec.lmbda, &spec.method, spec.period)?;
                Fitted::YeoJohnson(t::YeoJohnson::fit(y, method).map_err(text)?)
            }
            "difference" => Fitted::Difference(t::Differencer::fit(y, spec.d).map_err(text)?),
            "seasonal_difference" => Fitted::SeasonalDifference(
                t::SeasonalDifferencer::fit(y, spec.period, spec.d).map_err(text)?,
            ),
            "detrend" => Fitted::Detrend(t::Detrender::fit(y, spec.degree).map_err(text)?),
            "deseasonalize" => {
                let period = u32::try_from(spec.period).map_err(text)?;
                let mode = decompose_mode(&spec.mode)?;
                Fitted::Deseasonalize(t::Deseasonalizer::fit(y, period, mode).map_err(text)?)
            }
            other => return Err(format!("{other:?} has no fitted form")),
        })
    }

    /// The fitted trend at `start..start + len`, for a detrender.
    fn trend(&self, start: usize, len: usize) -> Result<Vec<f64>, String> {
        match self {
            Fitted::Detrend(f) => Ok(f.trend(start, len)),
            _ => Err("only a detrender has a trend".into()),
        }
    }

    /// The fitted parameters by name.
    fn params(&self) -> Vec<(&'static str, Value)> {
        use Value::*;
        match self {
            Fitted::Standard(f) => vec![("mean", Float(f.mean())), ("std_dev", Float(f.std_dev()))],
            Fitted::MinMax(f) => vec![("min", Float(f.min())), ("max", Float(f.max()))],
            Fitted::Robust(f) => vec![("center", Float(f.center())), ("scale", Float(f.scale()))],
            Fitted::Quantile(f) => vec![("quantiles", Floats(f.quantiles().to_vec()))],
            Fitted::BoxCox(f) => vec![("lmbda", Float(f.lambda()))],
            Fitted::YeoJohnson(f) => vec![("lmbda", Float(f.lambda()))],
            Fitted::Difference(f) => vec![("d", Int(f.order()))],
            Fitted::SeasonalDifference(f) => {
                vec![("period", Int(f.period())), ("d", Int(f.order()))]
            }
            Fitted::Detrend(f) => vec![("degree", Int(f.degree()))],
            Fitted::Deseasonalize(f) => vec![
                ("period", Int(f.period())),
                ("seasonal_indices", Floats(f.seasonal_indices().to_vec())),
            ],
        }
    }
}

// ---- decompositions ------------------------------------------------------

pub fn seasonal_decompose(
    y: &[f64],
    period: u32,
    mode: &str,
    missing: &str,
) -> Result<Decomposition, String> {
    let opts = SeasonalDecomposeOpts::new(period)
        .with_mode(decompose_mode(mode)?)
        .with_missing(numeric::missing(missing)?);
    gannet::seasonal_decompose(y, opts).map_err(text)
}

/// What an MSTL decomposition is built from.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct MstlSpec {
    pub periods: Vec<u32>,
    /// STL seasonal window per period, in the order of `periods`.
    pub windows: Option<Vec<u32>>,
    pub iterations: u32,
    pub robust: bool,
    pub mode: String,
}

impl MstlSpec {
    /// The periods in the order the components come back: ascending.
    pub fn sorted_periods(&self) -> Vec<u32> {
        let mut periods = self.periods.clone();
        periods.sort_unstable();
        periods
    }
}

pub fn mstl(y: &[f64], spec: &MstlSpec) -> Result<MstlDecomposition, String> {
    let mut opts = MstlOpts::new(&spec.periods)
        .with_iterations(spec.iterations)
        .with_outer_iters(if spec.robust { 15 } else { 0 })
        .with_mode(decompose_mode(&spec.mode)?);
    if let Some(windows) = &spec.windows {
        if windows.len() != spec.periods.len() {
            return Err(format!(
                "windows has {} entries but periods has {}",
                windows.len(),
                spec.periods.len()
            ));
        }
        opts = opts.with_windows(windows);
    }
    gannet::mstl(y, opts).map_err(text)
}

// ---- metrics -------------------------------------------------------------

/// A metric chosen at run time.
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct MetricSpec {
    pub metric: String,
    /// Seasonal period for MASE and RMSSE.
    pub period: usize,
    /// Quantile for the pinball loss.
    pub q: f64,
    /// Interval coverage for the Winkler score, in percent.
    pub level: f64,
}

impl MetricSpec {
    /// How many columns the metric reads.
    pub fn arity(&self) -> usize {
        match self.metric.as_str() {
            "mase" | "rmsse" | "coverage" | "winkler_score" => 3,
            _ => 2,
        }
    }
}

/// Score a forecast. `columns` holds `actual` and `forecast`, then
/// `train` for MASE and RMSSE. The interval scores take `actual`,
/// `lower`, and `upper`.
pub fn metric(spec: &MetricSpec, columns: &[&[f64]]) -> Result<f64, String> {
    use gannet::metrics as m;
    if columns.len() != spec.arity() {
        return Err(format!(
            "{} takes {} series, got {}",
            spec.metric,
            spec.arity(),
            columns.len()
        ));
    }
    let (a, b) = (columns[0], columns[1]);
    if spec.metric == "pinball_loss" && !(0.0..=1.0).contains(&spec.q) {
        return Err(format!("q must be between 0 and 1, got {}", spec.q));
    }
    match spec.metric.as_str() {
        "mae" => m::try_mae(a, b),
        "mse" => m::try_mse(a, b),
        "rmse" => m::try_rmse(a, b),
        "mape" => m::try_mape(a, b),
        "smape" => m::try_smape(a, b),
        "r2_score" => m::try_r2_score(a, b),
        "pinball_loss" => m::try_pinball_loss(a, b, spec.q),
        "mase" => m::try_mase(a, b, columns[2], spec.period),
        "rmsse" => m::try_rmsse(a, b, columns[2], spec.period),
        "coverage" => {
            return m::try_coverage(a, b, columns[2])
                .map_err(|_| interval_lengths(a, b, columns[2]));
        }
        "winkler_score" => {
            return m::try_winkler_score(a, b, columns[2], alpha(spec.level)?)
                .map_err(|_| interval_lengths(a, b, columns[2]));
        }
        other => return Err(format!("unknown metric {other:?}")),
    }
    .map_err(text)
}

fn interval_lengths(actual: &[f64], lower: &[f64], upper: &[f64]) -> String {
    format!(
        "actual, lower, and upper lengths differ: {}, {}, {}",
        actual.len(),
        lower.len(),
        upper.len()
    )
}

// ---- statistics, tests, and features --------------------------------------

/// A statistic or test chosen at run time. Fields a test does not use
/// are ignored.
#[derive(Deserialize, Clone, Debug)]
#[serde(default, deny_unknown_fields)]
pub struct TestSpec {
    pub test: String,
    pub period: usize,
    /// Lag count. `None` is the test's default.
    pub lags: Option<usize>,
    /// Deterministic terms: "n", "c", "ct", and for Zivot-Andrews "t".
    pub regression: String,
    pub max_lag: Option<usize>,
    /// "aic", "bic", or "fixed".
    pub lag_selection: String,
    pub trim: f64,
    pub fitted_params: usize,
    /// Cap on the differencing order.
    pub max_d: u32,
    /// `nsdiffs`: "strength", "ocsb", or "ch". Lambda estimators:
    /// "mle", "pearsonr", or "guerrero".
    pub method: String,
    pub max_period: Option<usize>,
    /// catch22: use pycatch22's short names.
    pub short_names: bool,
    /// How many series a multi-series test reads, the first included.
    pub n_series: usize,
    /// Kolmogorov-Smirnov: the normal distribution to test against.
    pub mean: f64,
    pub std_dev: f64,
    /// Breusch-Pagan: "koenker" or "original".
    pub form: String,
    /// `acf_confint`: one minus the coverage of the band.
    pub alpha: f64,
    /// Spectra: samples per unit of time.
    pub fs: f64,
    pub nperseg: usize,
    pub noverlap: Option<usize>,
    /// "boxcar", "hann", "hamming", or "blackman".
    pub window: String,
    /// "none", "constant", or "linear".
    pub detrend: String,
    /// catch22: compute only these features, by long or short name.
    pub features: Option<Vec<String>>,
}

impl Default for TestSpec {
    fn default() -> Self {
        TestSpec {
            test: String::new(),
            period: 0,
            lags: None,
            regression: "c".into(),
            max_lag: None,
            lag_selection: "aic".into(),
            trim: 0.15,
            fitted_params: 0,
            max_d: 2,
            method: String::new(),
            max_period: None,
            short_names: false,
            n_series: 2,
            mean: 0.0,
            std_dev: 1.0,
            form: "koenker".into(),
            alpha: 0.05,
            fs: 1.0,
            nperseg: 256,
            noverlap: None,
            window: "hann".into(),
            detrend: "constant".into(),
            features: None,
        }
    }
}

/// One field of a result.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Float(f64),
    Int(usize),
    Bool(bool),
    Floats(Vec<f64>),
    Ints(Vec<usize>),
}

/// The type of a [`Value`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Float,
    Int,
    Bool,
    Floats,
    Ints,
}

impl Value {
    fn kind(&self) -> Kind {
        match self {
            Value::Float(_) => Kind::Float,
            Value::Int(_) => Kind::Int,
            Value::Bool(_) => Kind::Bool,
            Value::Floats(_) => Kind::Floats,
            Value::Ints(_) => Kind::Ints,
        }
    }
}

/// A result with a single field carries this name. Both surfaces then
/// return the bare value.
pub const VALUE: &str = "value";

pub type Schema = Vec<(&'static str, Kind)>;

const UNIT_ROOT: [(&str, Kind); 8] = [
    ("statistic", Kind::Float),
    ("p_value", Kind::Float),
    ("lags_used", Kind::Int),
    ("n_obs", Kind::Int),
    ("critical_1pct", Kind::Float),
    ("critical_5pct", Kind::Float),
    ("critical_10pct", Kind::Float),
    ("reject_unit_root", Kind::Bool),
];

const SEASONALITY: [(&str, Kind); 4] = [
    ("statistic", Kind::Float),
    ("p_value", Kind::Float),
    ("df", Kind::Int),
    ("seasonal", Kind::Bool),
];

const NORMALITY: [(&str, Kind); 3] = [
    ("statistic", Kind::Float),
    ("p_value", Kind::Float),
    ("reject_normality", Kind::Bool),
];

impl TestSpec {
    /// How many value series the test reads.
    pub fn arity(&self) -> usize {
        match self.test.as_str() {
            "ccf" | "granger_causality" => 2,
            "engle_granger" | "breusch_pagan" | "white" | "johansen" => self.n_series,
            _ => 1,
        }
    }

    /// The features to compute: the ones asked for, or the full set.
    fn catch_features(&self) -> Result<Vec<catch22::Feature>, String> {
        match &self.features {
            None if self.test == "catch24" => Ok(catch22::Feature::CATCH24.to_vec()),
            None => Ok(catch22::Feature::CATCH22.to_vec()),
            Some(names) => features(names),
        }
    }

    fn catch_names(&self) -> Result<Vec<&'static str>, String> {
        Ok(self
            .catch_features()?
            .iter()
            .map(|f| {
                if self.short_names {
                    f.short_name()
                } else {
                    f.name()
                }
            })
            .collect())
    }

    /// The names of the catch22 or catch24 features, in order.
    pub fn feature_names(catch24: bool, short_names: bool) -> Vec<&'static str> {
        TestSpec {
            test: if catch24 { "catch24" } else { "catch22" }.into(),
            short_names,
            ..TestSpec::default()
        }
        .catch_names()
        .expect("the full feature set has no names to look up")
    }

    /// The fields of the result, in order.
    pub fn schema(&self) -> Result<Schema, String> {
        use Kind::*;
        Ok(match self.test.as_str() {
            "acf" | "pacf" | "ccf" => vec![(VALUE, Floats)],
            "ndiffs" | "nsdiffs" => vec![(VALUE, Int)],
            "seasonal_strength" | "box_cox_lambda" | "yeo_johnson_lambda" => vec![(VALUE, Float)],
            "phillips_perron" => UNIT_ROOT.to_vec(),
            "kpss" => vec![
                ("statistic", Float),
                ("p_value", Float),
                ("lags_used", Int),
                ("critical_5pct", Float),
                ("reject_stationarity", Bool),
            ],
            "zivot_andrews" => vec![
                ("statistic", Float),
                ("p_value", Float),
                ("lags_used", Int),
                ("break_index", Int),
                ("critical_1pct", Float),
                ("critical_5pct", Float),
                ("critical_10pct", Float),
                ("reject_unit_root", Bool),
            ],
            "ljung_box" => vec![("statistic", Float), ("p_value", Float), ("df", Int)],
            "jarque_bera" | "shapiro_wilk" | "lilliefors" => NORMALITY.to_vec(),
            "arch_lm" => vec![
                ("statistic", Float),
                ("p_value", Float),
                ("df", Int),
                ("reject_homoskedasticity", Bool),
            ],
            "qs_test" | "friedman_test" | "kruskal_wallis_test" => SEASONALITY.to_vec(),
            "canova_hansen" => vec![
                ("statistic", Float),
                ("critical_5pct", Float),
                ("reject_stable_seasonality", Bool),
            ],
            "find_periods" => vec![("periods", Ints), ("acf", Floats)],
            "granger_causality" => vec![
                ("f_statistic", Float),
                ("f_p_value", Float),
                ("df_num", Int),
                ("df_denom", Int),
                ("chi2_statistic", Float),
                ("chi2_p_value", Float),
                ("lr_statistic", Float),
                ("lr_p_value", Float),
                ("causes", Bool),
            ],
            "engle_granger" => vec![
                ("statistic", Float),
                ("p_value", Float),
                ("lags_used", Int),
                ("critical_1pct", Float),
                ("critical_5pct", Float),
                ("critical_10pct", Float),
                ("cointegrated", Bool),
            ],
            "catch22" | "catch24" => self
                .catch_names()?
                .into_iter()
                .map(|n| (n, Float))
                .collect(),
            "kolmogorov_smirnov" => NORMALITY.to_vec(),
            "breusch_pagan" | "white" => vec![
                ("statistic", Float),
                ("p_value", Float),
                ("df", Int),
                ("reject_homoskedasticity", Bool),
            ],
            "johansen" => vec![
                ("rank", Int),
                ("eigenvalues", Floats),
                ("trace_statistics", Floats),
                ("trace_critical_90pct", Floats),
                ("trace_critical_95pct", Floats),
                ("trace_critical_99pct", Floats),
                ("max_eigen_statistics", Floats),
                ("max_eigen_critical_90pct", Floats),
                ("max_eigen_critical_95pct", Floats),
                ("max_eigen_critical_99pct", Floats),
                ("eigenvectors", Floats),
            ],
            "acovf" => vec![(VALUE, Floats)],
            "acf_confint" => vec![("lower", Floats), ("upper", Floats)],
            "periodogram" | "welch" => vec![("freqs", Floats), ("power", Floats)],
            other => return Err(format!("unknown test {other:?}")),
        })
    }

    fn unit_root_regression(&self) -> Result<UnitRootRegression, String> {
        match self.regression.as_str() {
            "n" => Ok(UnitRootRegression::None),
            "c" => Ok(UnitRootRegression::Constant),
            "ct" => Ok(UnitRootRegression::ConstantTrend),
            other => Err(format!(
                "regression must be \"n\", \"c\", or \"ct\", got {other:?}"
            )),
        }
    }

    fn lag_selection(&self) -> Result<LagSelection, String> {
        match self.lag_selection.as_str() {
            "aic" => Ok(LagSelection::Aic),
            "bic" => Ok(LagSelection::Bic),
            "fixed" => Ok(LagSelection::Fixed),
            other => Err(format!(
                "lag_selection must be \"aic\", \"bic\", or \"fixed\", got {other:?}"
            )),
        }
    }

    fn welch_opts(&self, n: usize) -> Result<WelchOpts, String> {
        let window = match self.window.as_str() {
            "boxcar" => Window::Boxcar,
            "hann" => Window::Hann,
            "hamming" => Window::Hamming,
            "blackman" => Window::Blackman,
            other => {
                return Err(format!(
                    "window must be \"boxcar\", \"hann\", \"hamming\", or \"blackman\", \
                     got {other:?}"
                ));
            }
        };
        let detrend = match self.detrend.as_str() {
            "none" => Detrend::None,
            "constant" => Detrend::Constant,
            "linear" => Detrend::Linear,
            other => {
                return Err(format!(
                    "detrend must be \"none\", \"constant\", or \"linear\", got {other:?}"
                ));
            }
        };
        if self.nperseg == 0 {
            return Err("nperseg must be at least 1".into());
        }
        // welch caps the segment at the series length.
        let capped = self.nperseg.min(n.max(1));
        if let Some(noverlap) = self.noverlap
            && noverlap >= capped
        {
            return Err(format!(
                "noverlap must be less than nperseg ({capped} for this series), got {noverlap}"
            ));
        }
        Ok(WelchOpts::new(self.nperseg)
            .with_fs(self.fs)
            .with_noverlap(self.noverlap)
            .with_window(window)
            .with_detrend(detrend))
    }

    /// Lags for the correlation functions: statsmodels' default,
    /// `min(10·log10(n), n − 1)`, when none is given.
    fn nlags(&self, n: usize) -> usize {
        self.lags.unwrap_or_else(|| {
            let default = (10.0 * (n.max(1) as f64).log10()).floor() as usize;
            default.min(n.saturating_sub(1))
        })
    }
}

fn unit_root(r: UnitRootResult) -> Vec<Value> {
    vec![
        Value::Float(r.statistic),
        Value::Float(r.p_value),
        Value::Int(r.lags_used),
        Value::Int(r.n_obs),
        Value::Float(r.critical_1pct),
        Value::Float(r.critical_5pct),
        Value::Float(r.critical_10pct),
        Value::Bool(r.reject_unit_root),
    ]
}

fn seasonality(r: diagnostics::SeasonalityTest) -> Vec<Value> {
    vec![
        Value::Float(r.statistic),
        Value::Float(r.p_value),
        Value::Int(r.df),
        Value::Bool(r.seasonal),
    ]
}

fn normality(r: diagnostics::NormalityTest) -> Vec<Value> {
    vec![
        Value::Float(r.statistic),
        Value::Float(r.p_value),
        Value::Bool(r.reject_normality),
    ]
}

/// Run a statistic or test. `series` holds [`TestSpec::arity`] series.
/// The result pairs each field of [`TestSpec::schema`] with its value.
pub fn test(spec: &TestSpec, series: &[&[f64]]) -> Result<Vec<(&'static str, Value)>, String> {
    use Value::*;
    let schema = spec.schema()?;
    if series.len() != spec.arity() {
        return Err(format!(
            "{} takes {} series, got {}",
            spec.test,
            spec.arity(),
            series.len()
        ));
    }
    let y = series[0];
    for other in &series[1..] {
        same_length(y, other, "the series")?;
    }
    // catch22 v1.0 maps an invalid observation to a full row of NaNs.
    if !matches!(spec.test.as_str(), "catch22" | "catch24") {
        for one in series {
            all_finite(one, "the series")?;
        }
    }
    let period32 = || u32::try_from(spec.period).map_err(text);
    let values = match spec.test.as_str() {
        "acf" => vec![Floats(gannet::stats::acf(y, spec.nlags(y.len())))],
        "pacf" => vec![Floats(gannet::stats::pacf(y, spec.nlags(y.len())))],
        "ccf" => vec![Floats(gannet::stats::ccf(
            y,
            series[1],
            spec.nlags(y.len()),
        ))],
        "ndiffs" => vec![Int(diagnostics::ndiffs(y, spec.max_d) as usize)],
        "nsdiffs" => {
            let test = match spec.method.as_str() {
                "strength" => SeasonalDiffTest::Strength,
                "ocsb" => SeasonalDiffTest::Ocsb,
                "ch" => SeasonalDiffTest::CanovaHansen,
                other => {
                    return Err(format!(
                        "test must be \"strength\", \"ocsb\", or \"ch\", got {other:?}"
                    ));
                }
            };
            let d = diagnostics::nsdiffs_with(y, period32()?, spec.max_d, test);
            vec![Int(d as usize)]
        }
        "seasonal_strength" => vec![Float(diagnostics::seasonal_strength(y, period32()?))],
        "box_cox_lambda" => {
            let method = lambda(None, &spec.method, spec.period)?;
            vec![Float(
                gannet::BoxCox::fit(y, method).map_err(text)?.lambda(),
            )]
        }
        "yeo_johnson_lambda" => {
            let method = lambda(None, &spec.method, spec.period)?;
            vec![Float(
                gannet::YeoJohnson::fit(y, method).map_err(text)?.lambda(),
            )]
        }
        "phillips_perron" => {
            let opts = PhillipsPerronOpts::default()
                .with_regression(spec.unit_root_regression()?)
                .with_lags(spec.lags);
            unit_root(diagnostics::phillips_perron(y, opts))
        }
        "kpss" => {
            let regression = match spec.regression.as_str() {
                "c" => KpssRegression::Constant,
                "ct" => KpssRegression::ConstantTrend,
                other => return Err(format!("regression must be \"c\" or \"ct\", got {other:?}")),
            };
            if y.len() < 3 {
                return Err(format!(
                    "kpss needs at least 3 observations, got {}",
                    y.len()
                ));
            }
            let r = diagnostics::kpss(y, regression);
            vec![
                Float(r.statistic),
                Float(r.p_value),
                Int(r.lag_used),
                Float(r.critical_5pct),
                Bool(r.reject_stationarity),
            ]
        }
        "zivot_andrews" => {
            let regression = match spec.regression.as_str() {
                "c" => BreakRegression::Constant,
                "t" => BreakRegression::Trend,
                "ct" => BreakRegression::ConstantTrend,
                other => {
                    return Err(format!(
                        "regression must be \"c\", \"t\", or \"ct\", got {other:?}"
                    ));
                }
            };
            let opts = ZivotAndrewsOpts::default()
                .with_regression(regression)
                .with_trim(spec.trim)
                .with_max_lag(spec.max_lag)
                .with_lag_selection(spec.lag_selection()?);
            let r = diagnostics::zivot_andrews(y, opts);
            vec![
                Float(r.statistic),
                Float(r.p_value),
                Int(r.lags_used),
                Int(r.break_index),
                Float(r.critical_1pct),
                Float(r.critical_5pct),
                Float(r.critical_10pct),
                Bool(r.reject_unit_root),
            ]
        }
        "ljung_box" => {
            let lags = spec.lags.ok_or("ljung_box needs `lags`")?;
            let r = diagnostics::ljung_box(y, lags, spec.fitted_params);
            vec![Float(r.q), Float(r.p_value), Int(r.df)]
        }
        "jarque_bera" => normality(diagnostics::jarque_bera(y)),
        "shapiro_wilk" => normality(diagnostics::shapiro_wilk(y)),
        "lilliefors" => normality(diagnostics::lilliefors(y)),
        "arch_lm" => {
            let r = diagnostics::arch_lm(y, spec.lags);
            vec![
                Float(r.statistic),
                Float(r.p_value),
                Int(r.df),
                Bool(r.reject_homoskedasticity),
            ]
        }
        "qs_test" => seasonality(diagnostics::qs_test(y, spec.period)),
        "friedman_test" => seasonality(diagnostics::friedman_test(y, spec.period)),
        "kruskal_wallis_test" => seasonality(diagnostics::kruskal_wallis_test(y, spec.period)),
        "canova_hansen" => {
            let r = diagnostics::canova_hansen(y, spec.period);
            vec![
                Float(r.statistic),
                Float(r.critical_5pct),
                Bool(r.reject_stable_seasonality),
            ]
        }
        "find_periods" => {
            let found = diagnostics::find_periods(y, spec.max_period);
            vec![
                Ints(found.iter().map(|c| c.period).collect()),
                Floats(found.iter().map(|c| c.acf).collect()),
            ]
        }
        "granger_causality" => {
            let lags = spec.lags.ok_or("granger_causality needs `lags`")?;
            let r = diagnostics::granger_causality(y, series[1], lags);
            vec![
                Float(r.f_statistic),
                Float(r.f_p_value),
                Int(r.df_num),
                Int(r.df_denom),
                Float(r.chi2_statistic),
                Float(r.chi2_p_value),
                Float(r.lr_statistic),
                Float(r.lr_p_value),
                Bool(r.causes),
            ]
        }
        "engle_granger" => {
            let opts = EngleGrangerOpts::default()
                .with_trend(spec.unit_root_regression()?)
                .with_max_lag(spec.max_lag)
                .with_lag_selection(spec.lag_selection()?);
            let r = diagnostics::engle_granger(y, &series[1..], opts);
            vec![
                Float(r.statistic),
                Float(r.p_value),
                Int(r.lags_used),
                Float(r.critical_1pct),
                Float(r.critical_5pct),
                Float(r.critical_10pct),
                Bool(r.cointegrated),
            ]
        }
        "catch22" | "catch24" => match &spec.features {
            None if spec.test == "catch24" => catch22::catch24(y).into_iter().map(Float).collect(),
            None => catch22::catch22(y).into_iter().map(Float).collect(),
            Some(names) => catch22::Catch22::new(y)
                .features(&features(names)?)
                .into_iter()
                .map(Float)
                .collect(),
        },
        "kolmogorov_smirnov" => {
            if !(spec.std_dev.is_finite() && spec.std_dev > 0.0 && spec.mean.is_finite()) {
                return Err(format!(
                    "kolmogorov_smirnov needs a finite mean and a positive std, got {} and {}",
                    spec.mean, spec.std_dev
                ));
            }
            normality(diagnostics::kolmogorov_smirnov(y, spec.mean, spec.std_dev))
        }
        "breusch_pagan" | "white" => {
            let predictors = &series[1..];
            if predictors.is_empty() {
                return Err(format!("{} needs at least one regressor", spec.test));
            }
            let r = if spec.test == "white" {
                diagnostics::white(y, predictors)
            } else {
                let form = match spec.form.as_str() {
                    "koenker" => BreuschPaganForm::Koenker,
                    "original" => BreuschPaganForm::Original,
                    other => {
                        return Err(format!(
                            "form must be \"koenker\" or \"original\", got {other:?}"
                        ));
                    }
                };
                diagnostics::breusch_pagan(y, predictors, form)
            };
            vec![
                Float(r.statistic),
                Float(r.p_value),
                Int(r.df),
                Bool(r.reject_homoskedasticity),
            ]
        }
        "johansen" => {
            let trend = match spec.regression.as_str() {
                "n" => JohansenTrend::None,
                "c" => JohansenTrend::Constant,
                "ct" => JohansenTrend::Trend,
                other => {
                    return Err(format!(
                        "trend must be \"n\", \"c\", or \"ct\", got {other:?}"
                    ));
                }
            };
            let k = series.len();
            if !(2..=12).contains(&k) {
                return Err(format!("johansen takes 2 to 12 series, got {k}"));
            }
            let lags = spec.lags.unwrap_or(1);
            let r = diagnostics::johansen(series, trend, lags).ok_or_else(|| {
                format!(
                    "johansen needs more than {} observations for {k} series and {lags} lags, \
                     got {}",
                    k * (lags + 1) + lags + 3,
                    y.len()
                )
            })?;
            let column =
                |table: &[[f64; 3]], j: usize| Floats(table.iter().map(|c| c[j]).collect());
            vec![
                Int(r.rank),
                Floats(r.eigenvalues),
                Floats(r.trace_statistics),
                column(&r.trace_critical_values, 0),
                column(&r.trace_critical_values, 1),
                column(&r.trace_critical_values, 2),
                Floats(r.max_eigen_statistics),
                column(&r.max_eigen_critical_values, 0),
                column(&r.max_eigen_critical_values, 1),
                column(&r.max_eigen_critical_values, 2),
                Floats(r.eigenvectors.concat()),
            ]
        }
        "acovf" => vec![Floats(gannet::stats::acovf(y, spec.nlags(y.len())))],
        "acf_confint" => {
            if !(spec.alpha > 0.0 && spec.alpha < 1.0) {
                return Err(format!("alpha must be between 0 and 1, got {}", spec.alpha));
            }
            let band = gannet::stats::acf_confint(y, spec.nlags(y.len()), spec.alpha);
            vec![
                Floats(band.iter().map(|b| b.0).collect()),
                Floats(band.iter().map(|b| b.1).collect()),
            ]
        }
        "periodogram" | "welch" => {
            if !(spec.fs.is_finite() && spec.fs > 0.0) {
                return Err(format!("fs must be positive, got {}", spec.fs));
            }
            let psd = if spec.test == "periodogram" {
                gannet::stats::periodogram(y, spec.fs)
            } else {
                gannet::stats::welch(y, spec.welch_opts(y.len())?)
            };
            vec![Floats(psd.freqs), Floats(psd.power)]
        }
        other => return Err(format!("unknown test {other:?}")),
    };
    debug_assert!(
        values.len() == schema.len()
            && values.iter().zip(&schema).all(|(v, (_, k))| v.kind() == *k),
        "the result of {} does not match its schema",
        spec.test
    );
    Ok(schema
        .into_iter()
        .map(|(name, _)| name)
        .zip(values)
        .collect())
}

/// Features by long or short name.
fn features(names: &[String]) -> Result<Vec<catch22::Feature>, String> {
    if names.is_empty() {
        return Err("`features` is empty; name at least one".into());
    }
    names
        .iter()
        .map(|name| {
            catch22::Feature::from_name(name)
                .ok_or_else(|| format!("unknown catch22 feature {name:?}"))
        })
        .collect()
}

/// catch22 (or catch24) for many series at once, one row of features
/// per series, row after row. With `only`, just those features.
pub fn catch_batch(
    series: &[&[f64]],
    catch24: bool,
    only: Option<&[String]>,
) -> Result<Vec<f64>, String> {
    if let Some(names) = only {
        return Ok(catch22::features_batch(series, &features(names)?)
            .into_iter()
            .flatten()
            .collect());
    }
    Ok(if catch24 {
        catch22::catch24_batch(series)
            .into_iter()
            .flatten()
            .collect()
    } else {
        catch22::catch22_batch(series)
            .into_iter()
            .flatten()
            .collect()
    })
}

/// The distance named by `name`. `window` only applies to DTW and
/// `gamma` only to soft-DTW.
pub fn distance_metric(name: &str, window: Option<usize>, gamma: f64) -> Result<Metric, String> {
    if window.is_some() && name != "dtw" {
        return Err(format!(
            "`window` only applies to metric \"dtw\", not {name:?}"
        ));
    }
    match name {
        "euclidean" => Ok(Metric::Euclidean),
        "dtw" => Ok(Metric::Dtw { window }),
        "soft_dtw" => Ok(Metric::SoftDtw { gamma }),
        "sbd" => Ok(Metric::Sbd),
        other => Err(format!(
            "unknown metric {other:?}; use \"euclidean\", \"dtw\", \"soft_dtw\", or \"sbd\""
        )),
    }
}

/// Everything a clustering model is fitted with. Each model reads the
/// fields it uses and ignores the rest.
#[derive(Deserialize)]
pub struct ClusterSpec {
    pub k: usize,
    pub metric: String,
    pub window: Option<usize>,
    pub gamma: f64,
    pub max_iter: usize,
    pub n_init: usize,
    pub tol: f64,
    pub seed: u64,
    pub barycenter_iter: usize,
    /// k-medoids only: `"build"` (the default) or `"random"`.
    #[serde(default)]
    pub init: Option<String>,
}

impl ClusterSpec {
    fn metric(&self) -> Result<Metric, String> {
        distance_metric(&self.metric, self.window, self.gamma)
    }
}

/// A fitted clustering model of any kind.
#[allow(clippy::enum_variant_names)]
pub enum ClusterFit {
    KMeans(KMeansFit),
    KShape(KShapeFit),
    KMedoids(KMedoidsFit),
}

pub fn kmeans(series: &[&[f64]], spec: &ClusterSpec) -> Result<ClusterFit, String> {
    let opts = KMeansOpts::new(spec.k)
        .with_metric(spec.metric()?)
        .with_max_iter(spec.max_iter)
        .with_n_init(spec.n_init)
        .with_tol(spec.tol)
        .with_seed(spec.seed)
        .with_barycenter_iter(spec.barycenter_iter);
    clustering::kmeans(series, opts)
        .map(ClusterFit::KMeans)
        .map_err(|e| e.to_string())
}

pub fn kshape(series: &[&[f64]], spec: &ClusterSpec) -> Result<ClusterFit, String> {
    let opts = KShapeOpts::new(spec.k)
        .with_max_iter(spec.max_iter)
        .with_n_init(spec.n_init)
        .with_seed(spec.seed);
    clustering::kshape(series, opts)
        .map(ClusterFit::KShape)
        .map_err(|e| e.to_string())
}

fn kmedoids_opts(spec: &ClusterSpec) -> Result<KMedoidsOpts, String> {
    let init = match spec.init.as_deref() {
        None | Some("build") => KMedoidsInit::Build,
        Some("random") => KMedoidsInit::Random,
        Some(other) => return Err(format!("init must be 'build' or 'random'; got '{other}'")),
    };
    Ok(KMedoidsOpts::new(spec.k)
        .with_init(init)
        .with_metric(spec.metric()?)
        .with_max_iter(spec.max_iter)
        .with_n_init(spec.n_init)
        .with_seed(spec.seed))
}

pub fn kmedoids(series: &[&[f64]], spec: &ClusterSpec) -> Result<ClusterFit, String> {
    clustering::kmedoids(series, kmedoids_opts(spec)?)
        .map(ClusterFit::KMedoids)
        .map_err(|e| e.to_string())
}

pub fn kmedoids_precomputed(
    dist: &[Vec<f64>],
    spec: &ClusterSpec,
) -> Result<KMedoidsAssignment, String> {
    clustering::kmedoids_precomputed(dist, kmedoids_opts(spec)?).map_err(|e| e.to_string())
}

impl ClusterFit {
    pub fn labels(&self) -> &[usize] {
        match self {
            ClusterFit::KMeans(f) => &f.labels,
            ClusterFit::KShape(f) => &f.labels,
            ClusterFit::KMedoids(f) => &f.labels,
        }
    }

    /// The centroids, or for k-medoids the medoid series.
    pub fn centers(&self) -> &[Vec<f64>] {
        match self {
            ClusterFit::KMeans(f) => &f.centroids,
            ClusterFit::KShape(f) => &f.centroids,
            ClusterFit::KMedoids(f) => &f.medoids,
        }
    }

    /// Input index of each medoid. Empty for the other models.
    pub fn medoid_indices(&self) -> &[usize] {
        match self {
            ClusterFit::KMedoids(f) => &f.medoid_indices,
            _ => &[],
        }
    }

    pub fn inertia(&self) -> f64 {
        match self {
            ClusterFit::KMeans(f) => f.inertia,
            ClusterFit::KShape(f) => f.inertia,
            ClusterFit::KMedoids(f) => f.inertia,
        }
    }

    pub fn n_iter(&self) -> usize {
        match self {
            ClusterFit::KMeans(f) => f.n_iter,
            ClusterFit::KShape(f) => f.n_iter,
            ClusterFit::KMedoids(f) => f.n_iter,
        }
    }

    pub fn converged(&self) -> bool {
        match self {
            ClusterFit::KMeans(f) => f.converged,
            ClusterFit::KShape(f) => f.converged,
            ClusterFit::KMedoids(f) => f.converged,
        }
    }

    pub fn predict(&self, series: &[&[f64]]) -> Result<Vec<usize>, String> {
        match self {
            ClusterFit::KMeans(f) => f.predict(series),
            ClusterFit::KShape(f) => f.predict(series),
            ClusterFit::KMedoids(f) => f.predict(series),
        }
        .map_err(|e| e.to_string())
    }

    pub fn distances(&self, series: &[&[f64]]) -> Result<Vec<Vec<f64>>, String> {
        match self {
            ClusterFit::KMeans(f) => f.distances(series),
            ClusterFit::KShape(f) => f.distances(series),
            ClusterFit::KMedoids(f) => f.distances(series),
        }
        .map_err(|e| e.to_string())
    }
}

/// The distance between two series under `metric`.
pub fn pair_distance(x: &[f64], y: &[f64], metric: Metric) -> Result<f64, String> {
    metric.distance(x, y).map_err(|e| e.to_string())
}

pub fn change_points(
    y: &[f64],
    method: &str,
    penalty: f64,
    min_size: usize,
) -> Result<Vec<usize>, String> {
    let algo = match method {
        "pelt" => gannet::ChangeMethod::Pelt,
        "binary" => gannet::ChangeMethod::Binary,
        other => return Err(format!("unknown segmentation method {other:?}")),
    };
    gannet::change_points(y, algo, penalty, min_size)
}
