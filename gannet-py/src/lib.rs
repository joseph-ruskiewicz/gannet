//! Python bindings for gannet, published on PyPI as `gannet-ts`.
//!
//! Two surfaces share the same calls into gannet:
//!
//! - functions on NumPy arrays, wrapped by `gannet_ts/__init__.py`;
//! - Polars expression plugins, wrapped by `gannet_ts/polars.py`.

mod arrow;
mod clustering;
mod core;
mod datasets;
mod expressions;

// No `pyo3_polars::PolarsAllocator` here yet. In pyo3-polars 0.28.0 its
// first allocation calls `Python::attach`, which with pyo3 0.29.3 on
// macOS allocates and so recurses until the stack overflows on import
// (pola-rs/polars#29731). The fix (pola-rs/polars#29763) is merged but
// not in a release. Add the allocator back once one ships. Until then
// the system allocator is used; buffers handed to Polars carry their
// own release callbacks, so that is safe.

use crate::core::TransformBinding;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};

type Array<'py> = Bound<'py, PyArray1<f64>>;

// MessagePack preserves non-finite padding and the recursive fitted state.
fn snapshot<'py>(
    py: Python<'py>,
    model: &impl serde::Serialize,
) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
    let bytes = rmp_serde::to_vec(model).map_err(|e| value_error(e.to_string()))?;
    Ok(pyo3::types::PyBytes::new(py, &bytes))
}

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

#[pyclass]
struct OnlineBaseline(gannet::models::OnlineBaseline);

#[pymethods]
impl OnlineBaseline {
    #[new]
    fn new(name: &str, period: Option<u32>) -> PyResult<Self> {
        use gannet::models::Baseline;
        let method = match (name, period) {
            ("naive", None) => Baseline::Naive,
            ("drift", None) => Baseline::Drift,
            ("historic_average", None) => Baseline::HistoricAverage,
            ("seasonal_naive", Some(period)) => Baseline::SeasonalNaive { period },
            _ => {
                return Err(value_error(
                    "choose naive, drift, historic_average or seasonal_naive with a period".into(),
                ));
            }
        };
        gannet::models::OnlineBaseline::new(method)
            .map(Self)
            .map_err(|e| value_error(e.to_string()))
    }

    #[getter]
    fn count(&self) -> usize {
        self.0.count()
    }

    fn update(&mut self, value: f64) -> PyResult<()> {
        self.0.update(value).map_err(|e| value_error(e.to_string()))
    }

    fn forecast<'py>(
        &self,
        py: Python<'py>,
        steps: usize,
        alpha: f64,
    ) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
        let f = self
            .0
            .forecast(steps, alpha)
            .map_err(|e| value_error(e.to_string()))?;
        Ok((
            f.mean.into_pyarray(py),
            f.lower.into_pyarray(py),
            f.upper.into_pyarray(py),
        ))
    }
}

#[pyfunction]
#[pyo3(signature = (y, timestamps, span, degree, query=None))]
fn loess_timed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    timestamps: PyReadonlyArray1<'py, f64>,
    span: f64,
    degree: u8,
    query: Option<f64>,
) -> PyResult<Array<'py>> {
    let (y, t) = (y.as_slice()?, timestamps.as_slice()?);
    let result = py
        .detach(|| match query {
            Some(q) => gannet::loess_timed_at(y, t, q, span, degree).map(|v| vec![v]),
            None => gannet::loess_timed(y, t, span, degree),
        })
        .map_err(|e| value_error(e.to_string()))?;
    Ok(result.into_pyarray(py))
}

/// `(mean, lower, upper)` forecasts that repeat the last season.
#[pyfunction]
fn seasonal_naive_forecast<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    period: u32,
    steps: usize,
    level: f64,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let f =
        core::seasonal_naive_forecast(y.as_slice()?, period, steps, level).map_err(value_error)?;
    Ok((
        f.mean.into_pyarray(py),
        f.lower.into_pyarray(py),
        f.upper.into_pyarray(py),
    ))
}

/// `(trend, seasonal, residual)` from an STL decomposition.
#[pyfunction]
fn stl<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    period: u32,
    options: &str,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let y = y.as_slice()?;
    let opts = spec(options)?;
    let d = py
        .detach(|| core::stl(y, period, &opts))
        .map_err(value_error)?;
    Ok((
        d.trend.into_pyarray(py),
        d.seasonal.into_pyarray(py),
        d.residual.into_pyarray(py),
    ))
}

/// `(statistic, p_value, lags_used, n_obs, critical values, reject)`
/// from an augmented Dickey-Fuller test.
#[pyfunction]
fn adf(
    y: PyReadonlyArray1<'_, f64>,
    options: &str,
) -> PyResult<(f64, f64, usize, usize, [f64; 3], bool)> {
    let r = core::adf(y.as_slice()?, &spec(options)?).map_err(value_error)?;
    Ok((
        r.statistic,
        r.p_value,
        r.lags_used,
        r.n_obs,
        [r.critical_1pct, r.critical_5pct, r.critical_10pct],
        r.reject_unit_root,
    ))
}

/// The strongest seasonal period, or `None`.
#[pyfunction]
#[pyo3(signature = (y, max_period=None))]
fn detect_period(
    y: PyReadonlyArray1<'_, f64>,
    max_period: Option<usize>,
) -> PyResult<Option<usize>> {
    Ok(core::detect_period(y.as_slice()?, max_period))
}

/// `(statistic, critical_5pct, lags_used, seasonal_unit_root)` from an
/// OCSB test.
#[pyfunction]
fn ocsb(y: PyReadonlyArray1<'_, f64>, period: usize) -> PyResult<(f64, f64, usize, bool)> {
    let r = core::ocsb(y.as_slice()?, period).map_err(value_error)?;
    Ok((
        r.statistic,
        r.critical_5pct,
        r.lags_used,
        r.seasonal_unit_root,
    ))
}

/// Split a matrix flattened column by column into its `k` columns.
fn columns(flat: &[f64], k: usize) -> PyResult<Vec<&[f64]>> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if !flat.len().is_multiple_of(k) {
        return Err(value_error(
            "matrix size does not divide into its columns".into(),
        ));
    }
    let rows = flat.len() / k;
    Ok((0..k).map(|j| &flat[j * rows..(j + 1) * rows]).collect())
}

type RegressionOutput<'py> = (
    f64,
    Array<'py>,
    f64,
    Array<'py>,
    Array<'py>,
    Array<'py>,
    Array<'py>,
    Array<'py>,
    (f64, f64, f64, usize),
);

fn regression_output<'py>(py: Python<'py>, fit: &gannet::RegressionFit) -> RegressionOutput<'py> {
    (
        fit.intercept,
        fit.coefficients.clone().into_pyarray(py),
        fit.intercept_std_error,
        fit.std_errors.clone().into_pyarray(py),
        fit.t_statistics().into_pyarray(py),
        fit.p_values().into_pyarray(py),
        fit.fitted.clone().into_pyarray(py),
        fit.residuals.clone().into_pyarray(py),
        (
            fit.r_squared,
            fit.adj_r_squared,
            fit.sigma2,
            fit.df_residual,
        ),
    )
}

/// A regression of `y` on the `k` columns flattened into `x`. Returns
/// the intercept, coefficients, the intercept's standard error, the
/// coefficients' standard errors, t-statistics, p-values, fitted
/// values, residuals, and `(r_squared, adj_r_squared, sigma2,
/// df_residual)`.
#[pyfunction]
fn regression<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    x: PyReadonlyArray1<'py, f64>,
    k: usize,
    method: &str,
    penalty: f64,
    fit_intercept: bool,
) -> PyResult<RegressionOutput<'py>> {
    let x = columns(x.as_slice()?, k)?;
    let fit =
        core::regression(y.as_slice()?, &x, method, penalty, fit_intercept).map_err(value_error)?;
    Ok(regression_output(py, &fit))
}

/// A fitted regression on lags.
#[pyclass(frozen)]
struct LagModel {
    fit: gannet::LagRegressionFit,
    terms: Vec<String>,
}

#[pymethods]
impl LagModel {
    /// A name for each coefficient.
    fn terms(&self) -> Vec<String> {
        self.terms.clone()
    }

    /// Number of outside regressors.
    fn n_predictors(&self) -> usize {
        self.fit.n_predictors
    }

    /// The underlying regression, as `regression` returns it.
    fn regression<'py>(&self, py: Python<'py>) -> RegressionOutput<'py> {
        regression_output(py, &self.fit.regression)
    }

    /// `(mean, lower, upper)` forecasts. `future_predictors` is flattened
    /// column by column.
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        steps: usize,
        level: f64,
        future_predictors: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
        let future_predictors = columns(future_predictors.as_slice()?, self.fit.n_predictors)?;
        let f =
            core::lag_forecast(&self.fit, &future_predictors, steps, level).map_err(value_error)?;
        Ok((
            f.mean.into_pyarray(py),
            f.lower.into_pyarray(py),
            f.upper.into_pyarray(py),
        ))
    }
}

/// Fit a regression on lags.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn lag_regression(
    y: PyReadonlyArray1<'_, f64>,
    lags: Vec<usize>,
    rolling_means: Vec<usize>,
    trend: bool,
    seasonal_dummies: usize,
    fourier: (f64, usize),
    penalties: (f64, f64),
    fit_intercept: bool,
    predictors: PyReadonlyArray1<'_, f64>,
    n_predictors: usize,
) -> PyResult<LagModel> {
    let spec = core::LagSpec {
        lags,
        rolling_means,
        trend,
        seasonal_dummies,
        fourier_period: fourier.0,
        fourier_k: fourier.1,
        ridge: penalties.0,
        lasso: penalties.1,
        fit_intercept,
    };
    let predictors = columns(predictors.as_slice()?, n_predictors)?;
    let fit = core::lag_regression(y.as_slice()?, &predictors, &spec).map_err(value_error)?;
    Ok(LagModel {
        fit,
        terms: spec.term_names(n_predictors),
    })
}

/// A spec sent from Python as JSON.
fn spec<'a, T: serde::Deserialize<'a>>(json: &'a str) -> PyResult<T> {
    serde_json::from_str(json).map_err(|e| value_error(e.to_string()))
}

fn to_python<'py>(py: Python<'py>, value: core::Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match value {
        core::Value::Float(v) => v.into_pyobject(py)?.into_any(),
        core::Value::Int(v) => v.into_pyobject(py)?.into_any(),
        core::Value::Bool(v) => PyBool::new(py, v).to_owned().into_any(),
        core::Value::Floats(v) => v.into_pyarray(py).into_any(),
        core::Value::Ints(v) => v.into_pyobject(py)?.into_any(),
    })
}

fn to_dict<'py>(
    py: Python<'py>,
    fields: Vec<(&'static str, core::Value)>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    for (name, value) in fields {
        out.set_item(name, to_python(py, value)?)?;
    }
    Ok(out)
}

/// `(mean, lower, upper)` forecasts from the model a JSON spec names.
/// The bounds are NaN for a model with no intervals.
#[pyfunction]
fn forecast<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    model: &str,
    steps: usize,
    level: f64,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let model: core::ModelSpec = spec(model)?;
    let y = y.as_slice()?;
    let f = py
        .detach(|| model.forecast(y, steps, level))
        .map_err(value_error)?;
    Ok((
        f.mean.into_pyarray(py),
        f.lower.into_pyarray(py),
        f.upper.into_pyarray(py),
    ))
}

/// A model fitted to one series.
#[pyclass(frozen)]
#[derive(serde::Serialize, serde::Deserialize)]
struct FittedModel {
    fit: core::Fit,
    fitted: Vec<f64>,
    residuals: Vec<f64>,
}

#[pymethods]
impl FittedModel {
    fn _snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        crate::snapshot(py, self)
    }
    #[staticmethod]
    fn _restore(data: &[u8]) -> PyResult<Self> {
        rmp_serde::from_slice(data).map_err(|e| value_error(e.to_string()))
    }

    fn ljung_box(&self, lags: usize) -> PyResult<(f64, f64, usize)> {
        let core::Fit::Arima(fit) = &self.fit else {
            return Err(value_error("ljung_box requires an ARIMA fit".into()));
        };
        let lb = fit.ljung_box(lags);
        Ok((lb.q, lb.p_value, lb.df))
    }

    /// What was estimated, by name.
    fn details<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, self.fit.details())
    }

    /// One-step-ahead fitted values, one per observation.
    fn fitted<'py>(&self, py: Python<'py>) -> Array<'py> {
        self.fitted.clone().into_pyarray(py)
    }

    /// The observations minus the fitted values.
    fn residuals<'py>(&self, py: Python<'py>) -> Array<'py> {
        self.residuals.clone().into_pyarray(py)
    }

    /// `(mean, lower, upper)` forecasts. The bounds are NaN for a model
    /// with no intervals.
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        steps: usize,
        level: f64,
        future_predictors: PyReadonlyArray1<'py, f64>,
        n_predictors: usize,
    ) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
        let future = columns(future_predictors.as_slice()?, n_predictors)?;
        let f = py
            .detach(|| self.fit.forecast_at(steps, level, &future))
            .map_err(value_error)?;
        Ok((
            f.mean.into_pyarray(py),
            f.lower.into_pyarray(py),
            f.upper.into_pyarray(py),
        ))
    }
}

/// Fit the model a JSON spec names.
#[pyfunction]
fn fit_model(
    py: Python<'_>,
    y: PyReadonlyArray1<'_, f64>,
    model: &str,
    predictors: PyReadonlyArray1<'_, f64>,
    n_predictors: usize,
) -> PyResult<FittedModel> {
    let model: core::ModelSpec = spec(model)?;
    let y = y.as_slice()?;
    let predictors = columns(predictors.as_slice()?, n_predictors)?;
    py.detach(|| {
        let fit = model.fit_with_predictors(y, &predictors)?;
        let fitted = fit.fitted(y.len());
        let residuals = fit.residuals(y);
        Ok(FittedModel {
            fit,
            fitted,
            residuals,
        })
    })
    .map_err(value_error)
}

/// A trend column: `start + 1, start + 2, ...` for `n` rows.
#[pyfunction]
fn linear_trend(py: Python<'_>, n: usize, start: usize) -> Array<'_> {
    gannet::transforms::features::linear_trend(n, start).into_pyarray(py)
}

/// Seasonal dummy columns, flattened one after another.
#[pyfunction]
fn seasonal_dummies(py: Python<'_>, n: usize, period: usize, start: usize) -> PyResult<Array<'_>> {
    Ok(core::seasonal_dummies(n, period, start)
        .map_err(value_error)?
        .into_pyarray(py))
}

/// Fourier columns, flattened one after another, and their count.
#[pyfunction]
fn fourier_terms(
    py: Python<'_>,
    n: usize,
    period: f64,
    k: usize,
    start: usize,
) -> PyResult<(Array<'_>, usize)> {
    let (flat, count) = core::fourier_terms(n, period, k, start).map_err(value_error)?;
    Ok((flat.into_pyarray(py), count))
}

/// Lag columns flattened one after another, the target, and the index
/// of the first row kept.
#[pyfunction]
fn lag_matrix<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    lags: Vec<usize>,
) -> PyResult<(Array<'py>, Array<'py>, usize)> {
    let (columns, target, start) = core::lag_matrix(y.as_slice()?, &lags).map_err(value_error)?;
    Ok((columns.into_pyarray(py), target.into_pyarray(py), start))
}

type Fold = (usize, usize, usize, usize);

fn fold(split: &gannet::splitters::Split) -> Fold {
    (
        split.train.start,
        split.train.end,
        split.test.start,
        split.test.end,
    )
}

/// Cross-validation folds as `(train_start, train_end, test_start,
/// test_end)`.
#[pyfunction]
#[pyo3(signature = (n, train, horizon, step, gap, window))]
fn splits(
    n: usize,
    train: usize,
    horizon: usize,
    step: Option<usize>,
    gap: usize,
    window: &str,
) -> PyResult<Vec<Fold>> {
    let folds = core::splits(n, train, horizon, step, gap, window).map_err(value_error)?;
    Ok(folds.iter().map(fold).collect())
}

/// Refit a model on each fold. Returns the folds and the forecasts,
/// lower bounds, and upper bounds, each flattened fold after fold. The
/// bounds are empty without `level`.
#[pyfunction]
#[pyo3(signature = (y, model, train, horizon, step, gap, window, level, predictors, n_predictors))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn backtest<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    model: &str,
    train: usize,
    horizon: usize,
    step: Option<usize>,
    gap: usize,
    window: &str,
    level: Option<f64>,
    predictors: PyReadonlyArray1<'py, f64>,
    n_predictors: usize,
) -> PyResult<(Vec<Fold>, Array<'py>, Array<'py>, Array<'py>)> {
    let model: core::ModelSpec = spec(model)?;
    let y = y.as_slice()?;
    let folds = core::splits(y.len(), train, horizon, step, gap, window).map_err(value_error)?;
    let predictors = columns(predictors.as_slice()?, n_predictors)?;
    let (ranges, forecast, lower, upper) = py
        .detach(|| {
            let run = core::backtest_with_predictors(y, &predictors, &model, folds, level)?;
            let pool = |pick: fn(&gannet::BacktestFold) -> &Vec<f64>| -> Vec<f64> {
                run.folds
                    .iter()
                    .flat_map(|f| pick(f).iter().copied())
                    .collect()
            };
            let ranges: Vec<Fold> = run.folds.iter().map(|f| fold(&f.split)).collect();
            Ok::<_, String>((
                ranges,
                pool(|f| &f.forecast),
                pool(|f| &f.lower),
                pool(|f| &f.upper),
            ))
        })
        .map_err(value_error)?;
    Ok((
        ranges,
        forecast.into_pyarray(py),
        lower.into_pyarray(py),
        upper.into_pyarray(py),
    ))
}

#[pyfunction]
fn change_points(
    py: Python<'_>,
    y: PyReadonlyArray1<'_, f64>,
    method: &str,
    penalty: f64,
    min_size: usize,
) -> PyResult<Vec<usize>> {
    let y = y.as_slice()?;
    py.detach(|| core::change_points(y, method, penalty, min_size))
        .map_err(value_error)
}

/// Apply the transform a JSON spec names. Returns the result and the
/// lambda used (NaN when the transform has none).
#[pyfunction]
fn transform<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    op: &str,
) -> PyResult<(Array<'py>, f64)> {
    let op: core::TransformSpec = spec(op)?;
    let y = y.as_slice()?;
    let out = py.detach(|| core::transform(&op, y)).map_err(value_error)?;
    Ok((out.values.into_pyarray(py), out.lambda))
}

/// A transform fitted on one series.
#[pyclass(frozen)]
#[derive(serde::Serialize, serde::Deserialize)]
struct Transformer {
    fitted: core::Fitted,
}

#[pymethods]
impl Transformer {
    fn _snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        crate::snapshot(py, self)
    }
    #[staticmethod]
    fn _restore(data: &[u8]) -> PyResult<Self> {
        rmp_serde::from_slice(data).map_err(|e| value_error(e.to_string()))
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py>> {
        let y = y.as_slice()?;
        let out = py
            .detach(|| self.fitted.transform(y))
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn inverse_transform<'py>(
        &self,
        py: Python<'py>,
        z: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py>> {
        let z = z.as_slice()?;
        let out = py
            .detach(|| self.fitted.inverse_transform(z))
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn inverse_forecast<'py>(
        &self,
        py: Python<'py>,
        z: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Array<'py>> {
        let out = self
            .fitted
            .inverse_forecast(z.as_slice()?)
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    fn trend<'py>(&self, py: Python<'py>, start: usize, len: usize) -> PyResult<Array<'py>> {
        let out = self.fitted.trend(start, len).map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// The fitted parameters by name.
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        to_dict(py, self.fitted.params())
    }
}

/// Fit the transform a JSON spec names.
#[pyfunction]
fn fit_transformer(
    py: Python<'_>,
    y: PyReadonlyArray1<'_, f64>,
    op: &str,
) -> PyResult<Transformer> {
    let op: core::TransformSpec = spec(op)?;
    let y = y.as_slice()?;
    let fitted = py
        .detach(|| core::Fitted::fit(&op, y))
        .map_err(value_error)?;
    Ok(Transformer { fitted })
}

/// `(trend, seasonal, residual)` from a classical decomposition.
#[pyfunction]
fn seasonal_decompose<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    period: u32,
    mode: &str,
    missing: &str,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let y = y.as_slice()?;
    let d = py
        .detach(|| core::seasonal_decompose(y, period, mode, missing))
        .map_err(value_error)?;
    Ok((
        d.trend.into_pyarray(py),
        d.seasonal.into_pyarray(py),
        d.residual.into_pyarray(py),
    ))
}

/// `(trend, periods, seasonal, residual)` from an MSTL decomposition.
/// `seasonal` holds one component per period, flattened period after
/// period.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn mstl<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    options: &str,
) -> PyResult<(Array<'py>, Vec<u32>, Array<'py>, Array<'py>)> {
    let options: core::MstlSpec = spec(options)?;
    let y = y.as_slice()?;
    let d = py.detach(|| core::mstl(y, &options)).map_err(value_error)?;
    Ok((
        d.trend.into_pyarray(py),
        d.periods,
        d.seasonal.concat().into_pyarray(py),
        d.residual.into_pyarray(py),
    ))
}

/// A forecast accuracy metric by name. `c` is the training series for
/// MASE and RMSSE, and the upper bound for the interval scores.
#[pyfunction]
#[pyo3(signature = (name, a, b, c, period, q, level))]
fn metric(
    name: &str,
    a: PyReadonlyArray1<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    c: Option<PyReadonlyArray1<'_, f64>>,
    period: usize,
    q: f64,
    level: f64,
) -> PyResult<f64> {
    let spec = core::MetricSpec {
        metric: name.into(),
        period,
        q,
        level,
    };
    let mut columns = vec![a.as_slice()?, b.as_slice()?];
    if let Some(c) = &c {
        columns.push(c.as_slice()?);
    }
    core::metric(&spec, &columns).map_err(value_error)
}

/// Run the statistic or test a JSON spec names. Returns its fields by
/// name.
///
/// `x` holds the other series a test takes, `k` of them flattened
/// one after another.
#[pyfunction]
#[pyo3(signature = (test, y, x=None, k=1))]
fn run_test<'py>(
    py: Python<'py>,
    test: &str,
    y: PyReadonlyArray1<'py, f64>,
    x: Option<PyReadonlyArray1<'py, f64>>,
    k: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let test: core::TestSpec = spec(test)?;
    let mut series = vec![y.as_slice()?];
    if let Some(x) = &x {
        series.extend(columns(x.as_slice()?, k)?);
    }
    let fields = py
        .detach(|| core::test(&test, &series))
        .map_err(value_error)?;
    to_dict(py, fields)
}

/// The catch22 or catch24 feature names, in the order of the values.
#[pyfunction]
fn catch_names(catch24: bool, short_names: bool) -> Vec<&'static str> {
    core::TestSpec::feature_names(catch24, short_names)
}

/// catch22 or catch24 for each row of a matrix. Returns the features
/// flattened row after row. With `features`, only those.
#[pyfunction]
#[pyo3(signature = (x, catch24, features=None))]
fn catch_batch<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    catch24: bool,
    features: Option<Vec<String>>,
) -> PyResult<Array<'py>> {
    let columns = x.shape()[1];
    let flat = x.as_slice()?;
    let rows: Vec<&[f64]> = if columns == 0 {
        Vec::new()
    } else {
        flat.chunks_exact(columns).collect()
    };
    let out = py
        .detach(|| core::catch_batch(&rows, catch24, features.as_deref()))
        .map_err(value_error)?;
    Ok(out.into_pyarray(py))
}

#[pymodule]
fn _internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(numeric, m)?)?;
    m.add_function(wrap_pyfunction!(frequencies, m)?)?;
    m.add_class::<CatchWorkspace>()?;
    m.add_function(wrap_pyfunction!(loess_timed, m)?)?;
    arrow::register(m)?;
    m.add_function(wrap_pyfunction!(seasonal_naive_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(stl, m)?)?;
    m.add_function(wrap_pyfunction!(adf, m)?)?;
    m.add_function(wrap_pyfunction!(detect_period, m)?)?;
    m.add_function(wrap_pyfunction!(ocsb, m)?)?;
    m.add_function(wrap_pyfunction!(regression, m)?)?;
    m.add_function(wrap_pyfunction!(lag_regression, m)?)?;
    m.add_class::<LagModel>()?;
    m.add_function(wrap_pyfunction!(forecast, m)?)?;
    m.add_function(wrap_pyfunction!(fit_model, m)?)?;
    m.add_class::<FittedModel>()?;
    m.add_function(wrap_pyfunction!(linear_trend, m)?)?;
    m.add_function(wrap_pyfunction!(seasonal_dummies, m)?)?;
    m.add_function(wrap_pyfunction!(fourier_terms, m)?)?;
    m.add_function(wrap_pyfunction!(lag_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(splits, m)?)?;
    m.add_function(wrap_pyfunction!(backtest, m)?)?;
    m.add_function(wrap_pyfunction!(change_points, m)?)?;
    m.add_function(wrap_pyfunction!(transform, m)?)?;
    m.add_function(wrap_pyfunction!(fit_transformer, m)?)?;
    m.add_class::<Transformer>()?;
    m.add_function(wrap_pyfunction!(seasonal_decompose, m)?)?;
    m.add_function(wrap_pyfunction!(mstl, m)?)?;
    m.add_function(wrap_pyfunction!(metric, m)?)?;
    m.add_function(wrap_pyfunction!(run_test, m)?)?;
    m.add_function(wrap_pyfunction!(catch_batch, m)?)?;
    m.add_function(wrap_pyfunction!(catch_names, m)?)?;
    clustering::register(m)?;
    m.add_class::<OnlineBaseline>()?;
    datasets::register(m)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

#[pyfunction]
fn numeric<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    settings: &str,
) -> PyResult<Array<'py>> {
    let op: core::numeric::Numeric = spec(settings)?;
    let y = y.as_slice()?;
    let values = py.detach(|| op.run(y)).map_err(value_error)?;
    Ok(values.into_pyarray(py))
}

use gannet::transforms::features::catch22::{Catch22, Workspace};
#[pyclass]
struct CatchWorkspace(Workspace);
#[pymethods]
impl CatchWorkspace {
    #[new]
    fn new() -> Self {
        Self(Workspace::new())
    }
    #[pyo3(signature=(y,extended=false,parallel=false))]
    fn compute<'py>(
        &mut self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
        extended: bool,
        parallel: bool,
    ) -> PyResult<Array<'py>> {
        let y = y.as_slice()?;
        let result = py.detach(|| {
            let mut state = Catch22::with_workspace(y, &mut self.0);
            match (extended, parallel) {
                (true, true) => state.par_catch24().to_vec(),
                (true, false) => state.catch24().to_vec(),
                (false, true) => state.par_catch22().to_vec(),
                (false, false) => state.catch22().to_vec(),
            }
        });
        Ok(result.into_pyarray(py))
    }
}

#[pyfunction]
fn frequencies(py: Python<'_>, n: usize, fs: f64) -> Array<'_> {
    gannet::stats::rfftfreq(n, fs).into_pyarray(py)
}
