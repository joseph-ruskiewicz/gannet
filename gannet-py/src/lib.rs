//! Python bindings for gannet, published on PyPI as `gannet-ts`.
//!
//! Two surfaces share the same calls into gannet:
//!
//! - functions on NumPy arrays, wrapped by `gannet_ts/__init__.py`;
//! - Polars expression plugins, wrapped by `gannet_ts/polars.py`.

mod core;
mod expressions;

// No `pyo3_polars::PolarsAllocator` here yet. In pyo3-polars 0.28.0 its
// first allocation calls `Python::attach`, which with pyo3 0.29.3 on
// macOS allocates and so recurses until the stack overflows on import
// (pola-rs/polars#29731). The fix (pola-rs/polars#29763) is merged but
// not in a release. Add the allocator back once one ships. Until then
// the system allocator is used; buffers handed to Polars carry their
// own release callbacks, so that is safe.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Array<'py> = Bound<'py, PyArray1<f64>>;

fn value_error(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// `(mean, lower, upper)` forecasts from a model chosen by `auto_arima`.
#[pyfunction]
fn auto_arima_forecast<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    period: u32,
    steps: usize,
    level: f64,
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let y = y.as_slice()?;
    let f = py
        .detach(|| core::auto_arima_forecast(y, period, steps, level))
        .map_err(value_error)?;
    Ok((
        f.mean.into_pyarray(py),
        f.lower.into_pyarray(py),
        f.upper.into_pyarray(py),
    ))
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
) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
    let y = y.as_slice()?;
    let d = py.detach(|| core::stl(y, period)).map_err(value_error)?;
    Ok((
        d.trend.into_pyarray(py),
        d.seasonal.into_pyarray(py),
        d.residual.into_pyarray(py),
    ))
}

/// `(statistic, p_value, lags_used, n_obs, critical values, reject)`
/// from an augmented Dickey-Fuller test.
#[pyfunction]
fn adf(y: PyReadonlyArray1<'_, f64>) -> PyResult<(f64, f64, usize, usize, [f64; 3], bool)> {
    let r = core::adf(y.as_slice()?);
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
    if flat.len() % k != 0 {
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
    fn n_exog(&self) -> usize {
        self.fit.n_exog
    }

    /// The underlying regression, as `regression` returns it.
    fn regression<'py>(&self, py: Python<'py>) -> RegressionOutput<'py> {
        regression_output(py, &self.fit.regression)
    }

    /// `(mean, lower, upper)` forecasts. `exog_future` is flattened
    /// column by column.
    fn forecast<'py>(
        &self,
        py: Python<'py>,
        steps: usize,
        level: f64,
        exog_future: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Array<'py>, Array<'py>, Array<'py>)> {
        let exog_future = columns(exog_future.as_slice()?, self.fit.n_exog)?;
        let f = core::lag_forecast(&self.fit, &exog_future, steps, level).map_err(value_error)?;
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
    exog: PyReadonlyArray1<'_, f64>,
    n_exog: usize,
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
    let exog = columns(exog.as_slice()?, n_exog)?;
    let fit = core::lag_regression(y.as_slice()?, &exog, &spec).map_err(value_error)?;
    Ok(LagModel {
        fit,
        terms: spec.term_names(n_exog),
    })
}

#[pymodule]
fn _internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_arima_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(seasonal_naive_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(stl, m)?)?;
    m.add_function(wrap_pyfunction!(adf, m)?)?;
    m.add_function(wrap_pyfunction!(detect_period, m)?)?;
    m.add_function(wrap_pyfunction!(ocsb, m)?)?;
    m.add_function(wrap_pyfunction!(regression, m)?)?;
    m.add_function(wrap_pyfunction!(lag_regression, m)?)?;
    m.add_class::<LagModel>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
