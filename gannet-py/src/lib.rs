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

#[pymodule]
fn _internal(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(auto_arima_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(seasonal_naive_forecast, m)?)?;
    m.add_function(wrap_pyfunction!(stl, m)?)?;
    m.add_function(wrap_pyfunction!(adf, m)?)?;
    m.add_function(wrap_pyfunction!(detect_period, m)?)?;
    m.add_function(wrap_pyfunction!(ocsb, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
