//! The bundled datasets, for `gannet_ts/datasets.py`.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;

use gannet::datasets::{self, Dataset};

/// A series and its details: name, description, values, period,
/// frequency, start and source.
type Series<'py> = (
    &'static str,
    &'static str,
    Bound<'py, PyArray1<f64>>,
    Option<usize>,
    String,
    &'static str,
    &'static str,
);

fn series(py: Python<'_>, d: Dataset) -> Series<'_> {
    (
        d.name,
        d.description,
        d.values.into_pyarray(py),
        d.period,
        format!("{:?}", d.frequency).to_lowercase(),
        d.start,
        d.source,
    )
}

/// The bundled series called `name`, or `None` if there isn't one.
#[pyfunction]
fn dataset<'py>(py: Python<'py>, name: &str) -> Option<Series<'py>> {
    datasets::load(name).map(|d| series(py, d))
}

/// Every bundled series.
#[pyfunction]
fn dataset_list(py: Python<'_>) -> Vec<Series<'_>> {
    datasets::list()
        .into_iter()
        .map(|d| series(py, d))
        .collect()
}

/// Cylinder-Bell-Funnel series as one row each, their classes, and the
/// class names.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn cbf(
    py: Python<'_>,
    n_per_class: usize,
    seed: u64,
) -> (Bound<'_, PyArray2<f64>>, Vec<usize>, Vec<&'static str>) {
    let d = datasets::cbf(n_per_class, seed);
    let cols = d.x.first().map_or(0, Vec::len);
    let flat: Vec<f64> = d.x.into_iter().flatten().collect();
    let x =
        Array2::from_shape_vec((d.y.len(), cols), flat).expect("every series has the same length");
    (x.into_pyarray(py), d.y, d.class_names)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dataset, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_list, m)?)?;
    m.add_function(wrap_pyfunction!(cbf, m)?)?;
    Ok(())
}
