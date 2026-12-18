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
    Option<Bound<'py, PyArray2<f64>>>,
    Vec<&'static str>,
);

fn series(py: Python<'_>, d: Dataset) -> Series<'_> {
    (
        d.name,
        d.description,
        d.values.into_pyarray(py),
        d.period,
        match d.frequency {
            datasets::Frequency::HalfHourly => "half_hourly".into(),
            other => format!("{other:?}").to_lowercase(),
        },
        d.start,
        d.source,
        (!d.predictors.is_empty()).then(|| matrix(py, d.predictors)),
        d.predictor_names.to_vec(),
    )
}

/// The bundled series called `name`, or `None` if there isn't one.
#[pyfunction]
fn dataset<'py>(py: Python<'py>, name: &str) -> Option<Series<'py>> {
    datasets::load(name).map(|d| series(py, d))
}

/// Every regular series.
#[pyfunction]
fn dataset_list(py: Python<'_>) -> Vec<Series<'_>> {
    datasets::list()
        .into_iter()
        .map(|d| series(py, d))
        .collect()
}

type Tourism<'py> = (
    Vec<&'static str>,
    Vec<&'static str>,
    Vec<&'static str>,
    Bound<'py, PyArray2<f64>>,
);

#[pyfunction]
fn tourism(py: Python<'_>) -> Tourism<'_> {
    let panel = datasets::tourism();
    (
        panel.iter().map(|r| r.state).collect(),
        panel.iter().map(|r| r.region).collect(),
        panel.iter().map(|r| r.purpose).collect(),
        matrix(py, panel.into_iter().map(|r| r.values).collect()),
    )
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
    (matrix(py, d.x), d.y, d.class_names)
}

fn matrix(py: Python<'_>, rows: Vec<Vec<f64>>) -> Bound<'_, PyArray2<f64>> {
    let shape = (rows.len(), rows.first().map_or(0, Vec::len));
    Array2::from_shape_vec(shape, rows.into_iter().flatten().collect())
        .expect("uniform row lengths")
        .into_pyarray(py)
}

type Activity<'py> = (
    Bound<'py, PyArray2<f64>>,
    Vec<usize>,
    Vec<&'static str>,
    Vec<usize>,
);

#[pyfunction]
fn human_activity<'py>(
    py: Python<'py>,
    split: &str,
    root: Option<std::path::PathBuf>,
) -> PyResult<Activity<'py>> {
    let part = match split {
        "train" => datasets::Split::Train,
        "test" => datasets::Split::Test,
        _ => return Err(crate::value_error("split must be train or test".into())),
    };
    let d = py
        .detach(|| match root {
            Some(dir) => datasets::human_activity_from(dir, part),
            None => Ok(datasets::human_activity(part)),
        })
        .map_err(crate::value_error)?;
    Ok((matrix(py, d.x), d.y, d.class_names.to_vec(), d.subjects))
}

type Vector<'py> = Bound<'py, PyArray1<f64>>;
type Labeled<'py, T> = (Vector<'py>, Vector<'py>, Vec<T>);

#[pyfunction]
fn anomalies(py: Python<'_>, n: usize, period: usize, seed: u64) -> PyResult<Labeled<'_, u8>> {
    let d = py
        .detach(|| datasets::anomalies(n, period, seed))
        .map_err(crate::value_error)?;
    Ok((
        d.values.into_pyarray(py),
        d.clean.into_pyarray(py),
        d.labels,
    ))
}

#[pyfunction]
fn synthetic_changes(
    py: Python<'_>,
    n: usize,
    n_changes: usize,
    seed: u64,
) -> PyResult<Labeled<'_, usize>> {
    let d = py
        .detach(|| datasets::change_points(n, n_changes, seed))
        .map_err(crate::value_error)?;
    Ok((
        d.values.into_pyarray(py),
        d.levels.into_pyarray(py),
        d.points,
    ))
}

#[pyfunction]
fn intermittent_demand(
    py: Python<'_>,
    n: usize,
    probability: f64,
    seed: u64,
) -> PyResult<Vector<'_>> {
    Ok(py
        .detach(|| datasets::intermittent_demand(n, probability, seed))
        .map_err(crate::value_error)?
        .into_pyarray(py))
}

type Hierarchy<'py> = (Bound<'py, PyArray2<f64>>, Vec<String>, Vec<isize>);
#[pyfunction]
fn hierarchical_sales(
    py: Python<'_>,
    n: usize,
    regions: usize,
    stores_per_region: usize,
    seed: u64,
) -> PyResult<Hierarchy<'_>> {
    let d = py
        .detach(|| datasets::hierarchical_sales(n, regions, stores_per_region, seed))
        .map_err(crate::value_error)?;
    Ok((
        matrix(py, d.values),
        d.names,
        d.parents
            .into_iter()
            .map(|v| v.map_or(-1, |i| i as isize))
            .collect(),
    ))
}

type Timed<'py> = (
    crate::Array<'py>,
    crate::Array<'py>,
    &'static str,
    Option<crate::Array<'py>>,
);

#[pyfunction]
fn timed_dataset<'py>(py: Python<'py>, name: &str, n: usize, seed: u64) -> PyResult<Timed<'py>> {
    let d = match name {
        "old_faithful" => datasets::old_faithful(),
        "online_retail" => datasets::online_retail(),
        "bike_sharing_hourly" => datasets::bike_sharing_hourly(),
        "co2_observed" => datasets::co2_observed(),
        "irregular_sampling" => {
            datasets::irregular_sampling(n, seed).map_err(crate::value_error)?
        }
        _ => return Err(crate::value_error(format!("unknown timed dataset: {name}"))),
    };
    Ok((
        d.timestamps.into_pyarray(py),
        d.values.into_pyarray(py),
        d.unit,
        d.truth.map(|v| v.into_pyarray(py)),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(timed_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(tourism, m)?)?;
    m.add_function(wrap_pyfunction!(dataset, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_list, m)?)?;
    m.add_function(wrap_pyfunction!(cbf, m)?)?;
    m.add("UCI_ATTRIBUTION", datasets::UCI_ATTRIBUTION)?;
    m.add_function(wrap_pyfunction!(human_activity, m)?)?;
    m.add_function(wrap_pyfunction!(anomalies, m)?)?;
    m.add_function(wrap_pyfunction!(synthetic_changes, m)?)?;
    m.add_function(wrap_pyfunction!(intermittent_demand, m)?)?;
    m.add_function(wrap_pyfunction!(hierarchical_sales, m)?)?;
    Ok(())
}
