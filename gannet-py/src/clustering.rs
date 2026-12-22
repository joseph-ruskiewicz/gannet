//! NumPy functions for distances, barycenters, and clustering.
//!
//! A collection of series arrives either as a 2-D array, one series per
//! row, or as a list of 1-D arrays that may differ in length. Every call
//! into gannet runs with the GIL released, since gannet spreads the work
//! across threads.

use gannet::models::clustering::{self, BarycenterOpts};
use gannet::stats;
use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;

use crate::core::{self, ClusterFit, ClusterSpec};
use crate::{Array, value_error};

/// Series handed over from Python.
enum Collection<'py> {
    /// One series per row.
    Matrix(PyReadonlyArray2<'py, f64>),
    /// One array per series.
    Rows(Vec<PyReadonlyArray1<'py, f64>>),
}

impl<'py> Collection<'py> {
    fn new(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
        if let Ok(matrix) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
            return Ok(Collection::Matrix(matrix));
        }
        Ok(Collection::Rows(obj.extract()?))
    }

    fn views(&self) -> PyResult<Vec<&[f64]>> {
        match self {
            Collection::Matrix(m) => {
                let (n, len) = (m.shape()[0], m.shape()[1]);
                // `as_slice` also accepts column-major arrays, whose
                // memory order is not one series per row.
                if !m.is_c_contiguous() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "series matrix must be C-contiguous",
                    ));
                }
                let flat = m.as_slice()?;
                Ok(if len == 0 {
                    vec![&flat[..0]; n]
                } else {
                    flat.chunks_exact(len).collect()
                })
            }
            Collection::Rows(rows) => rows
                .iter()
                .map(|r| r.as_slice().map_err(PyErr::from))
                .collect(),
        }
    }
}

/// A square or rectangular matrix as rows.
fn rows_of(m: &PyReadonlyArray2<'_, f64>) -> Vec<Vec<f64>> {
    m.as_array()
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect()
}

/// Rows of equal length as a 2-D array with `cols` columns.
fn matrix(py: Python<'_>, rows: Vec<Vec<f64>>, cols: usize) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let n = rows.len();
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    Array2::from_shape_vec((n, cols), flat)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| value_error(e.to_string()))
}

fn labels_out<'py>(py: Python<'py>, labels: &[usize]) -> Bound<'py, PyArray1<i64>> {
    labels
        .iter()
        .map(|&l| l as i64)
        .collect::<Vec<i64>>()
        .into_pyarray(py)
}

fn labels_in(labels: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    labels
        .as_slice()?
        .iter()
        .map(|&l| {
            usize::try_from(l).map_err(|_| value_error(format!("labels must be >= 0, got {l}")))
        })
        .collect()
}

fn metric(name: &str, window: Option<usize>, gamma: f64) -> PyResult<stats::Metric> {
    core::distance_metric(name, window, gamma).map_err(value_error)
}

fn distance_error(e: stats::DistanceError) -> PyErr {
    value_error(e.to_string())
}

fn clustering_error(e: clustering::ClusteringError) -> PyErr {
    value_error(e.to_string())
}

// ---- Distances between two series ---------------------------------------

/// Euclidean distance between two series of the same length.
#[pyfunction]
fn euclidean(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::euclidean(x, y)).map_err(distance_error)
}

/// DTW distance, with an optional Sakoe-Chiba radius.
#[pyfunction]
#[pyo3(signature = (x, y, window=None))]
fn dtw(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    window: Option<usize>,
) -> PyResult<f64> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::dtw_with_window(x, y, window))
        .map_err(distance_error)
}

/// `(distance, path)` where `path` has one `(i, j)` row per matched pair.
#[pyfunction]
#[pyo3(signature = (x, y, window=None))]
fn dtw_path<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    window: Option<usize>,
) -> PyResult<(f64, Bound<'py, PyArray2<i64>>)> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    let (d, path) = py
        .detach(|| stats::dtw_path(x, y, window))
        .map_err(distance_error)?;
    let flat: Vec<i64> = path
        .iter()
        .flat_map(|&(i, j)| [i as i64, j as i64])
        .collect();
    let path = Array2::from_shape_vec((path.len(), 2), flat)
        .map_err(|e| value_error(e.to_string()))?
        .into_pyarray(py);
    Ok((d, path))
}

/// Soft-DTW with smoothing `gamma`.
#[pyfunction]
fn soft_dtw(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    gamma: f64,
) -> PyResult<f64> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::soft_dtw(x, y, gamma))
        .map_err(distance_error)
}

/// Soft-DTW with the self-similarity removed.
#[pyfunction]
fn soft_dtw_divergence(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    gamma: f64,
) -> PyResult<f64> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::soft_dtw_divergence(x, y, gamma))
        .map_err(distance_error)
}

/// `(distance, shift)` for the shape-based distance.
#[pyfunction]
fn sbd_with_shift(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, isize)> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::sbd_with_shift(x, y))
        .map_err(distance_error)
}

/// LB_Keogh lower bound on windowed DTW.
#[pyfunction]
fn lb_keogh(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    window: usize,
) -> PyResult<f64> {
    let (x, y) = (x.as_slice()?, y.as_slice()?);
    py.detach(|| stats::lb_keogh(x, y, window))
        .map_err(distance_error)
}

// ---- Distance matrices ---------------------------------------------------

/// Distance between every pair of series, as an `n × n` array.
#[pyfunction]
#[pyo3(signature = (series, metric_name, window, gamma))]
fn pairwise_distances<'py>(
    py: Python<'py>,
    series: &Bound<'py, PyAny>,
    metric_name: &str,
    window: Option<usize>,
    gamma: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let metric = metric(metric_name, window, gamma)?;
    let series = Collection::new(series)?;
    let views = series.views()?;
    let n = views.len();
    let d = py
        .detach(|| stats::pairwise_distances(&views, metric))
        .map_err(distance_error)?;
    matrix(py, d, n)
}

/// Distance from every series in `a` to every series in `b`.
#[pyfunction]
#[pyo3(signature = (a, b, metric_name, window, gamma))]
fn cross_distances<'py>(
    py: Python<'py>,
    a: &Bound<'py, PyAny>,
    b: &Bound<'py, PyAny>,
    metric_name: &str,
    window: Option<usize>,
    gamma: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let metric = metric(metric_name, window, gamma)?;
    let (a, b) = (Collection::new(a)?, Collection::new(b)?);
    let (va, vb) = (a.views()?, b.views()?);
    let cols = vb.len();
    let d = py
        .detach(|| stats::cross_distances(&va, &vb, metric))
        .map_err(distance_error)?;
    matrix(py, d, cols)
}

// ---- Barycenters ---------------------------------------------------------

/// Pointwise mean of series of the same length.
#[pyfunction]
fn euclidean_barycenter<'py>(py: Python<'py>, series: &Bound<'py, PyAny>) -> PyResult<Array<'py>> {
    let series = Collection::new(series)?;
    let views = series.views()?;
    let c = py
        .detach(|| clustering::euclidean_barycenter(&views))
        .map_err(clustering_error)?;
    Ok(c.into_pyarray(py))
}

fn slice_of<'a>(a: &'a Option<PyReadonlyArray1<'_, f64>>) -> PyResult<Option<&'a [f64]>> {
    a.as_ref()
        .map(|a| a.as_slice())
        .transpose()
        .map_err(PyErr::from)
}

/// DTW barycenter averaging.
#[pyfunction]
#[pyo3(signature = (series, window, max_iter, tol, init, weights))]
fn dba<'py>(
    py: Python<'py>,
    series: &Bound<'py, PyAny>,
    window: Option<usize>,
    max_iter: usize,
    tol: f64,
    init: Option<PyReadonlyArray1<'py, f64>>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Array<'py>> {
    let series = Collection::new(series)?;
    let views = series.views()?;
    let (init, weights) = (slice_of(&init)?, slice_of(&weights)?);
    let opts = BarycenterOpts::new()
        .with_window(window)
        .with_max_iter(max_iter)
        .with_tol(tol);
    let c = py
        .detach(|| match init {
            Some(init) => clustering::dba_with_init(&views, init, weights, opts),
            None => clustering::dba(&views, opts),
        })
        .map_err(clustering_error)?;
    Ok(c.into_pyarray(py))
}

/// Soft-DTW barycenter.
#[pyfunction]
#[pyo3(signature = (series, gamma, max_iter, tol, init, weights))]
fn soft_dtw_barycenter<'py>(
    py: Python<'py>,
    series: &Bound<'py, PyAny>,
    gamma: f64,
    max_iter: usize,
    tol: f64,
    init: Option<PyReadonlyArray1<'py, f64>>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Array<'py>> {
    let series = Collection::new(series)?;
    let views = series.views()?;
    let (init, weights) = (slice_of(&init)?, slice_of(&weights)?);
    let opts = BarycenterOpts::new().with_max_iter(max_iter).with_tol(tol);
    let c = py
        .detach(|| match init {
            Some(init) => {
                clustering::soft_dtw_barycenter_with_init(&views, init, weights, gamma, opts)
            }
            None => clustering::soft_dtw_barycenter(&views, gamma, opts),
        })
        .map_err(clustering_error)?;
    Ok(c.into_pyarray(py))
}

/// k-Shape's shape extraction.
#[pyfunction]
#[pyo3(signature = (series, reference))]
fn shape_extraction<'py>(
    py: Python<'py>,
    series: &Bound<'py, PyAny>,
    reference: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Array<'py>> {
    let series = Collection::new(series)?;
    let views = series.views()?;
    let reference = slice_of(&reference)?;
    let c = py
        .detach(|| clustering::shape_extraction(&views, reference))
        .map_err(clustering_error)?;
    Ok(c.into_pyarray(py))
}

// ---- Models --------------------------------------------------------------

/// A fitted clustering model: k-means, k-Shape, or k-medoids.
#[pyclass(frozen)]
struct ClusterModel {
    fit: ClusterFit,
}

#[pymethods]
impl ClusterModel {
    fn labels<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        labels_out(py, self.fit.labels())
    }

    /// The centroids, or the medoid series.
    fn centers<'py>(&self, py: Python<'py>) -> Vec<Array<'py>> {
        self.fit
            .centers()
            .iter()
            .map(|c| c.clone().into_pyarray(py))
            .collect()
    }

    fn medoid_indices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        labels_out(py, self.fit.medoid_indices())
    }

    fn inertia(&self) -> f64 {
        self.fit.inertia()
    }

    fn n_iter(&self) -> usize {
        self.fit.n_iter()
    }

    fn converged(&self) -> bool {
        self.fit.converged()
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        series: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let series = Collection::new(series)?;
        let views = series.views()?;
        let labels = py
            .detach(|| self.fit.predict(&views))
            .map_err(value_error)?;
        Ok(labels_out(py, &labels))
    }

    fn distances<'py>(
        &self,
        py: Python<'py>,
        series: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let series = Collection::new(series)?;
        let views = series.views()?;
        let d = py
            .detach(|| self.fit.distances(&views))
            .map_err(value_error)?;
        matrix(py, d, self.fit.centers().len())
    }
}

#[allow(clippy::too_many_arguments)]
fn spec(
    k: usize,
    metric: &str,
    window: Option<usize>,
    gamma: f64,
    max_iter: usize,
    n_init: usize,
    tol: f64,
    seed: u64,
    barycenter_iter: usize,
) -> ClusterSpec {
    ClusterSpec {
        k,
        metric: metric.to_owned(),
        window,
        gamma,
        max_iter,
        n_init,
        tol,
        seed,
        barycenter_iter,
        init: None,
    }
}

type Fitter = fn(&[&[f64]], &ClusterSpec) -> Result<ClusterFit, String>;

fn fit_model(
    py: Python<'_>,
    series: &Bound<'_, PyAny>,
    spec: &ClusterSpec,
    fitter: Fitter,
) -> PyResult<ClusterModel> {
    let series = Collection::new(series)?;
    let views = series.views()?;
    let fit = py.detach(|| fitter(&views, spec)).map_err(value_error)?;
    Ok(ClusterModel { fit })
}

/// k-means under Euclidean, DTW, or soft-DTW.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (series, k, metric, window, gamma, max_iter, n_init, tol, seed, barycenter_iter))]
fn kmeans(
    py: Python<'_>,
    series: &Bound<'_, PyAny>,
    k: usize,
    metric: &str,
    window: Option<usize>,
    gamma: f64,
    max_iter: usize,
    n_init: usize,
    tol: f64,
    seed: u64,
    barycenter_iter: usize,
) -> PyResult<ClusterModel> {
    let spec = spec(
        k,
        metric,
        window,
        gamma,
        max_iter,
        n_init,
        tol,
        seed,
        barycenter_iter,
    );
    fit_model(py, series, &spec, core::kmeans)
}

/// k-Shape.
#[pyfunction]
#[pyo3(signature = (series, k, max_iter, n_init, seed))]
fn kshape(
    py: Python<'_>,
    series: &Bound<'_, PyAny>,
    k: usize,
    max_iter: usize,
    n_init: usize,
    seed: u64,
) -> PyResult<ClusterModel> {
    let spec = spec(k, "sbd", None, 1.0, max_iter, n_init, 0.0, seed, 0);
    fit_model(py, series, &spec, core::kshape)
}

/// k-medoids by PAM under any metric.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (series, k, metric, window, gamma, max_iter, n_init, seed, init))]
fn kmedoids(
    py: Python<'_>,
    series: &Bound<'_, PyAny>,
    k: usize,
    metric: &str,
    window: Option<usize>,
    gamma: f64,
    max_iter: usize,
    n_init: usize,
    seed: u64,
    init: &str,
) -> PyResult<ClusterModel> {
    let mut spec = spec(k, metric, window, gamma, max_iter, n_init, 0.0, seed, 0);
    spec.init = Some(init.to_owned());
    fit_model(py, series, &spec, core::kmedoids)
}

type AssignmentOutput<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    f64,
    usize,
    bool,
);

/// `(labels, medoids, inertia, n_iter, converged)` from k-medoids on a
/// distance matrix.
#[pyfunction]
#[pyo3(signature = (dist, k, max_iter, n_init, seed, init))]
fn kmedoids_precomputed<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f64>,
    k: usize,
    max_iter: usize,
    n_init: usize,
    seed: u64,
    init: &str,
) -> PyResult<AssignmentOutput<'py>> {
    let dist = rows_of(&dist);
    let mut spec = spec(k, "euclidean", None, 1.0, max_iter, n_init, 0.0, seed, 0);
    spec.init = Some(init.to_owned());
    let fit = py
        .detach(|| core::kmedoids_precomputed(&dist, &spec))
        .map_err(value_error)?;
    Ok((
        labels_out(py, &fit.labels),
        labels_out(py, &fit.medoids),
        fit.inertia,
        fit.n_iter,
        fit.converged,
    ))
}

// ---- Scores --------------------------------------------------------------

/// Silhouette of every row of a distance matrix.
#[pyfunction]
fn silhouette_samples<'py>(
    py: Python<'py>,
    dist: PyReadonlyArray2<'py, f64>,
    labels: PyReadonlyArray1<'py, i64>,
) -> PyResult<Array<'py>> {
    let dist = rows_of(&dist);
    let labels = labels_in(&labels)?;
    let s = py
        .detach(|| clustering::silhouette_samples(&dist, &labels))
        .map_err(clustering_error)?;
    Ok(s.into_pyarray(py))
}

/// Mean silhouette.
#[pyfunction]
fn silhouette_score(
    py: Python<'_>,
    dist: PyReadonlyArray2<'_, f64>,
    labels: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    let dist = rows_of(&dist);
    let labels = labels_in(&labels)?;
    py.detach(|| clustering::silhouette_score(&dist, &labels))
        .map_err(clustering_error)
}

/// Adjusted Rand index between two labelings.
#[pyfunction]
fn adjusted_rand_index(
    a: PyReadonlyArray1<'_, i64>,
    b: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    clustering::adjusted_rand_index(&labels_in(&a)?, &labels_in(&b)?).map_err(clustering_error)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MiniRocket>()?;
    m.add_function(wrap_pyfunction!(matrix_profile, m)?)?;
    m.add_class::<DtwClassifier>()?;
    m.add_class::<FeatureClassifier>()?;
    m.add_class::<DtwRegressor>()?;
    m.add_function(wrap_pyfunction!(euclidean, m)?)?;
    m.add_function(wrap_pyfunction!(dtw, m)?)?;
    m.add_function(wrap_pyfunction!(dtw_path, m)?)?;
    m.add_function(wrap_pyfunction!(soft_dtw, m)?)?;
    m.add_function(wrap_pyfunction!(soft_dtw_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(sbd_with_shift, m)?)?;
    m.add_function(wrap_pyfunction!(lb_keogh, m)?)?;
    m.add_function(wrap_pyfunction!(pairwise_distances, m)?)?;
    m.add_function(wrap_pyfunction!(cross_distances, m)?)?;
    m.add_function(wrap_pyfunction!(euclidean_barycenter, m)?)?;
    m.add_function(wrap_pyfunction!(dba, m)?)?;
    m.add_function(wrap_pyfunction!(soft_dtw_barycenter, m)?)?;
    m.add_function(wrap_pyfunction!(shape_extraction, m)?)?;
    m.add_function(wrap_pyfunction!(kmeans, m)?)?;
    m.add_function(wrap_pyfunction!(kshape, m)?)?;
    m.add_function(wrap_pyfunction!(kmedoids, m)?)?;
    m.add_function(wrap_pyfunction!(kmedoids_precomputed, m)?)?;
    m.add_function(wrap_pyfunction!(silhouette_samples, m)?)?;
    m.add_function(wrap_pyfunction!(silhouette_score, m)?)?;
    m.add_function(wrap_pyfunction!(adjusted_rand_index, m)?)?;
    m.add_class::<ClusterModel>()?;
    Ok(())
}

#[pyclass(frozen)]
#[derive(serde::Serialize, serde::Deserialize)]
struct DtwClassifier(gannet::DtwKnn);

#[pymethods]
impl DtwClassifier {
    fn _snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        crate::snapshot(py, self)
    }
    #[staticmethod]
    fn _restore(data: &[u8]) -> PyResult<Self> {
        rmp_serde::from_slice(data).map_err(|e| value_error(e.to_string()))
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        labels: Vec<usize>,
        k: usize,
        window: Option<usize>,
        weighted: bool,
    ) -> PyResult<Self> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        py.detach(|| gannet::DtwKnn::fit(&views, &labels, k, window, weighted))
            .map(Self)
            .map_err(value_error)
    }

    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        let rows = py
            .detach(|| {
                views
                    .iter()
                    .map(|q| self.0.predict_proba(q))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(value_error)?;
        matrix(py, rows, self.0.classes().len())
    }
}

#[pyclass(frozen)]
struct MiniRocket(gannet::models::patterns::MiniRocket);

#[pymethods]
impl MiniRocket {
    #[new]
    fn new(
        py: Python<'_>,
        x: PyReadonlyArray2<'_, f64>,
        features: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let rows = rows_of(&x);
        py.detach(|| gannet::models::patterns::MiniRocket::fit(&rows, features, seed))
            .map(Self)
            .map_err(value_error)
    }

    fn transform<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let rows = rows_of(&x);
        let result = py.detach(|| self.0.transform(&rows)).map_err(value_error)?;
        let width = result[0].len();
        matrix(py, result, width)
    }
}

#[pyfunction]
fn matrix_profile<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    window: usize,
) -> PyResult<(Array<'py>, Bound<'py, PyArray1<usize>>)> {
    let y = y.as_slice()?;
    let profile = py
        .detach(|| gannet::models::patterns::matrix_profile(y, window))
        .map_err(value_error)?;
    Ok((
        profile.distances.into_pyarray(py),
        profile.indices.into_pyarray(py),
    ))
}

#[pyclass(frozen)]
#[derive(serde::Serialize, serde::Deserialize)]
struct DtwRegressor(gannet::DtwKnnRegressor);

#[pymethods]
impl DtwRegressor {
    fn _snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        crate::snapshot(py, self)
    }
    #[staticmethod]
    fn _restore(data: &[u8]) -> PyResult<Self> {
        rmp_serde::from_slice(data).map_err(|e| value_error(e.to_string()))
    }

    #[new]
    fn new(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        targets: Vec<f64>,
        k: usize,
        window: Option<usize>,
        weighted: bool,
    ) -> PyResult<Self> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        py.detach(|| gannet::DtwKnnRegressor::fit(&views, &targets, k, window, weighted))
            .map(Self)
            .map_err(value_error)
    }

    fn predict<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Array<'py>> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        let out = py
            .detach(|| {
                views
                    .iter()
                    .map(|q| self.0.predict(q))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(value_error)?;
        Ok(out.into_pyarray(py))
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum FeatureModel {
    Forest(gannet::Catch22Classifier),
    Rocket(gannet::MiniRocketClassifier),
}

#[pyclass(frozen)]
#[derive(serde::Serialize, serde::Deserialize)]
struct FeatureClassifier(FeatureModel);

#[pymethods]
impl FeatureClassifier {
    #[staticmethod]
    fn forest(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        labels: Vec<usize>,
        trees: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let data = Collection::new(x)?;
        let rows = data.views()?;
        py.detach(|| gannet::Catch22Classifier::fit(&rows, &labels, trees, seed))
            .map(|fit| Self(FeatureModel::Forest(fit)))
            .map_err(value_error)
    }

    #[staticmethod]
    fn rocket(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        labels: Vec<usize>,
        features: usize,
        alpha: f64,
        seed: u64,
    ) -> PyResult<Self> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        py.detach(|| {
            let rows: Vec<_> = views.iter().map(|r| r.to_vec()).collect();
            gannet::MiniRocketClassifier::fit(&rows, &labels, features, alpha, seed)
        })
        .map(|fit| Self(FeatureModel::Rocket(fit)))
        .map_err(value_error)
    }

    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let data = Collection::new(x)?;
        let views = data.views()?;
        let width = match &self.0 {
            FeatureModel::Forest(m) => m.classes().len(),
            FeatureModel::Rocket(m) => m.classes().len(),
        };
        let rows = py
            .detach(|| {
                views
                    .iter()
                    .map(|q| match &self.0 {
                        FeatureModel::Forest(m) => m.predict_proba(q),
                        FeatureModel::Rocket(m) => m.predict_proba(q),
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .map_err(value_error)?;
        matrix(py, rows, width)
    }

    fn _snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        crate::snapshot(py, self)
    }
    #[staticmethod]
    fn _restore(data: &[u8]) -> PyResult<Self> {
        rmp_serde::from_slice(data).map_err(|e| value_error(e.to_string()))
    }
}
