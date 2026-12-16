//! Test cases ported from the test suites of tslearn, dtaidistance and aeon
//! onto gannet's distances and clustering models.
//!
//! Each test names the upstream project, file, test function, commit and
//! license it came from. Expected values are the ones hard-coded upstream.
//! Where gannet uses a different convention the expectation is converted
//! and the conversion is explained next to it.
//!
//! Upstream commits:
//! - tslearn 6243c175a15db888fbefc258a90db762dce40783, BSD-2-Clause
//! - dtaidistance 7973dda1845a4bc24cd1b2c14939f1d64d461b68, Apache-2.0
//! - aeon 24e740fa1471b6f64e349a8ca1ca2e9c5a81c380, BSD-3-Clause
//!
//! kshape-python (bfe27fd3, MIT) ships no tests, so nothing comes from it.
//!
//! Inputs that upstream builds with a NumPy random generator or loads from
//! a bundled dataset live in `tests/golden/upstream_clustering_inputs.json`.
//! They were dumped with tslearn 0.10.0 and aeon 1.6.0 using the same seeds
//! and loaders as the upstream tests. The expected outputs are not in that
//! file. They are written below, copied from the upstream sources.
//!
//! Convention notes used throughout:
//! - aeon `dtw_distance` returns the squared cost. gannet returns its
//!   square root, so aeon values are rooted before comparing.
//! - aeon's `window` is a fraction. Its Sakoe-Chiba band has radius
//!   `int(window * min(n, m))` (aeon/distances/elastic/_bounding_matrix.py,
//!   `_sakoe_chiba_bounding`).
//! - aeon `soft_dtw_distance` returns `abs()` of the soft-DTW value
//!   (aeon/distances/elastic/_soft_dtw.py, `_soft_dtw_distance`). gannet
//!   returns the signed value.
//! - aeon `sbd_distance` z-normalises with population std by default.
//!   gannet's `sbd` does not, so inputs are z-normalised first.
//! - dtaidistance `window=w` keeps cells with `|i - j| < w`, a radius of
//!   `w - 1` (src/DTAIDistanceC/DTAIDistanceC/dd_dtw.c, `dtw_distance`).
//! - tslearn's k-means inertia is a mean over series. gannet's is a sum.

#![cfg(feature = "models")]
// The data and expected values are copied from the upstream tests as
// written there, digits and all.
#![allow(
    clippy::excessive_precision,
    clippy::approx_constant,
    clippy::useless_vec
)]

use gannet::models::clustering::{
    BarycenterOpts, ClusteringError, KMeansOpts, KMedoidsOpts, KShapeOpts, dba, dba_with_init,
    euclidean_barycenter, kmeans, kmedoids, kshape, silhouette_samples, silhouette_score,
    soft_dtw_barycenter, soft_dtw_barycenter_with_init,
};
use gannet::stats::{
    Metric, cross_distances, dtw, dtw_path, dtw_with_window, euclidean, lb_keogh,
    pairwise_distances, sbd, soft_dtw, soft_dtw_divergence,
};
use serde::Deserialize;
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Inputs {
    #[serde(rename = "tslearn_silhouette_X")]
    tslearn_silhouette_x: Vec<Vec<f64>>,
    tslearn_silhouette_labels: Vec<usize>,
    aeon_unit_test_case0: Vec<f64>,
    aeon_unit_test_case2: Vec<f64>,
    aeon_x10_rs1: Vec<f64>,
    aeon_y10_rs2: Vec<f64>,
    aeon_x5_rs1: Vec<f64>,
    #[serde(rename = "aeon_petitjean_X")]
    aeon_petitjean_x: Vec<Vec<f64>>,
    #[serde(rename = "aeon_petitjean_weights_X")]
    aeon_petitjean_weights_x: Vec<Vec<f64>>,
    aeon_petitjean_random_weights: Vec<f64>,
}

fn inputs() -> Inputs {
    let path: PathBuf = ["tests", "golden", "upstream_clustering_inputs.json"]
        .iter()
        .collect();
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("failed to read {path:?}: {e}"));
    serde_json::from_str(&text).expect("invalid fixture JSON")
}

#[track_caller]
fn assert_close(got: f64, want: f64, tol: f64) {
    assert!(
        (got - want).abs() <= tol,
        "got {got}, want {want} (tol {tol}, diff {})",
        (got - want).abs()
    );
}

#[track_caller]
fn assert_rel(got: f64, want: f64, rel: f64) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "got {got}, want {want} (rel tol {rel})"
    );
}

#[track_caller]
fn assert_vec_close(got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "length differs: {got:?} vs {want:?}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "index {i}: got {g}, want {w} (tol {tol})\n got: {got:?}\nwant: {want:?}"
        );
    }
}

/// Z-normalisation with population std (ddof = 0), as aeon and tslearn's
/// `TimeSeriesScalerMeanVariance` do.
fn znorm(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    x.iter().map(|v| (v - mean) / sd).collect()
}

/// Small deterministic generator for the property tests whose upstream
/// inputs come from an unseeded or backend-specific RNG.
struct TestRng(u64);

impl TestRng {
    fn next_u64(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal()).collect()
    }
    fn dataset(&mut self, n: usize, len: usize) -> Vec<Vec<f64>> {
        (0..n).map(|_| self.normals(len)).collect()
    }
}

fn argmin(row: &[f64]) -> usize {
    row.iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap()
}

fn distinct(labels: &[usize]) -> usize {
    let mut l = labels.to_vec();
    l.sort_unstable();
    l.dedup();
    l.len()
}

const SQRT2: f64 = std::f64::consts::SQRT_2;

/// The six-series dataset used across dtaidistance's tests.
fn dtai_six() -> Vec<Vec<f64>> {
    vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1., 1.],
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1., 1.],
    ]
}

// ===========================================================================
// tslearn: tests/test_metrics.py
// ===========================================================================

// tslearn tests/test_metrics.py::test_dtw (dtw_path part)
// Commit 6243c175, BSD-2-Clause.
#[test]
fn tslearn_test_dtw_path() {
    let (d, path) = dtw_path(&[1., 2., 3.], &[1., 2., 2., 3.], None).unwrap();
    assert_eq!(path, vec![(0, 0), (1, 1), (1, 2), (2, 3)]);
    assert_close(d, 0.0, 1e-12);

    let (d, _) = dtw_path(&[1., 2., 3.], &[1., 2., 2., 3., 4.], None).unwrap();
    assert_close(d, 1.0, 1e-12);

    // `dtw_path([], [])` raises upstream. The `[1]` vs `[[1, 2]]` case
    // checks a feature-dimension mismatch, which univariate gannet cannot
    // express.
    assert!(dtw_path(&[], &[], None).is_err());
}

// tslearn tests/test_metrics.py::test_dtw (dtw == dtw_path and errors)
// Commit 6243c175, BSD-2-Clause.
// Upstream draws multivariate (15, 3) and (10, 3) series from an unseeded
// RNG. This uses univariate series of the same lengths. The NaN case is
// kept: a series of NaNs must be rejected.
#[test]
fn tslearn_test_dtw_matches_path_and_rejects_bad_input() {
    let mut rng = TestRng(1);
    let x = rng.normals(15);
    let y = rng.normals(10);
    assert_close(
        dtw(&x, &y).unwrap(),
        dtw_path(&x, &y, None).unwrap().0,
        1e-12,
    );

    let nan_y = vec![f64::NAN; 5];
    assert!(dtw(&x, &nan_y).is_err());
    assert!(dtw(&[], &[]).is_err());
}

// tslearn tests/test_metrics.py::test_dtw (cdist_dtw part)
// Commit 6243c175, BSD-2-Clause.
// `cdist_dtw(X)` maps to `pairwise_distances`, `cdist_dtw(X, Y)` to
// `cross_distances`. The n_jobs=2 case maps to gannet's own parallel
// matrix, which must equal the per-pair values.
#[test]
fn tslearn_test_dtw_cdist() {
    let a = vec![vec![1., 2., 2., 3.], vec![1., 2., 3., 4.]];
    let d = pairwise_distances(&a, Metric::dtw()).unwrap();
    assert_vec_close(&d[0], &[0.0, 1.0], 1e-7);
    assert_vec_close(&d[1], &[1.0, 0.0], 1e-7);

    let b = vec![vec![1., 2., 3.], vec![2., 3., 4., 5.]];
    let d = cross_distances(&a, &b, Metric::dtw()).unwrap();
    assert_vec_close(&d[0], &[0.0, 2.44949], 1e-5);
    assert_vec_close(&d[1], &[1.0, 1.414214], 1e-5);
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            assert_eq!(d[i][j], dtw(ai, bj).unwrap());
        }
    }
}

// tslearn tests/test_metrics.py::test_constrained_paths (Sakoe-Chiba part)
// Commit 6243c175, BSD-2-Clause.
// DTW with Sakoe-Chiba radius 0 is the Euclidean distance. Upstream uses a
// multivariate (10, 3) pair; this uses a univariate pair of length 10. The
// itakura half and the soft-DTW half (gannet's soft-DTW takes no window)
// are not ported.
#[test]
fn tslearn_test_constrained_paths_sakoe_chiba_radius_zero() {
    let mut rng = TestRng(0);
    let x = rng.normals(10);
    let y = rng.normals(10);
    let banded = dtw_with_window(&x, &y, Some(0)).unwrap();
    assert_close(banded, euclidean(&x, &y).unwrap(), 1e-5);
}

// tslearn tests/test_metrics.py::test_gak (cdist_soft_dtw part)
// Commit 6243c175, BSD-2-Clause.
// `cdist_soft_dtw(X, gamma=0.01)` and `cdist_soft_dtw(X, X, gamma=0.01)`.
// The diagonal of tslearn's single-dataset cdist is soft_dtw(x, x), which is
// what gannet's pairwise_distances puts there under Metric::SoftDtw.
#[test]
fn tslearn_test_gak_cdist_soft_dtw() {
    let a = vec![vec![1., 2., 2., 3.], vec![1., 2., 3., 4.]];
    let metric = Metric::SoftDtw { gamma: 0.01 };
    let want = [[-0.010986, 1.0], [1.0, 0.0]];
    let d = pairwise_distances(&a, metric).unwrap();
    let c = cross_distances(&a, &a, metric).unwrap();
    for i in 0..2 {
        assert_vec_close(&d[i], &want[i], 1e-5);
        assert_vec_close(&c[i], &want[i], 1e-5);
    }
}

// tslearn tests/test_metrics.py::test_symmetric_cdist (dtw and soft-DTW parts)
// Commit 6243c175, BSD-2-Clause.
// cdist(X) must equal cdist(X, X). Upstream uses (5, 10, 2) multivariate
// data; this uses five univariate series of length 10. GAK has no gannet
// counterpart, and gannet has no matrix form of normalised soft-DTW.
#[test]
fn tslearn_test_symmetric_cdist() {
    let mut rng = TestRng(0);
    let data = rng.dataset(5, 10);
    for metric in [Metric::dtw(), Metric::SoftDtw { gamma: 1.0 }] {
        let a = pairwise_distances(&data, metric).unwrap();
        let b = cross_distances(&data, &data, metric).unwrap();
        for i in 0..5 {
            assert_vec_close(&a[i], &b[i], 1e-7);
        }
    }
}

// tslearn tests/test_metrics.py::test_lb_keogh
// Commit 6243c175, BSD-2-Clause.
// Upstream checks `lb_envelope([1, 2, 3, 2, 1], radius=1)` directly:
// lower [1, 1, 2, 1, 1], upper [2, 3, 3, 3, 2]. gannet keeps the envelope
// private, so each value is read back through `lb_keogh`: with every
// other point at 2.0 (inside the band), a single probe at +100 costs
// `100 - upper[i]` and a probe at -100 costs `lower[i] + 100`.
#[test]
fn tslearn_test_lb_keogh_envelope() {
    let y = [1., 2., 3., 2., 1.];
    let lower = [1., 1., 2., 1., 1.];
    let upper = [2., 3., 3., 3., 2.];
    for i in 0..5 {
        let mut x = vec![2.0; 5];
        x[i] = 100.0;
        assert_close(lb_keogh(&x, &y, 1).unwrap(), 100.0 - upper[i], 1e-12);
        x[i] = -100.0;
        assert_close(lb_keogh(&x, &y, 1).unwrap(), lower[i] + 100.0, 1e-12);
    }
}

// tslearn tests/test_metrics.py::test_softdtw
// Commit 6243c175, BSD-2-Clause.
// Ported: soft_dtw_normalized(s1, s1) == 0, soft_dtw([0], [1], gamma=1) == 1,
// and the empty-input errors. Upstream also asserts that gamma=0 gives
// exactly the squared DTW. gannet rejects gamma=0 (it requires gamma > 0),
// so that part is converted: gamma=0 must be an error, and gamma=1e-6 must
// be within 1e-4 of squared DTW. The (10, 2) multivariate inputs become
// univariate series of lengths 10 and 30. The soft alignment matrix and
// the itakura / sakoe_chiba masks have no gannet counterpart.
#[test]
fn tslearn_test_softdtw() {
    let mut rng = TestRng(0);
    let s1: Vec<f64> = (0..10).map(|_| rng.uniform()).collect();
    let s2: Vec<f64> = (0..30).map(|_| rng.uniform()).collect();

    assert!(soft_dtw(&[], &s1, 1.0).is_err());
    assert!(soft_dtw_divergence(&s1, &[], 1.0).is_err());

    let dist_ref = dtw(&s1, &s2).unwrap();

    for gamma in [0.1, 0.37, 1.0, 5.0] {
        assert_eq!(soft_dtw_divergence(&s1, &s1, gamma).unwrap(), 0.0);
    }

    assert!(soft_dtw(&s1, &s2, 0.0).is_err());
    assert_close(soft_dtw(&s1, &s2, 1e-6).unwrap(), dist_ref.powi(2), 1e-4);
    assert_close(
        soft_dtw_divergence(&s1, &s2, 1e-6).unwrap(),
        dist_ref.powi(2),
        1e-4,
    );

    assert_eq!(soft_dtw(&[0.0], &[1.0], 1.0).unwrap(), 1.0);
}

// tslearn tests/test_metrics.py::test_dtw_path_with_empty_or_nan_inputs
// Commit 6243c175, BSD-2-Clause.
// Upstream uses (3, 10) multivariate arrays. The univariate version keeps
// the two cases: an empty series and an all-NaN series are both rejected.
#[test]
fn tslearn_test_dtw_path_with_empty_or_nan_inputs() {
    let s1 = vec![0.0; 3];
    assert!(dtw_path(&s1, &[], None).is_err());
    assert!(dtw_path(&s1, &[f64::NAN; 3], None).is_err());
}

// ===========================================================================
// tslearn: tests/test_barycenters.py
// ===========================================================================

// tslearn tests/test_barycenters.py::test_dba_global_constraint
// Commit 6243c175, BSD-2-Clause.
// Both parametrisations set sakoe_chiba_radius=0, so DBA starting from
// x[0] must land on the pointwise mean. tslearn's default max_iter is 30.
// The subgradient variant has no gannet counterpart.
#[test]
fn tslearn_test_dba_global_constraint() {
    let x = vec![vec![0., 0., 0., 1., 0.], vec![0., 1., 0., 0., 0.]];
    let mean = euclidean_barycenter(&x).unwrap();
    let opts = BarycenterOpts::new().with_max_iter(30).with_window(Some(0));
    let got = dba_with_init(&x, &x[0], None, opts).unwrap();
    assert_vec_close(&got, &mean, 1e-7);
}

// tslearn tests/test_barycenters.py::test_dba ("Equal length, 0 iterations
// -> Euclidean")
// Commit 6243c175, BSD-2-Clause.
// tslearn's DBA starts from the pointwise mean, so zero iterations return
// the mean. gannet's `dba` starts from whichever of the inputs and the mean
// has the lowest total DTW cost (documented on `dba`). So the literal
// port is: with zero iterations, `dba_with_init` from the mean returns the
// mean, and plain `dba` returns either the mean or one of the inputs.
// Upstream data is multivariate (15, 10, 3); this uses 15 univariate
// series of length 10.
#[test]
fn tslearn_test_dba_zero_iterations() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    let mean = euclidean_barycenter(&ts).unwrap();
    let opts = BarycenterOpts::new().with_max_iter(0);
    let from_mean = dba_with_init(&ts, &mean, None, opts).unwrap();
    assert_vec_close(&from_mean, &mean, 1e-12);
    let start = dba(&ts, opts).unwrap();
    assert!(start == mean || ts.contains(&start));
}

// tslearn tests/test_barycenters.py::test_softdtw_barycenter ("Equal
// length, 0 iterations -> Euclidean")
// Commit 6243c175, BSD-2-Clause.
// Same conversion as the DBA case above: start from the mean explicitly.
// The gamma=0 case is not ported (gannet needs gamma > 0), and the
// hard-coded reference barycenter is multivariate.
#[test]
fn tslearn_test_softdtw_barycenter_zero_iterations() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    let mean = euclidean_barycenter(&ts).unwrap();
    let opts = BarycenterOpts::new().with_max_iter(0);
    let got = soft_dtw_barycenter_with_init(&ts, &mean, None, 1.0, opts).unwrap();
    assert_vec_close(&got, &mean, 1e-12);
    let start = soft_dtw_barycenter(&ts, 1.0, opts).unwrap();
    assert!(start == mean || ts.contains(&start));
}

// tslearn tests/test_barycenters.py::test_euclidean_barycenter
// Commit 6243c175, BSD-2-Clause.
// The unweighted half: the barycenter is the pointwise mean. gannet's
// `euclidean_barycenter` takes no weights. Univariate data.
#[test]
fn tslearn_test_euclidean_barycenter() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    let got = euclidean_barycenter(&ts).unwrap();
    let want: Vec<f64> = (0..10)
        .map(|t| ts.iter().map(|s| s[t]).sum::<f64>() / 15.0)
        .collect();
    assert_vec_close(&got, &want, 1e-12);
}

// ===========================================================================
// tslearn: tests/test_clustering.py
// ===========================================================================

/// Shared check for the k-means part of tslearn's `test_kmeans`: labels are
/// the argmin of the distance to the centroids, and equal `predict`.
fn check_kmeans_consistency(ts: &[Vec<f64>], metric: Metric, cost: impl Fn(&[f64], &[f64]) -> f64) {
    let fit = kmeans(
        ts,
        KMeansOpts::new(3)
            .with_metric(metric)
            .with_max_iter(5)
            .with_seed(0),
    )
    .unwrap();
    let dists: Vec<Vec<f64>> = ts
        .iter()
        .map(|s| fit.centroids.iter().map(|c| cost(s, c)).collect())
        .collect();
    let argmins: Vec<usize> = dists.iter().map(|r| argmin(r)).collect();
    assert_eq!(fit.labels, argmins, "labels are not the nearest centroid");
    assert_eq!(fit.predict(ts).unwrap(), fit.labels, "predict disagrees");
    // tslearn: inertia_ == mean of squared distance to own centroid. gannet
    // sums instead of averaging, and its cost is already squared for
    // Euclidean and DTW and is the raw value for soft-DTW.
    let total: f64 = (0..ts.len()).map(|i| dists[i][fit.labels[i]]).sum();
    assert_close(fit.inertia, total, 1e-9 * total.abs().max(1.0));
}

// tslearn tests/test_clustering.py::test_kmeans (Euclidean, DTW, soft-DTW
// label and inertia consistency)
// Commit 6243c175, BSD-2-Clause.
// Upstream uses (15, 10, 3) multivariate data with a NumPy RNG. The
// property it asserts transfers: labels_ equal the argmin of cdist to the
// centers and equal predict(X), and inertia_ matches the centers. This
// uses 15 univariate series of length 10. tslearn's inertia is a mean;
// gannet's is a sum, so the check sums. The dtw_inertia option has no
// gannet counterpart.
#[test]
fn tslearn_test_kmeans_consistency() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    check_kmeans_consistency(&ts, Metric::Euclidean, |a, b| {
        euclidean(a, b).unwrap().powi(2)
    });
    check_kmeans_consistency(&ts, Metric::dtw(), |a, b| dtw(a, b).unwrap().powi(2));
    check_kmeans_consistency(&ts, Metric::SoftDtw { gamma: 1.0 }, |a, b| {
        soft_dtw(a, b, 1.0).unwrap()
    });
}

// tslearn tests/test_clustering.py::test_kmeans (n_clusters=101 errors,
// KShape n_clusters=101 errors)
// Commit 6243c175, BSD-2-Clause.
// tslearn warns and leaves the k-means model unfitted, and raises for
// KShape. gannet returns an error for both, which is the transferable part.
#[test]
fn tslearn_test_kmeans_too_many_clusters() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    assert!(kmeans(&ts, KMeansOpts::new(101)).is_err());
    assert!(kshape(&ts, KShapeOpts::new(101)).is_err());
}

// tslearn tests/test_clustering.py::test_kmeans (variable-length fits and
// barycenter sizes, case 1)
// Commit 6243c175, BSD-2-Clause.
// Variable-length inputs fit under DTW and soft-DTW without error, and on
// equal-length data every centroid has the input length. Case 2 (forced
// init of other lengths) needs an init option gannet lacks.
#[test]
fn tslearn_test_kmeans_variable_length_and_centroid_size() {
    let x_bis = vec![
        vec![1., 2., 3., 4.],
        vec![1., 2., 3.],
        vec![2., 5., 6., 7., 8., 9.],
    ];
    kmeans(
        &x_bis,
        KMeansOpts::new(2)
            .with_metric(Metric::SoftDtw { gamma: 1.0 })
            .with_max_iter(5),
    )
    .unwrap();
    kmeans(
        &x_bis,
        KMeansOpts::new(2)
            .with_metric(Metric::dtw())
            .with_max_iter(5),
    )
    .unwrap();

    let mut rng = TestRng(3);
    let ts = rng.dataset(15, 10);
    for metric in [Metric::Euclidean, Metric::dtw()] {
        let fit = kmeans(&ts, KMeansOpts::new(3).with_metric(metric).with_max_iter(5)).unwrap();
        assert!(fit.centroids.iter().all(|c| c.len() == 10));
    }
}

// tslearn tests/test_clustering.py::test_kmeans ("A simple dataset, can we
// extract the correct number of clusters?")
// Commit 6243c175, BSD-2-Clause.
// Five variable-length series under DTW: with k=3 and k=4 every cluster
// must be used.
#[test]
fn tslearn_test_kmeans_simple_dataset_uses_every_cluster() {
    let ts = vec![
        vec![1., 2., 3.],
        vec![7., 8., 9., 11.],
        vec![0.1, 0.2, 2.],
        vec![1., 1., 1., 9.],
        vec![10., 20., 30., 1000.],
    ];
    for k in [3, 4] {
        let fit = kmeans(
            &ts,
            KMeansOpts::new(k)
                .with_metric(Metric::dtw())
                .with_max_iter(5),
        )
        .unwrap();
        assert_eq!(distinct(&fit.labels), k, "labels {:?}", fit.labels);
    }
}

// tslearn tests/test_clustering.py::test_kmeans_inertia_matches_centers_at_iteration_limit
// Commit 6243c175, BSD-2-Clause.
// Four length-1 series [0, 2, 8, 10], one cluster, one iteration. The
// centre must be 5 and the inertia must be computed against that centre.
// tslearn starts from X[0]; gannet has no init option and seeds by
// k-means++, which with k=1 still ends at the mean after one update.
// tslearn's inertia is the mean squared distance (17); gannet's is the sum
// (68). Under soft-DTW a length-1 pair costs exactly the squared gap.
#[test]
fn tslearn_test_kmeans_inertia_matches_centers_at_iteration_limit() {
    let x = vec![vec![0.0], vec![2.0], vec![8.0], vec![10.0]];
    for metric in [
        Metric::Euclidean,
        Metric::dtw(),
        Metric::SoftDtw { gamma: 1.0 },
    ] {
        let fit = kmeans(&x, KMeansOpts::new(1).with_metric(metric).with_max_iter(1)).unwrap();
        assert_close(fit.centroids[0][0], 5.0, 1e-6);
        let d = fit.distances(&x).unwrap();
        let from_centers: f64 = d.iter().map(|r| r[0]).sum::<f64>();
        let from_centers = match metric {
            // `distances` returns the metric's own value: rooted for
            // Euclidean and DTW, raw for soft-DTW.
            Metric::SoftDtw { .. } => from_centers,
            _ => d.iter().map(|r| r[0] * r[0]).sum::<f64>(),
        };
        assert_close(fit.inertia, from_centers, 1e-6);
        assert_close(fit.inertia / 4.0, 17.0, 1e-5);
    }
}

// tslearn tests/test_clustering.py::test_kshape (labels_ == predict, k=101)
// Commit 6243c175, BSD-2-Clause.
// Upstream data is (15, 10, 3); this is univariate. The second half of the
// upstream test checks that multivariate shape extraction uses the second
// feature, which gannet cannot express.
#[test]
fn tslearn_test_kshape_labels_match_predict() {
    let mut rng = TestRng(0);
    let ts = rng.dataset(15, 10);
    let fit = kshape(&ts, KShapeOpts::new(3)).unwrap();
    assert_eq!(fit.predict(&ts).unwrap(), fit.labels);
}

// tslearn tests/test_clustering.py::test_kshape_unnormalized_input
// Commit 6243c175, BSD-2-Clause.
// k-Shape z-normalises internally, so fitting raw random walks and fitting
// their z-normalised copies with the same seed must give the same labels,
// and labels must equal predict on the raw data. Upstream draws
// randn(15, 30, 1).cumsum(axis=1) from RandomState(0); this draws the same
// shape from the local generator.
#[test]
fn tslearn_test_kshape_unnormalized_input() {
    let mut rng = TestRng(0);
    let x: Vec<Vec<f64>> = (0..15)
        .map(|_| {
            let mut acc = 0.0;
            rng.normals(30)
                .into_iter()
                .map(|v| {
                    acc += v;
                    acc
                })
                .collect()
        })
        .collect();
    let opts = KShapeOpts::new(3).with_seed(0);
    let ks = kshape(&x, opts).unwrap();
    assert_eq!(ks.labels, ks.predict(&x).unwrap());
    let x_norm: Vec<Vec<f64>> = x.iter().map(|s| znorm(s)).collect();
    let ks_norm = kshape(&x_norm, opts).unwrap();
    assert_eq!(ks.labels, ks_norm.labels);
}

// tslearn tests/test_clustering.py::test_kshape_multivariate_centroid_sign
// (first block, one channel)
// Commit 6243c175, BSD-2-Clause.
// Three copies of w = [1, 2, 4, 3, 1, 0] with one cluster: the centroid
// must be the z-normalised w, with the right sign, and the inertia zero.
// Upstream stacks w, -w, -w as three channels; the channel-0 case is the
// univariate one. The noisy two-cluster block is multivariate only.
#[test]
fn tslearn_test_kshape_centroid_sign() {
    let w = vec![1.0, 2.0, 4.0, 3.0, 1.0, 0.0];
    let x = vec![w.clone(), w.clone(), w.clone()];
    let ks = kshape(&x, KShapeOpts::new(1).with_seed(0)).unwrap();
    assert_vec_close(&ks.centroids[0], &znorm(&w), 1e-6);
    assert_close(ks.inertia, 0.0, 1e-12);
}

// tslearn tests/test_clustering.py::test_silhouette
// Commit 6243c175, BSD-2-Clause.
// Inputs: np.random.seed(0); random_walks(n_ts=20, sz=16, d=1); labels =
// randint(2, size=20), from the fixture. Expected values are upstream's.
// metric="dtw", a callable dtw and metric="precomputed" with cdist_dtw are
// the same matrix here. metric="softdtw" in tslearn means the normalised
// soft-DTW matrix (cdist_soft_dtw_normalized, gamma=1), built here from
// soft_dtw_divergence.
#[test]
fn tslearn_test_silhouette() {
    let inp = inputs();
    let x = &inp.tslearn_silhouette_x;
    let labels = &inp.tslearn_silhouette_labels;

    let d_dtw = pairwise_distances(x, Metric::dtw()).unwrap();
    assert_rel(silhouette_score(&d_dtw, labels).unwrap(), 0.13383800, 1e-7);

    let d_euc = pairwise_distances(x, Metric::Euclidean).unwrap();
    assert_rel(silhouette_score(&d_euc, labels).unwrap(), 0.09126917, 1e-7);

    let d_soft = soft_divergence_matrix(x, 1.0);
    assert_rel(silhouette_score(&d_soft, labels).unwrap(), 0.17953934, 1e-7);
}

fn soft_divergence_matrix(x: &[Vec<f64>], gamma: f64) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut d = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                d[i][j] = soft_dtw_divergence(&x[i], &x[j], gamma).unwrap();
            }
        }
    }
    d
}

// tslearn tests/test_clustering.py::test_silhouette_samples
// Commit 6243c175, BSD-2-Clause.
// Same inputs as test_silhouette. Per-sample values lie in [-1, 1] and
// average to the same scores. The Sakoe-Chiba radius 2 matrix must give
// different samples from the unconstrained one. The kwarg-forwarding
// checks are Python plumbing and are not ported.
#[test]
fn tslearn_test_silhouette_samples() {
    let inp = inputs();
    let x = &inp.tslearn_silhouette_x;
    let labels = &inp.tslearn_silhouette_labels;
    let cases = [
        (pairwise_distances(x, Metric::dtw()).unwrap(), 0.13383800),
        (
            pairwise_distances(x, Metric::Euclidean).unwrap(),
            0.09126917,
        ),
        (soft_divergence_matrix(x, 1.0), 0.17953934),
    ];
    for (d, expected) in &cases {
        let s = silhouette_samples(d, labels).unwrap();
        assert_eq!(s.len(), 20);
        assert!(s.iter().all(|v| (-1.0..=1.0).contains(v)));
        let mean = s.iter().sum::<f64>() / s.len() as f64;
        assert_rel(mean, *expected, 1e-7);
    }

    let constrained = silhouette_samples(
        &pairwise_distances(x, Metric::Dtw { window: Some(2) }).unwrap(),
        labels,
    )
    .unwrap();
    let unconstrained = silhouette_samples(&cases[0].0, labels).unwrap();
    assert!(
        constrained
            .iter()
            .zip(&unconstrained)
            .any(|(a, b)| (a - b).abs() > 1e-8)
    );
}

// ===========================================================================
// dtaidistance: tests/test_dtw.py, test_purec.py, test_cython.py,
// test_bugs.py, test_penalty.py, test_warping.py, test_subsequence.py
// ===========================================================================

// dtaidistance tests/test_dtw.py::test_distance1_a, test_distance1_b,
// test_distance1_c, test_distance1_d; tests/test_purec.py::test_distance1_array,
// test_distance1_numpy
// Commit 7973dda1, Apache-2.0.
// All assert dtw(s1, s2) == sqrt(2) through different entry points
// (Python, C, warping_paths). gannet has one entry point plus dtw_path.
// The `inner_dist='euclidean'` variants (expected 2) have no gannet
// counterpart.
#[test]
fn dtaidistance_test_distance1() {
    let s1 = [0., 0., 1., 2., 1., 0., 1., 0., 0.];
    let s2 = [0., 1., 2., 0., 0., 0., 0., 0., 0.];
    assert_close(dtw(&s1, &s2).unwrap(), SQRT2, 1e-12);
    assert_close(dtw_path(&s1, &s2, None).unwrap().0, SQRT2, 1e-12);
}

// dtaidistance tests/test_dtw.py::test_distance_matrix1_a .. _e
// Commit 7973dda1, Apache-2.0.
// m[0, 1] == sqrt(2), with and without a third series of length 8.
#[test]
fn dtaidistance_test_distance_matrix1() {
    let two = vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
    ];
    let m = pairwise_distances(&two, Metric::dtw()).unwrap();
    assert_close(m[0][1], SQRT2, 1e-12);
    let mut three = two.clone();
    three.push(vec![1., 2., 0., 0., 0., 0., 0., 1.]);
    let m = pairwise_distances(&three, Metric::dtw()).unwrap();
    assert_close(m[0][1], SQRT2, 1e-12);
}

// dtaidistance tests/test_dtw.py::test_distance_matrix2_e
// Commit 7973dda1, Apache-2.0.
// Nine series (three repeated three times); m[0, 1] must equal
// sqrt(2) exactly, not approximately.
#[test]
fn dtaidistance_test_distance_matrix2_e() {
    let base = vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1.],
    ];
    let s: Vec<Vec<f64>> = base.iter().cycle().take(9).cloned().collect();
    let m = pairwise_distances(&s, Metric::dtw()).unwrap();
    assert_eq!(m[0][1], SQRT2);
}

// dtaidistance tests/test_dtw.py::test_distance_matrix_block
// Commit 7973dda1, Apache-2.0.
// Upstream computes only the block rows 1..4, columns 3..5 and checks
// m[1, 3] == sqrt(2) (and that m[1, 2], outside the block, is inf).
// gannet has no block option, so the full matrix is computed and only the
// in-block value is checked.
#[test]
fn dtaidistance_test_distance_matrix_block() {
    let s = vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1., 1.],
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1., 1.],
    ];
    let m = pairwise_distances(&s, Metric::dtw()).unwrap();
    assert_close(m[1][3], SQRT2, 1e-12);
}

// dtaidistance tests/test_cython.py::test_numpymatrix,
// test_numpymatrix_compact, test_numpymatrix_transpose
// Commit 7973dda1, Apache-2.0.
// Upper triangle [sqrt(2), sqrt(3), sqrt(2)] to 4 decimals. The three
// tests differ only in array layout (full, condensed, transposed view).
#[test]
fn dtaidistance_test_numpymatrix() {
    let s = vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0., 1., 2., 0., 0., 0., 0., 0., 0.],
        vec![1., 2., 0., 0., 0., 0., 0., 1., 0.],
    ];
    let m = pairwise_distances(&s, Metric::dtw()).unwrap();
    assert_close(m[0][1], 1.41421356, 1e-4);
    assert_close(m[0][2], 1.73205081, 1e-4);
    assert_close(m[1][2], 1.41421356, 1e-4);
}

// dtaidistance tests/test_cython.py::test_negativedimensions2
// Commit 7973dda1, Apache-2.0.
// Ten identical series of 104 ones with window int(0.01 * 104) = 1, which
// is Sakoe-Chiba radius 0. Upstream only checks that it runs; the matrix
// must be all zeros.
#[test]
fn dtaidistance_test_negativedimensions2() {
    let s = vec![vec![1.0; 104]; 10];
    let m = pairwise_distances(&s, Metric::Dtw { window: Some(0) }).unwrap();
    assert!(m.iter().flatten().all(|&v| v == 0.0));
}

// dtaidistance tests/test_cython.py::test_overflowdistance
// Commit 7973dda1, Apache-2.0.
// Values at the 32-bit integer limit. Upstream only prints the result;
// the transferable check is that it is finite.
#[test]
fn dtaidistance_test_overflowdistance() {
    let big = 2147483647.0;
    let a = [big, big, 1., 2., 1., 0., 1., 0., 0.];
    let b = [1., 2., 0., 0., 0., 0., 0., 1., 0.];
    assert!(dtw(&a, &b).unwrap().is_finite());
}

// dtaidistance tests/test_bugs.py::test_distance1_a
// Commit 7973dda1, Apache-2.0.
// Converted window. dtaidistance's window=3 keeps |i - j| < 3, which is
// Sakoe-Chiba radius 2. On these unequal lengths (12 and 11) dtaidistance
// widens the band on the side of the longer series only
// (src/DTAIDistanceC/DTAIDistanceC/dd_dtw.c, `dtw_distance`), and gannet's
// `dtw_with_window` uses the same slanted band, so radius 2 gives
// dtaidistance's 0.02.
#[test]
fn dtaidistance_test_bugs_distance1_a() {
    let s1 = [0., 0.01, 0., 0.01, 0., 0., 0., 0.01, 0.01, 0.02, 0., 0.];
    let s2 = [0., 0.02, 0.02, 0., 0., 0.01, 0.01, 0., 0., 0., 0.];
    assert_close(dtw_with_window(&s1, &s2, Some(2)).unwrap(), 0.02, 1e-8);
}

// dtaidistance tests/test_bugs.py::test_distance1_b
// Commit 7973dda1, Apache-2.0.
// Unconstrained: distance == warping-paths distance == 0.02.
#[test]
fn dtaidistance_test_bugs_distance1_b() {
    let s1 = [0., 0.01, 0., 0.01, 0., 0., 0., 0.01, 0.01, 0.02, 0., 0.];
    let s2 = [0., 0.02, 0.02, 0., 0., 0.01, 0.01, 0., 0., 0., 0.];
    let d1 = dtw(&s1, &s2).unwrap();
    let d3 = dtw_path(&s1, &s2, None).unwrap().0;
    assert_eq!(d1, d3);
    assert_close(d1, 0.02, 1e-8);
}

// dtaidistance tests/test_bugs.py::test_distance2_c
// Commit 7973dda1, Apache-2.0.
// Unconstrained DTW is 1.0. The max_dist and max_step variants
// (test_distance2_a, _aa, _b, _bb) have no gannet counterpart.
#[test]
fn dtaidistance_test_bugs_distance2_c() {
    let s1 = [0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 0.0];
    let s2 = [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    assert_close(dtw(&s1, &s2).unwrap(), 1.0, 1e-12);
}

// dtaidistance tests/test_bugs.py::test_bug1, test_bug1_serial
// Commit 7973dda1, Apache-2.0.
// A distance matrix over series of lengths 9, 11 and 8. Upstream only
// checks that it runs. The matrix must also be symmetric and match the
// per-pair distances.
#[test]
fn dtaidistance_test_bug1() {
    let series = vec![
        vec![0., 0., 1., 2., 1., 0., 1., 0., 0.],
        vec![0.0, 1., 2., 0., 0., 0., 0., 0., 0., 0., 0.],
        vec![0.0, 0., 1., 2., 1., 0., 0., 0.],
    ];
    let m = pairwise_distances(&series, Metric::dtw()).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(m[i][j], m[j][i]);
            if i != j {
                assert_eq!(m[i][j], dtw(&series[i], &series[j]).unwrap());
            }
        }
    }
}

// dtaidistance tests/test_bugs.py::test_bug2
// Commit 7973dda1, Apache-2.0.
// Two series of 70 points: distance and warping-paths distance agree. The
// max_dist=0.2 variants have no gannet counterpart.
#[test]
fn dtaidistance_test_bug2() {
    let s1 = [
        5.005335029629605081e-01,
        5.157722489130834864e-01,
        4.804319657333316340e-01,
        4.520537745752661318e-01,
        4.867408184050183717e-01,
        4.806534229629605415e-01,
        4.530552579964135518e-01,
        4.667067057333316171e-01,
        4.567955137333316040e-01,
        4.414902037333315876e-01,
        4.240597964014319321e-01,
        4.225263829008334970e-01,
        4.030970017333316280e-01,
        4.404482984865574768e-01,
        3.852339312962939077e-01,
        3.634947117333316435e-01,
        3.861488867383516266e-01,
        3.413363679008334928e-01,
        3.451913457333316004e-01,
        3.695692377333316680e-01,
        3.434781337333315809e-01,
        3.063217006568062506e-01,
        2.845283817333316145e-01,
        2.955394357333315791e-01,
        3.151374838781335619e-01,
        2.561411067352764026e-01,
        2.301194263297469400e-01,
        2.478605028202762184e-01,
        1.972828198566299318e-01,
        2.150545617333316228e-01,
        2.232865857333316273e-01,
        2.492665580680986370e-01,
        2.144049374050155388e-01,
        2.079081117333316520e-01,
        1.879600957333316391e-01,
        1.638555197333316227e-01,
        1.425566689000865583e-01,
        2.016327177333316067e-01,
        2.290943870240647606e-01,
        1.900932117333316296e-01,
        1.503233018025057766e-01,
        1.970833717333316248e-01,
        1.999393777333316191e-01,
        2.018818837333316019e-01,
        2.554168153357214144e-01,
        2.345002377333316179e-01,
        2.407103957333316113e-01,
        2.762874997333316096e-01,
        3.059693477333316203e-01,
        3.328774862341668528e-01,
        3.583867537333316200e-01,
        3.743879884050183016e-01,
        4.266385131705089373e-01,
        4.445410410742424712e-01,
        4.642271795675002033e-01,
        4.402678696630802357e-01,
        4.814591396296271641e-01,
        5.317886460815400840e-01,
        5.548714817383517683e-01,
        5.062713000716849709e-01,
        5.431524597333317050e-01,
        5.537961812962939323e-01,
        5.720852595675002261e-01,
        5.933977447347652534e-01,
        5.845479257333316969e-01,
        6.133363017333317568e-01,
        6.276481431102108877e-01,
        6.132085097333317414e-01,
        5.922371597333316862e-01,
        5.778388756463566089e-01,
    ];
    let s2 = [
        5.584292601075275808e-01,
        5.214504501075275522e-01,
        4.877978901075275542e-01,
        5.078206201075274873e-01,
        4.769738701075275644e-01,
        4.478925501075275428e-01,
        4.242528301075275676e-01,
        4.307546401075275644e-01,
        4.370594201075275187e-01,
        4.331284101075275617e-01,
        4.810766301075275475e-01,
        4.250942801075275335e-01,
        3.973955801075275684e-01,
        4.380910701075275693e-01,
        3.786794801075275552e-01,
        3.850050201075275180e-01,
        3.576176301075275621e-01,
        2.987050201075275302e-01,
        3.377542001075275468e-01,
        3.262601401075275187e-01,
        3.278248801075275276e-01,
        3.347294101075275474e-01,
        3.222199801075275594e-01,
        3.372712101075275304e-01,
        2.526810801075275448e-01,
        1.774206901075275622e-01,
        2.384015601075275825e-01,
        2.419624201075275816e-01,
        1.694136001075275677e-01,
        1.983933401075275715e-01,
        2.272449101075275646e-01,
        1.490059201075275563e-01,
        1.416013701075275744e-01,
        1.997542401075275698e-01,
        1.791462801075275613e-01,
        1.712680901075275819e-01,
        1.851759601075275707e-01,
        1.450854801075275591e-01,
        1.041379601075275718e-01,
        9.028068310752757064e-02,
        1.358144301075275839e-01,
        2.006444701075275616e-01,
        2.003521501075275768e-01,
        2.100136501075275663e-01,
        2.521797401075275280e-01,
        2.364524601075275734e-01,
        2.236850301075275771e-01,
        2.873612101075275205e-01,
        3.358473801075275156e-01,
        3.288144201075275386e-01,
        3.195859301075275605e-01,
        3.482947201075275445e-01,
        4.032929801075275655e-01,
        4.566962501075275682e-01,
        5.173766201075274962e-01,
        5.463256501075275384e-01,
        5.172673701075275465e-01,
        5.054312901075275200e-01,
        5.344046101075274890e-01,
        5.389180101075274898e-01,
        5.188896901075275014e-01,
        5.484243401075274971e-01,
        5.899157901075275934e-01,
        5.987863201075275255e-01,
        6.357147701075275270e-01,
        6.277379101075275525e-01,
        5.519873201075274904e-01,
        5.634240801075275362e-01,
        6.307956401075275332e-01,
        6.488636001075275272e-01,
    ];
    let d1 = dtw(&s1, &s2).unwrap();
    let d3 = dtw_path(&s1, &s2, None).unwrap().0;
    assert_close(d1, d3, 1e-12 * d1.max(1.0));
}

// dtaidistance tests/test_bugs.py::test_bug_size
// Commit 7973dda1, Apache-2.0.
// Two random series of 1500 points must not trip a size limit, and the
// full-matrix path distance must equal the distance. Upstream uses an
// unseeded np.random.rand; this uses the local generator.
#[test]
fn dtaidistance_test_bug_size() {
    let mut rng = TestRng(1500);
    let s1: Vec<f64> = (0..1500).map(|_| rng.uniform()).collect();
    let s2: Vec<f64> = (0..1500).map(|_| rng.uniform()).collect();
    let d1 = dtw_path(&s1, &s2, None).unwrap().0;
    let d2 = dtw(&s1, &s2).unwrap();
    assert_close(d1, d2, 1e-9 * d2);
}

// dtaidistance tests/test_penalty.py::test_penalty_cyclicalshift (d1 only)
// Commit 7973dda1, Apache-2.0.
// Without a penalty the distance is sqrt(10). The penalty=1 value
// (sqrt(14)) has no gannet counterpart.
#[test]
fn dtaidistance_test_penalty_cyclicalshift_no_penalty() {
    let s1 = [0., 1., 2., 1., 0., 1., 2., 1., 0., 1., 2., 1., 0.];
    let s2 = [2., 1., 0., 1., 2., 1., 0., 1., 2., 1., 0., 1., 2.];
    assert_close(dtw(&s1, &s2).unwrap(), 10f64.sqrt(), 1e-12);
}

// dtaidistance tests/test_warping.py::test_warping_path1
// Commit 7973dda1, Apache-2.0.
// The warping path and its distance. Upstream compares the Python and C
// paths against a fixed list.
#[test]
fn dtaidistance_test_warping_path1() {
    let s1 = [0., 0., 1., 2., 1., 0., 1., 0., 0., 0., 0.];
    let s2 = [0., 1., 2., 0., 0., 0., 0., 0., 0., 0., 0.];
    let (d, path) = dtw_path(&s1, &s2, None).unwrap();
    let path3 = vec![
        (0, 0),
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (5, 5),
        (6, 6),
        (7, 7),
        (8, 8),
        (9, 9),
        (10, 10),
    ];
    assert_eq!(path, path3);
    assert_close(d, dtw(&s1, &s2).unwrap(), 1e-12);
}

// dtaidistance tests/test_warping.py::test_warping_path2
// Commit 7973dda1, Apache-2.0.
// window=2 in dtaidistance is radius 1. Distance and path distance agree.
// The lengths are 6 and 7: dtaidistance widens its band by the length
// difference on one side, gannet symmetrically, so only the internal
// agreement upstream asserts is checked, not a value.
#[test]
fn dtaidistance_test_warping_path2() {
    let x = [1., 2., 2., 4., 5., 5.];
    let y = [1., 2., 2., 4., 4., 4., 5.];
    let dist = dtw_with_window(&x, &y, Some(1)).unwrap();
    let (dist_a, path) = dtw_path(&x, &y, Some(1)).unwrap();
    assert_close(dist, dist_a, 1e-12);
    assert_eq!(path.first(), Some(&(0, 0)));
    assert_eq!(path.last(), Some(&(5, 6)));
}

// dtaidistance tests/test_subsequence.py::test_lb1
// Commit 7973dda1, Apache-2.0.
// lb_keogh(a, b, window=2) == sqrt(5). dtaidistance builds the envelope on
// b, as gannet does, and window=2 is radius 1.
#[test]
fn dtaidistance_test_lb1() {
    let a = [1., 2., 1., 3.];
    let b = [3., 4., 3., 0.];
    assert_close(lb_keogh(&a, &b, 1).unwrap(), 2.23606797749979, 1e-12);
}

// ===========================================================================
// dtaidistance: tests/test_barycenter.py, tests/test_clustering.py
// ===========================================================================

// dtaidistance tests/test_barycenter.py::test_barycenter
// Commit 7973dda1, Apache-2.0.
// dba_loop with no initial average starts from s[0] and runs up to 10
// DBA passes (stopping when the average moves less than 0.001). gannet's
// DBA stops on relative cost change instead; on this input both reach a
// fixed point.
#[test]
fn dtaidistance_test_barycenter() {
    let s = vec![
        vec![0., 1., 1., 1.],
        vec![0., 2., 0., 0.],
        vec![1., 0., 0., 0.],
        vec![0., 1., 1., 1.],
        vec![0., 2., 0., 0.],
        vec![1., 0., 0., 0.],
    ];
    let exp = [0.33333333, 1.33333333, 0.25, 0.33333333];
    let got = dba_with_init(&s, &s[0], None, BarycenterOpts::new().with_max_iter(10)).unwrap();
    // assert_array_almost_equal: 6 decimals.
    assert_vec_close(&got, &exp, 1.5e-6);
}

// dtaidistance tests/test_barycenter.py::test_nparray_kmeans
// Commit 7973dda1, Apache-2.0.
// k=4 DBA k-means with window = 9 (radius 8) on the six-series dataset.
// Upstream asserts every series lands in exactly one cluster. The six
// series are three patterns, each twice, so k=4 asks for more clusters
// than there are distinct series. dtaidistance accepts that and gives
// duplicates their own clusters; aeon raises ValueError in that case
// (test_k_means.py::test_empty_cluster); gannet returns
// TooFewDistinctSeries. The test asserts gannet's error for k=4, and for
// k=3 that the fit succeeds with every label in 0..3.
#[test]
fn dtaidistance_test_nparray_kmeans() {
    let s = dtai_six();
    let opts = |k| {
        KMeansOpts::new(k)
            .with_metric(Metric::Dtw { window: Some(8) })
            .with_max_iter(10)
            .with_barycenter_iter(20)
    };
    assert_eq!(
        kmeans(&s, opts(4)).unwrap_err(),
        ClusteringError::TooFewDistinctSeries { k: 4 }
    );
    let fit = kmeans(&s, opts(3)).unwrap();
    assert_eq!(fit.labels.len(), 6);
    assert!(fit.labels.iter().all(|&l| l < 3));
}

// dtaidistance tests/test_clustering.py::test_clustering_centroid
// Commit 7973dda1, Apache-2.0.
// KMedoids with k=3 on seven series. Upstream asserts nothing beyond
// running (its own assertion is commented out). The fit must succeed and
// label every series.
#[test]
fn dtaidistance_test_clustering_centroid() {
    let mut s = dtai_six();
    s.push(vec![1., 2., 0., 0., 0., 0., 0., 1., 1.]);
    let fit = kmedoids(&s, KMedoidsOpts::new(3)).unwrap();
    assert_eq!(fit.labels.len(), 7);
    assert!(fit.labels.iter().all(|&l| l < 3));
}

// ===========================================================================
// aeon: aeon/distances/elastic/tests/test_distance_correctness.py
// ===========================================================================

// aeon aeon/distances/elastic/tests/test_distance_correctness.py::test_univariate_correctness
// (euclidean, squared, dtw parts)
// Commit 24e740fa, BSD-3-Clause.
// UnitTest cases 0 and 2 (length 24), from the fixture. aeon's DTW is
// squared, so expected values are rooted. Windows 0.0, 0.1 and 1.0 of
// length 24 are radii int(0.0*24)=0, int(0.1*24)=2, and no limit.
// "squared" is euclidean squared. The other distances (wdtw, lcss, erp,
// edr, ddtw, wddtw, twe, msm) have no gannet counterpart.
#[test]
fn aeon_test_univariate_correctness() {
    let inp = inputs();
    let a = &inp.aeon_unit_test_case0;
    let b = &inp.aeon_unit_test_case2;
    let e = euclidean(a, b).unwrap();
    // assert_almost_equal(..., 4): |diff| < 1.5e-4.
    assert_close(e, 619.7959, 1.5e-4);
    assert_close(e * e, 384147.0, 1.5e-4);
    let windows = [Some(0), Some(2), None];
    let expected_sq = [384147.0, 315012.0, 275854.0];
    for (w, want) in windows.iter().zip(expected_sq) {
        let d = dtw_with_window(a, b, *w).unwrap();
        assert_close(d * d, want, 1.5e-4);
        assert_close(d, f64::sqrt(want), 1e-6);
    }
}

// ===========================================================================
// aeon: aeon/distances/tests/test_distances.py and
// aeon/testing/expected_results/expected_distance_results.py
// ===========================================================================

// aeon aeon/distances/tests/test_distances.py::test_distances[euclidean, squared]
// Commit 24e740fa, BSD-3-Clause.
// Expected values from _expected_distance_results: index 0 (univariate,
// length 10, make_example_1d_numpy random_state 1 vs 2) and index 4 (single
// points 10 vs 15). "squared" is euclidean squared. aeon's euclidean on
// unequal lengths (index 2) compares a prefix; gannet rejects unequal
// lengths, so that case is not ported.
#[test]
fn aeon_test_distances_euclidean() {
    let inp = inputs();
    let (x, y) = (&inp.aeon_x10_rs1, &inp.aeon_y10_rs2);
    let e = euclidean(x, y).unwrap();
    assert_close(e, 1.045183524092443, 1.5e-7);
    assert_close(e * e, 1.0924085990342982, 1.5e-7);
    assert_close(euclidean(&[10.0], &[15.0]).unwrap(), 5.0, 1.5e-7);
    assert!(euclidean(&inp.aeon_x5_rs1, y).is_err());
}

// aeon aeon/distances/tests/test_distances.py::test_distances[dtw]
// Commit 24e740fa, BSD-3-Clause.
// Index 0: 0.344520787316184, index 2 (lengths 5 vs 10):
// 0.2998607605839068, index 4: 25.0. aeon's DTW is squared, so gannet's
// value is squared before comparing. Unequal lengths are also checked
// swapped, as upstream does.
#[test]
fn aeon_test_distances_dtw() {
    let inp = inputs();
    let (x, y, x5) = (&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, &inp.aeon_x5_rs1);
    assert_close(dtw(x, y).unwrap().powi(2), 0.344520787316184, 1.5e-7);
    assert_close(dtw(x5, y).unwrap().powi(2), 0.2998607605839068, 1.5e-7);
    assert_close(dtw(y, x5).unwrap().powi(2), 0.2998607605839068, 1.5e-7);
    assert_close(dtw(&[10.0], &[15.0]).unwrap().powi(2), 25.0, 1.5e-7);
}

// aeon aeon/distances/tests/test_distances.py::test_distances[soft_dtw]
// Commit 24e740fa, BSD-3-Clause.
// Index 0: 12.948921674222193, index 2: 7.572515659641623, index 4: 25.0,
// all with aeon's default gamma=1. aeon returns abs() of the soft-DTW
// value; gannet returns it signed (tslearn gives -12.9489... on the same
// pair). So the expectation is compared against |gannet|.
#[test]
fn aeon_test_distances_soft_dtw() {
    let inp = inputs();
    let (x, y, x5) = (&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, &inp.aeon_x5_rs1);
    assert_close(
        soft_dtw(x, y, 1.0).unwrap().abs(),
        12.948921674222193,
        1.5e-7,
    );
    assert_close(
        soft_dtw(x5, y, 1.0).unwrap().abs(),
        7.572515659641623,
        1.5e-7,
    );
    assert_close(
        soft_dtw(y, x5, 1.0).unwrap().abs(),
        7.572515659641623,
        1.5e-7,
    );
    assert_close(soft_dtw(&[10.0], &[15.0], 1.0).unwrap().abs(), 25.0, 1.5e-7);
}

// aeon aeon/distances/tests/test_distances.py::test_distances[sbd]
// Commit 24e740fa, BSD-3-Clause.
// Index 0: 0.6617308353925114, index 2: 0.5750093257763462. aeon
// standardises (population std) by default and gannet does not, so inputs
// are z-normalised first. Index 4 (single points, expected 0.0): aeon
// returns 0 for single points without standardising, since a single point
// has no std. The gannet equivalent is the unstandardised SBD of 10 and
// 15, which is also 0.
#[test]
fn aeon_test_distances_sbd() {
    let inp = inputs();
    let (x, y, x5) = (&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, &inp.aeon_x5_rs1);
    let (zx, zy, zx5) = (znorm(x), znorm(y), znorm(x5));
    assert_close(sbd(&zx, &zy).unwrap(), 0.6617308353925114, 1.5e-7);
    assert_close(sbd(&zx5, &zy).unwrap(), 0.5750093257763462, 1.5e-7);
    assert_close(sbd(&zy, &zx5).unwrap(), 0.5750093257763462, 1.5e-7);
    assert_close(sbd(&[10.0], &[15.0]).unwrap(), 0.0, 1.5e-7);
}

// ===========================================================================
// aeon: aeon/distances/tests/test_numba_distance_parameters.py and
// _expected_distance_results_params
// ===========================================================================

// aeon aeon/distances/tests/test_numba_distance_parameters.py::test_new_distance_params[dtw]
// (window part)
// Commit 24e740fa, BSD-3-Clause.
// {"window": 0.2} on length 10 is radius int(0.2*10) = 2. Expected
// 0.344520787316184, squared, so gannet's value is squared. The
// itakura_max_slope case has no gannet counterpart.
#[test]
fn aeon_test_new_distance_params_dtw_window() {
    let inp = inputs();
    let d = dtw_with_window(&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, Some(2)).unwrap();
    assert_close(d * d, 0.344520787316184, 1e-6 * 0.344520787316184);
}

// aeon aeon/distances/tests/test_numba_distance_parameters.py::test_new_distance_params[sbd]
// Commit 24e740fa, BSD-3-Clause.
// {"standardize": False}: 0.2435580798173309, compared directly.
#[test]
fn aeon_test_new_distance_params_sbd_unstandardized() {
    let inp = inputs();
    let d = sbd(&inp.aeon_x10_rs1, &inp.aeon_y10_rs2).unwrap();
    assert_close(d, 0.2435580798173309, 1e-6 * 0.2435580798173309);
}

// aeon aeon/distances/tests/test_numba_distance_parameters.py::test_new_distance_params[soft_dtw]
// (gamma part)
// Commit 24e740fa, BSD-3-Clause.
// {"gamma": 0.2}: 1.750534284134988, compared against |gannet| (aeon takes
// abs()). The window=0.2 and itakura cases are not ported: gannet's
// soft-DTW has no window.
#[test]
fn aeon_test_new_distance_params_soft_dtw_gamma() {
    let inp = inputs();
    let d = soft_dtw(&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, 0.2).unwrap();
    assert_close(d.abs(), 1.750534284134988, 1e-6 * 1.750534284134988);
}

// ===========================================================================
// aeon: aeon/distances/elastic/tests/test_alignment_path.py
// ===========================================================================

// aeon aeon/distances/elastic/tests/test_alignment_path.py::test_alignment_path[dtw]
// Commit 24e740fa, BSD-3-Clause.
// The path's distance equals the plain distance on: two length-10
// series, a series against itself, lengths 5 vs 10 and swapped, and single
// points. Multivariate cases are not ported.
#[test]
fn aeon_test_alignment_path_dtw() {
    let inp = inputs();
    let (x, y, x5) = (&inp.aeon_x10_rs1, &inp.aeon_y10_rs2, &inp.aeon_x5_rs1);
    let pairs: Vec<(&[f64], &[f64])> = vec![(x, y), (x, x), (x5, y), (y, x5), (&[10.0], &[15.0])];
    for (a, b) in pairs {
        let (d, path) = dtw_path(a, b, None).unwrap();
        assert_close(d, dtw(a, b).unwrap(), 1e-7);
        assert_eq!(path.first(), Some(&(0, 0)));
        assert_eq!(path.last(), Some(&(a.len() - 1, b.len() - 1)));
    }
}

// ===========================================================================
// aeon: aeon/distances/tests/test_pairwise.py
// ===========================================================================

fn univariate_metrics() -> [Metric; 5] {
    [
        Metric::Euclidean,
        Metric::dtw(),
        Metric::Dtw { window: Some(2) },
        Metric::SoftDtw { gamma: 1.0 },
        Metric::Sbd,
    ]
}

// aeon aeon/distances/tests/test_pairwise.py::test_pairwise_distance
// Commit 24e740fa, BSD-3-Clause.
// The pairwise matrix equals per-pair distances, for an equal-length
// collection, an unequal-length one (metrics that allow it) and a single
// one-point series. Upstream collections come from aeon's generators with
// random_state=1; no values are hard-coded, so the local generator is used.
// Multivariate collections are not ported. gannet's diagonal is the
// metric's self-distance, which upstream also computes (its loop includes
// i == j).
#[test]
fn aeon_test_pairwise_distance() {
    let mut rng = TestRng(1);
    let equal = rng.dataset(5, 5);
    let unequal: Vec<Vec<f64>> = (0..5).map(|i| rng.normals(4 + i)).collect();
    for metric in univariate_metrics() {
        let m = pairwise_distances(&equal, metric).unwrap();
        for i in 0..5 {
            for j in 0..5 {
                assert_close(
                    m[i][j],
                    metric.distance(&equal[i], &equal[j]).unwrap(),
                    1e-7,
                );
            }
        }
        if metric != Metric::Euclidean {
            let m = pairwise_distances(&unequal, metric).unwrap();
            for i in 0..5 {
                for j in 0..5 {
                    assert_close(
                        m[i][j],
                        metric.distance(&unequal[i], &unequal[j]).unwrap(),
                        1e-7,
                    );
                }
            }
        }
        let single = vec![vec![10.0]];
        let m = pairwise_distances(&single, metric).unwrap();
        assert_eq!(m.len(), 1);
        assert_close(m[0][0], metric.distance(&[10.0], &[10.0]).unwrap(), 1e-12);
    }
}

// aeon aeon/distances/tests/test_pairwise.py::test_multiple_to_multiple_distances
// Commit 24e740fa, BSD-3-Clause.
// The cross matrix equals per-pair distances, in both orders.
#[test]
fn aeon_test_multiple_to_multiple_distances() {
    let mut rng = TestRng(2);
    let a = rng.dataset(5, 6);
    let b = rng.dataset(3, 6);
    let b_unequal: Vec<Vec<f64>> = (0..3).map(|i| rng.normals(5 + 2 * i)).collect();
    for metric in univariate_metrics() {
        for other in [&b, &b_unequal] {
            if metric == Metric::Euclidean && std::ptr::eq(other, &b_unequal) {
                continue;
            }
            let ab = cross_distances(&a, other, metric).unwrap();
            let ba = cross_distances(other, &a, metric).unwrap();
            assert_eq!((ab.len(), ab[0].len()), (5, 3));
            for i in 0..5 {
                for j in 0..3 {
                    assert_close(ab[i][j], metric.distance(&a[i], &other[j]).unwrap(), 1e-7);
                    assert_close(ba[j][i], metric.distance(&other[j], &a[i]).unwrap(), 1e-7);
                }
            }
        }
    }
}

// aeon aeon/distances/tests/test_pairwise.py::test_pairwise_distance_non_negative
// Commit 24e740fa, BSD-3-Clause.
// For seeds 1, 10, 42, 52, 100, the cross matrix of 10 series against 5 is
// non-negative. aeon's soft-DTW is non-negative only because it takes
// abs(); gannet's raw soft-DTW can be negative by design, so soft-DTW is
// left out here.
#[test]
fn aeon_test_pairwise_distance_non_negative() {
    for seed in [1u64, 10, 42, 52, 100] {
        let mut rng = TestRng(seed);
        let x = rng.dataset(5, 10);
        let x2 = rng.dataset(10, 10);
        for metric in [Metric::Euclidean, Metric::dtw(), Metric::Sbd] {
            let d = cross_distances(&x2, &x, metric).unwrap();
            let min = d.iter().flatten().cloned().fold(f64::INFINITY, f64::min);
            assert!(min >= 0.0, "{metric:?} gave {min}");
        }
    }
}

// aeon aeon/distances/tests/test_pairwise.py::test_dtw_pairwise_distance_unequal_length
// (window part)
// Commit 24e740fa, BSD-3-Clause.
// Unequal-length collections (lengths 8..11 and 9..11): the pairwise and
// cross matrices equal per-pair DTW with the same window. aeon's
// window=0.5 of the shorter series (length 8) is radius 4. Upstream uses
// RandomState(i).random(8 + i); the local generator stands in.
#[test]
fn aeon_test_dtw_pairwise_distance_unequal_length() {
    let mut rng = TestRng(7);
    let x: Vec<Vec<f64>> = (0..4)
        .map(|i| (0..8 + i).map(|_| rng.uniform()).collect())
        .collect();
    let y: Vec<Vec<f64>> = (0..3)
        .map(|i| (0..9 + i).map(|_| rng.uniform()).collect())
        .collect();
    let metric = Metric::Dtw { window: Some(4) };
    let s = pairwise_distances(&x, metric).unwrap();
    for i in 0..4 {
        for j in 0..4 {
            assert_close(
                s[i][j],
                dtw_with_window(&x[i], &x[j], Some(4)).unwrap(),
                1e-7,
            );
        }
    }
    let c = cross_distances(&x, &y, metric).unwrap();
    assert_eq!((c.len(), c[0].len()), (4, 3));
    for i in 0..4 {
        for j in 0..3 {
            assert_close(
                c[i][j],
                dtw_with_window(&x[i], &y[j], Some(4)).unwrap(),
                1e-7,
            );
        }
    }
}

// ===========================================================================
// aeon: aeon/clustering/tests/test_k_shape.py
// ===========================================================================

// aeon aeon/clustering/tests/test_k_shape.py::test_kshape_fit_structure[1]
// Commit 24e740fa, BSD-3-Clause.
// 12 series of length 12, k=2: labels in 0..2, centroids of the right
// shape and finite, inertia finite and >= 0, at least one iteration,
// predict labels in 0..2. The n_channels=2 case is multivariate.
#[test]
fn aeon_test_kshape_fit_structure() {
    let mut rng = TestRng(1);
    let x = rng.dataset(12, 12);
    let ks = kshape(&x, KShapeOpts::new(2).with_seed(1)).unwrap();
    assert_eq!(ks.labels.len(), 12);
    assert!(ks.labels.iter().all(|&l| l < 2));
    assert_eq!(ks.centroids.len(), 2);
    assert!(ks.centroids.iter().all(|c| c.len() == 12));
    assert!(ks.centroids.iter().flatten().all(|v| v.is_finite()));
    assert!(ks.inertia.is_finite() && ks.inertia >= 0.0);
    assert!(ks.n_iter >= 1);
    let preds = ks.predict(&x).unwrap();
    assert_eq!(preds.len(), 12);
    assert!(preds.iter().all(|&l| l < 2));
}

// aeon aeon/clustering/tests/test_k_shape.py::test_kshape_param_validation
// (n_clusters part)
// Commit 24e740fa, BSD-3-Clause.
// n_clusters=0 and n_clusters larger than the number of series are
// rejected. aeon also rejects max_iter=0, n_init=0, a negative tol and bad
// init values; gannet has no tol or init option, and its handling of
// max_iter=0 and n_init=0 is not an error by design, so those parts are
// not ported.
#[test]
fn aeon_test_kshape_param_validation() {
    let mut rng = TestRng(0);
    let x = rng.dataset(6, 8);
    assert!(kshape(&x, KShapeOpts::new(0)).is_err());
    assert!(kshape(&x, KShapeOpts::new(10)).is_err());
}

// aeon aeon/clustering/tests/test_k_shape.py::test_kshape_verbose_max_iter_and_tol
// (max_iter part)
// Commit 24e740fa, BSD-3-Clause.
// With max_iter=1 the fit runs exactly one iteration. The verbose output
// and the tol-based exit have no gannet counterpart.
#[test]
fn aeon_test_kshape_max_iter_one() {
    let mut rng = TestRng(4);
    let x = rng.dataset(10, 10);
    let ks = kshape(&x, KShapeOpts::new(2).with_max_iter(1).with_seed(4)).unwrap();
    assert_eq!(ks.n_iter, 1);
}

// aeon aeon/clustering/tests/test_k_shape.py::test_kshape_empty_cluster_reseeded
// Commit 24e740fa, BSD-3-Clause.
// Five series, four clusters: the fit must still give five labels and
// four finite centroids of length 8.
#[test]
fn aeon_test_kshape_empty_cluster_reseeded() {
    let mut rng = TestRng(5);
    let x = rng.dataset(5, 8);
    let ks = kshape(&x, KShapeOpts::new(4).with_max_iter(5).with_seed(3)).unwrap();
    assert_eq!(ks.labels.len(), 5);
    assert_eq!(ks.centroids.len(), 4);
    assert!(ks.centroids.iter().all(|c| c.len() == 8));
    assert!(ks.centroids.iter().flatten().all(|v| v.is_finite()));
}

// aeon aeon/clustering/tests/test_k_shape.py::test_ncc_time_major_zero_norm
// Commit 24e740fa, BSD-3-Clause.
// aeon's normalised cross-correlation of two all-zero series is all zeros.
// Converted to gannet's public API: SBD = 1 - max NCC = 1, which is also
// what gannet documents for an all-zero input.
#[test]
fn aeon_test_ncc_zero_norm() {
    let z = vec![0.0; 6];
    assert_eq!(sbd(&z, &z).unwrap(), 1.0);
}

// ===========================================================================
// aeon: aeon/clustering/tests/test_k_means.py
// ===========================================================================

// aeon aeon/clustering/tests/test_k_means.py::test_empty_cluster
// Commit 24e740fa, BSD-3-Clause.
// Upstream forces empty clusters with an explicit init of 3-channel
// centres, which gannet cannot express. The outcome it asserts transfers
// to univariate data: three distinct series with k=3 use all three
// clusters, four copies of one series plus another with k=2 use both, and
// four series with k=3 use all three. The fourth upstream case (k=3 on
// five identical series must raise) is ported separately below.
#[test]
fn aeon_test_empty_cluster() {
    let first = vec![1., 2., 3.];
    let second = vec![4., 5., 6.];
    let third = vec![24., 25., 26.];
    let forth = vec![14., 15., 16.];
    for seed in 0..5 {
        let opts = |k| {
            KMeansOpts::new(k)
                .with_max_iter(5)
                .with_seed(seed)
                .with_metric(Metric::Euclidean)
        };
        let fit = kmeans(
            &[first.clone(), second.clone(), third.clone(), forth.clone()],
            opts(3),
        )
        .unwrap();
        assert_eq!(distinct(&fit.labels), 3);
        let fit = kmeans(&[first.clone(), second.clone(), third.clone()], opts(3)).unwrap();
        assert_eq!(distinct(&fit.labels), 3);
        let fit = kmeans(
            &[
                first.clone(),
                first.clone(),
                first.clone(),
                first.clone(),
                second.clone(),
            ],
            opts(2),
        )
        .unwrap();
        assert_eq!(distinct(&fit.labels), 2);
    }
}

// aeon aeon/clustering/tests/test_k_means.py::test_empty_cluster
// ("Test impossible to have 3 different clusters")
// Commit 24e740fa, BSD-3-Clause.
// k=3 on five identical series must raise ValueError upstream. tslearn's
// test_all_inits_empty_cluster asserts the same outcome for k=2 on twelve
// identical series (a warning and an unfitted model). gannet returns
// TooFewDistinctSeries.
#[test]
fn aeon_test_empty_cluster_impossible() {
    let first = vec![1., 2., 3.];
    let x = vec![first; 5];
    let result = kmeans(&x, KMeansOpts::new(3).with_max_iter(5).with_seed(1));
    assert_eq!(
        result.map(|f| f.labels).unwrap_err(),
        ClusteringError::TooFewDistinctSeries { k: 3 }
    );
}

// ===========================================================================
// aeon: aeon/clustering/tests/test_k_medoids.py
// ===========================================================================

// aeon aeon/clustering/tests/test_k_medoids.py::test_kmedoids_build_init
// Commit 24e740fa, BSD-3-Clause.
// PAM with the BUILD start, k=3 on 12 series: all three clusters are
// used. gannet's first start is always BUILD. The n_init warning is
// Python plumbing.
#[test]
fn aeon_test_kmedoids_build_init() {
    let mut rng = TestRng(1);
    let x = rng.dataset(12, 10);
    let fit = kmedoids(&x, KMedoidsOpts::new(3).with_metric(Metric::Euclidean)).unwrap();
    assert_eq!(fit.labels.len(), 12);
    assert_eq!(distinct(&fit.labels), 3);
}

// aeon aeon/clustering/tests/test_k_medoids.py::test_kmedoids_param_validation
// (n_clusters part)
// Commit 24e740fa, BSD-3-Clause.
// More clusters than series is rejected. The "invalid method" case has
// no gannet counterpart.
#[test]
fn aeon_test_kmedoids_param_validation() {
    let mut rng = TestRng(0);
    let x = rng.dataset(5, 10);
    assert!(kmedoids(&x, KMedoidsOpts::new(10)).is_err());
}

// aeon aeon/clustering/tests/test_k_medoids.py::test_kmedoids_index_array_init
// (outcome only)
// Commit 24e740fa, BSD-3-Clause.
// k=2 on 12 series: both clusters used and the inertia finite. Upstream
// fixes the start to indices [0, 1], which gannet cannot.
#[test]
fn aeon_test_kmedoids_two_clusters_used() {
    let mut rng = TestRng(1);
    let x = rng.dataset(12, 10);
    let fit = kmedoids(&x, KMedoidsOpts::new(2)).unwrap();
    assert_eq!(fit.labels.len(), 12);
    assert_eq!(distinct(&fit.labels), 2);
    assert!(fit.inertia.is_finite());
}

// ===========================================================================
// aeon: aeon/clustering/averaging/tests/test_petitjean_ba.py
// ===========================================================================

// aeon aeon/clustering/averaging/tests/test_petitjean_ba.py::test_petitjean_ba_expected
// (univariate part)
// Commit 24e740fa, BSD-3-Clause.
// Input: make_example_3d_numpy(10, 1, 10, random_state=1), from the
// fixture. Expected: expected_petitjean_ba_univariate in
// aeon/testing/expected_results/expected_average_results.py. aeon's
// defaults: start from the mean, at most 30 passes, stop when the total
// cost changes by less than 1e-5. gannet stops on a relative change of
// 1e-5; both run to the same fixed point here. np.allclose defaults:
// rtol 1e-5, atol 1e-8.
#[test]
fn aeon_test_petitjean_ba_expected() {
    let inp = inputs();
    let x = &inp.aeon_petitjean_x;
    let mean = euclidean_barycenter(x).unwrap();
    let got = dba_with_init(x, &mean, None, BarycenterOpts::new().with_max_iter(30)).unwrap();
    let want = [
        1.4108696053220873,
        2.394226235189873,
        1.1060488942437015,
        2.623297561062815,
        0.527766384447058,
        1.43188098329184,
        1.6236753043608105,
        1.2058072160220672,
        1.1967764056706969,
        2.0004477079532927,
    ];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= 1e-8 + 1e-5 * w.abs(), "got {got:?}");
    }
}

// aeon aeon/clustering/averaging/tests/test_petitjean_ba.py::test_petitjean_ba_weights
// (univariate part)
// Commit 24e740fa, BSD-3-Clause.
// Weights of ones give exactly the unweighted result; the random weights
// (np.random.seed(1); rand(4), from the fixture) give a different one.
// Start from the mean, as aeon does by default.
#[test]
fn aeon_test_petitjean_ba_weights() {
    let inp = inputs();
    let x = &inp.aeon_petitjean_weights_x;
    let mean = euclidean_barycenter(x).unwrap();
    let opts = BarycenterOpts::new().with_max_iter(30);
    let none = dba_with_init(x, &mean, None, opts).unwrap();
    let ones = dba_with_init(x, &mean, Some(&[1.0; 4]), opts).unwrap();
    let random = dba_with_init(x, &mean, Some(&inp.aeon_petitjean_random_weights), opts).unwrap();
    assert_eq!(none, ones);
    assert_ne!(none, random);
}
