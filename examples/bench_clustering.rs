//! Run one gannet clustering or distance job described by a JSON file and
//! print the result, with wall times, as JSON. The Python scripts in
//! `benchmarks/clustering/` call this through `subprocess` to compare
//! gannet with tslearn, dtaidistance, aeon and kshape without the Python
//! bindings.
//!
//!   cargo run --release --example bench_clustering -- job.json
//!
//! The job file is an object with an `op` and its inputs:
//!
//! | `op` | inputs | output |
//! | --- | --- | --- |
//! | `dtw_pair` | `series` (two), `window` | `value` |
//! | `pairwise_dtw` | `series`, `window` | `checksum` |
//! | `pairwise_sbd` | `series` | `checksum` |
//! | `dba` | `series`, `init`, `max_iter`, `tol`, `window` | `barycenter` |
//! | `kmeans` | `series`, `metric` (`euclidean`, `dtw`, `softdtw`), `k`, `n_init`, `seed`, `max_iter`, `tol`, `window`, `gamma`, `barycenter_iter` | `labels`, `inertia` |
//! | `kshape` | `series`, `k`, `n_init`, `seed`, `max_iter` | `labels`, `inertia` |
//! | `kmedoids` | `series`, `metric` (`euclidean`, `dtw`, `sbd`), `window`, `k`, `n_init`, `seed`, `max_iter` | `labels`, `inertia`, `medoids` |
//! | `kmedoids_precomputed` | `matrix` or `matrix_f64le` + `n`, `k`, `n_init`, `seed`, `max_iter` | `labels`, `inertia`, `medoids` |
//!
//! `repeats` (default 1) runs the job that many times. Every run is timed
//! and the output of the last run is printed. Reading the input is not
//! timed. `threads` in the output is rayon's thread count, which
//! `RAYON_NUM_THREADS` sets.

use std::time::Instant;

use gannet::models::clustering::{
    BarycenterOpts, KMeansOpts, KMedoidsInit, KMedoidsOpts, KShapeOpts, dba_with_init, kmeans,
    kmedoids, kmedoids_precomputed, kshape,
};
use gannet::stats::{Metric, dtw_with_window, pairwise_distances};
use serde_json::{Map, Value, json};

fn get_usize(job: &Map<String, Value>, key: &str, default: usize) -> usize {
    job.get(key)
        .and_then(Value::as_u64)
        .map_or(default, |v| v as usize)
}

fn get_f64(job: &Map<String, Value>, key: &str, default: f64) -> f64 {
    job.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn get_window(job: &Map<String, Value>) -> Option<usize> {
    job.get("window")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

fn series(job: &Map<String, Value>, key: &str) -> Vec<Vec<f64>> {
    serde_json::from_value(job.get(key).cloned().unwrap_or(Value::Null))
        .unwrap_or_else(|e| panic!("`{key}` must be a list of lists of numbers: {e}"))
}

fn medoid_init(job: &Map<String, Value>) -> KMedoidsInit {
    match job.get("medoid_init").and_then(Value::as_str) {
        Some("random") => KMedoidsInit::Random,
        _ => KMedoidsInit::Build,
    }
}

fn matrix(job: &Map<String, Value>) -> Vec<Vec<f64>> {
    if let Some(path) = job.get("matrix_f64le").and_then(Value::as_str) {
        let n = get_usize(job, "n", 0);
        let bytes = std::fs::read(path).expect("read matrix file");
        assert_eq!(bytes.len(), n * n * 8, "matrix file size must be n*n*8");
        let flat: Vec<f64> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        return flat.chunks(n).map(|r| r.to_vec()).collect();
    }
    series(job, "matrix")
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: bench_clustering <job.json>");
    let text = std::fs::read_to_string(&path).expect("read job file");
    let job: Map<String, Value> = serde_json::from_str(&text).expect("job must be a JSON object");
    let op = job
        .get("op")
        .and_then(Value::as_str)
        .expect("`op` is required")
        .to_string();
    let repeats = get_usize(&job, "repeats", 1).max(1);

    let mut times_ms = Vec::with_capacity(repeats);
    let mut out = Map::new();

    // Inputs are parsed once, outside the timed region.
    let data = if job.contains_key("series") {
        series(&job, "series")
    } else {
        Vec::new()
    };
    let mat = if op == "kmedoids_precomputed" {
        matrix(&job)
    } else {
        Vec::new()
    };

    for _ in 0..repeats {
        let start = Instant::now();
        out = match op.as_str() {
            "dtw_pair" => {
                let v = dtw_with_window(&data[0], &data[1], get_window(&job)).unwrap();
                let mut m = Map::new();
                m.insert("value".into(), json!(v));
                m
            }
            "pairwise_dtw" | "pairwise_sbd" => {
                let metric = if op == "pairwise_dtw" {
                    Metric::Dtw {
                        window: get_window(&job),
                    }
                } else {
                    Metric::Sbd
                };
                let d = pairwise_distances(&data, metric).unwrap();
                let checksum: f64 = d.iter().flatten().sum();
                let mut m = Map::new();
                m.insert("checksum".into(), json!(checksum));
                m
            }
            "dba" => {
                let init: Vec<f64> = serde_json::from_value(job["init"].clone()).expect("init");
                let opts = BarycenterOpts::new()
                    .with_max_iter(get_usize(&job, "max_iter", 30))
                    .with_tol(get_f64(&job, "tol", 1e-5))
                    .with_window(get_window(&job));
                let b = dba_with_init(&data, &init, None, opts).unwrap();
                let mut m = Map::new();
                m.insert("barycenter".into(), json!(b));
                m
            }
            "kmeans" => {
                let metric = match job.get("metric").and_then(Value::as_str).unwrap_or("dtw") {
                    "euclidean" => Metric::Euclidean,
                    "dtw" => Metric::Dtw {
                        window: get_window(&job),
                    },
                    "softdtw" => Metric::SoftDtw {
                        gamma: get_f64(&job, "gamma", 1.0),
                    },
                    other => panic!("unknown metric {other}"),
                };
                let mut opts = KMeansOpts::new(get_usize(&job, "k", 2))
                    .with_metric(metric)
                    .with_n_init(get_usize(&job, "n_init", 1))
                    .with_seed(get_usize(&job, "seed", 0) as u64)
                    .with_max_iter(get_usize(&job, "max_iter", 50))
                    .with_tol(get_f64(&job, "tol", 1e-6));
                if job.contains_key("barycenter_iter") {
                    opts = opts.with_barycenter_iter(get_usize(&job, "barycenter_iter", 10));
                }
                let fit = kmeans(&data, opts).unwrap();
                let mut m = Map::new();
                m.insert("labels".into(), json!(fit.labels));
                m.insert("inertia".into(), json!(fit.inertia));
                m.insert("n_iter".into(), json!(fit.n_iter));
                m.insert("converged".into(), json!(fit.converged));
                m.insert("centroids".into(), json!(fit.centroids));
                m
            }
            "kshape" => {
                let opts = KShapeOpts::new(get_usize(&job, "k", 2))
                    .with_n_init(get_usize(&job, "n_init", 1))
                    .with_seed(get_usize(&job, "seed", 0) as u64)
                    .with_max_iter(get_usize(&job, "max_iter", 100));
                let fit = kshape(&data, opts).unwrap();
                let mut m = Map::new();
                m.insert("labels".into(), json!(fit.labels));
                m.insert("inertia".into(), json!(fit.inertia));
                m.insert("n_iter".into(), json!(fit.n_iter));
                m.insert("converged".into(), json!(fit.converged));
                m.insert("centroids".into(), json!(fit.centroids));
                m
            }
            "kmedoids_precomputed" => {
                let opts = KMedoidsOpts::new(get_usize(&job, "k", 2))
                    .with_init(medoid_init(&job))
                    .with_n_init(get_usize(&job, "n_init", 1))
                    .with_seed(get_usize(&job, "seed", 0) as u64)
                    .with_max_iter(get_usize(&job, "max_iter", 100));
                let fit = kmedoids_precomputed(&mat, opts).unwrap();
                let mut m = Map::new();
                m.insert("labels".into(), json!(fit.labels));
                m.insert("inertia".into(), json!(fit.inertia));
                m.insert("medoids".into(), json!(fit.medoids));
                m.insert("n_iter".into(), json!(fit.n_iter));
                m
            }
            "kmedoids" => {
                let metric = match job.get("metric").and_then(Value::as_str).unwrap_or("dtw") {
                    "euclidean" => Metric::Euclidean,
                    "dtw" => Metric::Dtw {
                        window: get_window(&job),
                    },
                    "sbd" => Metric::Sbd,
                    other => panic!("unknown metric {other}"),
                };
                let opts = KMedoidsOpts::new(get_usize(&job, "k", 2))
                    .with_metric(metric)
                    .with_init(medoid_init(&job))
                    .with_n_init(get_usize(&job, "n_init", 1))
                    .with_seed(get_usize(&job, "seed", 0) as u64)
                    .with_max_iter(get_usize(&job, "max_iter", 100));
                let fit = kmedoids(&data, opts).unwrap();
                let mut m = Map::new();
                m.insert("labels".into(), json!(fit.labels));
                m.insert("inertia".into(), json!(fit.inertia));
                m.insert("medoids".into(), json!(fit.medoid_indices));
                m.insert("n_iter".into(), json!(fit.n_iter));
                m
            }
            other => panic!("unknown op {other}"),
        };
        times_ms.push(start.elapsed().as_secs_f64() * 1e3);
    }

    let mut sorted = times_ms.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 1 {
        sorted[sorted.len() / 2]
    } else {
        0.5 * (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2])
    };
    out.insert("op".into(), json!(op));
    out.insert("times_ms".into(), json!(times_ms));
    out.insert("median_ms".into(), json!(median));
    out.insert("threads".into(), json!(rayon::current_num_threads()));
    println!("{}", Value::Object(out));
}
