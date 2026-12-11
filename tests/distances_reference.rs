//! Parity tests for the distances in `gannet::stats` against tslearn,
//! dtaidistance, aeon and the kshape package.
//!
//! The fixture `tests/golden/clustering_distances_reference.json` comes
//! from `tests/golden/gen_clustering_reference.py`, which records the
//! library versions it ran with. Run with `-- --nocapture` to see the
//! largest difference found for each comparison.
//!
//! Conventions that differ between the libraries, and how each test
//! handles them:
//!
//! - DTW value: tslearn, dtaidistance and gannet return the square root
//!   of the summed squared differences. aeon's `dtw_distance` returns the
//!   sum itself, so its value is square-rooted before comparing.
//! - DTW window: gannet and tslearn take a Sakoe-Chiba radius `r` and keep
//!   cells with `|i - j| <= r`. dtaidistance's `window = w` keeps
//!   `|i - j| < w`, so `w = r + 1`. aeon's `window` is a fraction of the
//!   shorter length; the generator only keeps aeon values where its band
//!   is exactly `|i - j| <= r`.
//! - DTW window on unequal lengths: all three libraries use the same
//!   slanted band, `i - (n - m) - r <= j <= i + r` for `n >= m` (and the
//!   mirror image for `n < m`), so unequal lengths are compared exactly as
//!   equal lengths are.
//! - Soft-DTW: tslearn and gannet both return the raw value, which can be
//!   negative. aeon returns its absolute value, and returns the DTW cost
//!   when the two inputs are equal.
//! - SBD: gannet does not standardise. aeon's value is taken with
//!   `standardize=False`. tslearn and the kshape package only handle
//!   equal lengths. On an all-zero input the kshape package and gannet
//!   return 1; aeon returns NaN.

use gannet::stats::{dtw, dtw_path, dtw_with_window, lb_keogh, sbd, soft_dtw, soft_dtw_divergence};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Fixture {
    versions: BTreeMap<String, Option<String>>,
    cases: Vec<Case>,
    sbd_special: Vec<SbdSpecial>,
}

#[derive(Deserialize)]
struct Case {
    seed: u64,
    x: Vec<f64>,
    y: Vec<f64>,
    dtw_tslearn: f64,
    /// `distance_fast(x, y, use_pruning=False)`.
    dtw_dtaidistance: f64,
    /// `distance_fast(x, y)` with its default pruning. `None` where it
    /// returned infinity. See `dtaidistance_pruning_returns_inf_at_the_bound`.
    dtw_dtaidistance_pruned: Option<f64>,
    dtw_dtaidistance_py: f64,
    dtw_aeon_squared: f64,
    windows: Vec<Window>,
    path_tslearn: Vec<(usize, usize)>,
    path_cost_tslearn: f64,
    path_r2_tslearn: Vec<(usize, usize)>,
    path_r2_cost_tslearn: f64,
    soft_dtw: Vec<Soft>,
    sbd_aeon: Option<f64>,
    sbd_tslearn: Option<f64>,
    sbd_kshape: Option<f64>,
    lb_keogh_tslearn: Option<Vec<Lb>>,
}

#[derive(Deserialize)]
struct Window {
    radius: usize,
    dtw_tslearn: f64,
    dtw_dtaidistance: f64,
    dtw_dtaidistance_pruned: Option<f64>,
    dtw_aeon_squared: Option<f64>,
}

#[derive(Deserialize)]
struct Soft {
    gamma: f64,
    tslearn: f64,
    tslearn_normalized: f64,
    aeon: f64,
}

#[derive(Deserialize)]
struct Lb {
    radius: usize,
    value: f64,
}

#[derive(Deserialize)]
struct SbdSpecial {
    name: String,
    x: Vec<f64>,
    y: Vec<f64>,
    sbd_kshape: f64,
    sbd_aeon: Option<f64>,
}

fn load() -> Fixture {
    let path = "tests/golden/clustering_distances_reference.json";
    let bytes = std::fs::read(path).unwrap_or_else(|e| {
        panic!("failed to read {path}: {e}; run tests/golden/gen_clustering_reference.py")
    });
    serde_json::from_slice(&bytes).expect("invalid fixture JSON")
}

/// Tracks the largest absolute and relative difference for one
/// comparison and the cases that broke the tolerance.
struct Check {
    name: &'static str,
    tol: f64,
    count: usize,
    max_abs: f64,
    max_rel: f64,
    failures: Vec<String>,
}

impl Check {
    fn new(name: &'static str, tol: f64) -> Self {
        Self {
            name,
            tol,
            count: 0,
            max_abs: 0.0,
            max_rel: 0.0,
            failures: Vec::new(),
        }
    }

    /// Passes when `|ours - theirs| <= tol * max(1, |theirs|)`.
    fn add(&mut self, ours: f64, theirs: f64, what: impl FnOnce() -> String) {
        self.count += 1;
        let abs = (ours - theirs).abs();
        let rel = abs / theirs.abs().max(f64::MIN_POSITIVE);
        if abs.is_nan() {
            self.failures
                .push(format!("{}: ours {ours}, theirs {theirs}", what()));
            return;
        }
        self.max_abs = self.max_abs.max(abs);
        if theirs.abs() > 1e-300 {
            self.max_rel = self.max_rel.max(rel);
        }
        if abs > self.tol * theirs.abs().max(1.0) {
            self.failures
                .push(format!("{}: ours {ours}, theirs {theirs}", what()));
        }
    }

    fn finish(self) {
        println!(
            "PARITY | {} | {} | {:.3e} | {:.3e} | {:.0e} | {} |",
            self.name,
            self.count,
            self.max_abs,
            self.max_rel,
            self.tol,
            if self.failures.is_empty() {
                "pass"
            } else {
                "FAIL"
            }
        );
        assert!(self.count > 0, "{}: nothing compared", self.name);
        assert!(
            self.failures.is_empty(),
            "{}: {} of {} beyond tolerance {}:\n{}",
            self.name,
            self.failures.len(),
            self.count,
            self.tol,
            self.failures.join("\n")
        );
    }
}

#[test]
fn fixture_records_versions() {
    let f = load();
    for lib in ["tslearn", "dtaidistance", "aeon", "kshape", "numpy"] {
        assert!(
            f.versions.get(lib).and_then(|v| v.as_ref()).is_some(),
            "fixture lacks the {lib} version"
        );
    }
    println!("versions: {:?}", f.versions);
}

#[test]
fn dtw_unconstrained_matches_tslearn_dtaidistance_aeon() {
    let f = load();
    let mut ts = Check::new("dtw vs tslearn.metrics.dtw", 1e-10);
    let mut dd = Check::new(
        "dtw vs dtaidistance.dtw.distance_fast(use_pruning=False)",
        1e-10,
    );
    let mut ddpy = Check::new("dtw vs dtaidistance.dtw.distance (Python)", 1e-10);
    let mut ae = Check::new("dtw vs sqrt(aeon dtw_distance)", 1e-10);
    for c in &f.cases {
        let ours = dtw(&c.x, &c.y).unwrap();
        let tag = || format!("seed {} ({}x{})", c.seed, c.x.len(), c.y.len());
        ts.add(ours, c.dtw_tslearn, tag);
        dd.add(ours, c.dtw_dtaidistance, tag);
        ddpy.add(ours, c.dtw_dtaidistance_py, tag);
        ae.add(ours, c.dtw_aeon_squared.sqrt(), tag);
    }
    ts.finish();
    dd.finish();
    ddpy.finish();
    ae.finish();
}

#[test]
fn dtaidistance_pruning_returns_inf_at_the_bound() {
    // dtaidistance 2.5.1's `distance_fast` prunes by default: it takes a
    // Euclidean-style upper bound as `max_dist` and returns infinity once
    // the cost passes it. When the DTW value equals that bound (window=1,
    // tiny or unequal-length inputs) rounding makes it return infinity
    // instead of the distance. Its unpruned path returns the right value,
    // which is what the parity tests use. This counts the cases and checks
    // that every finite pruned value agrees with the unpruned one.
    let f = load();
    let mut inf = 0;
    let mut total = 0;
    for c in &f.cases {
        let pairs = std::iter::once((None, c.dtw_dtaidistance, c.dtw_dtaidistance_pruned)).chain(
            c.windows.iter().map(|w| {
                (
                    Some(w.radius),
                    w.dtw_dtaidistance,
                    w.dtw_dtaidistance_pruned,
                )
            }),
        );
        for (window, unpruned, pruned) in pairs {
            total += 1;
            match pruned {
                Some(v) => assert!(
                    (unpruned - v).abs() <= 1e-10 * v.max(1.0),
                    "seed {} {window:?}",
                    c.seed
                ),
                None => inf += 1,
            }
        }
    }
    println!("dtaidistance distance_fast with pruning returned inf in {inf} of {total} cases");
}

#[test]
fn dtw_window_matches_on_equal_lengths() {
    let f = load();
    let mut ts = Check::new(
        "dtw_with_window(r) vs tslearn sakoe_chiba_radius=r, equal lengths",
        1e-10,
    );
    let mut dd = Check::new(
        "dtw_with_window(r) vs dtaidistance window=r+1, equal lengths",
        1e-10,
    );
    let mut ae = Check::new(
        "dtw_with_window(r) vs sqrt(aeon window=r/n), equal lengths",
        1e-10,
    );
    for c in f.cases.iter().filter(|c| c.x.len() == c.y.len()) {
        for w in &c.windows {
            let ours = dtw_with_window(&c.x, &c.y, Some(w.radius)).unwrap();
            let tag = || format!("seed {} n {} r {}", c.seed, c.x.len(), w.radius);
            ts.add(ours, w.dtw_tslearn, tag);
            dd.add(ours, w.dtw_dtaidistance, tag);
            if let Some(a) = w.dtw_aeon_squared {
                ae.add(ours, a.sqrt(), tag);
            }
        }
    }
    ts.finish();
    dd.finish();
    ae.finish();
}

#[test]
fn dtaidistance_window_is_tslearn_radius_plus_one_on_all_lengths() {
    // Checks the mapping itself, on the reference values alone: the two
    // libraries agree on every case, equal lengths or not.
    let f = load();
    let mut chk = Check::new(
        "tslearn radius r vs dtaidistance window r+1 (all lengths)",
        1e-10,
    );
    for c in &f.cases {
        for w in &c.windows {
            chk.add(w.dtw_dtaidistance, w.dtw_tslearn, || {
                format!("seed {} r {}", c.seed, w.radius)
            });
        }
    }
    chk.finish();
}

#[test]
fn dtw_window_matches_on_unequal_lengths() {
    let f = load();
    let mut ts = Check::new(
        "dtw_with_window(r) vs tslearn sakoe_chiba_radius=r, unequal lengths",
        1e-10,
    );
    let mut dd = Check::new(
        "dtw_with_window(r) vs dtaidistance window=r+1, unequal lengths",
        1e-10,
    );
    for c in f.cases.iter().filter(|c| c.x.len() != c.y.len()) {
        for w in &c.windows {
            let ours = dtw_with_window(&c.x, &c.y, Some(w.radius)).unwrap();
            let tag = || {
                format!(
                    "seed {} ({}x{}) r {}",
                    c.seed,
                    c.x.len(),
                    c.y.len(),
                    w.radius
                )
            };
            ts.add(ours, w.dtw_tslearn, tag);
            dd.add(ours, w.dtw_dtaidistance, tag);
        }
    }
    ts.finish();
    dd.finish();
}

#[test]
fn dtw_path_matches_tslearn() {
    let f = load();
    let mut cost = Check::new("dtw_path cost vs tslearn.metrics.dtw_path", 1e-10);
    let mut cost_r2 = Check::new(
        "dtw_path(r=2) cost vs tslearn dtw_path radius 2, equal lengths",
        1e-10,
    );
    let mut same_path = 0;
    let mut total = 0;
    for c in &f.cases {
        let (d, path) = dtw_path(&c.x, &c.y, None).unwrap();
        cost.add(d, c.path_cost_tslearn, || format!("seed {}", c.seed));
        check_path(&path, c.x.len(), c.y.len(), None);
        let along: f64 = path.iter().map(|&(i, j)| (c.x[i] - c.y[j]).powi(2)).sum();
        assert!((along.sqrt() - d).abs() <= 1e-10 * d.max(1.0));
        total += 1;
        if path == c.path_tslearn {
            same_path += 1;
        }
        if c.x.len() == c.y.len() {
            let (d2, p2) = dtw_path(&c.x, &c.y, Some(2)).unwrap();
            cost_r2.add(d2, c.path_r2_cost_tslearn, || format!("seed {}", c.seed));
            check_path(&p2, c.x.len(), c.y.len(), Some(2));
            total += 1;
            if p2 == c.path_r2_tslearn {
                same_path += 1;
            }
        }
    }
    println!("DTW paths identical to tslearn's: {same_path} of {total}");
    // Both break ties diagonal, then up, then left, so on these inputs
    // (no exact ties) the paths are the same.
    assert_eq!(same_path, total);
    cost.finish();
    cost_r2.finish();
}

fn check_path(path: &[(usize, usize)], n: usize, m: usize, radius: Option<usize>) {
    assert_eq!(path[0], (0, 0));
    assert_eq!(*path.last().unwrap(), (n - 1, m - 1));
    for p in path.windows(2) {
        let (di, dj) = (p[1].0 - p[0].0, p[1].1 - p[0].1);
        assert!(di <= 1 && dj <= 1 && di + dj >= 1, "bad step {p:?}");
    }
    if let Some(r) = radius {
        assert!(path.iter().all(|&(i, j)| i.abs_diff(j) <= r));
    }
}

#[test]
fn soft_dtw_matches_tslearn_and_aeon() {
    let f = load();
    let mut ts = Check::new("soft_dtw vs tslearn.metrics.soft_dtw", 1e-10);
    let mut norm = Check::new(
        "soft_dtw_divergence vs tslearn.metrics.soft_dtw_normalized",
        1e-9,
    );
    let mut ae = Check::new("|soft_dtw| vs aeon soft_dtw_distance", 1e-10);
    for c in &f.cases {
        for s in &c.soft_dtw {
            let tag = || {
                format!(
                    "seed {} ({}x{}) gamma {}",
                    c.seed,
                    c.x.len(),
                    c.y.len(),
                    s.gamma
                )
            };
            let ours = soft_dtw(&c.x, &c.y, s.gamma).unwrap();
            ts.add(ours, s.tslearn, tag);
            norm.add(
                soft_dtw_divergence(&c.x, &c.y, s.gamma).unwrap(),
                s.tslearn_normalized,
                tag,
            );
            if c.x != c.y {
                ae.add(ours.abs(), s.aeon, tag);
            }
        }
    }
    ts.finish();
    norm.finish();
    ae.finish();
}

#[test]
fn sbd_matches_tslearn_kshape_aeon() {
    let f = load();
    let mut ts = Check::new("sbd vs 1 - max(tslearn cdist_normalized_cc)", 1e-10);
    let mut ks = Check::new("sbd vs 1 - max(kshape _ncc_c_3dim)", 1e-10);
    let mut ae = Check::new("sbd vs aeon sbd_distance(standardize=False)", 1e-10);
    let mut length_one = 0;
    for c in &f.cases {
        let ours = sbd(&c.x, &c.y).unwrap();
        let tag = || format!("seed {} ({}x{})", c.seed, c.x.len(), c.y.len());
        if let Some(v) = c.sbd_aeon {
            ae.add(ours, v, tag);
        }
        if c.x.len() == 1 && c.y.len() == 1 {
            // Two length-1 series have one lag, so the SBD is 1 - sign(x y):
            // 0 or 2. gannet and aeon return that. tslearn and the kshape
            // package return 1 whenever the signs differ: kshape slices the
            // cross-correlation with `cc[-(n - 1):]`, which for n = 1 is
            // `cc[-0:]`, the whole padded array, so a zero padding lag joins
            // the maximum. tslearn gives the same. Their values are skipped
            // here, and checked to be the padded-lag value.
            let want = 1.0 - (c.x[0] * c.y[0]).signum();
            assert!((ours - want).abs() < 1e-12, "{}", tag());
            for v in [c.sbd_tslearn, c.sbd_kshape].into_iter().flatten() {
                assert!((v - want.min(1.0)).abs() < 1e-12, "{}: {v}", tag());
            }
            length_one += 1;
            continue;
        }
        if let Some(v) = c.sbd_tslearn {
            ts.add(ours, v, tag);
        }
        if let Some(v) = c.sbd_kshape {
            ks.add(ours, v, tag);
        }
    }
    println!("SBD length-1 pairs handled separately: {length_one}");
    for s in &f.sbd_special {
        let ours = sbd(&s.x, &s.y).unwrap();
        assert!(
            (ours - s.sbd_kshape).abs() < 1e-10,
            "{}: ours {ours}, kshape {}",
            s.name,
            s.sbd_kshape
        );
        match s.sbd_aeon {
            Some(v) => assert!(
                (ours - v).abs() < 1e-10,
                "{}: ours {ours}, aeon {v}",
                s.name
            ),
            // aeon divides by a zero norm. gannet returns 1, like kshape.
            None => assert_eq!(s.name, "zero_vs_wave"),
        }
    }
    ts.finish();
    ks.finish();
    ae.finish();
}

#[test]
fn lb_keogh_matches_tslearn() {
    let f = load();
    let mut chk = Check::new("lb_keogh vs tslearn.metrics.lb_keogh", 1e-10);
    for c in &f.cases {
        let Some(lbs) = &c.lb_keogh_tslearn else {
            continue;
        };
        for lb in lbs {
            // tslearn's lb_keogh(ts_query, ts_candidate) builds the
            // envelope around the candidate, as gannet's lb_keogh(x, y)
            // builds it around y.
            let ours = lb_keogh(&c.x, &c.y, lb.radius).unwrap();
            chk.add(ours, lb.value, || {
                format!("seed {} r {}", c.seed, lb.radius)
            });
        }
    }
    chk.finish();
}
