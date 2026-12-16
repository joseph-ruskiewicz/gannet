//! Parity and quality tests for `gannet::models::clustering` against
//! tslearn, aeon, the kshape package, scikit-learn, scikit-learn-extra and
//! the kmedoids (FasterPAM) package.
//!
//! The fixtures come from `tests/golden/gen_clustering_reference.py`.
//! Run with `-- --nocapture` to see the comparison tables.
//!
//! What is compared, and how far apart the answers may be:
//!
//! - DBA: `dba_with_init` and tslearn's `dtw_barycenter_averaging` from
//!   the same start, for the same number of passes, with early stopping
//!   off. Both break DTW path ties the same way (diagonal, then up, then
//!   left), so they compute the same barycenter up to rounding.
//! - Soft-DTW barycenter: the optimisers differ (gannet runs its own
//!   L-BFGS, tslearn runs scipy's L-BFGS-B), so only the objective, the
//!   mean soft-DTW to the inputs, is compared.
//! - Shape extraction: gannet aligns members to the reference and then
//!   takes the eigenvector, as tslearn's `KShape._shape_extraction` does.
//!   The kshape package also z-normalises each member again after the
//!   shift, which changes the result; that pipeline is rebuilt from
//!   gannet's primitives and compared separately. The kshape package
//!   z-normalises with `ddof=1`, gannet with `ddof=0`, so its centroid is
//!   gannet's times `sqrt((n - 1) / n)`. The sign of an eigenvector is
//!   arbitrary and each library fixes it with a different rule, so the
//!   comparison is up to sign.
//! - Silhouette and adjusted Rand index: scikit-learn, to `1e-12`.
//! - k-medoids: gannet runs PAM's BUILD and then an eager (FasterPAM
//!   style) SWAP, so its first start can stop at a different local optimum
//!   than `kmedoids.pam` and scikit-learn-extra's classic PAM. The test
//!   checks that it is a true single-swap local optimum and stays within a
//!   small margin of the references, and prints the full table.

#![cfg(feature = "models")]

use gannet::models::clustering::{
    BarycenterOpts, KMedoidsOpts, adjusted_rand_index, dba_with_init, kmedoids_precomputed,
    shape_extraction, silhouette_samples, silhouette_score, soft_dtw_barycenter_with_init,
};
use gannet::stats::{dtw, sbd_with_shift, soft_dtw};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::collections::BTreeMap;

fn load<T: DeserializeOwned>(name: &str) -> T {
    let path = format!("tests/golden/{name}");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| {
        panic!("failed to read {path}: {e}; run tests/golden/gen_clustering_reference.py")
    });
    serde_json::from_slice(&bytes).expect("invalid fixture JSON")
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn znorm(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    x.iter().map(|v| (v - mean) / sd).collect()
}

/// Move `x` right by `shift` (left when negative), padding with zeros.
fn shifted(x: &[f64], shift: isize) -> Vec<f64> {
    let n = x.len() as isize;
    let mut out = vec![0.0; x.len()];
    for t in 0..n {
        let to = t + shift;
        if (0..n).contains(&to) {
            out[to as usize] = x[t as usize];
        }
    }
    out
}

/// Distance up to sign, and whether the signs agree.
fn diff_up_to_sign(a: &[f64], b: &[f64]) -> (f64, bool) {
    let plus = max_abs_diff(a, b);
    let neg: Vec<f64> = b.iter().map(|v| -v).collect();
    let minus = max_abs_diff(a, &neg);
    if plus <= minus {
        (plus, true)
    } else {
        (minus, false)
    }
}

// ---------------------------------------------------------------------------
// Barycenters
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Barycenters {
    versions: BTreeMap<String, Option<String>>,
    dba: Vec<DbaCase>,
    soft_dtw: Vec<SoftCase>,
    shape_extraction: Vec<ShapeCase>,
}

#[derive(Deserialize)]
struct DbaCase {
    seed: u64,
    series: Vec<Vec<f64>>,
    init: Vec<f64>,
    max_iter: usize,
    tslearn: Vec<f64>,
    tslearn_cost: f64,
    aeon: Option<Vec<f64>>,
    aeon_cost: Option<f64>,
}

#[derive(Deserialize)]
struct SoftCase {
    seed: u64,
    series: Vec<Vec<f64>>,
    init: Vec<f64>,
    gamma: f64,
    max_iter: usize,
    tslearn_objective: f64,
    init_objective: f64,
}

#[derive(Deserialize)]
struct ShapeCase {
    seed: u64,
    series: Vec<Vec<f64>>,
    reference: Vec<f64>,
    kshape_no_reference: Vec<f64>,
    kshape_reference: Vec<f64>,
    tslearn_reference: Vec<f64>,
}

fn dtw_cost(center: &[f64], series: &[Vec<f64>]) -> f64 {
    series.iter().map(|s| dtw(center, s).unwrap().powi(2)).sum()
}

#[test]
fn dba_matches_tslearn_from_the_same_start() {
    let f: Barycenters = load("clustering_barycenters_reference.json");
    println!("versions: {:?}", f.versions);
    println!(
        "| seed | n | lengths | max_iter | max abs diff vs tslearn | cost gannet | cost tslearn |"
    );
    let mut worst: f64 = 0.0;
    for c in &f.dba {
        let opts = BarycenterOpts::new()
            .with_max_iter(c.max_iter)
            .with_tol(0.0);
        let ours = dba_with_init(&c.series, &c.init, None, opts).unwrap();
        let diff = max_abs_diff(&ours, &c.tslearn);
        let cost = dtw_cost(&ours, &c.series);
        let lens: Vec<usize> = c.series.iter().map(|s| s.len()).collect();
        let (lo, hi) = (lens.iter().min().unwrap(), lens.iter().max().unwrap());
        println!(
            "| {} | {} | {lo}-{hi} | {} | {diff:.3e} | {cost:.12} | {:.12} |",
            c.seed,
            c.series.len(),
            c.max_iter,
            c.tslearn_cost
        );
        worst = worst.max(diff);
        assert!(
            diff < 1e-10,
            "seed {} max_iter {}: diff {diff}",
            c.seed,
            c.max_iter
        );
        assert!((cost - c.tslearn_cost).abs() <= 1e-9 * c.tslearn_cost.max(1.0));
    }
    println!(
        "PARITY | dba_with_init vs tslearn dtw_barycenter_averaging (values) | {} | {worst:.3e} | | 1e-10 | pass |",
        f.dba.len()
    );
}

#[test]
fn dba_versus_aeon_from_the_same_start() {
    // aeon's petitjean_barycenter_average counts and stops its passes
    // differently, and its first pass starts from the given init in the
    // same way, so values are reported and the cost compared.
    let f: Barycenters = load("clustering_barycenters_reference.json");
    println!("| seed | max_iter | max abs diff vs aeon | cost gannet | cost aeon |");
    let mut worst: f64 = 0.0;
    let mut count = 0;
    for c in &f.dba {
        let (Some(aeon), Some(aeon_cost)) = (&c.aeon, c.aeon_cost) else {
            continue;
        };
        let opts = BarycenterOpts::new()
            .with_max_iter(c.max_iter)
            .with_tol(0.0);
        let ours = dba_with_init(&c.series, &c.init, None, opts).unwrap();
        let diff = max_abs_diff(&ours, aeon);
        let cost = dtw_cost(&ours, &c.series);
        println!(
            "| {} | {} | {diff:.3e} | {cost:.12} | {aeon_cost:.12} |",
            c.seed, c.max_iter
        );
        worst = worst.max(diff);
        count += 1;
        assert!(
            diff < 1e-10,
            "seed {} max_iter {}: diff {diff}",
            c.seed,
            c.max_iter
        );
    }
    println!(
        "PARITY | dba_with_init vs aeon petitjean_barycenter_average (values) | {count} | {worst:.3e} | | 1e-10 | pass |"
    );
    assert!(count > 0);
}

#[test]
fn soft_dtw_barycenter_objective_versus_tslearn() {
    let f: Barycenters = load("clustering_barycenters_reference.json");
    println!(
        "| seed | n | gamma | max_iter | objective at init | gannet | tslearn | gannet - tslearn |"
    );
    let mut gannet_lower = 0;
    let mut worst_rel: f64 = 0.0;
    for c in &f.soft_dtw {
        let opts = BarycenterOpts::new()
            .with_max_iter(c.max_iter)
            .with_tol(1e-3);
        let ours = soft_dtw_barycenter_with_init(&c.series, &c.init, None, c.gamma, opts).unwrap();
        let obj = c
            .series
            .iter()
            .map(|s| soft_dtw(&ours, s, c.gamma).unwrap())
            .sum::<f64>()
            / c.series.len() as f64;
        let delta = obj - c.tslearn_objective;
        println!(
            "| {} | {} | {} | {} | {:.6} | {obj:.6} | {:.6} | {delta:+.3e} |",
            c.seed,
            c.series.len(),
            c.gamma,
            c.max_iter,
            c.init_objective,
            c.tslearn_objective
        );
        if obj <= c.tslearn_objective {
            gannet_lower += 1;
        }
        let scale = (c.init_objective - c.tslearn_objective).abs().max(1e-9);
        worst_rel = worst_rel.max(delta / scale);
        assert!(
            obj <= c.init_objective + 1e-12,
            "seed {}: objective rose",
            c.seed
        );
    }
    println!(
        "soft-DTW barycenter: gannet objective <= tslearn in {gannet_lower} of {} cases; worst excess {worst_rel:.3e} of tslearn's improvement over the start",
        f.soft_dtw.len()
    );
    // gannet is behind tslearn in one case of the fixture: seed 3003,
    // gamma 0.1, max_iter 10, by 3.8% of the improvement tslearn makes over
    // the start (gannet catches up and passes it at max_iter 50). The bound
    // allows that and catches anything worse.
    assert!(worst_rel <= 0.05, "worst excess {worst_rel}");
}

#[test]
fn shape_extraction_matches_tslearn() {
    let f: Barycenters = load("clustering_barycenters_reference.json");
    let mut worst: f64 = 0.0;
    let mut sign_agree = 0;
    for c in &f.shape_extraction {
        let ours = shape_extraction(&c.series, Some(&c.reference)).unwrap();
        // tslearn returns the unit-norm eigenvector; its KShape then
        // z-normalises it with ddof=0.
        let theirs = znorm(&c.tslearn_reference);
        let (diff, same_sign) = diff_up_to_sign(&ours, &theirs);
        worst = worst.max(diff);
        sign_agree += same_sign as usize;
        assert!(diff < 1e-6, "seed {}: diff {diff}", c.seed);
    }
    println!(
        "PARITY | shape_extraction(ref) vs tslearn KShape._shape_extraction (up to sign) | {} | {worst:.3e} | | 1e-6 | pass |",
        f.shape_extraction.len()
    );
    println!(
        "shape_extraction sign agrees with tslearn in {sign_agree} of {}",
        f.shape_extraction.len()
    );
}

#[test]
fn shape_extraction_matches_the_kshape_package() {
    let f: Barycenters = load("clustering_barycenters_reference.json");
    let mut worst_none: f64 = 0.0;
    let mut worst_rebuilt: f64 = 0.0;
    let mut worst_direct: f64 = 0.0;
    let mut sign_agree = 0;
    for c in &f.shape_extraction {
        let n = c.reference.len() as f64;
        let ddof1 = ((n - 1.0) / n).sqrt();
        let scale = |v: Vec<f64>| -> Vec<f64> { v.iter().map(|x| x * ddof1).collect() };

        // No reference: no alignment, the same eigenproblem.
        let ours = scale(shape_extraction(&c.series, None).unwrap());
        let (d, s) = diff_up_to_sign(&ours, &c.kshape_no_reference);
        worst_none = worst_none.max(d);
        sign_agree += s as usize;
        assert!(d < 1e-6, "seed {} (no reference): diff {d}", c.seed);

        // With a reference, rebuilt from gannet's primitives the way the
        // kshape package does it: shift each member by its best SBD lag,
        // then z-normalise the shifted member again.
        let aligned: Vec<Vec<f64>> = c
            .series
            .iter()
            .map(|s| {
                let (_, shift) = sbd_with_shift(&c.reference, s).unwrap();
                shifted(s, shift)
            })
            .collect();
        let rebuilt = scale(shape_extraction(&aligned, None).unwrap());
        let (d, _) = diff_up_to_sign(&rebuilt, &c.kshape_reference);
        worst_rebuilt = worst_rebuilt.max(d);
        assert!(d < 1e-6, "seed {} (rebuilt): diff {d}", c.seed);

        // gannet's own shape_extraction skips the second normalisation.
        let direct = scale(shape_extraction(&c.series, Some(&c.reference)).unwrap());
        worst_direct = worst_direct.max(diff_up_to_sign(&direct, &c.kshape_reference).0);
    }
    let count = f.shape_extraction.len();
    println!(
        "PARITY | shape_extraction(None) * sqrt((n-1)/n) vs kshape _extract_shape (zero centre, up to sign) | {count} | {worst_none:.3e} | | 1e-6 | pass |"
    );
    println!(
        "PARITY | kshape pipeline rebuilt from sbd_with_shift + shape_extraction vs kshape _extract_shape(ref) | {count} | {worst_rebuilt:.3e} | | 1e-6 | pass |"
    );
    println!(
        "shape_extraction(ref) vs kshape _extract_shape(ref), no re-normalisation after the shift: max abs diff {worst_direct:.3e} (expected to differ)"
    );
    println!("shape_extraction sign agrees with kshape in {sign_agree} of {count}");
}

// ---------------------------------------------------------------------------
// Scores
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Scores {
    silhouette: Vec<SilCase>,
    ari: Vec<AriCase>,
}

#[derive(Deserialize)]
struct SilCase {
    dist: Vec<Vec<f64>>,
    labels: Vec<usize>,
    score: f64,
    samples: Vec<f64>,
}

#[derive(Deserialize)]
struct AriCase {
    a: Vec<usize>,
    b: Vec<usize>,
    ari: f64,
}

#[test]
fn silhouette_matches_sklearn() {
    let f: Scores = load("clustering_scores_reference.json");
    let mut worst: f64 = 0.0;
    for (i, c) in f.silhouette.iter().enumerate() {
        let score = silhouette_score(&c.dist, &c.labels).unwrap();
        let samples = silhouette_samples(&c.dist, &c.labels).unwrap();
        let d = (score - c.score)
            .abs()
            .max(max_abs_diff(&samples, &c.samples));
        worst = worst.max(d);
        assert!(d < 1e-12, "case {i}: diff {d}");
    }
    println!(
        "PARITY | silhouette_score / silhouette_samples vs sklearn (precomputed) | {} | {worst:.3e} | | 1e-12 | pass |",
        f.silhouette.len()
    );
}

#[test]
fn adjusted_rand_index_matches_sklearn() {
    let f: Scores = load("clustering_scores_reference.json");
    let mut worst: f64 = 0.0;
    for (i, c) in f.ari.iter().enumerate() {
        let ours = adjusted_rand_index(&c.a, &c.b).unwrap();
        let d = (ours - c.ari).abs();
        worst = worst.max(d);
        assert!(
            d < 1e-12,
            "case {i}: a {:?} b {:?}: ours {ours}, sklearn {}",
            c.a,
            c.b,
            c.ari
        );
    }
    println!(
        "PARITY | adjusted_rand_index vs sklearn adjusted_rand_score | {} | {worst:.3e} | | 1e-12 | pass |",
        f.ari.len()
    );
}

// ---------------------------------------------------------------------------
// k-medoids
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct KMedoids {
    versions: BTreeMap<String, Option<String>>,
    cases: Vec<KmCase>,
}

#[derive(Deserialize)]
struct KmCase {
    seed: u64,
    kind: String,
    k: usize,
    dist: Vec<Vec<f64>>,
    kmedoids_pam_loss: f64,
    kmedoids_fasterpam_losses: Vec<f64>,
    sklearn_extra_pam_inertia: Option<f64>,
    sklearn_extra_alternate_inertia: Option<f64>,
}

#[test]
fn kmedoids_matches_pam_and_fasterpam() {
    let f: KMedoids = load("clustering_kmedoids_reference.json");
    println!("versions: {:?}", f.versions);
    println!(
        "| seed | kind | n | k | gannet BUILD+SWAP | kmedoids.pam | sklearn-extra pam | gannet best of 10 starts | FasterPAM best of 10 | FasterPAM mean of 10 | sklearn-extra alternate |"
    );
    let mut equal_pam = 0;
    let mut lower_than_pam = 0;
    let mut worse_than_alternate = Vec::new();
    let mut beat_or_tie_faster = 0;
    for c in &f.cases {
        let n = c.dist.len();
        let one = kmedoids_precomputed(&c.dist, KMedoidsOpts::new(c.k)).unwrap();
        let ten = kmedoids_precomputed(&c.dist, KMedoidsOpts::new(c.k).with_n_init(10)).unwrap();
        let fp_best = c
            .kmedoids_fasterpam_losses
            .iter()
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let fp_mean = c.kmedoids_fasterpam_losses.iter().sum::<f64>()
            / c.kmedoids_fasterpam_losses.len() as f64;
        let opt = |v: Option<f64>| v.map_or("not run".to_string(), |x| format!("{x:.9}"));
        println!(
            "| {} | {} | {n} | {} | {:.9} | {:.9} | {} | {:.9} | {fp_best:.9} | {fp_mean:.9} | {} |",
            c.seed,
            c.kind,
            c.k,
            one.inertia,
            c.kmedoids_pam_loss,
            opt(c.sklearn_extra_pam_inertia),
            ten.inertia,
            opt(c.sklearn_extra_alternate_inertia),
        );
        let tol = 1e-9 * c.kmedoids_pam_loss.max(1.0);
        if (one.inertia - c.kmedoids_pam_loss).abs() <= tol {
            equal_pam += 1;
        } else if one.inertia < c.kmedoids_pam_loss {
            lower_than_pam += 1;
        }
        if ten.inertia <= fp_best + tol {
            beat_or_tie_faster += 1;
        }
        // gannet's SWAP is eager (FasterPAM style: a candidate swaps in as
        // soon as it helps), not classic best-swap PAM, so from the same
        // BUILD it can stop at a different single-swap local optimum. The
        // checks are the properties that must hold, with the margins
        // measured on this fixture.
        let pam_best = c
            .kmedoids_pam_loss
            .min(c.sklearn_extra_pam_inertia.unwrap_or(f64::INFINITY));
        assert!(
            one.inertia <= pam_best * 1.02 + tol,
            "seed {}: gannet {} more than 2% above PAM {pam_best}",
            c.seed,
            one.inertia
        );
        assert!(
            ten.inertia <= fp_best * 1.005 + tol,
            "seed {}: gannet best of 10 {} more than 0.5% above FasterPAM best of 10 {fp_best}",
            c.seed,
            ten.inertia
        );
        // Not asserted: from BUILD, gannet (like classic PAM) can stop at a
        // local optimum worse than scikit-learn-extra's alternate method
        // from k-medoids++. Seed 7008 does: 152.044 against 149.507.
        if let Some(alt) = c.sklearn_extra_alternate_inertia {
            if one.inertia > alt + tol {
                worse_than_alternate.push(c.seed);
            }
        }
        // No single swap improves gannet's answer.
        let cost = |meds: &[usize]| -> f64 {
            c.dist
                .iter()
                .map(|row| meds.iter().map(|&m| row[m]).fold(f64::INFINITY, f64::min))
                .sum()
        };
        for fit in [&one, &ten] {
            assert!((cost(&fit.medoids) - fit.inertia).abs() <= tol);
            for s in 0..c.k {
                for h in (0..n).filter(|h| !fit.medoids.contains(h)) {
                    let mut trial = fit.medoids.clone();
                    trial[s] = h;
                    assert!(
                        cost(&trial) >= fit.inertia - tol,
                        "seed {}: swapping slot {s} for {h} improves the result",
                        c.seed
                    );
                }
            }
        }
        // More starts never hurt.
        assert!(ten.inertia <= one.inertia + tol);
    }
    println!(
        "k-medoids: BUILD+SWAP equals kmedoids.pam in {equal_pam} of {}, lower in {lower_than_pam}; best of 10 <= FasterPAM best of 10 in {beat_or_tie_faster} of {}; first start worse than sklearn-extra alternate on seeds {worse_than_alternate:?}",
        f.cases.len(),
        f.cases.len()
    );
}
