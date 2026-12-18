//! Time-series clustering: group series by shape, with no labels.
//!
//! Each model takes a collection of series, one slice per series, and
//! returns a fit that holds a label per series and one representative
//! per cluster. The fit's `predict` labels series it has not seen.
//!
//! - [`kmeans`] alternates between assigning each series to its nearest
//!   centroid and averaging each cluster. With
//!   [`Metric::Dtw`](crate::stats::Metric::Dtw) the average is DTW
//!   barycenter averaging, which is what makes it suit series that share
//!   a shape but run at different speeds. It also takes
//!   [`Metric::Euclidean`](crate::stats::Metric::Euclidean) and
//!   [`Metric::SoftDtw`](crate::stats::Metric::SoftDtw).
//! - [`kshape`] clusters by the shape-based distance, which ignores
//!   shift and scale. It is the fast choice: each comparison is an FFT.
//! - [`kmedoids`] uses actual series as the cluster centres and works
//!   with any distance. [`kmedoids_precomputed`] takes a distance matrix
//!   you computed yourself.
//!
//! [`silhouette_score`] rates a clustering without ground truth, which
//! is how to choose `k`. [`adjusted_rand_index`] compares a clustering
//! with known classes.
//!
//! The averaging steps are available on their own: [`dba`],
//! [`soft_dtw_barycenter`], [`shape_extraction`], and
//! [`euclidean_barycenter`]. The distances are in
//! [`stats`](crate::stats).
//!
//! Every model is seeded, so the same seed gives the same clusters, on
//! any number of threads.
//!
//! ```
//! use gannet::models::clustering::{kmeans, KMeansOpts};
//! use gannet::stats::Metric;
//!
//! // Two shapes, each seen at three different speeds.
//! let rise = |n: usize| -> Vec<f64> { (0..n).map(|t| t as f64 / n as f64).collect() };
//! let peak = |n: usize| -> Vec<f64> {
//!     (0..n).map(|t| 1.0 - (2.0 * t as f64 / n as f64 - 1.0).abs()).collect()
//! };
//! let series = vec![rise(20), peak(20), rise(25), peak(25), rise(30), peak(30)];
//!
//! let fit = kmeans(&series, KMeansOpts::new(2).with_metric(Metric::dtw())).unwrap();
//! assert_eq!(fit.labels[0], fit.labels[2]);
//! assert_eq!(fit.labels[1], fit.labels[3]);
//! assert_ne!(fit.labels[0], fit.labels[1]);
//! assert_eq!(fit.predict(&[rise(22)]).unwrap()[0], fit.labels[0]);
//! ```

pub mod barycenters;
mod evaluation;
mod kmeans;
mod kmedoids;
mod kshape;
pub(super) mod rng;

pub use crate::error::ClusteringError;
pub use barycenters::{
    BarycenterOpts, dba, dba_with_init, euclidean_barycenter, shape_extraction,
    soft_dtw_barycenter, soft_dtw_barycenter_with_init,
};
pub use evaluation::{adjusted_rand_index, silhouette_samples, silhouette_score};
pub use kmeans::{KMeansFit, KMeansOpts, kmeans};
pub use kmedoids::{
    KMedoidsAssignment, KMedoidsFit, KMedoidsInit, KMedoidsOpts, kmedoids, kmedoids_precomputed,
};
pub use kshape::{KShapeFit, KShapeOpts, kshape};

use rng::Rng;

fn check_k(n: usize, k: usize) -> Result<(), ClusteringError> {
    if k == 0 {
        return Err(ClusteringError::InvalidK);
    }
    if n < k {
        return Err(ClusteringError::TooFewSeries { n, k });
    }
    Ok(())
}

/// Greedy k-means++ seeding.
///
/// The first centre is uniform at random. Each later one is drawn with
/// probability proportional to its cost to the nearest centre chosen so
/// far (Arthur and Vassilvitskii, 2007). The greedy part: several
/// candidates are drawn that way and the one that lowers the total cost
/// most is kept, which gives steadier starts than a single draw.
///
/// `lower(c, nearest)` must lower `nearest[i]` to the cost between
/// series `i` and series `c` wherever that is smaller. Costs must be
/// non-negative.
///
/// Returns the chosen indices, and whether fewer than `k` distinct
/// series were found, in which case duplicates fill the tail.
fn plus_plus(
    n: usize,
    k: usize,
    rng: &mut Rng,
    lower: impl Fn(usize, &mut [f64]),
) -> (Vec<usize>, bool) {
    let trials = 2 + (k as f64).ln().floor() as usize;
    let mut chosen = Vec::with_capacity(k);
    let mut taken = vec![false; n];
    let mut degenerate = false;
    let first = rng.below(n);
    chosen.push(first);
    taken[first] = true;
    let mut nearest = vec![f64::INFINITY; n];
    lower(first, &mut nearest);
    nearest[first] = 0.0;
    while chosen.len() < k {
        let total: f64 = nearest.iter().sum();
        if !(total > 0.0 && total.is_finite()) {
            // Every remaining series duplicates a centre.
            degenerate = true;
            let pick = (0..n)
                .find(|&i| !taken[i])
                .expect("k <= n leaves an untaken series");
            chosen.push(pick);
            taken[pick] = true;
            continue;
        }
        let mut best: Option<(f64, usize, Vec<f64>)> = None;
        for _ in 0..trials {
            let target = rng.uniform() * total;
            let mut acc = 0.0;
            let mut pick = None;
            for (i, &w) in nearest.iter().enumerate() {
                acc += w;
                if w > 0.0 && acc > target {
                    pick = Some(i);
                    break;
                }
            }
            let pick = pick.unwrap_or_else(|| {
                (0..n)
                    .rev()
                    .find(|&i| nearest[i] > 0.0)
                    .expect("total > 0 means some weight is positive")
            });
            if best.as_ref().is_some_and(|b| b.1 == pick) {
                continue;
            }
            let mut trial = nearest.clone();
            lower(pick, &mut trial);
            trial[pick] = 0.0;
            let cost: f64 = trial.iter().sum();
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, pick, trial));
            }
        }
        let (_, pick, trial) = best.expect("trials >= 2");
        chosen.push(pick);
        taken[pick] = true;
        nearest = trial;
    }
    (chosen, degenerate)
}

/// Gives each empty cluster the series that fits its own cluster worst.
/// Returns `(cluster, series)` for each one moved.
fn fill_empty(labels: &mut [usize], costs: &mut [f64], k: usize) -> Vec<(usize, usize)> {
    let mut sizes = vec![0usize; k];
    for &l in labels.iter() {
        sizes[l] += 1;
    }
    let mut moved = Vec::new();
    for c in 0..k {
        if sizes[c] > 0 {
            continue;
        }
        let worst = (0..labels.len())
            .filter(|&i| sizes[labels[i]] > 1)
            .max_by(|&a, &b| costs[a].total_cmp(&costs[b]));
        let Some(i) = worst else { break };
        sizes[labels[i]] -= 1;
        sizes[c] = 1;
        labels[i] = c;
        costs[i] = 0.0;
        moved.push((c, i));
    }
    moved
}

fn members_of(labels: &[usize], k: usize) -> Vec<Vec<usize>> {
    let mut out = vec![Vec::new(); k];
    for (i, &l) in labels.iter().enumerate() {
        out[l].push(i);
    }
    out
}

#[cfg(test)]
pub(crate) mod testdata {
    use super::rng::Rng;

    /// Three motifs on a flat baseline (one bump, one sine cycle, two
    /// bumps), `per` of each, at a random position, slightly stretched,
    /// with noise. Returns the series and their true classes.
    pub(crate) fn shapes(per: usize, len: usize, seed: u64) -> (Vec<Vec<f64>>, Vec<usize>) {
        let mut rng = Rng::new(seed);
        let mut series = Vec::new();
        let mut classes = Vec::new();
        let width = len as f64 / 3.0;
        for class in 0..3 {
            for _ in 0..per {
                let start = len as f64 / 3.0 + (rng.uniform() - 0.5) * len as f64 / 4.0;
                let w = width * (1.0 + 0.2 * (rng.uniform() - 0.5));
                let s: Vec<f64> = (0..len)
                    .map(|t| {
                        let u = (t as f64 - start) / w;
                        let base = if (0.0..1.0).contains(&u) {
                            let pi = std::f64::consts::PI;
                            match class {
                                0 => (pi * u).sin(),
                                1 => (2.0 * pi * u).sin(),
                                _ => (2.0 * pi * u).sin().abs(),
                            }
                        } else {
                            0.0
                        };
                        base + 0.1 * (rng.uniform() - 0.5)
                    })
                    .collect();
                series.push(s);
                classes.push(class);
            }
        }
        (series, classes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plus_plus_picks_distinct_spread_out_seeds() {
        let points = [0.0_f64, 0.1, 0.2, 10.0, 10.1, 20.0];
        for seed in 0..20 {
            let mut rng = Rng::new(seed);
            let (chosen, degenerate) = plus_plus(points.len(), 3, &mut rng, |c, nearest| {
                for (i, p) in points.iter().enumerate() {
                    nearest[i] = nearest[i].min((p - points[c]).powi(2));
                }
            });
            let mut sorted = chosen.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), 3);
            assert!(!degenerate);
        }
        // All duplicates: still k distinct indices.
        let mut rng = Rng::new(1);
        let (chosen, degenerate) = plus_plus(4, 4, &mut rng, |_, nearest| {
            nearest.iter_mut().for_each(|v| *v = 0.0)
        });
        assert!(degenerate);
        let mut sorted = chosen;
        sorted.sort_unstable();
        assert_eq!(sorted, vec![0, 1, 2, 3]);
    }

    #[test]
    fn fill_empty_takes_the_worst_fitting_series() {
        let mut labels = vec![0, 0, 0, 2];
        let mut costs = vec![1.0, 9.0, 2.0, 50.0];
        let moved = fill_empty(&mut labels, &mut costs, 3);
        assert_eq!(moved, vec![(1, 1)]);
        assert_eq!(labels, vec![0, 1, 0, 2]);
        assert_eq!(costs[1], 0.0);
    }
}
