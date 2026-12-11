//! k-Shape: clustering by the shape-based distance.

use rayon::prelude::*;

use super::barycenters::{shape_centroid, znorm};
use super::rng::Rng;
use super::{check_k, fill_empty, members_of, plus_plus};
use crate::error::{ClusteringError, DistanceError};
use crate::stats::{check_collection, Metric, Prepared, Xcorr};

/// Options for [`kshape`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KShapeOpts {
    k: usize,
    max_iter: usize,
    n_init: usize,
    seed: u64,
}

impl KShapeOpts {
    /// `k` clusters with the defaults: at most 100 iterations, one
    /// start, seed `0`.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            max_iter: 100,
            n_init: 1,
            seed: 0,
        }
    }
    /// Most refine-then-assign iterations per start.
    pub fn with_max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Number of random starts. The fit with the lowest inertia is kept.
    pub fn with_n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Seed for the random starts. The same seed gives the same fit.
    pub fn with_seed(mut self, value: u64) -> Self {
        self.seed = value;
        self
    }
    /// Number of clusters.
    pub fn k(&self) -> usize {
        self.k
    }
    /// Most iterations per start.
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
    /// Number of random starts.
    pub fn n_init(&self) -> usize {
        self.n_init
    }
    /// The seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

/// A fitted k-Shape clustering, from [`kshape`].
#[derive(Debug, Clone)]
pub struct KShapeFit {
    /// The cluster of each input series, in `0..k`.
    pub labels: Vec<usize>,
    /// One centroid per cluster, standardised to zero mean and unit
    /// variance.
    pub centroids: Vec<Vec<f64>>,
    /// Sum over the series of the shape-based distance to their
    /// centroid. Lower is tighter.
    pub inertia: f64,
    /// Iterations run by the start that was kept.
    pub n_iter: usize,
    /// Whether that start settled before `max_iter`.
    pub converged: bool,
}

fn assign(series: &[Prepared], centroids: &[Prepared], plan: &Xcorr) -> (Vec<usize>, Vec<f64>) {
    let pairs: Vec<(usize, f64)> = series
        .par_iter()
        .map(|x| {
            let mut best = f64::INFINITY;
            let mut label = 0;
            for (c, centroid) in centroids.iter().enumerate() {
                let d = 1.0 - plan.max_ncc(centroid, x).0;
                if d < best {
                    best = d;
                    label = c;
                }
            }
            (label, best)
        })
        .collect();
    pairs.into_iter().unzip()
}

struct State {
    labels: Vec<usize>,
    centroids: Vec<Vec<f64>>,
    inertia: f64,
}

/// Iterations without a new best inertia before a start gives up.
const PATIENCE: usize = 10;

fn run(
    series: &[Prepared],
    opts: &KShapeOpts,
    plan: &Xcorr,
    rng: &mut Rng,
) -> Result<KShapeFit, ClusteringError> {
    let n = series.len();
    let (chosen, degenerate) = plus_plus(n, opts.k, rng, |c, nearest| {
        nearest
            .par_iter_mut()
            .zip(series.par_iter())
            .for_each(|(slot, x)| {
                let d = (1.0 - plan.max_ncc(&series[c], x).0).max(0.0);
                if d * d < *slot {
                    *slot = d * d;
                }
            });
    });
    if degenerate {
        return Err(ClusteringError::TooFewDistinctSeries { k: opts.k });
    }
    let mut centroids: Vec<Prepared> = chosen
        .iter()
        .map(|&i| plan.prepare(series[i].values()))
        .collect();
    let mut best: Option<State> = None;
    let mut labels: Option<Vec<usize>> = None;
    let mut converged = false;
    let mut n_iter = 0;
    let mut stale = 0;
    for _ in 0..opts.max_iter.max(1) {
        n_iter += 1;
        let (mut new_labels, mut costs) = assign(series, &centroids, plan);
        let moved = fill_empty(&mut new_labels, &mut costs, opts.k);
        let inertia: f64 = costs.iter().sum();
        // k-Shape is not guaranteed to improve every iteration, so keep
        // the best state seen instead of the last.
        if moved.is_empty() && best.as_ref().is_none_or(|b| inertia < b.inertia) {
            best = Some(State {
                labels: new_labels.clone(),
                centroids: centroids.iter().map(|c| c.values().to_vec()).collect(),
                inertia,
            });
            stale = 0;
        } else {
            stale += 1;
        }
        if moved.is_empty() && labels.as_ref() == Some(&new_labels) {
            converged = true;
            break;
        }
        if stale >= PATIENCE {
            break;
        }
        let groups = members_of(&new_labels, opts.k);
        let next: Vec<Vec<f64>> = groups
            .par_iter()
            .enumerate()
            .map(|(c, group)| {
                if let Some(&(_, i)) = moved.iter().find(|&&(cluster, _)| cluster == c) {
                    return series[i].values().to_vec();
                }
                let members: Vec<&Prepared> = group.iter().map(|&i| &series[i]).collect();
                let shape = shape_centroid(&members, Some(&centroids[c]), plan);
                if shape.iter().all(|v| *v == 0.0) {
                    centroids[c].values().to_vec()
                } else {
                    shape
                }
            })
            .collect();
        centroids = next.iter().map(|c| plan.prepare(c)).collect();
        labels = Some(new_labels);
    }
    let state = best.unwrap_or_else(|| {
        let (labels, costs) = assign(series, &centroids, plan);
        State {
            inertia: costs.iter().sum(),
            labels,
            centroids: centroids.iter().map(|c| c.values().to_vec()).collect(),
        }
    });
    Ok(KShapeFit {
        labels: state.labels,
        centroids: state.centroids,
        inertia: state.inertia,
        n_iter,
        converged,
    })
}

/// k-Shape clustering (Paparrizos and Gravano, 2015).
///
/// Groups series by shape, ignoring where in time the shape sits and how
/// large it is. Distances are the shape-based distance
/// ([`sbd`](crate::stats::sbd)) and each centroid is the shape that
/// correlates best with its members once they are shifted into line
/// ([`shape_extraction`](super::shape_extraction)).
///
/// Every series is standardised to zero mean and unit variance first, so
/// you do not have to. All series must be the same length.
///
/// k-Shape costs `O(n log n)` per comparison against DTW's `O(n²)`, so
/// it scales to long series and large collections. It does not handle
/// stretching: two series that trace one shape at different speeds are
/// better served by [`kmeans`](super::kmeans) with DTW.
///
/// Differences from the reference implementation, all of which lower the
/// final inertia or the running time and none of which change the
/// method:
///
/// - Seeds come from greedy k-means++ on the shape-based distance instead of a
///   random assignment.
/// - The fit returned is the best iteration seen, since k-Shape's
///   inertia can rise between iterations.
/// - Each series is transformed by FFT once, not once per comparison.
/// - The centroid's eigenvector comes from power iteration on the
///   members, so the `m × m` matrix is never built or decomposed.
///
/// ```
/// use gannet::models::clustering::{kshape, KShapeOpts};
///
/// // A bump and a step, each at three positions.
/// let bump = |at: usize| -> Vec<f64> {
///     (0..32).map(|t| if (at..at + 4).contains(&t) { 1.0 } else { 0.0 }).collect()
/// };
/// let step = |at: usize| -> Vec<f64> {
///     (0..32).map(|t| if t >= at { 1.0 } else { 0.0 }).collect()
/// };
/// let series = vec![bump(4), step(10), bump(12), step(14), bump(20), step(18)];
/// let fit = kshape(&series, KShapeOpts::new(2)).unwrap();
/// assert_eq!(fit.labels[0], fit.labels[2]);
/// assert_eq!(fit.labels[1], fit.labels[3]);
/// assert_ne!(fit.labels[0], fit.labels[1]);
/// ```
pub fn kshape<S: AsRef<[f64]> + Sync>(
    series: &[S],
    opts: KShapeOpts,
) -> Result<KShapeFit, ClusteringError> {
    // The Euclidean check is the equal-length check.
    let views = check_collection(series, Metric::Euclidean)?;
    check_k(views.len(), opts.k)?;
    let len = views[0].len();
    let plan = Xcorr::new(len, len);
    let prepared: Vec<Prepared> = views.par_iter().map(|v| plan.prepare(&znorm(v))).collect();
    let mut best: Option<KShapeFit> = None;
    for start in 0..opts.n_init.max(1) {
        let mut rng = Rng::new(opts.seed.wrapping_add(start as u64));
        let fit = run(&prepared, &opts, &plan, &mut rng)?;
        if best.as_ref().is_none_or(|b| fit.inertia < b.inertia) {
            best = Some(fit);
        }
    }
    Ok(best.expect("n_init >= 1"))
}

impl KShapeFit {
    fn prepare_new<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<(Xcorr, Vec<Prepared>, Vec<Prepared>), ClusteringError> {
        let views = check_collection(series, Metric::Sbd)?;
        let len = self.centroids.first().map_or(0, |c| c.len());
        if let Some(v) = views.iter().find(|v| v.len() != len) {
            return Err(DistanceError::LengthMismatch {
                expected: len,
                got: v.len(),
            }
            .into());
        }
        let plan = Xcorr::new(len.max(1), len.max(1));
        let prepared = views.par_iter().map(|v| plan.prepare(&znorm(v))).collect();
        let centroids = self.centroids.iter().map(|c| plan.prepare(c)).collect();
        Ok((plan, prepared, centroids))
    }

    /// The cluster of each new series: the index of its nearest centroid
    /// by shape-based distance. The series are standardised first and
    /// must have the length the model was fitted on.
    pub fn predict<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<usize>, ClusteringError> {
        let (plan, prepared, centroids) = self.prepare_new(series)?;
        if prepared.is_empty() {
            return Ok(Vec::new());
        }
        Ok(assign(&prepared, &centroids, &plan).0)
    }

    /// Shape-based distance from each new series to every centroid, one
    /// row per series and one column per cluster.
    pub fn distances<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<Vec<f64>>, ClusteringError> {
        let (plan, prepared, centroids) = self.prepare_new(series)?;
        Ok(prepared
            .par_iter()
            .map(|x| {
                centroids
                    .iter()
                    .map(|c| 1.0 - plan.max_ncc(c, x).0)
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::evaluation::adjusted_rand_index;
    use super::super::testdata::shapes;
    use super::*;
    use crate::stats::sbd;

    #[test]
    fn recovers_shape_classes_whatever_the_scale_and_level() {
        let (mut series, classes) = shapes(12, 64, 9);
        for (i, s) in series.iter_mut().enumerate() {
            let scale = 1.0 + (i % 5) as f64;
            let level = (i % 3) as f64 * 10.0;
            s.iter_mut().for_each(|v| *v = scale * *v + level);
        }
        let fit = kshape(&series, KShapeOpts::new(3).with_n_init(3)).unwrap();
        let ari = adjusted_rand_index(&fit.labels, &classes).unwrap();
        assert!(ari > 0.9, "ARI {ari}");
        assert_eq!(fit.predict(&series).unwrap(), fit.labels);
    }

    #[test]
    fn inertia_and_distances_agree_with_sbd() {
        let (series, _) = shapes(6, 50, 4);
        let fit = kshape(&series, KShapeOpts::new(3)).unwrap();
        let d = fit.distances(&series).unwrap();
        let mut total = 0.0;
        for (i, s) in series.iter().enumerate() {
            let own = sbd(&znorm(s), &fit.centroids[fit.labels[i]]).unwrap();
            assert!((d[i][fit.labels[i]] - own).abs() < 1e-9);
            assert!(d[i].iter().all(|v| *v >= own - 1e-9));
            total += own;
        }
        assert!((fit.inertia - total).abs() < 1e-8);
        for c in &fit.centroids {
            let mean: f64 = c.iter().sum::<f64>() / c.len() as f64;
            assert!(mean.abs() < 1e-9);
        }
    }

    #[test]
    fn same_seed_same_fit() {
        let (series, _) = shapes(8, 40, 1);
        let opts = KShapeOpts::new(3).with_seed(5);
        let a = kshape(&series, opts).unwrap();
        let b = kshape(&series, opts).unwrap();
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.centroids, b.centroids);
        let many = kshape(&series, opts.with_n_init(4)).unwrap();
        assert!(many.inertia <= a.inertia);
    }

    #[test]
    fn survives_constant_series_and_duplicates() {
        let mut series = vec![vec![3.0; 20]; 4];
        series.push((0..20).map(|t| t as f64).collect());
        series.push((0..20).map(|t| (t as f64 * 0.7).sin()).collect());
        let fit = kshape(&series, KShapeOpts::new(3)).unwrap();
        assert_eq!(fit.labels.len(), 6);
        assert!(fit.inertia.is_finite());
        assert!(fit.centroids.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_bad_input() {
        let ragged = vec![vec![1.0, 2.0, 3.0], vec![1.0, 2.0]];
        assert!(kshape(&ragged, KShapeOpts::new(1)).is_err());
        let series = vec![vec![1.0, 2.0, 4.0], vec![3.0, 1.0, 2.0]];
        assert_eq!(
            kshape(&series, KShapeOpts::new(3)).unwrap_err(),
            ClusteringError::TooFewSeries { n: 2, k: 3 }
        );
        let fit = kshape(&series, KShapeOpts::new(2)).unwrap();
        assert!(fit.predict(&[vec![1.0, 2.0]]).is_err());
    }
}
