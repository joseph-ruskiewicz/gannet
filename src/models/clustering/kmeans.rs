//! k-means for time series, under Euclidean, DTW, or soft-DTW.

use rayon::prelude::*;

use super::barycenters::{dba_refine, mean_of, soft_refine};
use super::rng::Rng;
use super::{check_k, fill_empty, members_of, plus_plus};
use crate::error::{ClusteringError, DistanceError};
use crate::stats::{Metric, check_collection, dtw_sq_bounded, envelope, euclidean_sq, lb_keogh_sq};

/// Options for [`kmeans`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KMeansOpts {
    k: usize,
    metric: Metric,
    max_iter: usize,
    n_init: usize,
    tol: f64,
    seed: u64,
    barycenter_iter: usize,
}

impl KMeansOpts {
    /// `k` clusters with the defaults: Euclidean distance, at most 50
    /// iterations, one start, tolerance `1e-6`, seed `0`, and up to 10
    /// barycenter passes per iteration.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            metric: Metric::Euclidean,
            max_iter: 50,
            n_init: 1,
            tol: 1e-6,
            seed: 0,
            barycenter_iter: 10,
        }
    }
    /// The distance: [`Metric::Euclidean`], [`Metric::Dtw`], or
    /// [`Metric::SoftDtw`]. For [`Metric::Sbd`] use
    /// [`kshape`](super::kshape).
    pub fn with_metric(mut self, value: Metric) -> Self {
        self.metric = value;
        self
    }
    /// Most assign-then-average iterations per start.
    pub fn with_max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Number of random starts. The fit with the lowest inertia is kept.
    /// k-means finds a local optimum, so more starts cost more time and
    /// give a better answer.
    pub fn with_n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Stop once an iteration lowers the inertia by less than this
    /// fraction.
    pub fn with_tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }
    /// Seed for the random starts. The same seed gives the same fit.
    pub fn with_seed(mut self, value: u64) -> Self {
        self.seed = value;
        self
    }
    /// Most DBA passes, or soft-DTW barycenter L-BFGS steps, when
    /// re-averaging a cluster. Each iteration starts from the previous
    /// centroid, so a few passes are enough.
    pub fn with_barycenter_iter(mut self, value: usize) -> Self {
        self.barycenter_iter = value;
        self
    }
    /// Number of clusters.
    pub fn k(&self) -> usize {
        self.k
    }
    /// The distance.
    pub fn metric(&self) -> Metric {
        self.metric
    }
    /// Most iterations per start.
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
    /// Number of random starts.
    pub fn n_init(&self) -> usize {
        self.n_init
    }
    /// The stopping tolerance.
    pub fn tol(&self) -> f64 {
        self.tol
    }
    /// The seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }
    /// Most barycenter passes per iteration.
    pub fn barycenter_iter(&self) -> usize {
        self.barycenter_iter
    }
}

/// A fitted k-means clustering, from [`kmeans`].
#[derive(Debug, Clone)]
pub struct KMeansFit {
    /// The cluster of each input series, in `0..k`.
    pub labels: Vec<usize>,
    /// One centroid per cluster. Under DTW and soft-DTW a centroid's
    /// length is that of the series it grew from, which can differ
    /// between clusters when the inputs differ in length.
    pub centroids: Vec<Vec<f64>>,
    /// Sum over the series of the cost to their centroid: the squared
    /// distance under Euclidean and DTW, the soft-DTW value under
    /// soft-DTW. Lower is tighter.
    pub inertia: f64,
    /// Iterations run by the start that was kept.
    pub n_iter: usize,
    /// Whether that start settled before `max_iter`.
    pub converged: bool,
    /// The distance the model was fitted with.
    pub metric: Metric,
}

/// Assigns each series to its nearest centroid. Returns the labels and
/// each series' cost to its centroid.
///
/// Under DTW the search starts at the series' previous centroid, skips
/// any centroid whose LB_Keogh bound already loses, and abandons a DTW
/// run as soon as it passes the best cost found. None of that changes
/// the answer.
fn assign(
    views: &[&[f64]],
    centroids: &[Vec<f64>],
    metric: Metric,
    previous: Option<&[usize]>,
) -> (Vec<usize>, Vec<f64>) {
    let k = centroids.len();
    let pairs: Vec<(usize, f64)> = match metric {
        Metric::Dtw { window } => {
            let len = views[0].len();
            let uniform =
                views.iter().all(|v| v.len() == len) && centroids.iter().all(|c| c.len() == len);
            let envelopes: Vec<(Vec<f64>, Vec<f64>)> = if uniform {
                let radius = window.unwrap_or(len);
                centroids.iter().map(|c| envelope(c, radius)).collect()
            } else {
                Vec::new()
            };
            views
                .par_iter()
                .enumerate()
                .map(|(i, x)| {
                    let first = previous.map_or(0, |p| p[i]);
                    let mut best = dtw_sq_bounded(x, &centroids[first], window, f64::INFINITY);
                    let mut label = first;
                    for c in (0..k).filter(|&c| c != first) {
                        if uniform {
                            let (upper, lower) = &envelopes[c];
                            if lb_keogh_sq(x, upper, lower, best) >= best {
                                continue;
                            }
                        }
                        let d = dtw_sq_bounded(x, &centroids[c], window, best);
                        if d < best {
                            best = d;
                            label = c;
                        }
                    }
                    (label, best)
                })
                .collect()
        }
        _ => {
            let cost = |x: &[f64], centroid: &[f64]| match metric {
                Metric::Euclidean => euclidean_sq(x, centroid),
                _ => metric.distance_unchecked(x, centroid),
            };
            views
                .par_iter()
                .enumerate()
                .map(|(i, x)| {
                    // Start at the previous centroid so a tie keeps a
                    // series where it was.
                    let first = previous.map_or(0, |p| p[i]);
                    let mut best = cost(x, &centroids[first]);
                    let mut label = first;
                    for c in (0..k).filter(|&c| c != first) {
                        let d = cost(x, &centroids[c]);
                        if d < best {
                            best = d;
                            label = c;
                        }
                    }
                    (label, best)
                })
                .collect()
        }
    };
    pairs.into_iter().unzip()
}

/// k-means++ seeds. Soft-DTW can be negative, so it seeds by DTW.
fn seed(
    views: &[&[f64]],
    k: usize,
    metric: Metric,
    rng: &mut Rng,
) -> Result<Vec<Vec<f64>>, ClusteringError> {
    let (chosen, degenerate) = plus_plus(views.len(), k, rng, |c, nearest| {
        let center = views[c];
        nearest
            .par_iter_mut()
            .zip(views.par_iter())
            .for_each(|(slot, x)| {
                let d = match metric {
                    Metric::Euclidean => euclidean_sq(x, center),
                    Metric::Dtw { window } => dtw_sq_bounded(x, center, window, *slot),
                    _ => dtw_sq_bounded(x, center, None, *slot),
                };
                if d < *slot {
                    *slot = d;
                }
            });
    });
    if degenerate {
        return Err(ClusteringError::TooFewDistinctSeries { k });
    }
    Ok(chosen.into_iter().map(|i| views[i].to_vec()).collect())
}

fn update(
    views: &[&[f64]],
    labels: &[usize],
    centroids: &[Vec<f64>],
    moved: &[(usize, usize)],
    opts: &KMeansOpts,
) -> Vec<Vec<f64>> {
    let groups = members_of(labels, opts.k);
    groups
        .par_iter()
        .enumerate()
        .map(|(c, group)| {
            if let Some(&(_, i)) = moved.iter().find(|&&(cluster, _)| cluster == c) {
                return views[i].to_vec();
            }
            if group.is_empty() {
                return centroids[c].clone();
            }
            let members: Vec<&[f64]> = group.iter().map(|&i| views[i]).collect();
            match opts.metric {
                Metric::Dtw { window } => dba_refine(
                    &members,
                    None,
                    centroids[c].clone(),
                    window,
                    opts.barycenter_iter,
                    1e-5,
                ),
                Metric::SoftDtw { gamma } => soft_refine(
                    &members,
                    None,
                    centroids[c].clone(),
                    gamma,
                    opts.barycenter_iter,
                    1e-4,
                ),
                _ => mean_of(&members, None),
            }
        })
        .collect()
}

fn run(views: &[&[f64]], opts: &KMeansOpts, rng: &mut Rng) -> Result<KMeansFit, ClusteringError> {
    let mut centroids = seed(views, opts.k, opts.metric, rng)?;
    // Under Euclidean distance, unchanged labels mean unchanged means,
    // so the fit is done. Under DTW and soft-DTW a centroid is refined
    // only a few passes per iteration and keeps improving with the
    // labels fixed, so only the inertia can say when to stop.
    let labels_settle = opts.metric == Metric::Euclidean;
    let mut labels: Option<Vec<usize>> = None;
    let mut inertia = f64::INFINITY;
    let mut converged = false;
    let mut n_iter = 0;
    for _ in 0..opts.max_iter {
        n_iter += 1;
        let (mut new_labels, mut costs) = assign(views, &centroids, opts.metric, labels.as_deref());
        let moved = fill_empty(&mut new_labels, &mut costs, opts.k);
        let new_inertia: f64 = costs.iter().sum();
        let settled = moved.is_empty()
            && ((labels_settle && labels.as_ref() == Some(&new_labels))
                || (inertia.is_finite() && inertia - new_inertia <= opts.tol * inertia.abs()));
        labels = Some(new_labels);
        inertia = new_inertia;
        if settled {
            converged = true;
            break;
        }
        centroids = update(
            views,
            labels.as_ref().expect("just set"),
            &centroids,
            &moved,
            opts,
        );
    }
    if !converged {
        // The centroids moved after the last assignment. Bring the
        // labels and inertia back in step with them.
        let (mut final_labels, mut costs) =
            assign(views, &centroids, opts.metric, labels.as_deref());
        let moved = fill_empty(&mut final_labels, &mut costs, opts.k);
        if !moved.is_empty() {
            // A cluster came out empty. Its centroid becomes the series
            // it was given, and the labels are read once more.
            for &(c, i) in &moved {
                centroids[c] = views[i].to_vec();
            }
            (final_labels, costs) = assign(views, &centroids, opts.metric, Some(&final_labels));
        }
        inertia = costs.iter().sum();
        labels = Some(final_labels);
    }
    Ok(KMeansFit {
        labels: labels.unwrap_or_default(),
        centroids,
        inertia,
        n_iter,
        converged,
        metric: opts.metric,
    })
}

/// k-means clustering of time series.
///
/// Starts from `k` seeds chosen by greedy k-means++ (each centre is the
/// best of a few candidates drawn far from the centres so far), then
/// repeats two steps:
/// assign every series to its nearest centroid, and replace every
/// centroid with the average of its series. What "nearest" and "average"
/// mean comes from the metric:
///
/// | Metric | Average | Lengths |
/// | --- | --- | --- |
/// | [`Metric::Euclidean`] | pointwise mean | must agree |
/// | [`Metric::Dtw`] | [`dba`](super::dba) | may differ |
/// | [`Metric::SoftDtw`] | [`soft_dtw_barycenter`](super::soft_dtw_barycenter) | may differ |
///
/// Euclidean k-means is fast and right when the series are already
/// aligned in time. DTW k-means handles series that share a shape but
/// are shifted or stretched, at a much higher cost per comparison. A
/// window (`Metric::Dtw { window: Some(r) }`) cuts that cost and often
/// improves the clusters as well. For shapes that differ only by shift
/// and scale, [`kshape`](super::kshape) is faster than either.
///
/// It stops once an iteration lowers the inertia by less than `tol`,
/// relatively. Under Euclidean distance it also stops as soon as the
/// labels repeat. Under DTW and soft-DTW it does not, because the
/// centroids keep improving for a while after the labels settle.
///
/// The series must include at least `k` distinct ones. Otherwise the
/// result is [`ClusteringError::TooFewDistinctSeries`].
///
/// The work runs in parallel, and the result for a given seed does not
/// depend on the number of threads.
///
/// ```
/// use gannet::models::clustering::{kmeans, KMeansOpts};
///
/// let series = vec![
///     vec![0.0, 0.1, 0.0, 0.1],
///     vec![0.1, 0.0, 0.1, 0.0],
///     vec![5.0, 5.1, 5.0, 5.1],
///     vec![5.1, 5.0, 5.1, 5.0],
/// ];
/// let fit = kmeans(&series, KMeansOpts::new(2)).unwrap();
/// assert_eq!(fit.labels[0], fit.labels[1]);
/// assert_eq!(fit.labels[2], fit.labels[3]);
/// assert_ne!(fit.labels[0], fit.labels[2]);
/// assert!(fit.converged);
/// ```
pub fn kmeans<S: AsRef<[f64]> + Sync>(
    series: &[S],
    opts: KMeansOpts,
) -> Result<KMeansFit, ClusteringError> {
    if opts.metric == Metric::Sbd {
        return Err(ClusteringError::UnsupportedMetric(
            "kmeans does not take the shape-based distance; use kshape",
        ));
    }
    let views = check_collection(series, opts.metric)?;
    check_k(views.len(), opts.k)?;
    let mut best: Option<KMeansFit> = None;
    for start in 0..opts.n_init.max(1) {
        let mut rng = Rng::new(opts.seed.wrapping_add(start as u64));
        let fit = run(&views, &opts, &mut rng)?;
        if best.as_ref().is_none_or(|b| fit.inertia < b.inertia) {
            best = Some(fit);
        }
    }
    Ok(best.expect("n_init >= 1"))
}

impl KMeansFit {
    fn check_new<'a, S: AsRef<[f64]>>(
        &self,
        series: &'a [S],
    ) -> Result<Vec<&'a [f64]>, ClusteringError> {
        let views = check_collection(series, self.metric)?;
        if self.centroids.is_empty() {
            return Err(ClusteringError::InvalidK);
        }
        if self.metric == Metric::Euclidean {
            let expected = self.centroids.first().map_or(0, |c| c.len());
            if let Some(v) = views.iter().find(|v| v.len() != expected) {
                return Err(DistanceError::LengthMismatch {
                    expected,
                    got: v.len(),
                }
                .into());
            }
        }
        Ok(views)
    }

    /// The cluster of each new series: the index of its nearest
    /// centroid.
    ///
    /// Under [`Metric::Euclidean`] the series must have the length the
    /// model was fitted on.
    pub fn predict<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<usize>, ClusteringError> {
        let views = self.check_new(series)?;
        if views.is_empty() {
            return Ok(Vec::new());
        }
        Ok(assign(&views, &self.centroids, self.metric, None).0)
    }

    /// Distance from each new series to every centroid, one row per
    /// series and one column per cluster.
    ///
    /// These are distances, not the squared costs summed in
    /// [`inertia`](Self::inertia). Under soft-DTW they are soft-DTW
    /// values.
    pub fn distances<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<Vec<f64>>, ClusteringError> {
        let views = self.check_new(series)?;
        Ok(views
            .par_iter()
            .map(|x| {
                self.centroids
                    .iter()
                    .map(|c| self.metric.distance_unchecked(x, c))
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
    use crate::stats::dtw_with_window;

    /// Assignment with none of the shortcuts.
    fn assign_plain(
        views: &[&[f64]],
        centroids: &[Vec<f64>],
        window: Option<usize>,
    ) -> (Vec<usize>, Vec<f64>) {
        views
            .iter()
            .map(|x| {
                let mut best = (0, f64::INFINITY);
                for (c, centroid) in centroids.iter().enumerate() {
                    let d = dtw_with_window(x, centroid, window).unwrap().powi(2);
                    if d < best.1 {
                        best = (c, d);
                    }
                }
                best
            })
            .unzip()
    }

    #[test]
    fn pruned_assignment_matches_the_plain_one() {
        let (series, _) = shapes(12, 48, 3);
        let views: Vec<&[f64]> = series.iter().map(|s| s.as_slice()).collect();
        let centroids: Vec<Vec<f64>> = [0, 13, 26, 5].iter().map(|&i| series[i].clone()).collect();
        for window in [None, Some(0), Some(3), Some(10)] {
            let (want_labels, want_costs) = assign_plain(&views, &centroids, window);
            for previous in [None, Some(vec![3usize; views.len()])] {
                let (labels, costs) = assign(
                    &views,
                    &centroids,
                    Metric::Dtw { window },
                    previous.as_deref(),
                );
                for i in 0..views.len() {
                    assert!((costs[i] - want_costs[i]).abs() < 1e-9, "{window:?} {i}");
                    // Labels can only differ on an exact tie.
                    if labels[i] != want_labels[i] {
                        let other = dtw_with_window(views[i], &centroids[labels[i]], window)
                            .unwrap()
                            .powi(2);
                        assert!((other - want_costs[i]).abs() < 1e-9);
                    }
                }
            }
        }
    }

    #[test]
    fn recovers_shape_classes_under_each_metric() {
        let (series, classes) = shapes(10, 40, 11);
        for metric in [
            Metric::Dtw { window: Some(6) },
            Metric::dtw(),
            Metric::SoftDtw { gamma: 0.1 },
        ] {
            let fit = kmeans(
                &series,
                KMeansOpts::new(3).with_metric(metric).with_n_init(3),
            )
            .unwrap();
            let ari = adjusted_rand_index(&fit.labels, &classes).unwrap();
            assert!(ari > 0.9, "{metric:?}: ARI {ari}");
            assert_eq!(fit.predict(&series).unwrap(), fit.labels);
            assert_eq!(fit.centroids.len(), 3);
        }
    }

    #[test]
    fn euclidean_matches_lloyd_on_separated_blobs() {
        let series: Vec<Vec<f64>> = (0..30)
            .map(|i| {
                let level = (i % 3) as f64 * 10.0;
                (0..8)
                    .map(|t| level + ((i * 7 + t * 3) % 5) as f64 * 0.1)
                    .collect()
            })
            .collect();
        let fit = kmeans(&series, KMeansOpts::new(3)).unwrap();
        assert!(fit.converged);
        for i in 0..30 {
            assert_eq!(fit.labels[i], fit.labels[i % 3]);
        }
        // Each centroid is the mean of its members.
        for c in 0..3 {
            let members: Vec<&[f64]> = (0..30)
                .filter(|&i| fit.labels[i] == c)
                .map(|i| series[i].as_slice())
                .collect();
            let mean = mean_of(&members, None);
            for (a, b) in mean.iter().zip(&fit.centroids[c]) {
                assert!((a - b).abs() < 1e-12);
            }
        }
        // Inertia is the summed squared distance to the centroids.
        let want: f64 = (0..30)
            .map(|i| euclidean_sq(&series[i], &fit.centroids[fit.labels[i]]))
            .sum();
        assert!((fit.inertia - want).abs() < 1e-9);
        let d = fit.distances(&series[..2]).unwrap();
        assert_eq!((d.len(), d[0].len()), (2, 3));
    }

    #[test]
    fn same_seed_same_fit_and_more_starts_never_hurt() {
        let (series, _) = shapes(8, 32, 5);
        let opts = KMeansOpts::new(4)
            .with_metric(Metric::Dtw { window: Some(4) })
            .with_seed(42);
        let a = kmeans(&series, opts).unwrap();
        let b = kmeans(&series, opts).unwrap();
        assert_eq!(a.labels, b.labels);
        assert_eq!(a.inertia, b.inertia);
        assert_eq!(a.centroids, b.centroids);
        let many = kmeans(&series, opts.with_n_init(5)).unwrap();
        assert!(many.inertia <= a.inertia);
    }

    #[test]
    fn handles_unequal_lengths_under_dtw() {
        let (mut series, classes) = shapes(6, 40, 2);
        for (i, s) in series.iter_mut().enumerate() {
            s.truncate(40 - (i % 4));
        }
        let fit = kmeans(
            &series,
            KMeansOpts::new(3).with_metric(Metric::dtw()).with_n_init(3),
        )
        .unwrap();
        assert!(adjusted_rand_index(&fit.labels, &classes).unwrap() > 0.8);
        assert!(kmeans(&series, KMeansOpts::new(3)).is_err());
    }

    #[test]
    fn k_equal_to_n_gives_every_series_its_own_cluster() {
        let series: Vec<Vec<f64>> = (0..5).map(|i| vec![i as f64, 2.0 * i as f64]).collect();
        let fit = kmeans(&series, KMeansOpts::new(5)).unwrap();
        let mut labels = fit.labels.clone();
        labels.sort_unstable();
        assert_eq!(labels, vec![0, 1, 2, 3, 4]);
        assert_eq!(fit.inertia, 0.0);
    }

    #[test]
    fn too_few_distinct_series_is_an_error() {
        let series = vec![vec![1.0, 2.0, 3.0]; 5];
        for metric in [Metric::Euclidean, Metric::dtw()] {
            assert_eq!(
                kmeans(&series, KMeansOpts::new(3).with_metric(metric)).unwrap_err(),
                ClusteringError::TooFewDistinctSeries { k: 3 }
            );
            assert!(kmeans(&series, KMeansOpts::new(1).with_metric(metric)).is_ok());
        }
    }

    #[test]
    fn rejects_bad_input() {
        let series = vec![vec![1.0, 2.0], vec![2.0, 3.0]];
        assert_eq!(
            kmeans(&series, KMeansOpts::new(0)).unwrap_err(),
            ClusteringError::InvalidK
        );
        assert_eq!(
            kmeans(&series, KMeansOpts::new(3)).unwrap_err(),
            ClusteringError::TooFewSeries { n: 2, k: 3 }
        );
        assert!(matches!(
            kmeans(&series, KMeansOpts::new(2).with_metric(Metric::Sbd)).unwrap_err(),
            ClusteringError::UnsupportedMetric(_)
        ));
        assert!(
            kmeans(
                &series,
                KMeansOpts::new(2).with_metric(Metric::SoftDtw { gamma: 0.0 })
            )
            .is_err()
        );
        assert!(kmeans(&[vec![f64::NAN], vec![1.0]], KMeansOpts::new(1)).is_err());
        let fit = kmeans(&series, KMeansOpts::new(2)).unwrap();
        assert!(fit.predict(&[vec![1.0]]).is_err());
        assert!(fit.predict(&Vec::<Vec<f64>>::new()).unwrap().is_empty());
    }

    #[test]
    fn rejects_overflowing_values_and_empty_hand_built_fits() {
        let series = vec![
            vec![0.0, 0.0],
            vec![1e200, 1e200],
            vec![-1e200, -1e200],
            vec![1.0, 1.0],
        ];
        assert_eq!(
            kmeans(&series, KMeansOpts::new(2)).unwrap_err(),
            ClusteringError::Distance(DistanceError::TooLarge)
        );
        let fit = KMeansFit {
            labels: vec![],
            centroids: vec![],
            inertia: 0.0,
            n_iter: 0,
            converged: true,
            metric: Metric::Euclidean,
        };
        assert_eq!(
            fit.predict(&[vec![1.0]]).unwrap_err(),
            ClusteringError::InvalidK
        );
    }
}
