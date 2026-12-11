//! k-medoids (PAM): clusters around actual series, under any distance.

use rayon::prelude::*;

use super::rng::Rng;
use super::{check_k, plus_plus};
use crate::error::{ClusteringError, DistanceError};
use crate::stats::{check_collection, pairwise_unchecked, Metric};

/// How [`kmedoids`] picks the medoids it starts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KMedoidsInit {
    /// PAM's BUILD step for the first start: greedy, deterministic, and
    /// usually close to the final answer. It costs about `k` passes
    /// over the distance matrix. Later starts use greedy k-means++.
    #[default]
    Build,
    /// `k` distinct series drawn uniformly at random, for every start.
    /// Costs nothing up front, so a fit is faster on a large matrix,
    /// but the result depends on the seed and one start can end worse
    /// than BUILD would.
    Random,
}

/// Options for [`kmedoids`] and [`kmedoids_precomputed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KMedoidsOpts {
    k: usize,
    metric: Metric,
    max_iter: usize,
    n_init: usize,
    seed: u64,
    init: KMedoidsInit,
}

impl KMedoidsOpts {
    /// `k` clusters with the defaults: unconstrained DTW, at most 100
    /// swaps, one start, seed `0`, BUILD initialisation.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            metric: Metric::dtw(),
            max_iter: 100,
            n_init: 1,
            seed: 0,
            init: KMedoidsInit::Build,
        }
    }
    /// How the starting medoids are picked. See [`KMedoidsInit`].
    pub fn with_init(mut self, value: KMedoidsInit) -> Self {
        self.init = value;
        self
    }
    /// The distance. Any [`Metric`] works. Ignored by
    /// [`kmedoids_precomputed`].
    pub fn with_metric(mut self, value: Metric) -> Self {
        self.metric = value;
        self
    }
    /// Most medoid swaps per start.
    pub fn with_max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// Number of starts. Under [`KMedoidsInit::Build`] the first uses
    /// PAM's deterministic BUILD step and the rest use greedy k-means++
    /// seeds. Under [`KMedoidsInit::Random`] every start is a uniform
    /// draw. The fit with the lowest inertia is kept.
    pub fn with_n_init(mut self, value: usize) -> Self {
        self.n_init = value;
        self
    }
    /// Seed for the random starts. Under [`KMedoidsInit::Build`] the
    /// first start is deterministic, so the seed only matters when
    /// `n_init` is above 1.
    pub fn with_seed(mut self, value: u64) -> Self {
        self.seed = value;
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
    /// Most swaps per start.
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
    /// Number of starts.
    pub fn n_init(&self) -> usize {
        self.n_init
    }
    /// The seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }
    /// How the starting medoids are picked.
    pub fn init(&self) -> KMedoidsInit {
        self.init
    }
}

/// `k` distinct indices below `n`, uniformly at random.
fn sample_distinct(n: usize, k: usize, rng: &mut Rng) -> Vec<usize> {
    let mut pool: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = i + rng.below(n - i);
        pool.swap(i, j);
    }
    pool.truncate(k);
    pool
}

/// A k-medoids clustering of a distance matrix, from
/// [`kmedoids_precomputed`].
#[derive(Debug, Clone, PartialEq)]
pub struct KMedoidsAssignment {
    /// The cluster of each row, in `0..k`.
    pub labels: Vec<usize>,
    /// The row index of each cluster's medoid.
    pub medoids: Vec<usize>,
    /// Sum over the rows of the distance to their medoid.
    pub inertia: f64,
    /// Swaps made by the start that was kept.
    pub n_iter: usize,
    /// Whether that start reached a point where no swap helps.
    pub converged: bool,
}

/// A fitted k-medoids clustering, from [`kmedoids`].
#[derive(Debug, Clone)]
pub struct KMedoidsFit {
    /// The cluster of each input series, in `0..k`.
    pub labels: Vec<usize>,
    /// Index into the input of each cluster's medoid.
    pub medoid_indices: Vec<usize>,
    /// A copy of each medoid series.
    pub medoids: Vec<Vec<f64>>,
    /// Sum over the series of the distance to their medoid. Under
    /// soft-DTW, distances are shifted so the smallest is zero.
    pub inertia: f64,
    /// Swaps made by the start that was kept.
    pub n_iter: usize,
    /// Whether that start reached a point where no swap helps.
    pub converged: bool,
    /// The distance the model was fitted with.
    pub metric: Metric,
}

/// Nearest and second-nearest medoid of every row.
struct Nearest {
    /// Position in the medoid list of the nearest medoid.
    slot: Vec<usize>,
    near: Vec<f64>,
    second: Vec<f64>,
}

fn nearest(dist: &[Vec<f64>], medoids: &[usize]) -> Nearest {
    let n = dist.len();
    let mut out = Nearest {
        slot: vec![0; n],
        near: vec![f64::INFINITY; n],
        second: vec![f64::INFINITY; n],
    };
    for o in 0..n {
        for (s, &m) in medoids.iter().enumerate() {
            let d = dist[o][m];
            if d < out.near[o] {
                out.second[o] = out.near[o];
                out.near[o] = d;
                out.slot[o] = s;
            } else if d < out.second[o] {
                out.second[o] = d;
            }
        }
    }
    out
}

/// PAM's BUILD: the most central row first, then whichever row lowers
/// the total cost most, `k` times.
fn build(dist: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = dist.len();
    let first = (0..n)
        .into_par_iter()
        .map(|c| (dist[c].iter().sum::<f64>(), c))
        .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
        .map_or(0, |(_, c)| c);
    let mut medoids = vec![first];
    let mut near: Vec<f64> = dist[first].clone();
    let mut taken = vec![false; n];
    taken[first] = true;
    while medoids.len() < k {
        let pick = (0..n)
            .into_par_iter()
            .filter(|&c| !taken[c])
            .map(|c| {
                // The matrix is symmetric, so read along the row.
                let gain: f64 = near
                    .iter()
                    .zip(&dist[c])
                    .map(|(near, d)| (near - d).max(0.0))
                    .sum();
                (gain, c)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)))
            .map(|(_, c)| c)
            .expect("k <= n leaves an untaken row");
        taken[pick] = true;
        medoids.push(pick);
        for (near, d) in near.iter_mut().zip(&dist[pick]) {
            *near = near.min(*d);
        }
    }
    medoids
}

/// PAM's SWAP, done eagerly as in FasterPAM (Schubert and Rousseeuw,
/// 2021).
///
/// For a candidate row `h`, one pass over the rows gives the change in
/// total cost of exchanging `h` with each of the `k` medoids at once:
/// `shared` is what `h` gains by drawing rows away from their medoids,
/// and `own[s]` corrects for the rows that lose medoid `s`. Classic PAM
/// scores every candidate and then makes the single best exchange.
/// Here each candidate is exchanged as soon as it helps, which reaches
/// a local optimum of the same kind in a handful of sweeps instead of
/// one sweep per exchange.
fn swap(dist: &[Vec<f64>], mut medoids: Vec<usize>, max_iter: usize) -> KMedoidsAssignment {
    let n = dist.len();
    let k = medoids.len();
    let mut is_medoid = vec![false; n];
    for &m in &medoids {
        is_medoid[m] = true;
    }
    let mut state = nearest(dist, &medoids);
    let mut total: f64 = state.near.iter().sum();
    let mut n_iter = 0;
    let mut converged = k == n;
    let mut own = vec![0.0; k];
    // Candidates seen since the last exchange. A full round with none
    // means no exchange helps.
    let mut quiet = 0;
    let mut h = 0;
    while !converged && n_iter < max_iter {
        if !is_medoid[h] {
            let column = &dist[h];
            let mut shared = 0.0;
            own.iter_mut().for_each(|v| *v = 0.0);
            for o in 0..n {
                // The matrix is symmetric, so read along the row.
                let d = column[o];
                let near = state.near[o];
                if d < near {
                    shared += d - near;
                } else {
                    let second = state.second[o];
                    own[state.slot[o]] += d.min(second) - near;
                }
            }
            let (slot, delta) = own
                .iter()
                .enumerate()
                .map(|(s, v)| (s, shared + v))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("k >= 1");
            if delta < -1e-12 * total.max(1.0) {
                is_medoid[medoids[slot]] = false;
                is_medoid[h] = true;
                medoids[slot] = h;
                state = nearest(dist, &medoids);
                total = state.near.iter().sum();
                n_iter += 1;
                quiet = 0;
            }
        }
        quiet += 1;
        if quiet >= n {
            converged = true;
        }
        h = (h + 1) % n;
    }
    // A medoid always belongs to its own cluster, also when a duplicate
    // row ties with it.
    for (s, &m) in medoids.iter().enumerate() {
        state.slot[m] = s;
        state.near[m] = 0.0;
    }
    KMedoidsAssignment {
        inertia: state.near.iter().sum(),
        labels: state.slot,
        medoids,
        n_iter,
        converged,
    }
}

fn solve(dist: &[Vec<f64>], opts: &KMedoidsOpts) -> KMedoidsAssignment {
    let n = dist.len();
    let mut best: Option<KMedoidsAssignment> = None;
    for start in 0..opts.n_init.max(1) {
        let mut rng = Rng::new(opts.seed.wrapping_add(start as u64));
        let seeds = if opts.init == KMedoidsInit::Random {
            sample_distinct(n, opts.k, &mut rng)
        } else if start == 0 {
            build(dist, opts.k)
        } else {
            plus_plus(n, opts.k, &mut rng, |c, nearest| {
                for (slot, d) in nearest.iter_mut().zip(&dist[c]) {
                    if d * d < *slot {
                        *slot = d * d;
                    }
                }
            })
            .0
        };
        let fit = swap(dist, seeds, opts.max_iter);
        if best.as_ref().is_none_or(|b| fit.inertia < b.inertia) {
            best = Some(fit);
        }
    }
    best.expect("n_init >= 1")
}

/// k-medoids on a distance matrix you already have.
///
/// `dist` must be square and symmetric, with finite non-negative
/// entries and zeros on the diagonal. The metric in `opts` is not used.
///
/// See [`kmedoids`] for the method.
///
/// ```
/// use gannet::models::clustering::{kmedoids_precomputed, KMedoidsOpts};
///
/// let points = [0.0_f64, 1.0, 2.0, 10.0, 11.0, 12.0];
/// let dist: Vec<Vec<f64>> = points
///     .iter()
///     .map(|a| points.iter().map(|b| (a - b).abs()).collect())
///     .collect();
/// let fit = kmedoids_precomputed(&dist, KMedoidsOpts::new(2)).unwrap();
/// let mut medoids = fit.medoids.clone();
/// medoids.sort_unstable();
/// assert_eq!(medoids, vec![1, 4]);
/// assert_eq!(fit.inertia, 4.0);
/// ```
pub fn kmedoids_precomputed(
    dist: &[Vec<f64>],
    opts: KMedoidsOpts,
) -> Result<KMedoidsAssignment, ClusteringError> {
    let n = dist.len();
    for row in dist {
        if row.len() != n || row.iter().any(|d| !d.is_finite() || *d < 0.0) {
            return Err(ClusteringError::InvalidMatrix);
        }
    }
    for i in 0..n {
        if dist[i][i] != 0.0 {
            return Err(ClusteringError::InvalidMatrix);
        }
        for j in 0..i {
            let (a, b) = (dist[i][j], dist[j][i]);
            if (a - b).abs() > 1e-9 * a.abs().max(b.abs()).max(1.0) {
                return Err(ClusteringError::InvalidMatrix);
            }
        }
    }
    check_k(n, opts.k)?;
    Ok(solve(dist, &opts))
}

/// k-medoids clustering by PAM.
///
/// Like k-means, but each cluster's centre is one of the input series,
/// its medoid: the member with the smallest total distance to the rest.
/// That has three consequences. Any distance works, including ones with
/// no notion of an average. The centres are real, readable series. And
/// outliers pull the centres less than they pull a mean.
///
/// The cost is the full matrix of pairwise distances, computed once in
/// parallel: `n·(n − 1) / 2` distance evaluations and `O(n²)` memory.
/// After that the search does not touch the series again.
///
/// The search is PAM (Kaufman and Rousseeuw, 1990): BUILD picks starting
/// medoids greedily, then SWAP exchanges a medoid for a non-medoid
/// whenever that lowers the total distance, until no exchange helps.
/// The exchanges are made eagerly, as in FasterPAM (Schubert and
/// Rousseeuw, 2021): one `O(n)` pass scores a candidate against all `k`
/// medoids, and it is swapped in as soon as it helps. The result is a
/// true local optimum of the k-medoids cost, where no single exchange
/// lowers it, which the cheaper "assign then re-pick" scheme does not
/// guarantee.
///
/// ```
/// use gannet::models::clustering::{kmedoids, KMedoidsOpts};
/// use gannet::stats::Metric;
///
/// let rise = |n: usize| -> Vec<f64> { (0..n).map(|t| t as f64 / n as f64).collect() };
/// let fall = |n: usize| -> Vec<f64> { (0..n).map(|t| 1.0 - t as f64 / n as f64).collect() };
/// let series = vec![rise(10), fall(10), rise(14), fall(14), rise(18), fall(18)];
/// let fit = kmedoids(&series, KMedoidsOpts::new(2).with_metric(Metric::dtw())).unwrap();
/// assert_eq!(fit.labels[0], fit.labels[2]);
/// assert_ne!(fit.labels[0], fit.labels[1]);
/// // The centres are input series.
/// assert_eq!(fit.medoids[0], series[fit.medoid_indices[0]]);
/// ```
pub fn kmedoids<S: AsRef<[f64]> + Sync>(
    series: &[S],
    opts: KMedoidsOpts,
) -> Result<KMedoidsFit, ClusteringError> {
    let views = check_collection(series, opts.metric)?;
    check_k(views.len(), opts.k)?;
    let mut dist = pairwise_unchecked(&views, opts.metric);
    if matches!(opts.metric, Metric::SoftDtw { .. }) {
        // Soft-DTW can be negative. PAM only compares sums of the same
        // number of terms, so a shift leaves the answer unchanged.
        let low = dist
            .iter()
            .flatten()
            .cloned()
            .fold(f64::INFINITY, f64::min)
            .min(0.0);
        for (i, row) in dist.iter_mut().enumerate() {
            for (j, d) in row.iter_mut().enumerate() {
                *d = if i == j { 0.0 } else { *d - low };
            }
        }
    }
    let fit = solve(&dist, &opts);
    Ok(KMedoidsFit {
        medoids: fit.medoids.iter().map(|&i| views[i].to_vec()).collect(),
        labels: fit.labels,
        medoid_indices: fit.medoids,
        inertia: fit.inertia,
        n_iter: fit.n_iter,
        converged: fit.converged,
        metric: opts.metric,
    })
}

impl KMedoidsFit {
    /// Distance from each new series to every medoid, one row per series
    /// and one column per cluster.
    pub fn distances<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<Vec<f64>>, ClusteringError> {
        let views = check_collection(series, self.metric)?;
        if self.metric == Metric::Euclidean {
            let expected = self.medoids.first().map_or(0, |c| c.len());
            if let Some(v) = views.iter().find(|v| v.len() != expected) {
                return Err(DistanceError::LengthMismatch {
                    expected,
                    got: v.len(),
                }
                .into());
            }
        }
        Ok(crate::stats::cross_distances(
            &views,
            &self.medoids,
            self.metric,
        )?)
    }

    /// The cluster of each new series: the index of its nearest medoid.
    pub fn predict<S: AsRef<[f64]> + Sync>(
        &self,
        series: &[S],
    ) -> Result<Vec<usize>, ClusteringError> {
        Ok(self
            .distances(series)?
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(c, _)| c)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::super::evaluation::adjusted_rand_index;
    use super::super::testdata::shapes;
    use super::*;
    use crate::stats::pairwise_distances;

    fn cost(dist: &[Vec<f64>], medoids: &[usize]) -> f64 {
        (0..dist.len())
            .map(|o| {
                medoids
                    .iter()
                    .map(|&m| dist[o][m])
                    .fold(f64::INFINITY, f64::min)
            })
            .sum()
    }

    /// Best medoid set by trying them all.
    fn exhaustive(dist: &[Vec<f64>], k: usize) -> f64 {
        fn go(dist: &[Vec<f64>], k: usize, from: usize, cur: &mut Vec<usize>, best: &mut f64) {
            if cur.len() == k {
                *best = best.min(cost(dist, cur));
                return;
            }
            for i in from..dist.len() {
                cur.push(i);
                go(dist, k, i + 1, cur, best);
                cur.pop();
            }
        }
        let mut best = f64::INFINITY;
        go(dist, k, 0, &mut Vec::new(), &mut best);
        best
    }

    #[test]
    fn swap_deltas_reach_a_true_local_optimum() {
        let (series, _) = shapes(5, 24, 8);
        let dist = pairwise_distances(&series, Metric::dtw()).unwrap();
        for k in 1..=4 {
            let fit = kmedoids_precomputed(&dist, KMedoidsOpts::new(k)).unwrap();
            assert!(fit.converged);
            assert!((fit.inertia - cost(&dist, &fit.medoids)).abs() < 1e-9);
            // No single swap improves it.
            for s in 0..k {
                for h in 0..dist.len() {
                    if fit.medoids.contains(&h) {
                        continue;
                    }
                    let mut trial = fit.medoids.clone();
                    trial[s] = h;
                    assert!(cost(&dist, &trial) >= fit.inertia - 1e-9);
                }
            }
            // Labels point at the nearest medoid.
            for o in 0..dist.len() {
                let d = dist[o][fit.medoids[fit.labels[o]]];
                assert!(fit.medoids.iter().all(|&m| dist[o][m] >= d - 1e-12));
            }
        }
    }

    #[test]
    fn finds_the_global_optimum_on_a_small_problem() {
        let (series, _) = shapes(4, 20, 21);
        let dist = pairwise_distances(&series, Metric::Dtw { window: Some(3) }).unwrap();
        let fit = kmedoids_precomputed(&dist, KMedoidsOpts::new(3).with_n_init(4)).unwrap();
        assert!((fit.inertia - exhaustive(&dist, 3)).abs() < 1e-9);
    }

    #[test]
    fn recovers_shape_classes_under_each_metric() {
        let (series, classes) = shapes(8, 40, 13);
        for metric in [
            Metric::dtw(),
            Metric::Sbd,
            Metric::SoftDtw { gamma: 0.1 },
            Metric::Dtw { window: Some(5) },
        ] {
            let fit = kmedoids(&series, KMedoidsOpts::new(3).with_metric(metric)).unwrap();
            let ari = adjusted_rand_index(&fit.labels, &classes).unwrap();
            assert!(ari > 0.9, "{metric:?}: ARI {ari}");
            assert_eq!(fit.predict(&series).unwrap(), fit.labels, "{metric:?}");
            for (c, &m) in fit.medoid_indices.iter().enumerate() {
                assert_eq!(fit.labels[m], c);
                assert_eq!(fit.medoids[c], series[m]);
            }
        }
    }

    #[test]
    fn duplicates_and_k_equal_to_n() {
        let series = vec![vec![1.0, 2.0, 3.0]; 4];
        let fit = kmedoids(&series, KMedoidsOpts::new(4)).unwrap();
        let mut labels = fit.labels.clone();
        labels.sort_unstable();
        assert_eq!(labels, vec![0, 1, 2, 3]);
        assert_eq!(fit.inertia, 0.0);
    }

    #[test]
    fn rejects_bad_input() {
        assert_eq!(
            kmedoids_precomputed(&[vec![0.0, 1.0]], KMedoidsOpts::new(1)).unwrap_err(),
            ClusteringError::InvalidMatrix
        );
        assert_eq!(
            kmedoids_precomputed(&[vec![0.0, -1.0], vec![-1.0, 0.0]], KMedoidsOpts::new(1))
                .unwrap_err(),
            ClusteringError::InvalidMatrix
        );
        assert_eq!(
            kmedoids_precomputed(&[vec![0.0, 1.0], vec![2.0, 0.0]], KMedoidsOpts::new(1))
                .unwrap_err(),
            ClusteringError::InvalidMatrix
        );
        let series = vec![vec![1.0, 2.0], vec![2.0, 3.0]];
        assert_eq!(
            kmedoids(&series, KMedoidsOpts::new(3)).unwrap_err(),
            ClusteringError::TooFewSeries { n: 2, k: 3 }
        );
    }

    #[test]
    fn rejects_a_non_zero_diagonal() {
        let dist = vec![
            vec![5.0, 1.0, 9.0],
            vec![1.0, 5.0, 9.0],
            vec![9.0, 9.0, 5.0],
        ];
        assert_eq!(
            kmedoids_precomputed(&dist, KMedoidsOpts::new(2)).unwrap_err(),
            ClusteringError::InvalidMatrix
        );
    }

    #[test]
    fn random_init_reaches_a_local_optimum_and_follows_the_seed() {
        let (series, _) = shapes(8, 24, 3);
        let dist = pairwise_unchecked(
            &series.iter().map(|s| s.as_slice()).collect::<Vec<_>>(),
            Metric::dtw(),
        );
        let built = kmedoids_precomputed(&dist, KMedoidsOpts::new(3)).unwrap();
        let opts = KMedoidsOpts::new(3).with_init(KMedoidsInit::Random);
        let a = kmedoids_precomputed(&dist, opts.with_seed(5)).unwrap();
        let b = kmedoids_precomputed(&dist, opts.with_seed(5)).unwrap();
        assert_eq!(a, b);
        assert!(a.converged);
        let mut sorted = a.medoids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 3);
        let best = kmedoids_precomputed(&dist, opts.with_n_init(10)).unwrap();
        assert!(best.inertia <= a.inertia);
        assert!(best.inertia <= built.inertia * 1.05);
        // k = n leaves one choice.
        let all = kmedoids_precomputed(
            &dist,
            KMedoidsOpts::new(dist.len()).with_init(KMedoidsInit::Random),
        )
        .unwrap();
        assert_eq!(all.inertia, 0.0);
    }
}
