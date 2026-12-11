//! Scores for a clustering: the silhouette, which needs no ground
//! truth, and the adjusted Rand index, which compares two labelings.

use crate::error::ClusteringError;

/// Renumbers labels to `0..k` in order of first appearance, so tables
/// are sized by the number of clusters and not by the largest label.
fn compact(labels: &[usize]) -> (Vec<usize>, usize) {
    let mut seen = std::collections::HashMap::new();
    let out = labels
        .iter()
        .map(|&l| {
            let next = seen.len();
            *seen.entry(l).or_insert(next)
        })
        .collect();
    (out, seen.len())
}

fn check_matrix(dist: &[Vec<f64>]) -> Result<(), ClusteringError> {
    let n = dist.len();
    for row in dist {
        if row.len() != n || row.iter().any(|d| !d.is_finite() || *d < 0.0) {
            return Err(ClusteringError::InvalidMatrix);
        }
    }
    Ok(())
}

/// Silhouette of every series.
///
/// For one series, `a` is its mean distance to the rest of its own
/// cluster and `b` its mean distance to the nearest other cluster. The
/// silhouette is `(b − a) / max(a, b)`: near `1` when the series sits
/// well inside its cluster, near `0` on a boundary, negative when
/// another cluster is closer. A series alone in its cluster scores `0`.
///
/// `dist` is a square distance matrix, as from
/// [`pairwise_distances`](crate::stats::pairwise_distances), and
/// `labels` gives the cluster of each row. At least two clusters are
/// needed.
pub fn silhouette_samples(
    dist: &[Vec<f64>],
    labels: &[usize],
) -> Result<Vec<f64>, ClusteringError> {
    check_matrix(dist)?;
    let n = dist.len();
    if labels.len() != n {
        return Err(ClusteringError::InvalidLabels(
            "labels and distance matrix differ in length",
        ));
    }
    let (labels, k) = compact(labels);
    let mut sizes = vec![0usize; k];
    for &l in &labels {
        sizes[l] += 1;
    }
    if sizes.iter().filter(|&&s| s > 0).count() < 2 {
        return Err(ClusteringError::InvalidLabels(
            "the silhouette needs at least two clusters",
        ));
    }
    let mut out = Vec::with_capacity(n);
    let mut sums = vec![0.0; k];
    for i in 0..n {
        sums.iter_mut().for_each(|s| *s = 0.0);
        for (j, &d) in dist[i].iter().enumerate() {
            if j != i {
                sums[labels[j]] += d;
            }
        }
        let own = labels[i];
        if sizes[own] == 1 {
            out.push(0.0);
            continue;
        }
        let a = sums[own] / (sizes[own] - 1) as f64;
        let b = (0..k)
            .filter(|&c| c != own && sizes[c] > 0)
            .map(|c| sums[c] / sizes[c] as f64)
            .fold(f64::INFINITY, f64::min);
        let denom = a.max(b);
        out.push(if denom > 0.0 { (b - a) / denom } else { 0.0 });
    }
    Ok(out)
}

/// Mean silhouette over all series, a single score for a clustering.
///
/// Higher is better, with `1` the ceiling. Fit several values of `k`
/// and keep the one that scores highest.
///
/// ```
/// use gannet::models::clustering::silhouette_score;
/// use gannet::stats::{pairwise_distances, Metric};
///
/// let series = vec![
///     vec![0.0, 0.1, 0.0],
///     vec![0.1, 0.0, 0.1],
///     vec![5.0, 5.1, 5.0],
///     vec![5.1, 5.0, 5.1],
/// ];
/// let dist = pairwise_distances(&series, Metric::Euclidean).unwrap();
/// let good = silhouette_score(&dist, &[0, 0, 1, 1]).unwrap();
/// let bad = silhouette_score(&dist, &[0, 1, 0, 1]).unwrap();
/// assert!(good > 0.9 && bad < 0.0);
/// ```
pub fn silhouette_score(dist: &[Vec<f64>], labels: &[usize]) -> Result<f64, ClusteringError> {
    let s = silhouette_samples(dist, labels)?;
    Ok(s.iter().sum::<f64>() / s.len() as f64)
}

/// Adjusted Rand index between two labelings of the same series.
///
/// It counts the pairs of series that the two labelings treat the same
/// way (together in both, or apart in both) and corrects for chance.
/// `1` means the labelings agree up to renaming the clusters, and values
/// near `0` are what random labels give. Use it to score a clustering
/// against known classes.
///
/// ```
/// use gannet::models::clustering::adjusted_rand_index;
///
/// // The same grouping under different names.
/// let ari = adjusted_rand_index(&[0, 0, 1, 1, 2], &[2, 2, 0, 0, 1]).unwrap();
/// assert!((ari - 1.0).abs() < 1e-12);
/// ```
pub fn adjusted_rand_index(a: &[usize], b: &[usize]) -> Result<f64, ClusteringError> {
    if a.len() != b.len() {
        return Err(ClusteringError::InvalidLabels(
            "the two labelings differ in length",
        ));
    }
    let n = a.len();
    if n < 2 {
        return Ok(1.0);
    }
    let (a, ka) = compact(a);
    let (b, kb) = compact(b);
    let mut table = vec![0u64; ka * kb];
    let mut rows = vec![0u64; ka];
    let mut cols = vec![0u64; kb];
    for (&x, &y) in a.iter().zip(&b) {
        table[x * kb + y] += 1;
        rows[x] += 1;
        cols[y] += 1;
    }
    let pairs = |c: u64| (c * c.saturating_sub(1) / 2) as f64;
    let index: f64 = table.iter().map(|&c| pairs(c)).sum();
    let sum_rows: f64 = rows.iter().map(|&c| pairs(c)).sum();
    let sum_cols: f64 = cols.iter().map(|&c| pairs(c)).sum();
    let total = pairs(n as u64);
    let expected = sum_rows * sum_cols / total;
    let max_index = 0.5 * (sum_rows + sum_cols);
    if (max_index - expected).abs() < f64::EPSILON {
        // Both labelings put everything in one cluster, or every series
        // in its own.
        return Ok(1.0);
    }
    Ok((index - expected) / (max_index - expected))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjusted_rand_matches_sklearn() {
        // sklearn.metrics.adjusted_rand_score reference values.
        let ari = adjusted_rand_index(&[0, 0, 1, 2], &[0, 0, 1, 1]).unwrap();
        assert!((ari - 0.5714285714285714).abs() < 1e-12);
        let ari = adjusted_rand_index(&[0, 0, 1, 1], &[0, 1, 0, 1]).unwrap();
        assert!((ari + 0.5).abs() < 1e-12);
        assert_eq!(adjusted_rand_index(&[0, 0, 0], &[0, 0, 0]).unwrap(), 1.0);
        assert!(adjusted_rand_index(&[0], &[0, 1]).is_err());
        // Labels need not be small or contiguous.
        let big = usize::MAX;
        assert_eq!(
            adjusted_rand_index(&[big, big, 7], &[0, 0, 1]).unwrap(),
            1.0
        );
    }

    #[test]
    fn silhouette_matches_sklearn() {
        // sklearn.metrics.silhouette_samples on points 0, 1, 10, 11, 12
        // on a line with labels [0, 0, 1, 1, 1].
        let x = [0.0_f64, 1.0, 10.0, 11.0, 12.0];
        let dist: Vec<Vec<f64>> = x
            .iter()
            .map(|a| x.iter().map(|b| (a - b).abs()).collect())
            .collect();
        let s = silhouette_samples(&dist, &[0, 0, 1, 1, 1]).unwrap();
        let want = [
            1.0 - 1.0 / 11.0,
            1.0 - 1.0 / 10.0,
            1.0 - 1.5 / 9.5,
            1.0 - 1.0 / 10.5,
            1.0 - 1.5 / 11.5,
        ];
        for (got, want) in s.iter().zip(want) {
            assert!((got - want).abs() < 1e-12);
        }
        assert!(silhouette_score(&dist, &[0, 0, 0, 0, 0]).is_err());
        assert_eq!(silhouette_samples(&dist, &[0, 0, 1, 1, 2]).unwrap()[4], 0.0);
        assert!(silhouette_score(&[vec![0.0, 1.0]], &[0]).is_err());
    }
}
