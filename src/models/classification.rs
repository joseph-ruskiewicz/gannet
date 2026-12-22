//! Classification and nearest-neighbor regression for univariate time series.
#[cfg(feature = "catch22")]
mod forest;
mod rocket;
#[cfg(feature = "catch22")]
pub use forest::Catch22Classifier;
pub use rocket::MiniRocketClassifier;

fn class_labels(n: usize, labels: &[usize]) -> Result<Vec<usize>, String> {
    if n == 0 || labels.len() != n {
        return Err("need nonempty training data and one label per training row".into());
    }
    let mut classes = labels.to_vec();
    classes.sort_unstable();
    classes.dedup();
    Ok(classes)
}

fn winner(classes: &[usize], scores: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    classes[best]
}

use crate::stats::dtw_sq_bounded;

/// DTW nearest neighbors with uniform or inverse-distance votes.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DtwKnn {
    neighbors: Neighbors,
    labels: Vec<usize>,
    classes: Vec<usize>,
}

impl DtwKnn {
    /// Store the training series. Labels need not be consecutive.
    pub fn fit(
        x: &[&[f64]],
        labels: &[usize],
        k: usize,
        window: Option<usize>,
        weighted: bool,
    ) -> Result<Self, String> {
        if x.len() != labels.len() {
            return Err("need one label per training row".into());
        }
        let neighbors = Neighbors::new(x, k, window, weighted)?;
        let mut classes = labels.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let labels = labels
            .iter()
            .map(|l| classes.binary_search(l).unwrap())
            .collect();
        Ok(Self {
            neighbors,
            labels,
            classes,
        })
    }
    /// Class order for vote probabilities.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    /// Normalized votes. Exact matches take all weight with distance weighting.
    pub fn predict_proba(&self, q: &[f64]) -> Result<Vec<f64>, String> {
        let mut votes = vec![0.; self.classes.len()];
        for (i, weight) in self.neighbors.weights(q)? {
            votes[self.labels[i]] += weight;
        }
        Ok(votes)
    }
    /// Predict the class with the largest vote, breaking ties by lowest label.
    pub fn predict(&self, q: &[f64]) -> Result<usize, String> {
        let votes = self.predict_proba(q)?;
        let mut best = 0;
        for i in 1..votes.len() {
            if votes[i] > votes[best] {
                best = i;
            }
        }
        Ok(self.classes[best])
    }
}

/// DTW k-nearest-neighbor regression for scalar targets and ragged series.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DtwKnnRegressor {
    neighbors: Neighbors,
    targets: Vec<f64>,
}

impl DtwKnnRegressor {
    /// Fit with uniform or inverse-distance weighting. An exact match
    /// excludes nonzero distances when inverse-distance weighting is used.
    pub fn fit(
        x: &[&[f64]],
        targets: &[f64],
        k: usize,
        window: Option<usize>,
        weighted: bool,
    ) -> Result<Self, String> {
        if targets.len() != x.len() || targets.iter().any(|t| !t.is_finite()) {
            return Err("need one finite target per training row".into());
        }
        Ok(Self {
            neighbors: Neighbors::new(x, k, window, weighted)?,
            targets: targets.to_vec(),
        })
    }

    /// Predict the scalar response for a single query series.
    pub fn predict(&self, q: &[f64]) -> Result<f64, String> {
        let weights = self.neighbors.weights(q)?;
        Ok(weights.iter().map(|&(i, w)| w * self.targets[i]).sum())
    }
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Neighbors {
    train: Vec<Vec<f64>>,
    k: usize,
    window: Option<usize>,
    weighted: bool,
}
impl Neighbors {
    fn new(x: &[&[f64]], k: usize, window: Option<usize>, weighted: bool) -> Result<Self, String> {
        if k == 0 || k > x.len() {
            return Err("need 1 <= k <= training size".into());
        }
        if x.iter()
            .any(|s| s.is_empty() || s.iter().any(|v| !v.is_finite()))
        {
            return Err("training series must be nonempty and finite".into());
        }

        Ok(Self {
            train: x.iter().map(|r| r.to_vec()).collect(),
            k,
            window,
            weighted,
        })
    }
    fn weights(&self, q: &[f64]) -> Result<Vec<(usize, f64)>, String> {
        if q.is_empty() || q.iter().any(|v| !v.is_finite()) {
            return Err("query series must be nonempty and finite".into());
        }
        let mut distances = Vec::with_capacity(self.train.len());
        let mut cutoff = f64::INFINITY;
        for (i, s) in self.train.iter().enumerate() {
            let d = dtw_sq_bounded(q, s, self.window, cutoff);
            if d.is_finite() {
                if self.k == 1 {
                    cutoff = d;
                }
                distances.push((d.sqrt(), i));
            }
        }
        if distances.len() < self.k {
            return Err("too few finite DTW distances for k".into());
        }
        distances
            .select_nth_unstable_by(self.k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let nearest = &distances[..self.k];
        let min = nearest.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);

        let mut weights: Vec<_> = nearest
            .iter()
            .map(|&(d, i)| {
                (
                    i,
                    if !self.weighted || d == 0. {
                        1.
                    } else {
                        min / d
                    },
                )
            })
            .collect();
        let total = weights.iter().map(|p| p.1).sum::<f64>();
        for pair in &mut weights {
            pair.1 /= total;
        }
        Ok(weights)
    }
}
