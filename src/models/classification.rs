//! Nearest-neighbor classification for ragged univariate time series.
use crate::stats::dtw_sq_bounded;

/// DTW nearest neighbors with uniform or inverse-distance votes.
pub struct DtwKnn {
    train: Vec<Vec<f64>>,
    labels: Vec<usize>,
    classes: Vec<usize>,
    k: usize,
    window: Option<usize>,
    weighted: bool,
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
        if x.len() != labels.len() || k == 0 || k > x.len() {
            return Err("need one label per training row and 1 <= k <= training size".into());
        }
        if x.iter()
            .any(|s| s.is_empty() || s.iter().any(|v| !v.is_finite()))
        {
            return Err("training series must be nonempty and finite".into());
        }
        let mut classes = labels.to_vec();
        classes.sort_unstable();
        classes.dedup();
        let labels = labels
            .iter()
            .map(|l| classes.binary_search(l).unwrap())
            .collect();
        Ok(Self {
            train: x.iter().map(|s| s.to_vec()).collect(),
            labels,
            classes,
            k,
            window,
            weighted,
        })
    }
    /// Class order for vote probabilities.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }
    /// Normalized votes. Exact matches take all weight with distance weighting.
    pub fn predict_proba(&self, q: &[f64]) -> Result<Vec<f64>, String> {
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
        let mut votes = vec![0.; self.classes.len()];
        for &(d, i) in nearest {
            votes[self.labels[i]] += if !self.weighted || d == 0. {
                1.
            } else {
                min / d
            };
        }
        let sum: f64 = votes.iter().sum();
        for v in &mut votes {
            *v /= sum;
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
