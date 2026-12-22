use super::{class_labels, winner};
use crate::models::clustering::rng::Rng;
use crate::transforms::features::catch22::{catch22, catch22_batch};
use rayon::prelude::*;

type Features = [f64; 22];

/// Bootstrap random forest over Catch22 features of possibly unequal-length series.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Catch22Classifier {
    classes: Vec<usize>,
    trees: Vec<Tree>,
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Tree {
    Leaf(Vec<f64>),
    Split {
        feature: usize,
        cutoff: f64,
        left: Box<Tree>,
        right: Box<Tree>,
    },
}

fn validate(row: &[f64]) -> Result<(), String> {
    if row.is_empty() || row.iter().any(|v| !v.is_finite()) {
        return Err("expected nonempty finite series".into());
    }
    Ok(())
}

// Some statistics are undefined on short or constant series.
fn clean(mut row: Features) -> Features {
    for v in &mut row {
        if !v.is_finite() {
            *v = 0.;
        }
    }
    row
}

impl Catch22Classifier {
    /// Fit seeded trees using Gini splits. Undefined Catch22 features become zero.
    pub fn fit<S: AsRef<[f64]> + Sync>(
        x: &[S],
        labels: &[usize],
        trees: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let classes = class_labels(x.len(), labels)?;
        if trees == 0 {
            return Err("need at least one tree".into());
        }
        for row in x {
            validate(row.as_ref())?;
        }
        let rows: Vec<_> = catch22_batch(x).into_iter().map(clean).collect();
        let y: Vec<_> = labels
            .iter()
            .map(|v| classes.binary_search(v).unwrap())
            .collect();
        let trees = (0..trees)
            .into_par_iter()
            .map(|i| {
                let mut rng = Rng::new(seed.wrapping_add(i as u64));
                let mut sample: Vec<_> = (0..x.len()).map(|_| rng.below(x.len())).collect();
                Tree::grow(&rows, &y, classes.len(), &mut sample, &mut rng, 0)
            })
            .collect();
        Ok(Self { classes, trees })
    }

    /// Sorted labels in probability column order.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// Average the class frequencies of the reached leaves.
    pub fn predict_proba(&self, q: &[f64]) -> Result<Vec<f64>, String> {
        validate(q)?;
        let row = clean(catch22(q));
        let mut votes = vec![0.; self.classes.len()];
        for tree in &self.trees {
            let mut node = tree;
            while let Tree::Split {
                feature,
                cutoff,
                left,
                right,
            } = node
            {
                node = if row[*feature] <= *cutoff {
                    left
                } else {
                    right
                };
            }
            if let Tree::Leaf(counts) = node {
                for (v, c) in votes.iter_mut().zip(counts) {
                    *v += c;
                }
            }
        }
        for v in &mut votes {
            *v /= self.trees.len() as f64;
        }
        Ok(votes)
    }

    /// Predict one label, resolving ties in sorted order.
    pub fn predict(&self, q: &[f64]) -> Result<usize, String> {
        Ok(winner(&self.classes, &self.predict_proba(q)?))
    }
}

impl Tree {
    fn grow(
        x: &[Features],
        y: &[usize],
        k: usize,
        ids: &mut [usize],
        rng: &mut Rng,
        depth: usize,
    ) -> Self {
        let mut counts = vec![0.; k];
        for &id in ids.iter() {
            counts[y[id]] += 1.;
        }
        let n = ids.len() as f64;
        let leaf = || Self::Leaf(counts.iter().map(|c| c / n).collect());
        if depth >= 64 || counts.contains(&n) {
            return leaf();
        }
        let mut features: [usize; 22] = std::array::from_fn(|i| i);
        let mut best = None;
        let squares: f64 = counts.iter().map(|c| c * c).sum();
        let mut score = f64::NEG_INFINITY;
        // Sample floor(sqrt(22)) features, continuing if all are constant.
        for i in 0..22 {
            features.swap(i, i + rng.below(22 - i));
            let f = features[i];
            ids.sort_unstable_by(|&a, &b| x[a][f].total_cmp(&x[b][f]));
            let mut left = vec![0.; k];
            let (mut l, mut r) = (0., squares);
            for j in 1..ids.len() {
                let a = ids[j - 1];
                let c = y[a];
                l += 2. * left[c] + 1.;
                r -= 2. * (counts[c] - left[c]) - 1.;
                left[c] += 1.;
                if x[a][f] == x[ids[j]][f] {
                    continue;
                }
                // Maximizing weighted squared frequencies minimizes weighted Gini.
                let gain = l / j as f64 + r / (n - j as f64);
                if gain > score {
                    score = gain;
                    let lo = x[a][f];
                    let hi = x[ids[j]][f];
                    let mid = lo * 0.5 + hi * 0.5;
                    best = Some((f, if mid >= hi { lo } else { mid.max(lo) }));
                }
            }
            if i >= 3 && best.is_some() {
                break;
            }
        }
        let Some((feature, cutoff)) = best else {
            return leaf();
        };
        ids.sort_unstable_by_key(|&id| x[id][feature] > cutoff);
        let split = ids.partition_point(|&id| x[id][feature] <= cutoff);
        let (a, b) = ids.split_at_mut(split);
        Self::Split {
            feature,
            cutoff,
            left: Box::new(Self::grow(x, y, k, a, rng, depth + 1)),
            right: Box::new(Self::grow(x, y, k, b, rng, depth + 1)),
        }
    }
}
