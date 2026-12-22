use super::{class_labels, winner};
use crate::linalg::{cholesky, dot, solve_upper_transposed};
use crate::models::patterns::MiniRocket;

/// MiniROCKET with training-set standardization and one-vs-rest ridge scores.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MiniRocketClassifier {
    transform: MiniRocket,
    classes: Vec<usize>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    weights: Vec<Vec<f64>>,
    intercept: Vec<f64>,
}

fn standardize(row: &mut [f64], mean: &[f64], scale: &[f64]) {
    for ((v, m), s) in row.iter_mut().zip(mean).zip(scale) {
        *v = (*v - m) / s;
    }
}

fn transpose(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    (0..x[0].len())
        .map(|j| x.iter().map(|row| row[j]).collect())
        .collect()
}

impl MiniRocketClassifier {
    /// Fit on equal-length rows with at least nine values. Alpha is a positive ridge penalty.
    pub fn fit(
        x: &[Vec<f64>],
        labels: &[usize],
        features: usize,
        alpha: f64,
        seed: u64,
    ) -> Result<Self, String> {
        let classes = class_labels(x.len(), labels)?;
        if !alpha.is_finite() || alpha <= 0. {
            return Err("alpha must be finite and positive".into());
        }
        let transform = MiniRocket::fit(x, features, seed)?;
        let mut rows = transform.transform(x)?;
        let n = rows.len();
        let p = rows[0].len();
        let mut mean = vec![0.; p];
        let mut scale = vec![0.; p];
        for row in &rows {
            for (m, v) in mean.iter_mut().zip(row) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        for row in &rows {
            for ((s, v), m) in scale.iter_mut().zip(row).zip(&mean) {
                *s += (v - m).powi(2);
            }
        }
        for s in &mut scale {
            *s = (*s / n as f64).sqrt();
            if *s < 1e-12 {
                *s = 1.;
            }
        }
        for row in &mut rows {
            standardize(row, &mean, &scale);
        }

        // Factor the smaller of XX' and X'X once for all class targets.
        let dual = n <= p;
        let basis = if dual { rows } else { transpose(&rows) };
        let d = basis.len();
        let gram = ridge_gram(&basis, alpha);
        let factor = cholesky(&gram, d, 0.).ok_or("ridge solve failed, increase alpha")?;
        let mut weights = Vec::new();
        let mut intercept = Vec::new();
        for class in &classes {
            let mut target: Vec<_> = labels
                .iter()
                .map(|l| if l == class { 1. } else { -1. })
                .collect();
            let bias = target.iter().sum::<f64>() / n as f64;
            intercept.push(bias);
            for t in &mut target {
                *t -= bias;
            }
            let mut rhs = if dual {
                target
            } else {
                basis.iter().map(|col| dot(col, &target)).collect()
            };
            // Forward substitution for a single class target.
            for i in 0..d {
                rhs[i] = (rhs[i] - dot(&factor[i * d..i * d + i], &rhs[..i])) / factor[i * d + i];
            }
            let solution = solve_upper_transposed(&factor, &rhs, d);
            weights.push(if dual {
                let mut w = vec![0.; p];
                for (row, a) in basis.iter().zip(solution) {
                    for (v, z) in w.iter_mut().zip(row) {
                        *v += a * z;
                    }
                }
                w
            } else {
                solution
            });
        }
        Ok(Self {
            transform,
            classes,
            mean,
            scale,
            weights,
            intercept,
        })
    }

    /// Sorted labels in score order.
    pub fn classes(&self) -> &[usize] {
        &self.classes
    }

    /// One ridge score per class.
    pub fn decision_function(&self, q: &[f64]) -> Result<Vec<f64>, String> {
        let mut rows = self.transform.transform(&[q.to_vec()])?;
        standardize(&mut rows[0], &self.mean, &self.scale);
        Ok(self
            .weights
            .iter()
            .zip(&self.intercept)
            .map(|(w, b)| dot(w, &rows[0]) + b)
            .collect())
    }

    /// Softmax-normalized scores, not calibrated probabilities.
    pub fn predict_proba(&self, q: &[f64]) -> Result<Vec<f64>, String> {
        let mut scores = self.decision_function(q)?;
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for v in &mut scores {
            *v = (*v - max).exp();
        }
        let sum = scores.iter().sum::<f64>();
        for v in &mut scores {
            *v /= sum;
        }
        Ok(scores)
    }

    /// Predict the highest-scoring class, resolving ties in sorted order.
    pub fn predict(&self, q: &[f64]) -> Result<usize, String> {
        Ok(winner(&self.classes, &self.decision_function(q)?))
    }
}

// Compute a 2x2 tile at a time to reuse each load across two dot products.
// Match linalg::dot's eight lanes and reduction order.
fn dot_tile(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> [f64; 4] {
    let mut sums = [[0.; 8]; 4];
    let (a, at) = a.as_chunks::<8>();
    let (b, bt) = b.as_chunks::<8>();
    let (c, ct) = c.as_chunks::<8>();
    let (d, dt) = d.as_chunks::<8>();
    for (((a, b), c), d) in a.iter().zip(b).zip(c).zip(d) {
        for i in 0..8 {
            sums[0][i] += a[i] * c[i];
            sums[1][i] += a[i] * d[i];
            sums[2][i] += b[i] * c[i];
            sums[3][i] += b[i] * d[i];
        }
    }
    let tails = [dot(at, ct), dot(at, dt), dot(bt, ct), dot(bt, dt)];
    std::array::from_fn(|i| {
        let s = sums[i];
        ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7])) + tails[i]
    })
}

fn ridge_gram(rows: &[Vec<f64>], alpha: f64) -> Vec<f64> {
    let n = rows.len();
    let mut gram = vec![0.; n * n];
    for i in (0..n).step_by(2) {
        let end = (i + 2).min(n);
        if end == i + 2 {
            for j in (0..i).step_by(2) {
                let [ac, ad, bc, bd] = dot_tile(&rows[i], &rows[i + 1], &rows[j], &rows[j + 1]);
                gram[i * n + j] = ac;
                gram[i * n + j + 1] = ad;
                gram[(i + 1) * n + j] = bc;
                gram[(i + 1) * n + j + 1] = bd;
            }
        }
        let start = if end == i + 2 { i } else { 0 };
        for r in i..end {
            for j in start..=r {
                gram[r * n + j] = dot(&rows[r], &rows[j]);
            }
            gram[r * n + r] += alpha;
        }
    }
    gram
}

#[test]
fn tiled_gram_matches_individual_dots() {
    for n in [1, 2, 5, 8] {
        for p in [3, 8, 17, 84, 9996] {
            let rows: Vec<Vec<_>> = (0..n)
                .map(|r| (0..p).map(|i| ((r * p + i) as f64).sin()).collect())
                .collect();
            let gram = ridge_gram(&rows, 1.);
            for i in 0..n {
                for j in 0..=i {
                    assert_eq!(
                        gram[i * n + j],
                        dot(&rows[i], &rows[j]) + if i == j { 1. } else { 0. }
                    );
                }
            }
        }
    }
}
