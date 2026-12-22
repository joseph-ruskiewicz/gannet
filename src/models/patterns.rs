//! Subsequence matching and univariate MiniROCKET features.
use super::clustering::rng::Rng;

/// Nearest non-trivial match at every subsequence start.
#[derive(Debug, Clone)]
pub struct MatrixProfile {
    /// Euclidean distances between z-normalized windows.
    pub distances: Vec<f64>,
    /// Zero-based starting offsets of the corresponding matches.
    pub indices: Vec<usize>,
}

/// Exact univariate self-join with a ceil(window / 4) exclusion radius.
/// Requires at least one eligible neighbor per window. Two constant windows
/// have zero distance. A constant vs nonconstant pair has distance sqrt(window).
/// Scan diagonals with rolling cross-products in O(n²) time and O(n) space.
pub fn matrix_profile(y: &[f64], window: usize) -> Result<MatrixProfile, String> {
    if window < 3 || window > y.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected finite observations and 3 <= window <= length".into());
    }
    let n = y.len() - window + 1;
    let gap = window.div_ceil(4) + 1;
    if n < 2 * gap {
        return Err("too few windows for a match outside the exclusion zone".into());
    }
    // Center before rescaling so small changes on a large baseline keep
    // their precision. Halving first is necessary only at extreme magnitudes.
    let factor = if y.iter().any(|v| v.abs() > f64::MAX / 2.) {
        0.5
    } else {
        1.
    };
    let mut x: Vec<_> = y.iter().map(|v| factor * v - factor * y[0]).collect();
    let scale = x.iter().map(|v| v.abs()).fold(f64::MIN_POSITIVE, f64::max);
    for v in &mut x {
        *v /= scale;
    }
    let w = window as f64;
    let (means, norms): (Vec<_>, Vec<_>) = x
        .windows(window)
        .map(|a| {
            if a.iter().all(|v| *v == a[0]) {
                return (a[0], 0.);
            }
            let m = a.iter().sum::<f64>() / w;
            (m, a.iter().map(|v| (v - m).powi(2)).sum::<f64>().sqrt())
        })
        .unzip();
    let mut best = vec![f64::INFINITY; n];
    let mut indices = vec![0; n];
    for lag in gap..n {
        let mut cov = 0.;
        for i in 0..n - lag {
            let j = i + lag;
            // Periodically re-center to bound drift along long diagonals.
            if i % window == 0 {
                cov = (0..window)
                    .map(|k| (x[i + k] - means[i]) * (x[j + k] - means[j]))
                    .sum();
            } else {
                let a = x[i + window - 1];
                let b = x[j + window - 1];
                cov += (a - x[i - 1]) * (b - means[j]) + (b - x[j - 1]) * (x[i - 1] - means[i - 1]);
            }
            let d = if norms[i] == 0. || norms[j] == 0. {
                if norms[i] == norms[j] { 0. } else { w }
            } else {
                let delta = 1. - (cov / (norms[i] * norms[j])).clamp(-1., 1.);
                // At unit correlation, roundoff is amplified by the square root.
                if delta <= 16. * f64::EPSILON {
                    0.
                } else {
                    2. * w * delta
                }
            };
            for (u, v) in [(i, j), (j, i)] {
                if d < best[u] || (d == best[u] && v < indices[u]) {
                    best[u] = d;
                    indices[u] = v;
                }
            }
        }
    }
    Ok(MatrixProfile {
        distances: best.into_iter().map(f64::sqrt).collect(),
        indices,
    })
}

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct Kernel {
    positive: [usize; 3],
    dilation: usize,
    trim: usize,
    biases: Vec<f64>,
}

impl Kernel {
    // The three selected taps have weight +2 and the other six have weight -1.
    fn convolve(&self, x: &[f64], out: &mut [f64]) {
        out.fill(0.);
        for tap in 0usize..9 {
            let weight = if self.positive.contains(&tap) {
                2.
            } else {
                -1.
            };
            let offset = tap.abs_diff(4) * self.dilation;
            let (src, dst) = if tap < 4 {
                (x, &mut out[offset..])
            } else {
                (&x[offset..], &mut out[..])
            };
            for (v, y) in src.iter().zip(dst) {
                *y += weight * v;
            }
        }
    }
}

// Cache both possible tap weights once per row. Padding the two buffers
// lets every tap read a contiguous slice, even for edge responses.
fn responses(kernel: &Kernel, neg: &[f64], twice: &[f64], start: usize, out: &mut [f64]) {
    let mut sources = [neg; 9];
    for tap in kernel.positive {
        sources[tap] = twice;
    }
    let base = start - 4 * kernel.dilation;
    let taps: [&[f64]; 9] = std::array::from_fn(|i| {
        let offset = base + i * kernel.dilation;
        &sources[i][offset..offset + out.len()]
    });
    // Keep the tap order of Kernel::convolve so threshold ties are exact.
    let (blocks, tail) = out.as_chunks_mut::<8>();
    let split = blocks.len() * 8;
    for (i, block) in blocks.iter_mut().enumerate() {
        let mut sum = [0.; 8];
        for tap in taps {
            let values = &tap[i * 8..i * 8 + 8];
            for j in 0..8 {
                sum[j] += values[j];
            }
        }
        *block = sum;
    }
    for (i, value) in tail.iter_mut().enumerate() {
        *value = taps.iter().map(|tap| tap[split + i]).sum();
    }
}

/// Fitted MiniROCKET transform (Dempster, Schmidt and Webb, 2021).
/// Feed the training features to a linear classifier and reuse the same
/// transform on test rows. Random sampling uses Gannet's seeded RNG.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MiniRocket {
    length: usize,
    kernels: Vec<Kernel>,
}

fn check_rows(x: &[Vec<f64>], len: usize) -> Result<(), String> {
    if x.is_empty()
        || len < 9
        || x.iter()
            .any(|r| r.len() != len || r.iter().any(|v| !v.is_finite() || v.abs() > f64::MAX / 32.))
    {
        return Err(
            "expected finite, equal-length series of the fitted length (at least nine)".into(),
        );
    }
    Ok(())
}
impl MiniRocket {
    /// Fit on one series per row. The output count rounds down to a multiple of 84.
    pub fn fit(x: &[Vec<f64>], features: usize, seed: u64) -> Result<Self, String> {
        let length = x.first().map_or(0, Vec::len);
        check_rows(x, length)?;
        let per = features / 84;
        if per == 0 {
            return Err("at least 84 features required".into());
        }
        let count = per.min(32);
        // Merge repeated integer dilations and redistribute leftover features.
        let mut groups = Vec::<(usize, usize)>::new();
        for i in 0..count {
            let d = (((length - 1) as f64 / 8.).powf(i as f64 / (count - 1).max(1) as f64)
                as usize)
                .min((length - 1) / 8);
            if let Some(last) = groups.last_mut().filter(|g| g.0 == d) {
                last.1 += 1
            } else {
                groups.push((d, 1))
            }
        }
        for (_, n) in &mut groups {
            *n = per / count * *n + (per % count) * *n / count;
        }
        let missing = per - groups.iter().map(|g| g.1).sum::<usize>();
        for (_, n) in groups.iter_mut().take(missing) {
            *n += 1;
        }
        let mut rng = Rng::new(seed);
        let mut kernels = Vec::new();
        let mut out = vec![0.; length];
        // Low-discrepancy quantiles from successive multiples of the golden ratio.
        let mut q = 0;
        for (group, (dilation, num)) in groups.into_iter().enumerate() {
            for a in 0..7 {
                for b in a + 1..8 {
                    for c in b + 1..9 {
                        let trim = if (group + kernels.len()) % 2 == 0 {
                            0
                        } else {
                            4 * dilation
                        };
                        let mut kernel = Kernel {
                            positive: [a, b, c],
                            dilation,
                            trim,
                            biases: Vec::new(),
                        };
                        kernel.convolve(&x[rng.below(x.len())], &mut out);
                        out.sort_unstable_by(f64::total_cmp);
                        kernel
                            .biases
                            .try_reserve_exact(num)
                            .map_err(|_| "too many features")?;
                        for _ in 0..num {
                            q += 1;
                            let index =
                                (q as f64 * 1.618033988749895).fract() * (length - 1) as f64;
                            let lo = index as usize;
                            let t = index.fract();
                            kernel
                                .biases
                                .push(out[lo] + t * (out[index.ceil() as usize] - out[lo]));
                        }
                        kernels.push(kernel);
                    }
                }
            }
        }
        Ok(Self { length, kernels })
    }

    /// Return the proportion of positive responses for each learned bias.
    pub fn transform(&self, x: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
        check_rows(x, self.length)?;
        let mut out = vec![0.; self.length];
        let pad = self.length / 2;
        let mut neg = vec![0.; self.length + 2 * pad];
        let mut twice = vec![0.; neg.len()];
        let width = self.kernels.iter().map(|k| k.biases.len()).sum();
        Ok(x.iter()
            .map(|row| {
                for (i, &v) in row.iter().enumerate() {
                    neg[pad + i] = -v;
                    twice[pad + i] = 2. * v;
                }
                let mut result = Vec::with_capacity(width);
                for k in &self.kernels {
                    let v = &mut out[..self.length - 2 * k.trim];
                    responses(k, &neg, &twice, pad + k.trim, v);
                    for b in &k.biases {
                        result.push(v.iter().filter(|a| *a > b).count() as f64 / v.len() as f64);
                    }
                }
                result
            })
            .collect())
    }
}

#[test]
fn optimized_features_match_direct_convolution() {
    for n in [9, 16, 31, 64, 151] {
        let x = vec![
            (0..n).map(|i| (i as f64 * 0.3).sin()).collect(),
            vec![1.; n],
        ];
        let transform = MiniRocket::fit(&x, 2688, 42).unwrap();
        let result = transform.transform(&x).unwrap();
        for (row, actual) in x.iter().zip(result) {
            let mut expected = Vec::new();
            let mut out = vec![0.; n];
            for k in &transform.kernels {
                k.convolve(row, &mut out);
                let values = &out[k.trim..n - k.trim];
                for b in &k.biases {
                    expected.push(
                        values.iter().filter(|v| *v > b).count() as f64 / values.len() as f64,
                    );
                }
            }
            assert_eq!(actual, expected);
        }
    }
}
