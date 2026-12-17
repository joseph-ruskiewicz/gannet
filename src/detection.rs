//! Offline point anomalies and changes in the mean.
use crate::stats::median;

/// Scale used for absolute anomaly scores.
#[derive(Clone, Copy, Debug)]
pub enum AnomalyMethod {
    /// Centered rolling median and scaled median absolute deviation.
    Hampel(usize),
    /// Median and scaled median absolute deviation over the entire series.
    Mad,
    /// Centered rolling mean and population standard deviation.
    ZScore(usize),
    /// Robust scores on residuals after robust STL decomposition.
    Stl(u32),
}

fn validate(y: &[f64]) -> Result<(), String> {
    if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
        return Err("expected a nonempty finite series".into());
    }
    Ok(())
}

fn robust(x: &[f64]) -> (f64, f64) {
    let center = median(x);
    let deviations: Vec<_> = x.iter().map(|v| (v - center).abs()).collect();
    (center, 1.482602218505602 * median(&deviations))
}

/// Absolute standardized deviations. Windows shrink at the edges. Against
/// a zero scale, departures score infinity and matching values score zero.
pub fn anomaly_scores(y: &[f64], method: AnomalyMethod) -> Result<Vec<f64>, String> {
    validate(y)?;
    let score = |v: f64, (center, scale): (f64, f64)| {
        if v == center {
            0.
        } else {
            (v - center).abs() / scale
        }
    };
    let w = match method {
        AnomalyMethod::Stl(period) => {
            if period < 2 {
                return Err("STL needs a period of at least 2".into());
            }
            let d = crate::stl(y, crate::StlOpts::new(period).with_outer_iters(15))
                .map_err(|e| e.to_string())?;
            return anomaly_scores(&d.residual, AnomalyMethod::Mad);
        }
        AnomalyMethod::Mad => {
            let params = robust(y);
            return Ok(y.iter().map(|&v| score(v, params)).collect());
        }
        AnomalyMethod::Hampel(w) | AnomalyMethod::ZScore(w) => w,
    };
    if w < 3 || w % 2 == 0 {
        return Err("window must be odd and at least three".into());
    }
    Ok(y.iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = &y[i.saturating_sub(w / 2)..y.len().min(i.saturating_add(w / 2 + 1))];
            let params = if matches!(method, AnomalyMethod::ZScore(_)) {
                let avg = x[0] + x.iter().map(|v| v - x[0]).sum::<f64>() / x.len() as f64;
                (
                    avg,
                    (x.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / x.len() as f64).sqrt(),
                )
            } else {
                robust(x)
            };
            score(v, params)
        })
        .collect())
}

/// Mark observations strictly above a positive threshold.
pub fn detect_anomalies(
    y: &[f64],
    method: AnomalyMethod,
    threshold: f64,
) -> Result<Vec<bool>, String> {
    if !threshold.is_finite() || threshold <= 0. {
        return Err("threshold must be finite and positive".into());
    }
    Ok(anomaly_scores(y, method)?
        .into_iter()
        .map(|s| s > threshold)
        .collect())
}

/// Algorithms for piecewise constant segmentation.
#[derive(Clone, Copy, Debug)]
pub enum ChangeMethod {
    /// Pruned exact linear time algorithm for penalized least squares.
    Pelt,
    /// Recursively split at the largest reduction in squared error.
    Binary,
}

/// First zero-based row of each new segment, excluding the final endpoint.
/// The penalty is in squared-error units per additional segment.
pub fn change_points(
    y: &[f64],
    method: ChangeMethod,
    penalty: f64,
    min_size: usize,
) -> Result<Vec<usize>, String> {
    validate(y)?;
    if !penalty.is_finite() || penalty < 0. || min_size == 0 || min_size > y.len() {
        return Err(
            "expected finite nonnegative penalty and min_size between 1 and series length".into(),
        );
    }
    let n = y.len();
    if y.iter().all(|v| *v == y[0]) || n / 2 < min_size {
        return Ok(vec![]);
    }
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push((0., 0.));
    let (mut sum, mut sq) = (0., 0.);
    for v in y {
        let x = v - y[0];
        sum += x;
        sq += x * x;
        prefix.push((sum, sq));
    }
    if !sq.is_finite() {
        return Err("rescale observations to avoid overflow".into());
    }
    let cost = |a: usize, b: usize| {
        let (s, q) = prefix[a];
        let (t, r) = prefix[b];
        (r - q - (t - s).powi(2) / (b - a) as f64).max(0.)
    };
    let mut cuts = vec![];
    match method {
        ChangeMethod::Binary => {
            let mut stack = vec![(0, n)];
            while let Some((a, b)) = stack.pop() {
                if (b - a) / 2 < min_size {
                    continue;
                }
                let mut best = cost(a, b) - penalty;
                let mut cut = None;
                for t in a + min_size..=b - min_size {
                    let s = cost(a, t) + cost(t, b);
                    if s < best {
                        best = s;
                        cut = Some(t);
                    }
                }
                if let Some(t) = cut {
                    cuts.push(t);
                    stack.extend([(a, t), (t, b)]);
                }
            }
            cuts.sort_unstable();
        }
        ChangeMethod::Pelt => {
            let mut best = vec![f64::INFINITY; n + 1];
            let mut prev = vec![0; n + 1];
            best[0] = -penalty;
            let mut active: Vec<(usize, usize)> = vec![];
            for b in min_size..=n {
                let a = b - min_size;
                if best[a].is_finite() {
                    active.push((a, usize::MAX));
                }
                active.retain(|&(_, until)| until > b);
                for &(a, _) in &active {
                    let v = best[a] + cost(a, b) + penalty;
                    if v < best[b] {
                        best[b] = v;
                        prev[b] = a;
                    }
                }
                // A better split at b cannot replace a until a complete
                // segment of length min_size can follow b.
                for (a, until) in &mut active {
                    if best[*a] + cost(*a, b) > best[b] {
                        *until = (*until).min(b + min_size);
                    }
                }
            }
            let mut b = n;
            while prev[b] > 0 {
                b = prev[b];
                cuts.push(b);
            }
            cuts.reverse();
        }
    }
    Ok(cuts)
}
