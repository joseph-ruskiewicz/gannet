//! Reproducible synthetic data with known answers.
use super::rng::Rng;
use std::f64::consts::TAU;

/// Seasonal data with three types of injected events.
#[derive(Debug, Clone, PartialEq)]
pub struct Anomalies {
    /// Observed series with anomalies.
    pub values: Vec<f64>,
    /// The same noise and seasonal pattern before injection.
    pub clean: Vec<f64>,
    /// Per-row codes, zero for normal, one for spike, two for dip, three for lost seasonality.
    pub labels: Vec<u8>,
    /// Seasonal cycle length.
    pub period: usize,
}

/// Add a spike, a dip and one flattened cycle in separate thirds of the series.
pub fn anomalies(n: usize, period: usize, seed: u64) -> Result<Anomalies, String> {
    if period < 4 || period > n / 3 {
        return Err("need a period of at least four and at least three cycles".into());
    }
    let mut rng = Rng(seed);
    let third = n / 3;
    let spike = rng.between(0, third - 1);
    let dip = rng.between(third, 2 * third - 1);
    let start = rng.between(2 * third, n - period);
    let mut clean = Vec::with_capacity(n);
    let mut values = Vec::with_capacity(n);
    let mut labels = vec![0; n];
    labels[spike] = 1;
    labels[dip] = 2;
    labels[start..start + period].fill(3);
    for (i, &label) in labels.iter().enumerate() {
        let base = 20. + 0.2 * rng.normal();
        let y = base + 4. * (TAU * (i % period) as f64 / period as f64).sin();
        clean.push(y);
        values.push(match label {
            1 => y + 12.,
            2 => y - 12.,
            3 => base - 5.,
            _ => y,
        });
    }
    Ok(Anomalies {
        values,
        clean,
        labels,
        period,
    })
}

/// Noisy piecewise constant series with exact break locations.
#[derive(Debug, Clone, PartialEq)]
pub struct Changes {
    /// Observations with Gaussian noise.
    pub values: Vec<f64>,
    /// Underlying mean at each observation.
    pub levels: Vec<f64>,
    /// First zero-based observation of each new segment.
    pub points: Vec<usize>,
}

/// Generate alternating upward and downward shifts around evenly spaced boundaries.
pub fn change_points(n: usize, n_changes: usize, seed: u64) -> Result<Changes, String> {
    if n_changes >= n / 6 {
        return Err("need at least six observations per segment".into());
    }
    let mut rng = Rng(seed);
    let width = n / (n_changes + 1);
    let points: Vec<_> = (1..=n_changes)
        .map(|i| rng.between(i * width - width / 4, i * width + width / 4))
        .collect();
    let mut levels = Vec::with_capacity(n);
    let mut level = 10.;
    for (i, &end) in points.iter().enumerate() {
        levels.resize(end, level);
        level += if i % 2 == 0 { 1. } else { -1. } * (4. + 2. * rng.uniform());
    }
    levels.resize(n, level);
    let values = levels.iter().map(|v| v + 0.25 * rng.normal()).collect();
    Ok(Changes {
        values,
        levels,
        points,
    })
}

/// Independent order arrivals with probability p and quantities uniform from 1 to 10.
pub fn intermittent_demand(n: usize, p: f64, seed: u64) -> Result<Vec<f64>, String> {
    if n == 0 || !(0.0..=1.0).contains(&p) {
        return Err("need positive length and probability between zero and one".into());
    }
    let mut rng = Rng(seed);
    Ok((0..n)
        .map(|_| {
            if rng.uniform() <= p {
                rng.between(1, 10) as f64
            } else {
                0.
            }
        })
        .collect())
}

/// Daily sales in total, region, then store order.
#[derive(Debug, Clone, PartialEq)]
pub struct Sales {
    /// One series per hierarchy node, oldest observation first.
    pub values: Vec<Vec<f64>>,
    /// Unique node names aligned with rows.
    pub names: Vec<String>,
    /// Parent row of each node. Only the root lacks a parent.
    pub parents: Vec<Option<usize>>,
}

/// Generate integer store sales with weekly seasonality, a trend and shared regional shocks.
/// Parent rows are exact sums of their child rows.
pub fn hierarchical_sales(
    n: usize,
    regions: usize,
    stores_per_region: usize,
    seed: u64,
) -> Result<Sales, String> {
    let count = regions
        .checked_mul(stores_per_region)
        .and_then(|s| s.checked_add(regions))
        .and_then(|v| v.checked_add(1))
        .ok_or("hierarchy too large")?;
    if n == 0
        || regions == 0
        || stores_per_region == 0
        || count
            .checked_mul(n)
            .is_none_or(|v| v > isize::MAX as usize / 8)
    {
        return Err("need positive dimensions that fit in memory".into());
    }
    let mut values = vec![vec![0.; n]; count];
    let mut names = vec!["total".into()];
    let mut parents = vec![None];
    let mut rng = Rng(seed);
    for r in 1..=regions {
        names.push(format!("region_{r}"));
        parents.push(Some(0));
    }
    for r in 1..=regions {
        let shocks: Vec<_> = (0..n).map(|_| 3. * rng.normal()).collect();
        for s in 1..=stores_per_region {
            let row = names.len();
            names.push(format!("region_{r}_store_{s}"));
            parents.push(Some(r));
            let base = rng.between(20, 75) as f64;
            for (t, &shock) in shocks.iter().enumerate() {
                let weekly = [0.9, 0.85, 0.95, 1., 1.15, 1.35, 0.8][t % 7];
                let sales = (base * weekly + 0.025 * t as f64 + shock + 4. * rng.normal())
                    .round()
                    .max(0.);
                values[row][t] = sales;
                values[r][t] += sales;
                values[0][t] += sales;
            }
        }
    }
    Ok(Sales {
        values,
        names,
        parents,
    })
}
