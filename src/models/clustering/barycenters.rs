//! Averages of several series: the plain mean, DTW barycenter averaging,
//! the soft-DTW barycenter, and k-Shape's shape extraction.
//!
//! The pointwise mean of series that are out of step with each other
//! smears their common shape flat. Each function here averages in the
//! sense of one distance instead: the result is the series with the
//! smallest total distance to the inputs.
//!
//! - [`euclidean_barycenter`] is the pointwise mean.
//! - [`dba`] minimises the summed squared DTW distance (Petitjean,
//!   Ketterlin and Gançarski, 2011).
//! - [`soft_dtw_barycenter`] minimises the summed soft-DTW (Cuturi and
//!   Blondel, 2017). It is smoother than DBA and less prone to the
//!   spikes DBA can produce.
//! - [`shape_extraction`] is the centroid k-Shape uses under the
//!   shape-based distance (Paparrizos and Gravano, 2015).
//!
//! The clustering models call these for you. Use them directly to
//! summarise a group of series you already have.

use rayon::prelude::*;

use crate::error::{ClusteringError, DistanceError};
use crate::models::arima::lbfgs;
use crate::stats::{
    check_collection, check_values, dtw_sq_bounded, soft_dtw_grad, soft_dtw_unchecked, Aligner,
    Metric, Prepared, Xcorr,
};

/// Series handled per parallel task. Fixed, so results do not depend on
/// the number of threads.
const CHUNK: usize = 8;

/// Options for [`dba`] and [`soft_dtw_barycenter`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BarycenterOpts {
    max_iter: usize,
    tol: f64,
    window: Option<usize>,
}

impl Default for BarycenterOpts {
    /// 30 iterations, tolerance `1e-5`, no warping window.
    fn default() -> Self {
        Self {
            max_iter: 30,
            tol: 1e-5,
            window: None,
        }
    }
}

impl BarycenterOpts {
    /// The defaults: 30 iterations, tolerance `1e-5`, no warping window.
    pub fn new() -> Self {
        Self::default()
    }
    /// Most refinement passes to run.
    pub fn with_max_iter(mut self, value: usize) -> Self {
        self.max_iter = value;
        self
    }
    /// When to stop early. DBA stops once a pass lowers the total cost
    /// by less than this fraction. The soft-DTW barycenter stops once
    /// the gradient norm falls below it.
    pub fn with_tol(mut self, value: f64) -> Self {
        self.tol = value;
        self
    }
    /// Sakoe-Chiba radius for the DTW alignments in [`dba`], or `None`
    /// for no limit. Ignored by [`soft_dtw_barycenter`].
    pub fn with_window(mut self, value: Option<usize>) -> Self {
        self.window = value;
        self
    }
    /// Most refinement passes to run.
    pub fn max_iter(&self) -> usize {
        self.max_iter
    }
    /// The stopping tolerance.
    pub fn tol(&self) -> f64 {
        self.tol
    }
    /// The Sakoe-Chiba radius, if any.
    pub fn window(&self) -> Option<usize> {
        self.window
    }
}

fn check_weights(weights: Option<&[f64]>, n: usize) -> Result<(), ClusteringError> {
    if let Some(w) = weights {
        if w.len() != n
            || w.iter().any(|v| !v.is_finite() || *v < 0.0)
            || !(w.iter().sum::<f64>() > 0.0 && w.iter().sum::<f64>().is_finite())
        {
            return Err(ClusteringError::InvalidWeights);
        }
    }
    Ok(())
}

fn check_nonempty<S: AsRef<[f64]>>(
    series: &[S],
    metric: Metric,
) -> Result<Vec<&[f64]>, ClusteringError> {
    let views = check_collection(series, metric)?;
    if views.is_empty() {
        return Err(ClusteringError::TooFewSeries { n: 0, k: 1 });
    }
    Ok(views)
}

fn check_init(init: &[f64]) -> Result<(), ClusteringError> {
    if init.is_empty() {
        return Err(DistanceError::Empty.into());
    }
    check_values(init)?;
    Ok(())
}

pub(crate) fn mean_of(members: &[&[f64]], weights: Option<&[f64]>) -> Vec<f64> {
    let len = members[0].len();
    let mut out = vec![0.0; len];
    let mut total = 0.0;
    for (i, s) in members.iter().enumerate() {
        let w = weights.map_or(1.0, |w| w[i]);
        total += w;
        for (o, v) in out.iter_mut().zip(s.iter()) {
            *o += w * v;
        }
    }
    for o in &mut out {
        *o /= total;
    }
    out
}

/// Pointwise mean of series of the same length.
///
/// ```
/// use gannet::models::clustering::euclidean_barycenter;
///
/// let mean = euclidean_barycenter(&[vec![0.0, 2.0], vec![2.0, 4.0]]).unwrap();
/// assert_eq!(mean, vec![1.0, 3.0]);
/// ```
pub fn euclidean_barycenter<S: AsRef<[f64]>>(series: &[S]) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::Euclidean)?;
    Ok(mean_of(&views, None))
}

/// One DBA pass: aligns every member to `center` and returns the
/// weighted sum and weight landing on each point of the centre, plus the
/// weighted squared DTW cost of `center` itself.
fn dba_pass(
    members: &[&[f64]],
    weights: Option<&[f64]>,
    center: &[f64],
    window: Option<usize>,
) -> (Vec<f64>, Vec<f64>, f64) {
    let len = center.len();
    let parts: Vec<(Vec<f64>, Vec<f64>, f64)> = members
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, group)| {
            let mut sums = vec![0.0; len];
            let mut counts = vec![0.0; len];
            let mut cost = 0.0;
            let mut aligner = Aligner::new();
            for (offset, s) in group.iter().enumerate() {
                let w = weights.map_or(1.0, |w| w[chunk * CHUNK + offset]);
                if w == 0.0 {
                    continue;
                }
                cost += w * aligner.align(center, s, window);
                aligner.backtrack(|i, j| {
                    sums[i] += w * s[j];
                    counts[i] += w;
                });
            }
            (sums, counts, cost)
        })
        .collect();
    let mut sums = vec![0.0; len];
    let mut counts = vec![0.0; len];
    let mut cost = 0.0;
    for (s, c, part) in parts {
        for i in 0..len {
            sums[i] += s[i];
            counts[i] += c[i];
        }
        cost += part;
    }
    (sums, counts, cost)
}

/// Refines `center` by DBA. Stops after `max_iter` passes or once a
/// pass improves the cost by less than `tol`, relatively.
pub(crate) fn dba_refine(
    members: &[&[f64]],
    weights: Option<&[f64]>,
    mut center: Vec<f64>,
    window: Option<usize>,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    let mut previous = f64::INFINITY;
    for _ in 0..max_iter {
        let (sums, counts, cost) = dba_pass(members, weights, &center, window);
        if previous.is_finite() && previous - cost <= tol * previous.abs() {
            break;
        }
        previous = cost;
        for i in 0..center.len() {
            if counts[i] > 0.0 {
                center[i] = sums[i] / counts[i];
            }
        }
    }
    center
}

/// A starting point for DBA: the member closest to all the others among
/// a spread of candidates, or the pointwise mean when the lengths agree
/// and the mean has the lower DTW cost.
///
/// The mean of badly aligned series is a smeared shape, and DBA started
/// there can settle somewhere worse than one of its own inputs. DBA
/// never raises the cost, so starting from the better of the two
/// guarantees a result at least as good as every candidate.
pub(crate) fn dba_start(
    members: &[&[f64]],
    weights: Option<&[f64]>,
    window: Option<usize>,
) -> Vec<f64> {
    let n = members.len();
    let total_cost = |center: &[f64]| -> f64 {
        members
            .iter()
            .enumerate()
            .map(|(i, s)| {
                weights.map_or(1.0, |w| w[i]) * dtw_sq_bounded(center, s, window, f64::INFINITY)
            })
            .sum()
    };
    let candidates: Vec<usize> = if n <= 32 {
        (0..n).collect()
    } else {
        (0..32).map(|c| c * n / 32).collect()
    };
    let costs: Vec<f64> = candidates
        .par_iter()
        .map(|&c| total_cost(members[c]))
        .collect();
    let (best, best_cost) = costs
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .map_or((0, f64::INFINITY), |(i, c)| (i, *c));
    let len = members[0].len();
    if members.iter().all(|s| s.len() == len) {
        let mean = mean_of(members, weights);
        if total_cost(&mean) <= best_cost {
            return mean;
        }
    }
    members[candidates[best]].to_vec()
}

/// DTW barycenter averaging (DBA).
///
/// Finds a series whose summed squared [`dtw`](crate::stats::dtw)
/// distance to the inputs is small. Each pass aligns every input to the
/// current average by DTW, then replaces each point of the average with
/// the mean of the input points aligned to it. The cost never rises from
/// one pass to the next.
///
/// The inputs may differ in length. The start is the input closest to
/// the others, or the pointwise mean when the lengths agree and the mean
/// is closer still. So the result is never worse than the best input
/// tried, and takes its length from the start. Every input is tried up
/// to 32 of them. Past that, 32 evenly spaced ones are. Use [`dba_with_init`] to choose
/// the start, and so the length, yourself, or to weight the inputs.
///
/// ```
/// use gannet::models::clustering::{dba, BarycenterOpts};
///
/// // One bump, at three different times.
/// let bump = |at: usize| -> Vec<f64> {
///     (0..12).map(|t| if t == at { 1.0 } else { 0.0 }).collect()
/// };
/// let series = vec![bump(3), bump(5), bump(7)];
/// let center = dba(&series, BarycenterOpts::new()).unwrap();
/// // The mean would hold three bumps of height 1/3. DBA keeps one of
/// // full height.
/// let peak = center.iter().cloned().fold(0.0, f64::max);
/// assert!((peak - 1.0).abs() < 1e-9);
/// ```
pub fn dba<S: AsRef<[f64]>>(
    series: &[S],
    opts: BarycenterOpts,
) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::dtw())?;
    let start = dba_start(&views, None, opts.window);
    Ok(dba_refine(
        &views,
        None,
        start,
        opts.window,
        opts.max_iter,
        opts.tol,
    ))
}

/// [`dba`] from a given starting series, with optional weights.
///
/// The result has the length of `init`. `weights` holds one
/// non-negative weight per input and scales how much each counts.
pub fn dba_with_init<S: AsRef<[f64]>>(
    series: &[S],
    init: &[f64],
    weights: Option<&[f64]>,
    opts: BarycenterOpts,
) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::dtw())?;
    check_init(init)?;
    check_weights(weights, views.len())?;
    Ok(dba_refine(
        &views,
        weights,
        init.to_vec(),
        opts.window,
        opts.max_iter,
        opts.tol,
    ))
}

/// Weighted mean soft-DTW from `center` to the members and its gradient.
fn soft_objective(
    members: &[&[f64]],
    weights: Option<&[f64]>,
    center: &[f64],
    gamma: f64,
) -> (f64, Vec<f64>) {
    let len = center.len();
    let parts: Vec<(f64, Vec<f64>)> = members
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, group)| {
            let mut grad = vec![0.0; len];
            let mut value = 0.0;
            let (mut r, mut e) = (Vec::new(), Vec::new());
            for (offset, s) in group.iter().enumerate() {
                let w = weights.map_or(1.0, |w| w[chunk * CHUNK + offset]);
                if w == 0.0 {
                    continue;
                }
                value += w * soft_dtw_grad(center, s, gamma, w, &mut grad, &mut r, &mut e);
            }
            (value, grad)
        })
        .collect();
    let total: f64 = weights.map_or(members.len() as f64, |w| w.iter().sum());
    let mut grad = vec![0.0; len];
    let mut value = 0.0;
    for (v, g) in parts {
        value += v;
        for i in 0..len {
            grad[i] += g[i];
        }
    }
    for g in &mut grad {
        *g /= total;
    }
    (value / total, grad)
}

/// Weighted mean soft-DTW from `center` to the members.
fn soft_value(members: &[&[f64]], weights: Option<&[f64]>, center: &[f64], gamma: f64) -> f64 {
    let parts: Vec<f64> = members
        .par_chunks(CHUNK)
        .enumerate()
        .map(|(chunk, group)| {
            group
                .iter()
                .enumerate()
                .map(|(offset, s)| {
                    let w = weights.map_or(1.0, |w| w[chunk * CHUNK + offset]);
                    if w == 0.0 {
                        0.0
                    } else {
                        w * soft_dtw_unchecked(center, s, gamma)
                    }
                })
                .sum()
        })
        .collect();
    let total: f64 = weights.map_or(members.len() as f64, |w| w.iter().sum());
    parts.iter().sum::<f64>() / total
}

pub(crate) fn soft_refine(
    members: &[&[f64]],
    weights: Option<&[f64]>,
    center: Vec<f64>,
    gamma: f64,
    max_iter: usize,
    tol: f64,
) -> Vec<f64> {
    if max_iter == 0 {
        return center;
    }
    let fg = |z: &[f64]| soft_objective(members, weights, z, gamma);
    // Line-search trials only need the value, which is the forward pass.
    let f = |z: &[f64]| soft_value(members, weights, z, gamma);
    let (best, value, _) = lbfgs::minimize_with_grad(&center, &f, &fg, max_iter, tol);
    if value.is_finite() && best.iter().all(|v| v.is_finite()) {
        best
    } else {
        center
    }
}

/// Soft-DTW barycenter.
///
/// Finds the series that minimises the summed
/// [`soft_dtw`](crate::stats::soft_dtw) to the inputs, by L-BFGS on the
/// exact gradient. `gamma > 0` is the soft-DTW smoothing: small values
/// behave like [`dba`], larger ones give a smoother average.
///
/// The inputs may differ in length. The start is chosen as in [`dba`],
/// by DTW cost.
/// Use [`soft_dtw_barycenter_with_init`] to choose it.
///
/// ```
/// use gannet::models::clustering::{soft_dtw_barycenter, BarycenterOpts};
///
/// let series = vec![
///     vec![0.0, 0.0, 1.0, 2.0, 1.0, 0.0],
///     vec![0.0, 1.0, 2.0, 1.0, 0.0, 0.0],
/// ];
/// let center = soft_dtw_barycenter(&series, 0.1, BarycenterOpts::new()).unwrap();
/// assert_eq!(center.len(), 6);
/// ```
pub fn soft_dtw_barycenter<S: AsRef<[f64]>>(
    series: &[S],
    gamma: f64,
    opts: BarycenterOpts,
) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::SoftDtw { gamma })?;
    let start = dba_start(&views, None, None);
    Ok(soft_refine(
        &views,
        None,
        start,
        gamma,
        opts.max_iter,
        opts.tol,
    ))
}

/// [`soft_dtw_barycenter`] from a given starting series, with optional
/// weights. The result has the length of `init`.
pub fn soft_dtw_barycenter_with_init<S: AsRef<[f64]>>(
    series: &[S],
    init: &[f64],
    weights: Option<&[f64]>,
    gamma: f64,
    opts: BarycenterOpts,
) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::SoftDtw { gamma })?;
    check_init(init)?;
    check_weights(weights, views.len())?;
    Ok(soft_refine(
        &views,
        weights,
        init.to_vec(),
        gamma,
        opts.max_iter,
        opts.tol,
    ))
}

/// Standardises to zero mean and unit variance. A constant series
/// becomes all zeros.
pub(crate) fn znorm(x: &[f64]) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let sd = var.sqrt();
    if sd <= f64::EPSILON * mean.abs().max(1.0) {
        return vec![0.0; x.len()];
    }
    x.iter().map(|v| (v - mean) / sd).collect()
}

/// Moves `x` right by `shift` steps (left when negative), padding with
/// zeros, into `out`.
fn shift_into(x: &[f64], shift: isize, out: &mut [f64]) {
    let n = x.len() as isize;
    out.iter_mut().for_each(|v| *v = 0.0);
    for t in 0..n {
        let to = t + shift;
        if to >= 0 && to < n {
            out[to as usize] = x[t as usize];
        }
    }
}

fn center_in_place(v: &mut [f64]) {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter_mut().for_each(|x| *x -= mean);
}

fn normalize(v: &mut [f64]) -> f64 {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
    norm
}

/// k-Shape's centroid for standardised members of one length.
///
/// Aligns each member to `reference` by its best cross-correlation
/// shift, then returns the standardised leading eigenvector of
/// `Q·AᵀA·Q`, where the rows of `A` are the aligned members and `Q`
/// removes the mean. The eigenvector comes from power iteration applied
/// to the rows directly, so the `m × m` matrix is never formed.
pub(crate) fn shape_centroid(
    members: &[&Prepared],
    reference: Option<&Prepared>,
    plan: &Xcorr,
) -> Vec<f64> {
    let Some(first) = members.first() else {
        return Vec::new();
    };
    let m = first.len();
    let n = members.len();
    let mut rows = vec![0.0; n * m];
    rows.par_chunks_mut(m)
        .zip(members.par_iter())
        .for_each(|(row, member)| {
            let shift = reference.map_or(0, |r| plan.max_ncc(r, member).1);
            shift_into(member.values(), shift, row);
        });

    // Start from the centred mean of the aligned rows, which is usually
    // close to the answer already.
    let mut v = vec![0.0; m];
    for row in rows.chunks(m) {
        for (a, b) in v.iter_mut().zip(row) {
            *a += b;
        }
    }
    center_in_place(&mut v);
    if normalize(&mut v) <= 1e-12 {
        v.copy_from_slice(&rows[..m]);
        center_in_place(&mut v);
        if normalize(&mut v) <= 1e-12 {
            return vec![0.0; m];
        }
    }
    let mut next = vec![0.0; m];
    for _ in 0..500 {
        next.iter_mut().for_each(|x| *x = 0.0);
        for row in rows.chunks(m) {
            let dot: f64 = row.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (o, a) in next.iter_mut().zip(row) {
                *o += dot * a;
            }
        }
        center_in_place(&mut next);
        if normalize(&mut next) <= 0.0 {
            break;
        }
        let change: f64 = next
            .iter()
            .zip(&v)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        std::mem::swap(&mut v, &mut next);
        if change < 1e-11 {
            break;
        }
    }
    // An eigenvector's sign is arbitrary. Point it the way the members
    // point.
    let agreement: f64 = rows
        .chunks(m)
        .map(|row| row.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>())
        .sum();
    if agreement < 0.0 {
        v.iter_mut().for_each(|x| *x = -*x);
    }
    znorm(&v)
}

/// Shape extraction, the averaging step of k-Shape.
///
/// Standardises the inputs, shifts each to line up with `reference` by
/// its best cross-correlation (see [`sbd`](crate::stats::sbd)), and
/// returns the standardised series that has the largest total squared
/// correlation with the aligned inputs. Without a `reference` the inputs
/// are taken as already aligned.
///
/// The inputs, and the reference, must all be the same length.
///
/// ```
/// use gannet::models::clustering::shape_extraction;
///
/// let bump = |at: usize| -> Vec<f64> {
///     (0..16).map(|t| if (at..at + 3).contains(&t) { 1.0 } else { 0.0 }).collect()
/// };
/// let series = vec![bump(4), bump(6), bump(9)];
/// let shape = shape_extraction(&series, Some(&bump(6))).unwrap();
/// // One clear bump where the reference has it.
/// let peak = shape.iter().cloned().fold(f64::MIN, f64::max);
/// assert!(shape[6..9].iter().all(|v| (v - peak).abs() < 1e-6));
/// ```
pub fn shape_extraction<S: AsRef<[f64]>>(
    series: &[S],
    reference: Option<&[f64]>,
) -> Result<Vec<f64>, ClusteringError> {
    let views = check_nonempty(series, Metric::Euclidean)?;
    let m = views[0].len();
    if let Some(r) = reference {
        check_init(r)?;
        if r.len() != m {
            return Err(DistanceError::LengthMismatch {
                expected: m,
                got: r.len(),
            }
            .into());
        }
    }
    let plan = Xcorr::new(m, m);
    let prepared: Vec<Prepared> = views.iter().map(|v| plan.prepare(&znorm(v))).collect();
    let members: Vec<&Prepared> = prepared.iter().collect();
    let reference = reference.map(|r| plan.prepare(&znorm(r)));
    Ok(shape_centroid(&members, reference.as_ref(), &plan))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stats::{dtw, soft_dtw};

    fn bump(len: usize, at: usize, height: f64) -> Vec<f64> {
        (0..len)
            .map(|t| {
                let d = t as f64 - at as f64;
                height * (-d * d / 4.0).exp()
            })
            .collect()
    }

    fn dtw_cost(center: &[f64], series: &[Vec<f64>]) -> f64 {
        series.iter().map(|s| dtw(center, s).unwrap().powi(2)).sum()
    }

    #[test]
    fn dba_beats_the_mean_and_every_input() {
        let series: Vec<Vec<f64>> = [8, 12, 15, 20, 24]
            .iter()
            .map(|&at| bump(40, at, 1.0))
            .collect();
        let center = dba(&series, BarycenterOpts::new()).unwrap();
        let cost = dtw_cost(&center, &series);
        let mean = euclidean_barycenter(&series).unwrap();
        assert!(cost < dtw_cost(&mean, &series));
        for s in &series {
            assert!(cost <= dtw_cost(s, &series) + 1e-9);
        }
    }

    #[test]
    fn dba_cost_never_rises() {
        let series: Vec<Vec<f64>> = (0..9)
            .map(|i| {
                (0..30 + i)
                    .map(|t| ((t as f64) * 0.3 + i as f64 * 0.4).sin() + 0.05 * i as f64)
                    .collect()
            })
            .collect();
        let views: Vec<&[f64]> = series.iter().map(|s| s.as_slice()).collect();
        let mut center = dba_start(&views, None, None);
        let mut last = f64::INFINITY;
        for _ in 0..15 {
            let cost = dtw_cost(&center, &series);
            assert!(cost <= last + 1e-9, "{cost} > {last}");
            last = cost;
            center = dba_refine(&views, None, center, None, 1, -1.0);
        }
    }

    #[test]
    fn dba_of_one_series_is_that_series() {
        let s = vec![bump(20, 7, 2.0)];
        let center = dba(&s, BarycenterOpts::new()).unwrap();
        assert!(dtw(&center, &s[0]).unwrap() < 1e-12);
    }

    #[test]
    fn dba_weights_pull_the_centre() {
        let series = vec![vec![0.0; 10], vec![4.0; 10]];
        let init = vec![1.0; 10];
        let even = dba_with_init(&series, &init, None, BarycenterOpts::new()).unwrap();
        let skew = dba_with_init(&series, &init, Some(&[3.0, 1.0]), BarycenterOpts::new()).unwrap();
        assert!(even.iter().all(|v| (v - 2.0).abs() < 1e-12));
        assert!(skew.iter().all(|v| (v - 1.0).abs() < 1e-12));
        assert_eq!(
            dba_with_init(&series, &init, Some(&[1.0]), BarycenterOpts::new()),
            Err(ClusteringError::InvalidWeights)
        );
    }

    #[test]
    fn dba_accepts_unequal_lengths() {
        let series = vec![bump(30, 10, 1.0), bump(40, 18, 1.0), bump(35, 12, 1.0)];
        let center = dba(&series, BarycenterOpts::new().with_window(Some(8))).unwrap();
        assert!([30, 35, 40].contains(&center.len()));
        assert!(center.iter().cloned().fold(0.0, f64::max) > 0.9);
    }

    #[test]
    fn soft_barycenter_lowers_the_soft_cost() {
        let series: Vec<Vec<f64>> = [6, 9, 13].iter().map(|&at| bump(24, at, 1.0)).collect();
        let gamma = 0.5;
        let cost =
            |c: &[f64]| -> f64 { series.iter().map(|s| soft_dtw(c, s, gamma).unwrap()).sum() };
        let mean = euclidean_barycenter(&series).unwrap();
        let center = soft_dtw_barycenter(&series, gamma, BarycenterOpts::new()).unwrap();
        assert!(cost(&center) < cost(&mean));
        assert!(soft_dtw_barycenter(&series, -1.0, BarycenterOpts::new()).is_err());
    }

    #[test]
    fn shape_extraction_recovers_a_shifted_shape() {
        let base = bump(64, 30, 1.0);
        let series: Vec<Vec<f64>> = [-9isize, -4, 0, 5, 11]
            .iter()
            .map(|&s| {
                let mut out = vec![0.0; 64];
                shift_into(&base, s, &mut out);
                out.iter().map(|v| 3.0 * v + 1.0).collect()
            })
            .collect();
        let shape = shape_extraction(&series, Some(&base)).unwrap();
        let d = crate::stats::sbd(&shape, &znorm(&base)).unwrap();
        assert!(d < 1e-3, "sbd {d}");
        // Standardised output.
        let mean: f64 = shape.iter().sum::<f64>() / 64.0;
        let var: f64 = shape.iter().map(|v| v * v).sum::<f64>() / 64.0;
        assert!(mean.abs() < 1e-9 && (var - 1.0).abs() < 1e-9);
    }

    #[test]
    fn shape_extraction_matches_a_dense_eigenvector() {
        // Check the implicit power iteration against one run on the
        // explicit matrix.
        let series: Vec<Vec<f64>> = (0..6)
            .map(|i| {
                (0..12)
                    .map(|t| ((t * (i + 2)) as f64 * 0.37).sin() + 0.1 * t as f64)
                    .collect()
            })
            .collect();
        let got = shape_extraction(&series, None).unwrap();
        let rows: Vec<Vec<f64>> = series.iter().map(|s| znorm(s)).collect();
        let m = 12;
        let mut s = vec![vec![0.0; m]; m];
        for r in &rows {
            for a in 0..m {
                for b in 0..m {
                    s[a][b] += r[a] * r[b];
                }
            }
        }
        let q = |v: &[f64]| -> Vec<f64> {
            let mean = v.iter().sum::<f64>() / m as f64;
            v.iter().map(|x| x - mean).collect()
        };
        let mut v: Vec<f64> = (0..m).map(|i| 1.0 + i as f64).collect();
        for _ in 0..5000 {
            let u = q(&v);
            let su: Vec<f64> = s
                .iter()
                .map(|row| row.iter().zip(&u).map(|(a, b)| a * b).sum())
                .collect();
            v = q(&su);
            let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
        }
        let mut want = znorm(&v);
        if want.iter().zip(&got).map(|(a, b)| a * b).sum::<f64>() < 0.0 {
            want.iter_mut().for_each(|x| *x = -*x);
        }
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn empty_input_is_an_error() {
        let none: Vec<Vec<f64>> = Vec::new();
        assert!(dba(&none, BarycenterOpts::new()).is_err());
        assert!(euclidean_barycenter(&[vec![1.0], vec![1.0, 2.0]]).is_err());
    }

    #[test]
    fn rejects_weights_whose_sum_overflows() {
        let series = vec![vec![0.0, 1.0], vec![2.0, 3.0]];
        let weights = [1e308, 1e308];
        assert_eq!(
            dba_with_init(
                &series,
                &[0.0, 0.0],
                Some(&weights),
                BarycenterOpts::default()
            )
            .unwrap_err(),
            ClusteringError::InvalidWeights
        );
    }
}
