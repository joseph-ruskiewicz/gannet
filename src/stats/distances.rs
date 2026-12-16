//! Distances between two series: Euclidean, dynamic time warping,
//! soft-DTW, and the shape-based distance.
//!
//! A plain Euclidean distance compares two series point by point, so two
//! copies of one shape a few steps apart look far from each other. The
//! elastic distances here forgive that.
//!
//! - [`euclidean`] is the point-by-point distance. Both series must be
//!   the same length.
//! - [`dtw`] stretches and squeezes the time axis to line the two series
//!   up before measuring. [`dtw_with_window`] limits how far it may
//!   stretch, and [`dtw_path`] also returns the alignment.
//! - [`soft_dtw`] is a smooth version of DTW that has a gradient, which
//!   is what makes averaging under it an ordinary optimisation problem.
//!   [`soft_dtw_divergence`] removes its bias, so a series is at
//!   distance zero from itself.
//! - [`sbd`] slides one series along the other and keeps the best
//!   normalised cross-correlation. It ignores shift and scale, and with
//!   the `spectral` feature costs `O(n log n)` where DTW costs `O(n²)`. [`sbd_with_shift`] also
//!   returns the shift.
//! - [`lb_keogh`] is a cheap lower bound on windowed DTW, for skipping
//!   DTW computations that cannot win a nearest-neighbour search.
//!
//! [`Metric`] names one of these so a clustering model, or
//! [`pairwise_distances`] and [`cross_distances`], can be told which to
//! use. The matrix functions run in parallel.
//!
//! DTW and soft-DTW take series of different lengths. The DTW value is
//! the square root of the summed squared differences along the best
//! alignment, the convention of `tslearn` and `dtaidistance`. Soft-DTW
//! is left unrooted, as in Cuturi and Blondel (2017).

use rayon::prelude::*;

pub use crate::error::DistanceError;

/// Which distance to use between two series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Metric {
    /// Point-by-point distance. Series must be the same length.
    Euclidean,
    /// Dynamic time warping, see [`dtw_with_window`]. `window` is the
    /// Sakoe-Chiba radius, or `None` for no limit.
    Dtw {
        /// Sakoe-Chiba radius, or `None` for unconstrained warping.
        window: Option<usize>,
    },
    /// Soft-DTW with smoothing `gamma > 0`, see [`soft_dtw`].
    SoftDtw {
        /// Smoothing. Smaller is closer to DTW squared.
        gamma: f64,
    },
    /// Shape-based distance, see [`sbd`].
    Sbd,
}

impl Metric {
    /// Unconstrained DTW.
    pub fn dtw() -> Self {
        Metric::Dtw { window: None }
    }

    /// The distance between `x` and `y` under this metric.
    ///
    /// ```
    /// use gannet::stats::Metric;
    ///
    /// let d = Metric::dtw().distance(&[0.0, 1.0, 2.0], &[0.0, 0.0, 1.0, 2.0]).unwrap();
    /// assert_eq!(d, 0.0);
    /// ```
    pub fn distance(&self, x: &[f64], y: &[f64]) -> Result<f64, DistanceError> {
        match *self {
            Metric::Euclidean => euclidean(x, y),
            Metric::Dtw { window } => dtw_with_window(x, y, window),
            Metric::SoftDtw { gamma } => soft_dtw(x, y, gamma),
            Metric::Sbd => sbd(x, y),
        }
    }

    /// Checks the metric's own parameters.
    pub(crate) fn validate(&self) -> Result<(), DistanceError> {
        if let Metric::SoftDtw { gamma } = *self {
            if !valid_gamma(gamma) {
                return Err(DistanceError::InvalidGamma(gamma));
            }
        }
        Ok(())
    }

    /// The distance with no input checks. Lengths must already be
    /// compatible with the metric.
    pub(crate) fn distance_unchecked(&self, x: &[f64], y: &[f64]) -> f64 {
        match *self {
            Metric::Euclidean => euclidean_sq(x, y).sqrt(),
            Metric::Dtw { window } => dtw_sq_bounded(x, y, window, f64::INFINITY).sqrt(),
            Metric::SoftDtw { gamma } => soft_dtw_unchecked(x, y, gamma),
            Metric::Sbd => {
                let plan = Xcorr::new(x.len(), y.len());
                1.0 - plan.max_ncc(&plan.prepare(x), &plan.prepare(y)).0
            }
        }
    }
}

fn check_pair(x: &[f64], y: &[f64]) -> Result<(), DistanceError> {
    if x.is_empty() || y.is_empty() {
        return Err(DistanceError::Empty);
    }
    check_values(x)?;
    check_values(y)
}

/// Largest magnitude accepted. Squares of larger values, summed along a
/// path, could overflow to infinity.
const MAX_MAGNITUDE: f64 = 1e140;

/// Rejects NaN, infinities, and values past [`MAX_MAGNITUDE`].
pub(crate) fn check_values(values: &[f64]) -> Result<(), DistanceError> {
    // One pass in the common case: the comparison is false for NaN too.
    if values.iter().all(|v| v.abs() <= MAX_MAGNITUDE) {
        return Ok(());
    }
    if crate::validation::has_non_finite(values) {
        Err(DistanceError::NonFinite)
    } else {
        Err(DistanceError::TooLarge)
    }
}

/// Whether `gamma` is usable: positive, finite, and with a finite
/// reciprocal.
fn valid_gamma(gamma: f64) -> bool {
    gamma > 0.0 && gamma.is_finite() && (1.0 / gamma).is_finite()
}

pub(crate) fn euclidean_sq(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// Euclidean distance between two series of the same length.
///
/// ```
/// use gannet::stats::euclidean;
///
/// assert_eq!(euclidean(&[0.0, 0.0], &[3.0, 4.0]).unwrap(), 5.0);
/// ```
pub fn euclidean(x: &[f64], y: &[f64]) -> Result<f64, DistanceError> {
    check_pair(x, y)?;
    if x.len() != y.len() {
        return Err(DistanceError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    Ok(euclidean_sq(x, y).sqrt())
}

/// The Sakoe-Chiba band for a pair of lengths, as how far `j` may fall
/// below and rise above `i`: cell `(i, j)` is allowed when
/// `i − below <= j <= i + above`.
///
/// For equal lengths both are the radius. When the lengths differ the
/// band is slanted to run from corner to corner, so it reaches
/// `|n − m|` further on the side of the longer series. This is the band
/// of `tslearn` and `dtaidistance`.
#[inline]
pub(crate) fn band(n: usize, m: usize, window: Option<usize>) -> (usize, usize) {
    match window {
        Some(r) => (
            r.saturating_add(n.saturating_sub(m)),
            r.saturating_add(m.saturating_sub(n)),
        ),
        None => (n.max(m), n.max(m)),
    }
}

/// Squared DTW cost, giving up once it is certain to exceed `cutoff`
/// (a squared distance). Returns `INFINITY` when it gives up.
///
/// A row of the DTW table is one dependency chain: each cell waits on
/// the cell to its left. Rows are therefore filled two at a time, the
/// lower one a column behind the upper, so the two chains overlap in
/// the processor. The arithmetic and its order are those of the plain
/// row-by-row loop, and so is the result, bit for bit.
pub(crate) fn dtw_sq_bounded(x: &[f64], y: &[f64], window: Option<usize>, cutoff: f64) -> f64 {
    let (n, m) = (x.len(), y.len());
    let (lag, lead) = band(n, m, window);
    // `above` is the last finished row, `upper` and `lower` the pair
    // being filled. Cells just outside a row's band are kept infinite.
    let mut above = vec![f64::INFINITY; m + 2];
    let mut upper = vec![f64::INFINITY; m + 2];
    let mut lower = vec![f64::INFINITY; m + 2];
    above[0] = 0.0;
    let mut i = 1;
    while i < n {
        let lo1 = i.saturating_sub(lag).max(1);
        let hi1 = i.saturating_add(lead).min(m);
        let lo2 = (i + 1).saturating_sub(lag).max(1);
        let hi2 = (i + 1).saturating_add(lead).min(m);
        upper[lo1 - 1] = f64::INFINITY;
        lower[lo2 - 1] = f64::INFINITY;
        let (x1, x2) = (x[i - 1], x[i]);
        let mut left1 = f64::INFINITY;
        let mut left2 = f64::INFINITY;
        let mut row_min = f64::INFINITY;
        for j in lo1..=hi1 {
            let d = x1 - y[j - 1];
            let v = d * d + above[j].min(above[j - 1]).min(left1);
            upper[j] = v;
            left1 = v;
            let jj = j - 1;
            if jj >= lo2 {
                let d = x2 - y[jj - 1];
                let v = d * d + upper[jj].min(upper[jj - 1]).min(left2);
                lower[jj] = v;
                left2 = v;
                row_min = row_min.min(v);
            }
        }
        upper[hi1 + 1] = f64::INFINITY;
        for jj in hi1.max(lo2)..=hi2 {
            let d = x2 - y[jj - 1];
            let v = d * d + upper[jj].min(upper[jj - 1]).min(left2);
            lower[jj] = v;
            left2 = v;
            row_min = row_min.min(v);
        }
        lower[hi2 + 1] = f64::INFINITY;
        // Row minima never fall from one row to the next, so checking
        // every second row loses nothing.
        if row_min > cutoff {
            return f64::INFINITY;
        }
        std::mem::swap(&mut above, &mut lower);
        i += 2;
    }
    if i == n {
        let lo = n.saturating_sub(lag).max(1);
        let hi = n.saturating_add(lead).min(m);
        let xi = x[n - 1];
        let mut left = f64::INFINITY;
        for j in lo..=hi {
            let d = xi - y[j - 1];
            left = d * d + above[j].min(above[j - 1]).min(left);
        }
        // The band always reaches the last column of the last row.
        return if left > cutoff { f64::INFINITY } else { left };
    }
    above[m]
}

/// Dynamic time warping distance with no limit on the warping.
///
/// DTW finds the alignment of `x` and `y` that minimises the summed
/// squared differences, where each point of one series may match several
/// consecutive points of the other. The result is the square root of
/// that minimum. The series may differ in length.
///
/// Costs `O(n·m)` time and `O(m)` memory.
///
/// ```
/// use gannet::stats::dtw;
///
/// // The same shape, one step late: Euclidean sees a gap, DTW does not.
/// let x = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0];
/// let y = [0.0, 1.0, 2.0, 1.0, 0.0, 0.0];
/// assert_eq!(dtw(&x, &y).unwrap(), 0.0);
/// ```
pub fn dtw(x: &[f64], y: &[f64]) -> Result<f64, DistanceError> {
    dtw_with_window(x, y, None)
}

/// DTW limited to a Sakoe-Chiba band.
///
/// `window` is the radius: point `i` of `x` may only match points
/// `i − window ..= i + window` of `y`. `Some(0)` on equal lengths is the
/// Euclidean distance, and `None` is unconstrained [`dtw`]. A band keeps
/// the alignment from pairing far-apart times, and cuts the cost to
/// `O(n · window)`.
///
/// When the lengths differ, the band is slanted to run from corner to
/// corner: for `x` longer than `y` by `d`, point `i` may match
/// `i − d − window ..= i + window`. `tslearn` and `dtaidistance` use the
/// same band.
///
/// ```
/// use gannet::stats::{dtw_with_window, euclidean};
///
/// let x = [1.0, 3.0, 2.0, 5.0];
/// let y = [2.0, 1.0, 4.0, 4.0];
/// let banded = dtw_with_window(&x, &y, Some(0)).unwrap();
/// assert!((banded - euclidean(&x, &y).unwrap()).abs() < 1e-12);
/// ```
pub fn dtw_with_window(x: &[f64], y: &[f64], window: Option<usize>) -> Result<f64, DistanceError> {
    check_pair(x, y)?;
    Ok(dtw_sq_bounded(x, y, window, f64::INFINITY).sqrt())
}

/// DTW with the alignment kept, for [`dtw_path`] and DBA.
///
/// Costs live in two rolling rows. What is stored per cell is one byte
/// saying which neighbour it came from, and only for cells inside the
/// band, so an alignment needs `n` times the band width in bytes instead of a
/// full matrix of floats. The buffers are reused between calls.
#[derive(Default)]
pub(crate) struct Aligner {
    prev: Vec<f64>,
    curr: Vec<f64>,
    next: Vec<f64>,
    steps: Vec<u8>,
    width: usize,
    below: usize,
    n: usize,
    m: usize,
}

const STEP_DIAG: u8 = 0;
const STEP_UP: u8 = 1;
const STEP_LEFT: u8 = 2;

/// One DTW cell: its cost and which neighbour it came from.
///
/// Written as selects, not branches: which neighbour wins is close to a
/// coin toss, and a mispredicted branch costs more than the arithmetic.
#[inline(always)]
fn step(d: f64, diag: f64, up: f64, left: f64) -> (f64, u8) {
    let up_wins = up < diag;
    let above = if up_wins { up } else { diag };
    let above_dir = if up_wins { STEP_UP } else { STEP_DIAG };
    let left_wins = left < above;
    let best = if left_wins { left } else { above };
    let dir = if left_wins { STEP_LEFT } else { above_dir };
    (d * d + best, dir)
}

impl Aligner {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Aligns `x` to `y` and returns the squared DTW cost. Ties prefer
    /// the diagonal step, then the step that advances `x`.
    ///
    /// Rows are filled two at a time, as in [`dtw_sq_bounded`].
    pub(crate) fn align(&mut self, x: &[f64], y: &[f64], window: Option<usize>) -> f64 {
        let (n, m) = (x.len(), y.len());
        let (lag, lead) = band(n, m, window);
        let width = m.min(lag.saturating_add(lead).saturating_add(1));
        self.n = n;
        self.m = m;
        self.below = lag;
        self.width = width;
        self.steps.resize(n * width, STEP_DIAG);
        for row in [&mut self.prev, &mut self.curr, &mut self.next] {
            row.clear();
            row.resize(m + 2, f64::INFINITY);
        }
        self.prev[0] = 0.0;
        let (above, upper, lower) = (&mut self.prev, &mut self.curr, &mut self.next);
        let steps = &mut self.steps;
        let mut i = 1;
        while i < n {
            let lo1 = i.saturating_sub(lag).max(1);
            let hi1 = i.saturating_add(lead).min(m);
            let lo2 = (i + 1).saturating_sub(lag).max(1);
            let hi2 = (i + 1).saturating_add(lead).min(m);
            upper[lo1 - 1] = f64::INFINITY;
            lower[lo2 - 1] = f64::INFINITY;
            let (x1, x2) = (x[i - 1], x[i]);
            let base1 = (i - 1) * width;
            let base2 = i * width;
            let mut left1 = f64::INFINITY;
            let mut left2 = f64::INFINITY;
            for j in lo1..=hi1 {
                let (v, dir) = step(x1 - y[j - 1], above[j - 1], above[j], left1);
                upper[j] = v;
                left1 = v;
                steps[base1 + (j - lo1)] = dir;
                let jj = j - 1;
                if jj >= lo2 {
                    let (v, dir) = step(x2 - y[jj - 1], upper[jj - 1], upper[jj], left2);
                    lower[jj] = v;
                    left2 = v;
                    steps[base2 + (jj - lo2)] = dir;
                }
            }
            upper[hi1 + 1] = f64::INFINITY;
            for jj in hi1.max(lo2)..=hi2 {
                let (v, dir) = step(x2 - y[jj - 1], upper[jj - 1], upper[jj], left2);
                lower[jj] = v;
                left2 = v;
                steps[base2 + (jj - lo2)] = dir;
            }
            lower[hi2 + 1] = f64::INFINITY;
            std::mem::swap(above, lower);
            i += 2;
        }
        if i == n {
            let lo = n.saturating_sub(lag).max(1);
            let hi = n.saturating_add(lead).min(m);
            let xi = x[n - 1];
            let base = (n - 1) * width;
            let mut left = f64::INFINITY;
            for j in lo..=hi {
                let (v, dir) = step(xi - y[j - 1], above[j - 1], above[j], left);
                left = v;
                steps[base + (j - lo)] = dir;
            }
            return left;
        }
        above[m]
    }

    /// Walks the last alignment from the far corner back to the origin,
    /// calling `visit(i, j)` for every matched pair, last pair first.
    pub(crate) fn backtrack(&self, mut visit: impl FnMut(usize, usize)) {
        let (mut i, mut j) = (self.n, self.m);
        while i > 0 && j > 0 {
            visit(i - 1, j - 1);
            let lo = i.saturating_sub(self.below).max(1);
            match self.steps[(i - 1) * self.width + (j - lo)] {
                STEP_DIAG => {
                    i -= 1;
                    j -= 1;
                }
                STEP_UP => i -= 1,
                _ => j -= 1,
            }
        }
    }
}

/// DTW distance and the alignment that achieves it.
///
/// The path is a list of `(i, j)` pairs, meaning `x[i]` is matched with
/// `y[j]`. It starts at `(0, 0)`, ends at `(x.len() − 1, y.len() − 1)`,
/// and each step advances `i`, `j`, or both by one. When several
/// alignments tie, the diagonal step is preferred.
///
/// Costs `O(n·m)` time, or `O(n · window)` with a window, and one byte
/// of memory per cell visited.
///
/// ```
/// use gannet::stats::dtw_path;
///
/// let (d, path) = dtw_path(&[1.0, 2.0, 3.0], &[1.0, 2.0, 2.0, 3.0], None).unwrap();
/// assert_eq!(d, 0.0);
/// assert_eq!(path, vec![(0, 0), (1, 1), (1, 2), (2, 3)]);
/// ```
pub fn dtw_path(
    x: &[f64],
    y: &[f64],
    window: Option<usize>,
) -> Result<(f64, Vec<(usize, usize)>), DistanceError> {
    check_pair(x, y)?;
    let mut aligner = Aligner::new();
    let total = aligner.align(x, y, window);
    let mut path = Vec::with_capacity(x.len() + y.len());
    aligner.backtrack(|i, j| path.push((i, j)));
    path.reverse();
    Ok((total.sqrt(), path))
}

/// Upper and lower running envelope of `y` over `±radius`, the pair
/// [`lb_keogh`] compares against.
pub(crate) fn envelope(y: &[f64], radius: usize) -> (Vec<f64>, Vec<f64>) {
    use std::collections::VecDeque;
    let n = y.len();
    let mut upper = vec![0.0; n];
    let mut lower = vec![0.0; n];
    let mut maxq: VecDeque<usize> = VecDeque::new();
    let mut minq: VecDeque<usize> = VecDeque::new();
    let mut next = 0usize;
    for i in 0..n {
        let hi = i.saturating_add(radius).min(n - 1);
        while next <= hi {
            while maxq.back().is_some_and(|&b| y[b] <= y[next]) {
                maxq.pop_back();
            }
            maxq.push_back(next);
            while minq.back().is_some_and(|&b| y[b] >= y[next]) {
                minq.pop_back();
            }
            minq.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(radius);
        while maxq.front().is_some_and(|&f| f < lo) {
            maxq.pop_front();
        }
        while minq.front().is_some_and(|&f| f < lo) {
            minq.pop_front();
        }
        upper[i] = y[maxq[0]];
        lower[i] = y[minq[0]];
    }
    (upper, lower)
}

/// Squared LB_Keogh of `x` against a precomputed envelope, giving up
/// once it passes `cutoff`.
#[inline]
pub(crate) fn lb_keogh_sq(x: &[f64], upper: &[f64], lower: &[f64], cutoff: f64) -> f64 {
    let mut acc = 0.0;
    for ((&v, &u), &l) in x.iter().zip(upper).zip(lower) {
        if v > u {
            acc += (v - u) * (v - u);
        } else if v < l {
            acc += (l - v) * (l - v);
        }
        if acc > cutoff {
            break;
        }
    }
    acc
}

/// LB_Keogh, a lower bound on [`dtw_with_window`] for series of the
/// same length.
///
/// It builds the band `y` can reach within `±window` and measures how
/// far `x` falls outside it. That is never more than the DTW distance
/// with the same window, and costs `O(n)`. In a nearest-neighbour search
/// a candidate whose bound already exceeds the best distance found can
/// be skipped without running DTW.
///
/// ```
/// use gannet::stats::{dtw_with_window, lb_keogh};
///
/// let x = [0.0, 1.0, 5.0, 1.0, 0.0, 0.0];
/// let y = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0];
/// let bound = lb_keogh(&x, &y, 1).unwrap();
/// assert!(bound <= dtw_with_window(&x, &y, Some(1)).unwrap());
/// assert!(bound > 0.0);
/// ```
pub fn lb_keogh(x: &[f64], y: &[f64], window: usize) -> Result<f64, DistanceError> {
    check_pair(x, y)?;
    if x.len() != y.len() {
        return Err(DistanceError::LengthMismatch {
            expected: x.len(),
            got: y.len(),
        });
    }
    let (upper, lower) = envelope(y, window);
    Ok(lb_keogh_sq(x, &upper, &lower, f64::INFINITY).sqrt())
}

/// Piecewise-polynomial table for `g(t) = ln(1 + exp(−t))`, `t >= 0`.
///
/// The smooth minimum of two values is `min(a, b) − γ · g(|a − b| / γ)`,
/// so this one function is all soft-DTW needs. Calling `exp` and
/// `ln_1p` for it costs about 10 ns a time on mixed inputs, most of it
/// in branches inside those routines. Here `[0, 37)` is cut into pieces
/// of width 1/8, each holding the degree-7 polynomial through `g` at
/// its eight Chebyshev points. The interpolation error is below
/// `1e-15`, a lookup is branch-free, and past 37 the function is under
/// `1e-16` and taken as zero.
struct SoftplusTable {
    pieces: Vec<Piece>,
}

/// Monomial coefficients in `u ∈ [−1, 1]` across one piece. One cache
/// line.
#[repr(align(64))]
#[derive(Clone, Copy)]
struct Piece([f64; 8]);

const PIECES_PER_UNIT: f64 = 8.0;
const SOFTPLUS_PIECES: usize = 37 * 8;

impl SoftplusTable {
    fn build() -> Self {
        use std::f64::consts::PI;
        let mut pieces = Vec::with_capacity(SOFTPLUS_PIECES + 1);
        for k in 0..SOFTPLUS_PIECES {
            // Chebyshev coefficients of the interpolant through the
            // eight Chebyshev points of the piece.
            let mut cheb = [0.0; 8];
            for j in 0..8 {
                let angle = PI * (j as f64 + 0.5) / 8.0;
                let t = (k as f64 + 0.5 * (angle.cos() + 1.0)) / PIECES_PER_UNIT;
                let g = (-t).exp().ln_1p();
                for (order, c) in cheb.iter_mut().enumerate() {
                    *c += g * (order as f64 * angle).cos();
                }
            }
            cheb[0] /= 8.0;
            cheb[1..].iter_mut().for_each(|c| *c /= 4.0);
            // Chebyshev polynomials T0..T7 written out in powers of u.
            let a = cheb;
            pieces.push(Piece([
                a[0] - a[2] + a[4] - a[6],
                a[1] - 3.0 * a[3] + 5.0 * a[5] - 7.0 * a[7],
                2.0 * a[2] - 8.0 * a[4] + 18.0 * a[6],
                4.0 * a[3] - 20.0 * a[5] + 56.0 * a[7],
                8.0 * a[4] - 48.0 * a[6],
                16.0 * a[5] - 112.0 * a[7],
                32.0 * a[6],
                64.0 * a[7],
            ]));
        }
        // Everything past the table is zero.
        pieces.push(Piece([0.0; 8]));
        Self { pieces }
    }

    fn get() -> &'static Self {
        static TABLE: std::sync::OnceLock<SoftplusTable> = std::sync::OnceLock::new();
        TABLE.get_or_init(Self::build)
    }

    /// The piece holding `t` and the position `u ∈ [−1, 1)` inside it.
    /// An infinite `t` lands on the zero piece.
    #[inline(always)]
    fn locate(&self, t: f64) -> (&[f64; 8], f64) {
        let scaled = t * PIECES_PER_UNIT;
        let k = (scaled as usize).min(SOFTPLUS_PIECES);
        let u = if k < SOFTPLUS_PIECES {
            2.0 * (scaled - k as f64) - 1.0
        } else {
            0.0
        };
        (&self.pieces[k].0, u)
    }

    /// `ln(1 + exp(−t))` for `t >= 0`.
    #[inline(always)]
    fn value(&self, t: f64) -> f64 {
        let (c, u) = self.locate(t);
        let u2 = u * u;
        let u4 = u2 * u2;
        // Estrin's scheme: the same polynomial as Horner's, in three
        // levels instead of a chain of seven.
        (c[0] + c[1] * u + (c[2] + c[3] * u) * u2)
            + ((c[4] + c[5] * u) + (c[6] + c[7] * u) * u2) * u4
    }

    /// `ln(1 + exp(−t))` and `exp(−t) / (1 + exp(−t))`, which is minus
    /// its derivative.
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    #[inline(always)]
    fn value_and_ratio_share(&self, t: f64) -> (f64, f64) {
        let (c, u) = self.locate(t);
        let u2 = u * u;
        let u4 = u2 * u2;
        let value = (c[0] + c[1] * u + (c[2] + c[3] * u) * u2)
            + ((c[4] + c[5] * u) + (c[6] + c[7] * u) * u2) * u4;
        let slope = (c[1] + 2.0 * c[2] * u + (3.0 * c[3] + 4.0 * c[4] * u) * u2)
            + ((5.0 * c[5] + 6.0 * c[6] * u) + 7.0 * c[7] * u2) * u4;
        // du/dt is twice the pieces per unit.
        (value, (-slope * 2.0 * PIECES_PER_UNIT).clamp(0.0, 0.5))
    }
}

/// Smooth minimum of two values, `−γ · ln(exp(−a / γ) + exp(−b / γ))`.
#[inline(always)]
fn softmin2(table: &SoftplusTable, a: f64, b: f64, gamma: f64, inv_gamma: f64) -> f64 {
    let low = a.min(b);
    if low == f64::INFINITY {
        return f64::INFINITY;
    }
    low - gamma * table.value((a - b).abs() * inv_gamma)
}

/// [`softmin2`] and the share of the sum that `a` contributes.
#[cfg_attr(not(feature = "models"), allow(dead_code))]
#[inline(always)]
fn softmin2_share(table: &SoftplusTable, a: f64, b: f64, gamma: f64, inv_gamma: f64) -> (f64, f64) {
    let low = a.min(b);
    if low == f64::INFINITY {
        return (f64::INFINITY, 0.0);
    }
    let (g, high_share) = table.value_and_ratio_share((a - b).abs() * inv_gamma);
    let share = if a <= b { 1.0 - high_share } else { high_share };
    (low - gamma * g, share)
}

/// Smooth minimum of the three DTW predecessors.
///
/// A three-way smooth minimum is two two-way ones. The first joins the
/// two cells of the row above and does not depend on the cell to the
/// left, so only the second sits on the chain that runs along a row.
#[inline(always)]
fn softmin3(
    table: &SoftplusTable,
    up: f64,
    diag: f64,
    left: f64,
    gamma: f64,
    inv_gamma: f64,
) -> f64 {
    let above = softmin2(table, up, diag, gamma, inv_gamma);
    softmin2(table, above, left, gamma, inv_gamma)
}

/// [`softmin3`] and the shares of the sum owed to `up` and to `diag`.
/// What is left is the share of `left`.
#[cfg_attr(not(feature = "models"), allow(dead_code))]
#[inline(always)]
fn softmin3_shares(
    table: &SoftplusTable,
    up: f64,
    diag: f64,
    left: f64,
    gamma: f64,
    inv_gamma: f64,
) -> (f64, f64, f64) {
    let (above, up_in_above) = softmin2_share(table, up, diag, gamma, inv_gamma);
    let (value, above_share) = softmin2_share(table, above, left, gamma, inv_gamma);
    let up_share = above_share * up_in_above;
    (value, up_share, above_share - up_share)
}

/// Rows advanced together by [`soft_forward`].
const WAVE: usize = 4;

/// Where [`soft_forward`] records each cell's `up` and `diag` shares:
/// two row-major buffers and their row stride.
type ShareSink<'a> = (&'a mut [f64], &'a mut [f64], usize);

/// The soft-DTW forward recurrence. Returns the value at the far corner.
///
/// Each cell needs a smooth minimum involving the cell to its left, so
/// a row is one long dependency chain and a row-by-row loop runs at the
/// latency of that step, not its throughput. This advances `WAVE` rows
/// at once, each one column behind the row above it. The rows' chains
/// are independent, so the processor overlaps them.
fn soft_forward(x: &[f64], y: &[f64], gamma: f64, mut shares: Option<ShareSink<'_>>) -> f64 {
    let (n, m) = (x.len(), y.len());
    let inv_gamma = 1.0 / gamma;
    let table = SoftplusTable::get();
    let w = m + 1;
    // Row 0 of the buffer is the last row of the previous block.
    let mut rows = vec![f64::INFINITY; (WAVE + 1) * w];
    rows[0] = 0.0;
    let mut done = 0;
    while done < n {
        let block = WAVE.min(n - done);
        for r in 1..=block {
            rows[r * w] = f64::INFINITY;
        }
        for t in 1..m + block {
            let r_lo = (t + 1).saturating_sub(m).max(1);
            let r_hi = block.min(t);
            for r in r_lo..=r_hi {
                let j = t + 1 - r;
                let up = rows[(r - 1) * w + j];
                let diag = rows[(r - 1) * w + j - 1];
                let left = rows[r * w + j - 1];
                let d = x[done + r - 1] - y[j - 1];
                let soft = match shares.as_mut() {
                    Some((up_out, diag_out, stride)) => {
                        let (soft, up_share, diag_share) =
                            softmin3_shares(table, up, diag, left, gamma, inv_gamma);
                        let at = (done + r) * *stride + j;
                        up_out[at] = up_share;
                        diag_out[at] = diag_share;
                        soft
                    }
                    None => softmin3(table, up, diag, left, gamma, inv_gamma),
                };
                rows[r * w + j] = d * d + soft;
            }
        }
        rows.copy_within(block * w..(block + 1) * w, 0);
        done += block;
    }
    rows[m]
}

pub(crate) fn soft_dtw_unchecked(x: &[f64], y: &[f64], gamma: f64) -> f64 {
    soft_forward(x, y, gamma, None)
}

/// Soft-DTW value of `x` against `y` and its gradient with respect to
/// `x`, added into `grad` scaled by `weight`. `up` and `diag` are
/// scratch.
///
/// The forward pass keeps, for each cell, the share of its smooth
/// minimum that came from the cell above and from the diagonal. Those
/// shares are exactly the factors the backward pass of Cuturi and
/// Blondel (2017, algorithm 2) recomputes with three more exponentials
/// per cell, so the backward pass here needs none.
#[cfg_attr(not(feature = "models"), allow(dead_code))]
pub(crate) fn soft_dtw_grad(
    x: &[f64],
    y: &[f64],
    gamma: f64,
    weight: f64,
    grad: &mut [f64],
    up: &mut Vec<f64>,
    diag: &mut Vec<f64>,
) -> f64 {
    let (n, m) = (x.len(), y.len());
    let w = m + 2;
    up.clear();
    up.resize((n + 2) * w, 0.0);
    diag.clear();
    diag.resize((n + 2) * w, 0.0);
    let value = soft_forward(
        x,
        y,
        gamma,
        Some((up.as_mut_slice(), diag.as_mut_slice(), w)),
    );
    // e[j] holds E[i][j], the weight of cell (i, j) in the gradient.
    // Rows n + 1 and column m + 1 are zero.
    let mut e_below = vec![0.0; w];
    let mut e_row = vec![0.0; w];
    for i in (1..=n).rev() {
        let xi = x[i - 1];
        let mut row_grad = 0.0;
        e_row[m + 1] = 0.0;
        for j in (1..=m).rev() {
            let eij = if i == n && j == m {
                1.0
            } else {
                // Left share of cell (i, j + 1) is what its up and
                // diagonal shares leave.
                let left_share = if j < m {
                    (1.0 - up[i * w + j + 1] - diag[i * w + j + 1]).max(0.0)
                } else {
                    0.0
                };
                e_below[j] * up[(i + 1) * w + j]
                    + e_row[j + 1] * left_share
                    + e_below[j + 1] * diag[(i + 1) * w + j + 1]
            };
            e_row[j] = eij;
            row_grad += eij * 2.0 * (xi - y[j - 1]);
        }
        grad[i - 1] += weight * row_grad;
        std::mem::swap(&mut e_below, &mut e_row);
    }
    value
}

/// Soft-DTW discrepancy (Cuturi and Blondel, 2017).
///
/// DTW takes the minimum cost over all alignments. Soft-DTW replaces
/// that hard minimum with a smooth one controlled by `gamma > 0`, so the
/// result is differentiable in both series. As `gamma` shrinks it
/// approaches the squared DTW distance. Larger values blend in more of
/// the near-optimal alignments.
///
/// The value is in squared units and is not a true distance: it can be
/// negative, and a series is not at zero from itself. Use
/// [`soft_dtw_divergence`] when that matters.
///
/// Costs `O(n·m)` time and `O(m)` memory.
///
/// ```
/// use gannet::stats::{dtw, soft_dtw};
///
/// let x = [1.0, 2.0, 4.0, 3.0];
/// let y = [1.0, 3.0, 4.0, 2.0];
/// let hard = dtw(&x, &y).unwrap().powi(2);
/// let soft = soft_dtw(&x, &y, 1e-3).unwrap();
/// assert!((hard - soft).abs() < 1e-2);
/// ```
pub fn soft_dtw(x: &[f64], y: &[f64], gamma: f64) -> Result<f64, DistanceError> {
    check_pair(x, y)?;
    if !valid_gamma(gamma) {
        return Err(DistanceError::InvalidGamma(gamma));
    }
    Ok(soft_dtw_unchecked(x, y, gamma))
}

/// Soft-DTW divergence: soft-DTW with its self-similarity removed.
///
/// `soft_dtw(x, y) − (soft_dtw(x, x) + soft_dtw(y, y)) / 2`. Unlike raw
/// [`soft_dtw`] it is zero when the series are equal and non-negative
/// otherwise (Blondel, Mensch and Vert, 2021).
///
/// ```
/// use gannet::stats::soft_dtw_divergence;
///
/// let x = [1.0, 2.0, 4.0, 3.0];
/// assert!(soft_dtw_divergence(&x, &x, 1.0).unwrap().abs() < 1e-12);
/// assert!(soft_dtw_divergence(&x, &[0.0, 5.0, 1.0], 1.0).unwrap() > 0.0);
/// ```
pub fn soft_dtw_divergence(x: &[f64], y: &[f64], gamma: f64) -> Result<f64, DistanceError> {
    let xy = soft_dtw(x, y, gamma)?;
    Ok(xy - 0.5 * (soft_dtw_unchecked(x, x, gamma) + soft_dtw_unchecked(y, y, gamma)))
}

#[cfg(feature = "spectral")]
mod fft_impl {
    use realfft::num_complex::Complex;
    use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
    use std::sync::Arc;

    pub(crate) type Spectrum = Vec<Complex<f64>>;

    pub(crate) struct Plan {
        len: usize,
        forward: Arc<dyn RealToComplex<f64>>,
        inverse: Arc<dyn ComplexToReal<f64>>,
    }

    impl Plan {
        pub(crate) fn new(len: usize) -> Self {
            let mut planner = RealFftPlanner::<f64>::new();
            Self {
                len,
                forward: planner.plan_fft_forward(len),
                inverse: planner.plan_fft_inverse(len),
            }
        }

        pub(crate) fn spectrum(&self, x: &[f64]) -> Spectrum {
            let mut input = vec![0.0; self.len];
            input[..x.len()].copy_from_slice(x);
            let mut out = self.forward.make_output_vec();
            self.forward
                .process(&mut input, &mut out)
                .expect("buffers are sized by the plan");
            out
        }

        /// Circular cross-correlation: `out[k] = Σ_t a[t + k] · b[t]`.
        pub(crate) fn correlate(&self, a: &Spectrum, b: &Spectrum) -> Vec<f64> {
            let mut prod: Spectrum = a.iter().zip(b).map(|(p, q)| p * q.conj()).collect();
            // The DC and Nyquist bins of a real signal are real. Clear
            // the rounding residue, which the inverse transform rejects.
            if let Some(first) = prod.first_mut() {
                first.im = 0.0;
            }
            if let Some(last) = prod.last_mut() {
                last.im = 0.0;
            }
            let mut out = vec![0.0; self.len];
            let _ = self.inverse.process(&mut prod, &mut out);
            let scale = 1.0 / self.len as f64;
            for v in &mut out {
                *v *= scale;
            }
            out
        }
    }
}

/// A series readied for repeated cross-correlation: its norm, and its
/// spectrum when the FFT path is in use.
pub(crate) struct Prepared {
    values: Vec<f64>,
    norm: f64,
    #[cfg(feature = "spectral")]
    spectrum: fft_impl::Spectrum,
}

impl Prepared {
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    pub(crate) fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Cross-correlation engine for the shape-based distance. Holds the FFT
/// plans so a clustering run plans once and transforms each series once.
pub(crate) struct Xcorr {
    #[cfg(feature = "spectral")]
    plan: Option<fft_impl::Plan>,
}

/// Below this many multiply-adds the direct sum beats the FFT.
#[cfg(feature = "spectral")]
const DIRECT_XCORR_LIMIT: usize = 48 * 48;

impl Xcorr {
    /// An engine for series up to the two given lengths.
    pub(crate) fn new(max_len_x: usize, max_len_y: usize) -> Self {
        #[cfg(feature = "spectral")]
        {
            let plan = (max_len_x * max_len_y > DIRECT_XCORR_LIMIT)
                .then(|| fft_impl::Plan::new((max_len_x + max_len_y - 1).next_power_of_two()));
            Self { plan }
        }
        #[cfg(not(feature = "spectral"))]
        {
            let _ = (max_len_x, max_len_y);
            Self {}
        }
    }

    pub(crate) fn prepare(&self, x: &[f64]) -> Prepared {
        // The distance ignores scale, so a series far from unit size is
        // brought to it first. Otherwise its squares overflow or vanish.
        let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let values: Vec<f64> = if peak > 0.0 && !(1e-100..=1e100).contains(&peak) {
            x.iter().map(|v| v / peak).collect()
        } else {
            x.to_vec()
        };
        let norm = values.iter().map(|v| v * v).sum::<f64>().sqrt();
        Prepared {
            #[cfg(feature = "spectral")]
            spectrum: self
                .plan
                .as_ref()
                .map(|p| p.spectrum(&values))
                .unwrap_or_default(),
            values,
            norm,
        }
    }

    /// The largest normalised cross-correlation of `a` against `b` and
    /// the shift `s` where it occurs: moving `b` right by `s` steps
    /// lines it up with `a`. Ties go to the smallest shift.
    pub(crate) fn max_ncc(&self, a: &Prepared, b: &Prepared) -> (f64, isize) {
        let denom = a.norm * b.norm;
        if denom <= f64::MIN_POSITIVE {
            return (0.0, 0);
        }
        let (na, nb) = (a.len() as isize, b.len() as isize);
        let mut best = f64::NEG_INFINITY;
        let mut best_shift = 0isize;
        #[cfg(feature = "spectral")]
        if let Some(plan) = &self.plan {
            let cc = plan.correlate(&a.spectrum, &b.spectrum);
            let len = cc.len() as isize;
            for s in (1 - nb)..na {
                let v = cc[if s < 0 {
                    (len + s) as usize
                } else {
                    s as usize
                }];
                if v > best {
                    best = v;
                    best_shift = s;
                }
            }
            return ((best / denom).clamp(-1.0, 1.0), best_shift);
        }
        for s in (1 - nb)..na {
            // Σ_t a[t + s] · b[t] over the overlap.
            let t_lo = (-s).max(0);
            let t_hi = nb.min(na - s);
            let mut v = 0.0;
            for t in t_lo..t_hi {
                v += a.values[(t + s) as usize] * b.values[t as usize];
            }
            if v > best {
                best = v;
                best_shift = s;
            }
        }
        ((best / denom).clamp(-1.0, 1.0), best_shift)
    }
}

/// Shape-based distance (Paparrizos and Gravano, 2015).
///
/// Slides `y` along `x`, computes the cross-correlation at every shift,
/// normalises by the two norms, and returns one minus the largest value.
/// The result is in `[0, 2]`: `0` for the same shape at any shift and
/// any positive scale, and larger the less the two can be made to
/// overlap.
///
/// SBD does not remove a level offset. Standardise the series first
/// (see [`standardize`](crate::transforms::standardize)) unless the
/// level is part of what you want compared.
/// [`kshape`](crate::models::clustering::kshape) does this itself.
///
/// If either series is all zeros there is no shape to compare, and the
/// distance is `1`.
///
/// With the `spectral` feature the cross-correlation uses an FFT and
/// costs `O(n log n)`. Without it, or for short series, it is a direct
/// `O(n·m)` sum.
///
/// ```
/// use gannet::stats::sbd;
///
/// let x = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 0.0];
/// let shifted_and_scaled = [0.0, 0.0, 0.0, 0.0, 3.0, 6.0, 3.0, 0.0];
/// assert!(sbd(&x, &shifted_and_scaled).unwrap() < 1e-12);
/// ```
pub fn sbd(x: &[f64], y: &[f64]) -> Result<f64, DistanceError> {
    sbd_with_shift(x, y).map(|(d, _)| d)
}

/// [`sbd`] and the shift that achieves it.
///
/// The shift `s` says how to line `y` up with `x`: move `y` right by `s`
/// steps (left when negative).
///
/// ```
/// use gannet::stats::sbd_with_shift;
///
/// let x = [0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
/// let y = [1.0, 2.0, 1.0, 0.0, 0.0, 0.0];
/// let (d, shift) = sbd_with_shift(&x, &y).unwrap();
/// assert!(d < 1e-12);
/// assert_eq!(shift, 3);
/// ```
pub fn sbd_with_shift(x: &[f64], y: &[f64]) -> Result<(f64, isize), DistanceError> {
    check_pair(x, y)?;
    let plan = Xcorr::new(x.len(), y.len());
    let (ncc, shift) = plan.max_ncc(&plan.prepare(x), &plan.prepare(y));
    Ok((1.0 - ncc, shift))
}

/// Checks a collection for use with `metric`, returning the views.
pub(crate) fn check_collection<S: AsRef<[f64]>>(
    series: &[S],
    metric: Metric,
) -> Result<Vec<&[f64]>, DistanceError> {
    metric.validate()?;
    let views: Vec<&[f64]> = series.iter().map(|s| s.as_ref()).collect();
    for v in &views {
        if v.is_empty() {
            return Err(DistanceError::Empty);
        }
        check_values(v)?;
    }
    if metric == Metric::Euclidean {
        if let Some(first) = views.first() {
            for v in &views {
                if v.len() != first.len() {
                    return Err(DistanceError::LengthMismatch {
                        expected: first.len(),
                        got: v.len(),
                    });
                }
            }
        }
    }
    Ok(views)
}

/// A reusable way to measure one metric over a fixed collection: for
/// SBD it plans the FFT once and transforms each series once.
pub(crate) enum Measurer {
    Plain(Metric),
    Sbd(Xcorr),
}

impl Measurer {
    pub(crate) fn new(metric: Metric, max_len: usize) -> Self {
        match metric {
            Metric::Sbd => Measurer::Sbd(Xcorr::new(max_len, max_len)),
            other => Measurer::Plain(other),
        }
    }
}

fn max_len(a: &[&[f64]]) -> usize {
    a.iter().map(|s| s.len()).max().unwrap_or(0)
}

/// Distance between every pair in a collection, as a symmetric matrix
/// with a zero diagonal.
///
/// Row `i`, column `j` is the distance between `series[i]` and
/// `series[j]`. Each pair is computed once, in parallel. Pass the result
/// to [`kmedoids_precomputed`](crate::models::clustering::kmedoids_precomputed)
/// or [`silhouette_score`](crate::models::clustering::silhouette_score).
///
/// Under [`Metric::SoftDtw`] the diagonal holds `soft_dtw(x, x)`, which
/// is not zero, and entries can be negative. Those two functions reject
/// such a matrix. [`kmedoids`](crate::models::clustering::kmedoids)
/// handles soft-DTW itself.
///
/// ```
/// use gannet::stats::{pairwise_distances, Metric};
///
/// let series = vec![vec![0.0, 1.0, 2.0], vec![0.0, 0.0, 1.0, 2.0], vec![5.0, 5.0, 5.0]];
/// let d = pairwise_distances(&series, Metric::dtw()).unwrap();
/// assert_eq!(d[0][1], 0.0);
/// assert_eq!(d[0][2], d[2][0]);
/// ```
pub fn pairwise_distances<S: AsRef<[f64]> + Sync>(
    series: &[S],
    metric: Metric,
) -> Result<Vec<Vec<f64>>, DistanceError> {
    let views = check_collection(series, metric)?;
    Ok(pairwise_unchecked(&views, metric))
}

pub(crate) fn pairwise_unchecked(views: &[&[f64]], metric: Metric) -> Vec<Vec<f64>> {
    let n = views.len();
    let soft = matches!(metric, Metric::SoftDtw { .. });
    let upper: Vec<Vec<f64>> = match Measurer::new(metric, max_len(views)) {
        Measurer::Sbd(plan) => {
            let prepared: Vec<Prepared> = views.par_iter().map(|v| plan.prepare(v)).collect();
            (0..n)
                .into_par_iter()
                .map(|i| {
                    (i + 1..n)
                        .map(|j| 1.0 - plan.max_ncc(&prepared[i], &prepared[j]).0)
                        .collect()
                })
                .collect()
        }
        Measurer::Plain(metric) => (0..n)
            .into_par_iter()
            .map(|i| {
                (i + 1..n)
                    .map(|j| metric.distance_unchecked(views[i], views[j]))
                    .collect()
            })
            .collect(),
    };
    let mut out = vec![vec![0.0; n]; n];
    for i in 0..n {
        if soft {
            out[i][i] = metric.distance_unchecked(views[i], views[i]);
        }
        for (offset, &d) in upper[i].iter().enumerate() {
            let j = i + 1 + offset;
            out[i][j] = d;
            out[j][i] = d;
        }
    }
    out
}

/// Distance from every series in `a` to every series in `b`.
///
/// Row `i`, column `j` is the distance between `a[i]` and `b[j]`.
/// Computed in parallel.
///
/// ```
/// use gannet::stats::{cross_distances, Metric};
///
/// let a = vec![vec![0.0, 1.0, 2.0]];
/// let b = vec![vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 0.0]];
/// let d = cross_distances(&a, &b, Metric::Euclidean).unwrap();
/// assert_eq!(d[0][0], 0.0);
/// assert!(d[0][1] > 0.0);
/// ```
pub fn cross_distances<A, B>(
    a: &[A],
    b: &[B],
    metric: Metric,
) -> Result<Vec<Vec<f64>>, DistanceError>
where
    A: AsRef<[f64]> + Sync,
    B: AsRef<[f64]> + Sync,
{
    let va = check_collection(a, metric)?;
    let vb = check_collection(b, metric)?;
    if metric == Metric::Euclidean {
        if let (Some(x), Some(y)) = (va.first(), vb.first()) {
            if x.len() != y.len() {
                return Err(DistanceError::LengthMismatch {
                    expected: x.len(),
                    got: y.len(),
                });
            }
        }
    }
    Ok(
        match Measurer::new(metric, max_len(&va).max(max_len(&vb))) {
            Measurer::Sbd(plan) => {
                let pa: Vec<Prepared> = va.par_iter().map(|v| plan.prepare(v)).collect();
                let pb: Vec<Prepared> = vb.par_iter().map(|v| plan.prepare(v)).collect();
                pa.par_iter()
                    .map(|x| pb.iter().map(|y| 1.0 - plan.max_ncc(x, y).0).collect())
                    .collect()
            }
            Measurer::Plain(metric) => va
                .par_iter()
                .map(|x| vb.iter().map(|y| metric.distance_unchecked(x, y)).collect())
                .collect(),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Textbook `O(n·m)` DTW over the full matrix, for checking the
    /// rolling and banded versions.
    fn dtw_reference(x: &[f64], y: &[f64], window: Option<usize>) -> f64 {
        let (n, m) = (x.len(), y.len());
        let (lag, lead) = band(n, m, window);
        let mut c = vec![vec![f64::INFINITY; m + 1]; n + 1];
        c[0][0] = 0.0;
        for i in 1..=n {
            for j in 1..=m {
                if j + lag < i || j > i + lead {
                    continue;
                }
                let d = (x[i - 1] - y[j - 1]).powi(2);
                c[i][j] = d + c[i - 1][j].min(c[i][j - 1]).min(c[i - 1][j - 1]);
            }
        }
        c[n][m].sqrt()
    }

    fn wave(n: usize, phase: f64, freq: f64) -> Vec<f64> {
        (0..n)
            .map(|t| (freq * t as f64 + phase).sin() + 0.1 * ((t * 7 % 5) as f64))
            .collect()
    }

    #[test]
    fn dtw_matches_reference_with_and_without_window() {
        let x = wave(37, 0.0, 0.31);
        let y = wave(52, 0.9, 0.27);
        for window in [None, Some(0), Some(3), Some(10), Some(100)] {
            let got = dtw_with_window(&x, &y, window).unwrap();
            assert!(
                close(got, dtw_reference(&x, &y, window), 1e-12),
                "{window:?}"
            );
            let (d, path) = dtw_path(&x, &y, window).unwrap();
            assert!(close(d, got, 1e-12));
            let along: f64 = path.iter().map(|&(i, j)| (x[i] - y[j]).powi(2)).sum();
            assert!(close(along.sqrt(), got, 1e-10));
        }
    }

    #[test]
    fn dtw_known_value() {
        // dtaidistance's documented example.
        let s1 = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let s2 = [0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(close(dtw(&s1, &s2).unwrap(), 2.0_f64.sqrt(), 1e-12));
    }

    #[test]
    fn dtw_path_is_monotone_and_spans_both_series() {
        let x = wave(20, 0.0, 0.5);
        let y = wave(31, 1.0, 0.4);
        let (_, path) = dtw_path(&x, &y, Some(4)).unwrap();
        assert_eq!(path[0], (0, 0));
        assert_eq!(*path.last().unwrap(), (19, 30));
        for pair in path.windows(2) {
            let (di, dj) = (pair[1].0 - pair[0].0, pair[1].1 - pair[0].1);
            assert!(di <= 1 && dj <= 1 && di + dj >= 1);
        }
    }

    #[test]
    fn early_abandon_never_changes_a_distance_under_the_cutoff() {
        let x = wave(40, 0.0, 0.3);
        let y = wave(40, 0.5, 0.3);
        let full = dtw_sq_bounded(&x, &y, Some(5), f64::INFINITY);
        assert_eq!(dtw_sq_bounded(&x, &y, Some(5), full), full);
        assert_eq!(dtw_sq_bounded(&x, &y, Some(5), full * 0.01), f64::INFINITY);
    }

    #[test]
    fn lb_keogh_bounds_dtw() {
        for seed in 0..20 {
            let x = wave(45, seed as f64, 0.2 + 0.03 * seed as f64);
            let y = wave(45, 2.0 * seed as f64, 0.5);
            for w in [0, 1, 4, 44] {
                let lb = lb_keogh(&x, &y, w).unwrap();
                let d = dtw_with_window(&x, &y, Some(w)).unwrap();
                assert!(lb <= d + 1e-12, "seed {seed} w {w}: {lb} > {d}");
            }
        }
        let x = wave(10, 0.0, 0.3);
        assert!(close(
            lb_keogh(&x, &wave(10, 1.0, 0.3), 0).unwrap(),
            euclidean(&x, &wave(10, 1.0, 0.3)).unwrap(),
            1e-12
        ));
    }

    #[test]
    fn envelope_matches_brute_force() {
        let y = wave(30, 0.3, 0.7);
        for r in [0, 1, 3, 29, 100] {
            let (u, l) = envelope(&y, r);
            for i in 0..y.len() {
                let lo = i.saturating_sub(r);
                let hi = (i + r).min(y.len() - 1);
                let mx = y[lo..=hi].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mn = y[lo..=hi].iter().cloned().fold(f64::INFINITY, f64::min);
                assert_eq!((u[i], l[i]), (mx, mn));
            }
        }
    }

    #[test]
    fn softplus_table_matches_the_closed_form() {
        let table = SoftplusTable::get();
        let mut worst_value = 0.0_f64;
        let mut worst_share = 0.0_f64;
        for step in 0..400_000 {
            let t = step as f64 * 1e-4;
            let ratio = (-t).exp();
            let (g, share) = table.value_and_ratio_share(t);
            worst_value = worst_value.max((g - ratio.ln_1p()).abs());
            worst_value = worst_value.max((table.value(t) - ratio.ln_1p()).abs());
            worst_share = worst_share.max((share - ratio / (1.0 + ratio)).abs());
        }
        assert!(worst_value < 2e-15, "value error {worst_value:e}");
        // The share is the slope of the interpolant, so it is an order or
        // two looser than the value.
        assert!(worst_share < 1e-11, "share error {worst_share:e}");
        assert_eq!(table.value(f64::INFINITY), 0.0);
        assert_eq!(table.value(1e300), 0.0);
        assert_eq!(softmin2(table, f64::INFINITY, 3.0, 1.0, 1.0), 3.0);
        assert_eq!(
            softmin2(table, f64::INFINITY, f64::INFINITY, 1.0, 1.0),
            f64::INFINITY
        );
    }

    /// Soft-DTW by the textbook three-exponential recurrence.
    fn soft_dtw_reference(x: &[f64], y: &[f64], gamma: f64) -> f64 {
        let (n, m) = (x.len(), y.len());
        let mut r = vec![vec![f64::INFINITY; m + 1]; n + 1];
        r[0][0] = 0.0;
        for i in 1..=n {
            for j in 1..=m {
                let v = [r[i - 1][j], r[i - 1][j - 1], r[i][j - 1]];
                let mn = v.iter().cloned().fold(f64::INFINITY, f64::min);
                let sum: f64 = v.iter().map(|a| (-(a - mn) / gamma).exp()).sum();
                r[i][j] = (x[i - 1] - y[j - 1]).powi(2) + mn - gamma * sum.ln();
            }
        }
        r[n][m]
    }

    #[test]
    fn soft_dtw_matches_the_textbook_recurrence() {
        for (n, m) in [
            (1, 1),
            (1, 7),
            (7, 1),
            (3, 5),
            (4, 4),
            (9, 13),
            (40, 33),
            (64, 64),
        ] {
            let x = wave(n, 0.2, 0.7);
            let y = wave(m, 1.1, 0.5);
            for gamma in [0.001, 0.1, 1.0, 10.0, 1000.0] {
                let got = soft_dtw(&x, &y, gamma).unwrap();
                let want = soft_dtw_reference(&x, &y, gamma);
                assert!(
                    (got - want).abs() <= 1e-11 * want.abs().max(1.0),
                    "n {n} m {m} gamma {gamma}: {got} vs {want}"
                );
            }
        }
    }

    #[test]
    fn soft_dtw_gradient_matches_finite_differences() {
        let x = wave(9, 0.0, 0.8);
        let y = wave(12, 0.4, 0.6);
        let gamma = 0.7;
        let mut grad = vec![0.0; x.len()];
        let (mut r, mut e) = (Vec::new(), Vec::new());
        let value = soft_dtw_grad(&x, &y, gamma, 1.0, &mut grad, &mut r, &mut e);
        assert!(close(value, soft_dtw(&x, &y, gamma).unwrap(), 1e-12));
        for i in 0..x.len() {
            let h = 1e-6;
            let mut up = x.clone();
            up[i] += h;
            let mut down = x.clone();
            down[i] -= h;
            let fd = (soft_dtw_unchecked(&up, &y, gamma) - soft_dtw_unchecked(&down, &y, gamma))
                / (2.0 * h);
            assert!(close(grad[i], fd, 1e-6), "{i}: {} vs {fd}", grad[i]);
        }
    }

    #[test]
    fn soft_dtw_is_a_lower_bound_that_tightens_as_gamma_shrinks() {
        let x = wave(25, 0.0, 0.4);
        let y = wave(30, 1.3, 0.35);
        let hard = dtw(&x, &y).unwrap().powi(2);
        let mut last = f64::NEG_INFINITY;
        for gamma in [10.0, 1.0, 0.1, 0.001] {
            let soft = soft_dtw(&x, &y, gamma).unwrap();
            assert!(soft <= hard + 1e-9);
            assert!(soft >= last);
            last = soft;
        }
        assert!(close(last, hard, 1e-2));
        assert_eq!(soft_dtw(&x, &y, 0.0), Err(DistanceError::InvalidGamma(0.0)));
    }

    #[test]
    fn sbd_fft_and_direct_paths_agree() {
        let x = wave(120, 0.0, 0.21);
        let y = wave(97, 1.1, 0.23);
        let fft = Xcorr::new(x.len(), y.len());
        let (ncc, shift) = fft.max_ncc(&fft.prepare(&x), &fft.prepare(&y));
        // Direct sum, written out.
        let nx: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let ny: f64 = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut best = (f64::NEG_INFINITY, 0isize);
        for s in (1 - y.len() as isize)..(x.len() as isize) {
            let mut v = 0.0;
            for (t, &yt) in y.iter().enumerate() {
                let k = t as isize + s;
                if k >= 0 && (k as usize) < x.len() {
                    v += x[k as usize] * yt;
                }
            }
            if v > best.0 {
                best = (v, s);
            }
        }
        assert!(close(ncc, best.0 / (nx * ny), 1e-12));
        assert_eq!(shift, best.1);
    }

    #[test]
    fn sbd_ignores_shift_and_scale_and_reports_the_shift() {
        let mut x = vec![0.0; 80];
        let mut y = vec![0.0; 80];
        for t in 0..10 {
            let bump = (std::f64::consts::PI * t as f64 / 9.0).sin();
            x[40 + t] = bump;
            y[15 + t] = 4.0 * bump;
        }
        let (d, shift) = sbd_with_shift(&x, &y).unwrap();
        assert!(d.abs() < 1e-10);
        assert_eq!(shift, 25);
        let neg: Vec<f64> = x.iter().map(|v| -v).collect();
        // A mirror image never correlates positively.
        assert!((sbd(&x, &neg).unwrap() - 1.0).abs() < 1e-12);
        let wave: Vec<f64> = (0..80).map(|t| (t as f64 * 0.4).sin()).collect();
        let flipped: Vec<f64> = wave.iter().map(|v| -v).collect();
        assert!(sbd(&wave, &flipped).unwrap() < 0.2);
        assert_eq!(sbd(&x, &[0.0; 80]).unwrap(), 1.0);
    }

    #[test]
    fn pairwise_is_symmetric_and_matches_single_calls() {
        let series: Vec<Vec<f64>> = (0..7).map(|i| wave(60 + i, i as f64, 0.3)).collect();
        for metric in [
            Metric::dtw(),
            Metric::Dtw { window: Some(5) },
            Metric::SoftDtw { gamma: 0.5 },
            Metric::Sbd,
        ] {
            let d = pairwise_distances(&series, metric).unwrap();
            let c = cross_distances(&series, &series, metric).unwrap();
            for i in 0..series.len() {
                for j in 0..series.len() {
                    let one = metric.distance(&series[i], &series[j]).unwrap();
                    assert_eq!(d[i][j], d[j][i]);
                    if i != j || matches!(metric, Metric::SoftDtw { .. }) {
                        assert!(close(d[i][j], one, 1e-9), "{metric:?} {i} {j}");
                    }
                    assert!(close(c[i][j], one, 1e-9));
                }
            }
        }
    }

    #[test]
    fn inputs_are_validated() {
        assert_eq!(dtw(&[], &[1.0]), Err(DistanceError::Empty));
        assert_eq!(dtw(&[f64::NAN], &[1.0]), Err(DistanceError::NonFinite));
        assert_eq!(
            euclidean(&[1.0, 2.0], &[1.0]),
            Err(DistanceError::LengthMismatch {
                expected: 2,
                got: 1
            })
        );
        let ragged = vec![vec![1.0, 2.0], vec![1.0]];
        assert!(pairwise_distances(&ragged, Metric::Euclidean).is_err());
        assert!(pairwise_distances(&ragged, Metric::dtw()).is_ok());
    }

    #[test]
    fn extreme_magnitudes_are_handled_or_rejected() {
        let x = [0.0, 1.0, 2.0, 1.0, 0.0];
        for scale in [1e-160, 1e120] {
            let scaled: Vec<f64> = x.iter().map(|v| v * scale).collect();
            assert!(sbd(&scaled, &scaled).unwrap().abs() < 1e-12);
            assert!(sbd(&scaled, &x).unwrap().abs() < 1e-12);
        }
        assert_eq!(dtw(&[1e200], &[-1e200]), Err(DistanceError::TooLarge));
        assert_eq!(sbd(&[1e200, 0.0], &x), Err(DistanceError::TooLarge));
        assert_eq!(
            soft_dtw(&[0.0, 0.0], &[0.0, 0.0], 1e-310),
            Err(DistanceError::InvalidGamma(1e-310))
        );
        assert!(
            soft_dtw(&[0.0, 1.0], &[0.0, 0.0], 1e-300)
                .unwrap()
                .is_finite()
        );
    }
}
