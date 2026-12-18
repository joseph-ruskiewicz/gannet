//! Locally estimated scatterplot smoothing (LOESS).
//!
//! Use [`loess_timed`] or [`loess_timed_at`] for explicit numeric timestamps.
//! The index-based functions assume equally spaced rows.
//!
//! For each output index `i`, takes the `span * n` nearest indices in the
//! input, weights them with the tricube `w(d) = (1 - |d|^3)^3` of the
//! distance from `i` (normalised by the furthest window point), and fits a
//! weighted polynomial of `degree` to those points. The fitted value at
//! index `i` (the intercept of the centred fit) is the smoothed output.
//!
//! `degree = 1` is the classic LOWESS smoother; `degree = 0` reduces to a
//! tricube-weighted moving average; `degree = 2` is Cleveland's default.
//! No robustness iterations — this is single-pass (non-robust) LOESS.

use crate::error::LoessError;
use crate::linalg::gauss_solve_n;
use crate::validation::check_finite;
use rayon::prelude::*;

/// Smooth the input series at every integer position `0..n`.
///
/// `span` is the fraction of points used in each local fit (0 < span <= 1);
/// `degree` is the polynomial degree (0, 1, or 2).
pub fn loess(y: &[f64], span: f64, degree: u8) -> Result<Vec<f64>, LoessError> {
    validate_loess_args(y, span, degree)?;
    let n = y.len();
    let degree_us = degree as usize;
    let window = ((span * n as f64).ceil() as usize)
        .max(degree_us + 2)
        .min(n);
    Ok(loess_compute(y, window, degree_us))
}

/// Fitted LOESS value at a single (possibly fractional) query point `xq`.
/// `xq` may be outside `[0, n-1]` — the window snaps to the nearest
/// boundary slice, giving LOESS extrapolation by extension of the
/// boundary fit. Used by STL's cycle-subseries one-period extrapolation.
pub fn loess_at(y: &[f64], xq: f64, span: f64, degree: u8) -> Result<f64, LoessError> {
    validate_loess_args(y, span, degree)?;
    let n = y.len();
    let degree_us = degree as usize;
    let window = ((span * n as f64).ceil() as usize)
        .max(degree_us + 2)
        .min(n);
    Ok(local_poly_fit_at_xf64(y, xq, window, degree_us))
}

/// Smooth at the supplied observation times. Times must be finite and strictly
/// increasing. Span selects a fraction of observations, not a fixed duration.
/// Distances and the local polynomial use elapsed time. Ties favor earlier samples.
pub fn loess_timed(
    y: &[f64],
    timestamps: &[f64],
    span: f64,
    degree: u8,
) -> Result<Vec<f64>, LoessError> {
    let k = timed_window(y, timestamps, span, degree)?;
    let fit = |&q: &f64| timed_fit(y, timestamps, q, k, degree as usize);
    Ok(if y.len() > 512 {
        timestamps.par_iter().map(fit).collect()
    } else {
        timestamps.iter().map(fit).collect()
    })
}

/// Evaluate timestamp-aware LOESS at a time in the same units as the observations.
/// Queries outside the data extrapolate from the nearest boundary window.
pub fn loess_timed_at(
    y: &[f64],
    timestamps: &[f64],
    query: f64,
    span: f64,
    degree: u8,
) -> Result<f64, LoessError> {
    let k = timed_window(y, timestamps, span, degree)?;
    if !(query - timestamps[0]).is_finite() || !(query - timestamps[y.len() - 1]).is_finite() {
        return Err(LoessError::InvalidTimestamps);
    }
    Ok(timed_fit(y, timestamps, query, k, degree as usize))
}

fn timed_window(y: &[f64], t: &[f64], span: f64, degree: u8) -> Result<usize, LoessError> {
    validate_loess_args(y, span, degree)?;
    if t.len() != y.len() {
        return Err(LoessError::LengthMismatch);
    }
    if !(t[t.len() - 1] - t[0]).is_finite()
        || t.windows(2).any(|w| !w[0].is_finite() || w[0] >= w[1])
    {
        return Err(LoessError::InvalidTimestamps);
    }
    Ok(((span * y.len() as f64).ceil() as usize)
        .max(degree as usize + 2)
        .min(y.len()))
}

fn timed_fit(y: &[f64], t: &[f64], q: f64, k: usize, degree: usize) -> f64 {
    if k == 1 {
        return y[0];
    }
    // Slide right while the next point is closer than the left endpoint.
    let (mut lo, mut end) = (0, t.len() - k);
    while lo < end {
        let mid = lo + (end - lo) / 2;
        if q - t[mid] > t[mid + k] - q {
            lo = mid + 1;
        } else {
            end = mid;
        }
    }
    let hi = lo + k;
    let radius = (q - t[lo]).abs().max((t[hi - 1] - q).abs());
    // One mean local spacing beyond the last neighbor, as in the index smoother.
    // Normalize before forming powers to keep seconds and milliseconds equivalent.
    let width = 1.0 + (t[hi - 1] - t[lo]) / radius / (k - 1) as f64;
    let near = lo + t[lo..hi].partition_point(|&x| x < q);
    let nearest = if near == hi || (near > lo && q - t[near - 1] <= t[near] - q) {
        near - 1
    } else {
        near
    };
    weighted_fit(
        y,
        lo..hi,
        degree,
        nearest,
        |i| (t[i] - q) / radius,
        width,
        None,
    )
}

// Internal helpers below are `pub(crate)` so `transforms::decomposition::stl` (Task 4)
// can reuse the LOESS primitives without re-exporting them publicly.

/// Window of size `k` (clipped to `n`) centred around the integer floor of
/// `xq`. `xq` may be outside `[0, n-1]`, in which case the window snaps to
/// the nearest boundary slice.
pub(crate) fn loess_window(n: usize, xq: f64, k: usize) -> (usize, usize) {
    if k >= n {
        return (0, n);
    }
    let half = k / 2;
    let xq_clamp = xq.max(0.0).min((n - 1) as f64);
    let lo_unclamped = (xq_clamp - half as f64).floor();
    let lo = (lo_unclamped.max(0.0) as usize).min(n - k);
    (lo, lo + k)
}

fn validate_loess_args(y: &[f64], span: f64, degree: u8) -> Result<(), LoessError> {
    if !(span > 0.0 && span <= 1.0) {
        return Err(LoessError::InvalidSpan(span));
    }
    if degree > 2 {
        return Err(LoessError::InvalidDegree(degree));
    }
    if y.is_empty() {
        return Err(LoessError::Empty);
    }
    check_finite(y).map_err(|_| LoessError::NonFinite)?;
    Ok(())
}

/// Local polynomial fit at (possibly fractional) position `xq`, using the
/// `k` closest indices in `y` and tricube distance weights. Returns the
/// fitted value at `xq` (the intercept of the centred fit). Falls back to
/// a weighted mean if the polynomial system is singular.
pub(crate) fn local_poly_fit_at_xf64(y: &[f64], xq: f64, k: usize, degree: usize) -> f64 {
    local_poly_fit_at_xf64_weighted(y, xq, k, degree, None)
}

/// Variant of `local_poly_fit_at_xf64` that folds an external per-point
/// weight vector into the tricube distance weights. Used by STL's robust
/// outer loop (Cleveland 1990 §3.5): the bisquare robustness weights
/// downweight outliers at each LOESS fit.
pub(crate) fn local_poly_fit_at_xf64_weighted(
    y: &[f64],
    xq: f64,
    k: usize,
    degree: usize,
    weights: Option<&[f64]>,
) -> f64 {
    let n = y.len();
    if n == 0 {
        return f64::NAN;
    }
    let (lo, hi) = loess_window(n, xq, k);

    let max_dist = {
        let left = (xq - lo as f64).abs();
        let right = ((hi - 1) as f64 - xq).abs();
        left.max(right).max(1.0) + 1.0
    };

    let nearest = xq.round().max(0.0).min((n - 1) as f64) as usize;
    weighted_fit(
        y,
        lo..hi,
        degree,
        nearest,
        |i| i as f64 - xq,
        max_dist,
        weights,
    )
}

fn weighted_fit(
    y: &[f64],
    range: std::ops::Range<usize>,
    degree: usize,
    nearest: usize,
    offset: impl Fn(usize) -> f64,
    max_dist: f64,
    weights: Option<&[f64]>,
) -> f64 {
    let (lo, hi) = (range.start, range.end);
    let m = degree + 1;

    let tricube = |i: usize| -> f64 {
        let d = offset(i).abs() / max_dist;
        let w_tri = if d >= 1.0 {
            0.0
        } else {
            let u = 1.0 - d * d * d;
            u * u * u
        };
        match weights {
            Some(w) => w_tri * w[i],
            None => w_tri,
        }
    };

    if degree == 0 {
        let mut wsum = 0.0;
        let mut wysum = 0.0;
        for (i, &yi) in y.iter().enumerate().take(hi).skip(lo) {
            let w = tricube(i);
            wsum += w;
            wysum += w * yi;
        }
        return if wsum > 0.0 { wysum / wsum } else { y[nearest] };
    }

    let mut xtwx = vec![0.0; m * m];
    let mut xtwy = vec![0.0; m];
    let p_len = 2 * m - 1;
    let mut powers = vec![0.0; p_len];

    let mut wsum = 0.0;
    for (i, &yi) in y.iter().enumerate().take(hi).skip(lo) {
        let dx = offset(i);
        let w = tricube(i);
        if w == 0.0 {
            continue;
        }
        wsum += w;

        powers[0] = 1.0;
        for r in 1..p_len {
            powers[r] = powers[r - 1] * dx;
        }
        for r in 0..m {
            xtwy[r] += w * powers[r] * yi;
            for c in 0..m {
                xtwx[r * m + c] += w * powers[r + c];
            }
        }
    }

    if wsum == 0.0 {
        return y[nearest];
    }

    match gauss_solve_n(m, xtwx, xtwy) {
        Some(coefs) => coefs[0],
        None => {
            // Fallback to weighted mean.
            let mut wsum = 0.0;
            let mut wysum = 0.0;
            for (i, &yi) in y.iter().enumerate().take(hi).skip(lo) {
                let w = tricube(i);
                wsum += w;
                wysum += w * yi;
            }
            if wsum > 0.0 { wysum / wsum } else { y[nearest] }
        }
    }
}

/// Integer-index convenience wrapper for the weighted fit (with
/// `weights = None` matching the unweighted form bitwise).
pub(crate) fn local_poly_fit_at_weighted(
    y: &[f64],
    xq: usize,
    k: usize,
    degree: usize,
    weights: Option<&[f64]>,
) -> f64 {
    local_poly_fit_at_xf64_weighted(y, xq as f64, k, degree, weights)
}

/// LOESS smoother that takes an integer window directly. Used by `loess`
/// (which converts a fractional span first) and STL (which uses integer
/// windows throughout). Parallelises via rayon when n >= 256.
pub(crate) fn loess_compute(y: &[f64], window: usize, degree: usize) -> Vec<f64> {
    loess_compute_with_jump(y, window, degree, 1)
}

/// LOESS with Cleveland 1990's "jump" approximation: fit LOESS at every
/// `jump`-th index and linearly interpolate between fit points. `jump = 1`
/// reproduces `loess_compute` exactly; larger jumps trade accuracy for
/// speed proportionally. The first and last indices are always exact fit
/// points, so the result is anchored at the endpoints.
pub(crate) fn loess_compute_with_jump(
    y: &[f64],
    window: usize,
    degree: usize,
    jump: usize,
) -> Vec<f64> {
    loess_compute_with_jump_weighted(y, window, degree, jump, None)
}

/// Jump-aware LOESS with optional per-point robustness weights folded
/// into each LOESS fit. `weights = None` is equivalent to
/// `loess_compute_with_jump` and reproduces it bitwise.
pub(crate) fn loess_compute_with_jump_weighted(
    y: &[f64],
    window: usize,
    degree: usize,
    jump: usize,
    weights: Option<&[f64]>,
) -> Vec<f64> {
    let n = y.len();
    if n == 0 {
        return Vec::new();
    }
    let k = window.max(degree + 2).min(n);
    let jump = jump.max(1);

    if jump == 1 {
        return if n >= 256 {
            (0..n)
                .into_par_iter()
                .map(|i| local_poly_fit_at_weighted(y, i, k, degree, weights))
                .collect()
        } else {
            (0..n)
                .map(|i| local_poly_fit_at_weighted(y, i, k, degree, weights))
                .collect()
        };
    }

    let fit_at = jump_indices(n, jump);
    let fit_vals: Vec<f64> = if fit_at.len() >= 64 {
        fit_at
            .par_iter()
            .map(|&i| local_poly_fit_at_weighted(y, i, k, degree, weights))
            .collect()
    } else {
        fit_at
            .iter()
            .map(|&i| local_poly_fit_at_weighted(y, i, k, degree, weights))
            .collect()
    };

    interpolate_between(&fit_at, &fit_vals, n)
}

/// Indices at which to fit LOESS when using a jump approximation:
/// `[0, jump, 2*jump, ...]` plus `n-1` if not already included.
fn jump_indices(n: usize, jump: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(n / jump + 2);
    let mut i = 0;
    while i < n {
        out.push(i);
        i += jump;
    }
    if *out.last().unwrap() != n - 1 {
        out.push(n - 1);
    }
    out
}

/// Linear interpolation between fit-point values, anchored at the
/// indices in `fit_at`. Output length is `n`.
fn interpolate_between(fit_at: &[usize], fit_vals: &[f64], n: usize) -> Vec<f64> {
    debug_assert_eq!(fit_at.len(), fit_vals.len());
    let mut out = vec![0.0; n];
    for window_idx in 0..(fit_at.len() - 1) {
        let i0 = fit_at[window_idx];
        let i1 = fit_at[window_idx + 1];
        let y0 = fit_vals[window_idx];
        let y1 = fit_vals[window_idx + 1];
        let span = (i1 - i0) as f64;
        out[i0] = y0;
        if i1 > i0 + 1 {
            for (offset, value) in out[i0 + 1..i1].iter_mut().enumerate() {
                let alpha = (offset + 1) as f64 / span;
                *value = y0 + alpha * (y1 - y0);
            }
        }
    }
    out[*fit_at.last().unwrap()] = *fit_vals.last().unwrap();
    out
}
