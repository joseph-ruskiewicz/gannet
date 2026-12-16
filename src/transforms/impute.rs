//! Filling gaps: [`forward_fill`], [`backward_fill`], and
//! [`linear_interpolate`].
//!
//! Most of the crate rejects a series with a `NaN` in it, or lets the
//! `NaN` spread through the result. Fill the gaps with one of these
//! first. Each returns a series the same length as the input, and
//! treats every non-finite value (`NaN` or an infinity) as missing.
//!
//! - [`forward_fill`] repeats the last known value. It uses only the
//!   past, so it is the one to use on data a forecast will be built
//!   from.
//! - [`backward_fill`] takes the next known value. It looks ahead.
//! - [`linear_interpolate`] draws a straight line across each gap. It
//!   looks ahead too, and gives the smoothest result.
//!
//! These are plain functions with nothing to fit. They chain: forward
//! fill, then backward fill, to cover a gap at the start as well.

/// Replace each missing value with the last finite value before it.
///
/// Missing values at the start, with nothing before them, stay as they
/// are. Follow with [`backward_fill`] to fill those too.
///
/// ```
/// use gannet::transforms::forward_fill;
///
/// let nan = f64::NAN;
/// let out = forward_fill(&[nan, 1.0, nan, nan, 4.0, nan]);
/// assert!(out[0].is_nan());
/// assert_eq!(out[1..], [1.0, 1.0, 1.0, 4.0, 4.0]);
/// ```
pub fn forward_fill(y: &[f64]) -> Vec<f64> {
    let mut last = None;
    y.iter()
        .map(|&v| {
            if v.is_finite() {
                last = Some(v);
                v
            } else {
                last.unwrap_or(v)
            }
        })
        .collect()
}

/// Replace each missing value with the next finite value after it.
///
/// Missing values at the end, with nothing after them, stay as they
/// are. Each filled value comes from the future, so don't use this on
/// data a model will be tested on.
///
/// ```
/// use gannet::transforms::backward_fill;
///
/// let nan = f64::NAN;
/// let out = backward_fill(&[nan, 1.0, nan, nan, 4.0, nan]);
/// assert_eq!(out[..5], [1.0, 1.0, 4.0, 4.0, 4.0]);
/// assert!(out[5].is_nan());
/// ```
pub fn backward_fill(y: &[f64]) -> Vec<f64> {
    let mut out = y.to_vec();
    let mut next = None;
    for v in out.iter_mut().rev() {
        if v.is_finite() {
            next = Some(*v);
        } else if let Some(fill) = next {
            *v = fill;
        }
    }
    out
}

/// Fill each gap with a straight line between the finite values on
/// either side of it.
///
/// A gap at the start or the end has only one neighbour, so it takes
/// that neighbour's value: the line is held flat, not extended. A
/// series with no finite value comes back unchanged.
///
/// This is the fill that `Missing::Interpolate` applies inside
/// [`stl()`](crate::transforms::decomposition::stl()) and
/// `seasonal_decompose`.
///
/// ```
/// use gannet::transforms::linear_interpolate;
///
/// let nan = f64::NAN;
/// let out = linear_interpolate(&[nan, 1.0, nan, nan, 4.0, nan]);
/// assert_eq!(out, [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]);
/// ```
pub fn linear_interpolate(y: &[f64]) -> Vec<f64> {
    try_linear_interpolate(y).unwrap_or_else(|| y.to_vec())
}

pub(crate) fn try_linear_interpolate(y: &[f64]) -> Option<Vec<f64>> {
    let n = y.len();
    let first = y.iter().position(|v| v.is_finite())?;
    let last = y
        .iter()
        .rposition(|v| v.is_finite())
        .expect("first exists ⇒ last exists");

    let mut out = y.to_vec();
    let lead = out[first];
    for slot in out.iter_mut().take(first) {
        *slot = lead;
    }
    let tail = out[last];
    for slot in out.iter_mut().take(n).skip(last + 1) {
        *slot = tail;
    }

    let mut i = first + 1;
    while i < last {
        if out[i].is_finite() {
            i += 1;
            continue;
        }
        // Find next finite index j > i (must exist before `last` since
        // out[last] is finite).
        let mut j = i + 1;
        while !out[j].is_finite() {
            j += 1;
        }
        let lo = out[i - 1];
        let hi = out[j];
        let gap = (j - (i - 1)) as f64;
        for (offset, value) in out[i..j].iter_mut().enumerate() {
            let alpha = (offset + 1) as f64 / gap;
            *value = lo + alpha * (hi - lo);
        }
        i = j + 1;
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: f64 = f64::NAN;

    /// Equal, counting NaN as equal to NaN.
    fn same(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                g == w || (g.is_nan() && w.is_nan()),
                "index {i}: {g} vs {w}"
            );
        }
    }

    #[test]
    fn matches_pandas() {
        // pd.Series(y).ffill() / .bfill() / .interpolate(limit_direction="both")
        let y = [N, N, 2.0, N, 5.0, N, N, N, 9.0, 8.0, N];
        same(
            &forward_fill(&y),
            &[N, N, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0, 9.0, 8.0, 8.0],
        );
        same(
            &backward_fill(&y),
            &[2.0, 2.0, 2.0, 5.0, 5.0, 9.0, 9.0, 9.0, 9.0, 8.0, N],
        );
        same(
            &linear_interpolate(&y),
            &[2.0, 2.0, 2.0, 3.5, 5.0, 6.0, 7.0, 8.0, 9.0, 8.0, 8.0],
        );
    }

    #[test]
    fn a_complete_series_is_unchanged() {
        let y = [3.0, -1.0, 4.0, 1.5];
        for fill in [forward_fill, backward_fill, linear_interpolate] {
            assert_eq!(fill(&y), y);
            assert!(fill(&[]).is_empty());
        }
    }

    #[test]
    fn nothing_finite_comes_back_as_it_was() {
        let y = [N, f64::INFINITY, N];
        for fill in [forward_fill, backward_fill, linear_interpolate] {
            let out = fill(&y);
            assert!(out[0].is_nan() && out[1] == f64::INFINITY && out[2].is_nan());
        }
        assert!(try_linear_interpolate(&y).is_none());
    }

    #[test]
    fn infinities_count_as_missing() {
        let y = [1.0, f64::INFINITY, f64::NEG_INFINITY, 4.0];
        assert_eq!(forward_fill(&y), [1.0, 1.0, 1.0, 4.0]);
        assert_eq!(backward_fill(&y), [1.0, 4.0, 4.0, 4.0]);
        assert_eq!(linear_interpolate(&y), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn forward_then_backward_fills_everything() {
        let y = [N, 2.0, N, 5.0, N];
        assert_eq!(backward_fill(&forward_fill(&y)), [2.0, 2.0, 2.0, 5.0, 5.0]);
    }

    #[test]
    fn forward_fill_never_looks_ahead() {
        let mut y = vec![1.0, N, 3.0, N, N, 6.0];
        let before = forward_fill(&y);
        y[5] = 600.0;
        y[2] = 30.0;
        let after = forward_fill(&y);
        same(&before[..2], &after[..2]);
    }
}
