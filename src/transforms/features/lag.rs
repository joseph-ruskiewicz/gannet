//! Lag features: earlier values of a series, lined up as regressor
//! columns.
//!
//! [`lag_matrix`] turns a series into one column per lag and a target
//! aligned with them, ready for `linear_regression` or any other
//! estimator. `lag_regression` builds its columns the same way.

use crate::error::RegressionError;

/// Lag columns and the target they line up with, from [`lag_matrix`].
#[derive(Debug, Clone, PartialEq)]
pub struct LagMatrix {
    /// One column per lag, in the order the lags were given. Row `r` of
    /// the column for lag `k` holds `y[start + r − k]`.
    pub columns: Vec<Vec<f64>>,
    /// The values being predicted: `y[start..]`.
    pub target: Vec<f64>,
    /// Index into `y` of the first row, which is the largest lag. Rows
    /// before it have no complete set of lags and are dropped.
    pub start: usize,
}

/// Build lag columns from a series.
///
/// Each row pairs one observation with the earlier values named by
/// `lags`. The first `max(lags)` observations have no complete history,
/// so the result has `y.len() − max(lags)` rows.
///
/// ```
/// use gannet::transforms::features::lag_matrix;
///
/// let y = [1.0, 2.0, 3.0, 4.0, 5.0];
/// let m = lag_matrix(&y, &[1, 2]).unwrap();
/// assert_eq!(m.start, 2);
/// assert_eq!(m.target, [3.0, 4.0, 5.0]);
/// assert_eq!(m.columns[0], [2.0, 3.0, 4.0]); // lag 1
/// assert_eq!(m.columns[1], [1.0, 2.0, 3.0]); // lag 2
/// ```
///
/// # Errors
///
/// - [`RegressionError::InvalidLags`] when `lags` is empty, holds a
///   zero, or repeats a lag.
/// - [`RegressionError::TooFewObservations`] when the series is no
///   longer than the largest lag.
pub fn lag_matrix(y: &[f64], lags: &[usize]) -> Result<LagMatrix, RegressionError> {
    let start = check_lags(lags)?;
    if y.len() <= start {
        return Err(RegressionError::TooFewObservations {
            n: y.len(),
            min: start + 1,
        });
    }
    Ok(LagMatrix {
        columns: lags
            .iter()
            .map(|&k| y[start - k..y.len() - k].to_vec())
            .collect(),
        target: y[start..].to_vec(),
        start,
    })
}

/// Validate the lags and return the largest.
pub(crate) fn check_lags(lags: &[usize]) -> Result<usize, RegressionError> {
    let repeated = lags.iter().enumerate().any(|(i, k)| lags[..i].contains(k));
    if lags.is_empty() || lags.contains(&0) || repeated {
        return Err(RegressionError::InvalidLags);
    }
    Ok(*lags.iter().max().expect("lags are not empty"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lag_matrix_lines_rows_up() {
        let y = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let m = lag_matrix(&y, &[3, 1]).unwrap();
        assert_eq!(m.start, 3);
        assert_eq!(m.target, [8.0, 16.0, 32.0]);
        assert_eq!(m.columns, [vec![1.0, 2.0, 4.0], vec![4.0, 8.0, 16.0]]);
        for bad in [&[][..], &[0, 1], &[2, 2], &[1, 3, 1]] {
            assert_eq!(
                lag_matrix(&y, bad).unwrap_err(),
                RegressionError::InvalidLags
            );
        }
        assert_eq!(
            lag_matrix(&y, &[6]).unwrap_err(),
            RegressionError::TooFewObservations { n: 6, min: 7 }
        );
    }
}
