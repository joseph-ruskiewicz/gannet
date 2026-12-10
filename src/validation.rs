//! Shared validation for common numeric input constraints.
//!
//! Public APIs translate these internal findings into operation-specific
//! error types so callers retain context about which operation failed.

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum InputIssue {
    NonFinite,
    #[cfg_attr(not(feature = "models"), allow(dead_code))]
    NonPositive {
        min: f64,
    },
}

pub(crate) fn check_finite(values: &[f64]) -> Result<(), InputIssue> {
    if values.iter().any(|value| !value.is_finite()) {
        Err(InputIssue::NonFinite)
    } else {
        Ok(())
    }
}

#[cfg_attr(not(feature = "models"), allow(dead_code))]
pub(crate) fn check_positive(values: &[f64]) -> Result<(), InputIssue> {
    check_finite(values)?;
    let min = values.iter().copied().fold(f64::INFINITY, f64::min);
    if min <= 0.0 {
        Err(InputIssue::NonPositive { min })
    } else {
        Ok(())
    }
}

pub(crate) fn has_non_finite(values: &[f64]) -> bool {
    values.iter().any(|value| !value.is_finite())
}

pub(crate) fn all_finite(values: &[f64]) -> bool {
    !has_non_finite(values)
}

pub(crate) fn all_finite_columns<'a>(columns: impl IntoIterator<Item = &'a [f64]>) -> bool {
    columns.into_iter().all(all_finite)
}
