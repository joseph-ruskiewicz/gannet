//! Classical (moving-average) seasonal-trend decomposition.
//!
//! Trend: centred moving average of length `period`, from
//! [`sma`].
//!
//! Seasonal (additive):       per-phase mean of `y - trend`, centred to
//!                            sum to zero across one period.
//! Seasonal (multiplicative): per-phase mean of `y / trend`, normalised
//!                            so the pattern's arithmetic mean across
//!                            one period is one.
//!
//! Residual: `y - trend - seasonal` (additive) or `y / (trend * seasonal)`
//! (multiplicative).
//!
//! Unlike STL, multiplicative `seasonal_decompose` uses the **direct**
//! algorithm (centered MA on `y`, then `y / trend`, then phase-mean
//! normalisation) — no log transform. The seasonal pattern and residual
//! are dimensionless ratios centred around 1.
//!
//! Matches `statsmodels.tsa.seasonal.seasonal_decompose` for both modes
//! to floating-point precision (~1e-12).
//!
//! The first/last `period/2` positions of `trend` and `residual` are
//! `NaN` (the centred moving-average edge band). When the input was
//! processed with `Missing::Interpolate`, `residual[i]` is also `NaN`
//! at originally non-finite positions.

use crate::error::SeasonalDecomposeError;
use crate::transforms::decomposition::{
    DecomposeMode, Decomposition, Missing, SeasonalDecomposeOpts,
};
use crate::transforms::impute::try_linear_interpolate;
use crate::transforms::smoothing::sma;
use crate::validation::{check_finite, check_positive, has_non_finite, InputIssue};

/// Classical centered-MA seasonal decomposition. Faster and simpler
/// than the [`stl`](super::stl::stl) function but coarser: the seasonal pattern is exactly
/// periodic by construction (a single per-phase mean repeated), and the
/// trend has `NaN` edges at the first/last `period/2` positions where
/// the centered window doesn't fit.
///
/// Matches `statsmodels.tsa.seasonal.seasonal_decompose` bitwise for
/// both additive and multiplicative modes — see the module docs for the
/// algorithmic difference vs STL on multiplicative.
///
/// ```ignore
/// use gannet::{seasonal_decompose, SeasonalDecomposeOpts, DecomposeMode};
///
/// let d = seasonal_decompose(
///     &y,
///     SeasonalDecomposeOpts::new(12).with_mode(DecomposeMode::Multiplicative),
/// )?;
/// ```
pub fn seasonal_decompose(
    y: &[f64],
    opts: SeasonalDecomposeOpts,
) -> Result<Decomposition, SeasonalDecomposeError> {
    if opts.period < 2 {
        return Err(SeasonalDecomposeError::InvalidPeriod(opts.period));
    }
    let period = opts.period as usize;

    if y.is_empty() {
        return Err(SeasonalDecomposeError::SeriesTooShort {
            n: 0,
            min: 2 * period,
        });
    }
    let mut missing_mask: Option<Vec<bool>> = None;
    let raw: Vec<f64> = match opts.missing {
        Missing::Error => {
            check_finite(y).map_err(|_| SeasonalDecomposeError::NonFinite)?;
            y.to_vec()
        }
        Missing::Interpolate => {
            let any_missing = has_non_finite(y);
            if any_missing {
                let mask: Vec<bool> = y.iter().map(|v| !v.is_finite()).collect();
                let filled = try_linear_interpolate(y).ok_or(SeasonalDecomposeError::NonFinite)?;
                missing_mask = Some(mask);
                filled
            } else {
                y.to_vec()
            }
        }
    };
    let n = raw.len();
    if n < 2 * period {
        return Err(SeasonalDecomposeError::SeriesTooShort { n, min: 2 * period });
    }

    let multiplicative = matches!(opts.mode, DecomposeMode::Multiplicative);
    if multiplicative {
        check_positive(&raw).map_err(|issue| match issue {
            InputIssue::NonFinite => SeasonalDecomposeError::NonFinite,
            InputIssue::NonPositive { min } => {
                SeasonalDecomposeError::NonPositiveForMultiplicative { min }
            }
        })?;
    }

    let trend = sma(&raw, period);

    // Detrend in the appropriate space.
    let detrended: Vec<f64> = raw
        .iter()
        .zip(trend.iter())
        .map(|(yi, ti)| {
            if ti.is_nan() {
                f64::NAN
            } else if multiplicative {
                yi / ti
            } else {
                yi - ti
            }
        })
        .collect();

    let mut phase_sums = vec![0.0f64; period];
    let mut phase_counts = vec![0usize; period];
    for (i, &d) in detrended.iter().enumerate() {
        if !d.is_nan() {
            phase_sums[i % period] += d;
            phase_counts[i % period] += 1;
        }
    }
    let phase_means: Vec<f64> = (0..period)
        .map(|k| {
            if phase_counts[k] > 0 {
                phase_sums[k] / phase_counts[k] as f64
            } else if multiplicative {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let pattern_mean: f64 = phase_means.iter().sum::<f64>() / period as f64;
    // Additive: subtract so the pattern sums to zero. Multiplicative:
    // divide so the pattern's arithmetic mean is one.
    let centered_pattern: Vec<f64> = if multiplicative {
        phase_means.iter().map(|m| m / pattern_mean).collect()
    } else {
        phase_means.iter().map(|m| m - pattern_mean).collect()
    };

    let seasonal: Vec<f64> = (0..n).map(|i| centered_pattern[i % period]).collect();

    let mut residual: Vec<f64> = (0..n)
        .map(|i| {
            if trend[i].is_nan() {
                f64::NAN
            } else if multiplicative {
                raw[i] / (trend[i] * seasonal[i])
            } else {
                raw[i] - trend[i] - seasonal[i]
            }
        })
        .collect();

    if let Some(mask) = missing_mask {
        for (i, &missing) in mask.iter().enumerate() {
            if missing {
                residual[i] = f64::NAN;
            }
        }
    }

    let _ = n;
    Ok(Decomposition {
        trend,
        seasonal,
        residual,
    })
}
