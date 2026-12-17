//! Whole-series operations for Polars lazy queries.

use super::TimeExpr;
use super::expressions::{numeric, require_numeric};
use super::{PolarsCompatError, same_name, values};
use crate::{
    BoxCox, DecomposeMode, Deseasonalizer, Detrender, Lambda, MinMaxScaler, OutputDistribution,
    QuantileTransformer, RobustScaler, StandardScaler, YeoJohnson,
};
use polars::prelude::*;

// These operations need an entire group, even when input and output lengths
// match. An elementwise map could split a time series at a chunk boundary.
pub(super) fn transform(
    input: TimeExpr,
    name: &'static str,
    run: impl Fn(&Series) -> Result<Series, PolarsCompatError> + Send + Sync + 'static,
) -> Expr {
    input.apply_with_fmt_str(
        move |column| {
            let floats = column.strict_cast(&DataType::Float64)?;
            let result = run(floats.as_materialized_series())
                .map_err(|e| polars_err!(ComputeError: "{name}: {e}"))?;
            Ok(result.with_name(column.name().clone()).into_column())
        },
        move |_, field| {
            require_numeric(name, field)?;
            Ok(Field::new(field.name().clone(), DataType::Float64))
        },
        name,
    )
}

pub(super) fn difference(input: TimeExpr, period: usize, order: usize) -> Expr {
    transform(input, "difference", move |s| {
        let diff = crate::seasonal_difference(&values(s)?, period, order)
            .map_err(|e| polars_err!(ComputeError: "{e}"))?;
        // Derive the padding from the actual result, avoiding period * order overflow.
        let lead = s.len() - diff.len();
        let mut out = Series::full_null(s.name().clone(), lead, &DataType::Float64);
        out.append(&same_name(s, diff))?;
        Ok(out)
    })
}

pub(super) fn sma(input: TimeExpr, window: usize) -> Expr {
    transform(input, "sma", move |s| {
        if window == 0 {
            return Err(polars_err!(ComputeError: "window must be positive").into());
        }
        let avg = crate::sma(&values(s)?, window);
        let half = window / 2;
        // Only unavailable positions are null. Preserve NaNs inside the window.
        let valid = (0..s.len())
            .map(|i| i >= half && i < s.len().saturating_sub(half))
            .collect();
        Ok(Float64Chunked::from_vec_validity(s.name().clone(), avg, Some(valid)).into_series())
    })
}

/// Transform to fit on selected rows with [`super::GannetExpr::transform_on`]
/// or undo using a reference series with [`super::GannetExpr::inverse_transform`].
#[derive(Clone, Copy, Debug)]
pub enum Transform {
    /// Mean and sample standard deviation.
    Standardize,
    /// Training minimum and maximum.
    MinMaxScale,
    /// Median and interquartile range.
    RobustScale,
    /// Empirical quantiles mapped to the chosen distribution.
    Quantile(OutputDistribution),
    /// Box-Cox with a fixed or estimated power.
    BoxCox(Lambda),
    /// Yeo-Johnson with a fixed or estimated power.
    YeoJohnson(Lambda),
    /// Polynomial trend of the given degree, starting at row zero.
    Detrend(usize),
    /// Repeating seasonal pattern starting at row zero.
    Deseasonalize(u32, DecomposeMode),
}

impl Transform {
    fn apply(self, y: &[f64], train: &[f64], inverse: bool) -> Result<Vec<f64>, PolarsCompatError> {
        macro_rules! apply_fit {
            ($fit:expr) => {{
                let fit = $fit;
                if inverse {
                    fit.inverse_transform(y)
                } else {
                    fit.transform(y)
                }
            }};
        }
        Ok(match self {
            Self::Standardize => apply_fit!(StandardScaler::fit(train)),
            Self::MinMaxScale => apply_fit!(MinMaxScaler::fit(train)),
            Self::RobustScale => apply_fit!(RobustScaler::fit(train)),
            Self::Quantile(output) => apply_fit!(QuantileTransformer::fit(train, output)),
            Self::BoxCox(lambda) => apply_fit!(BoxCox::fit(train, lambda)?)?,
            Self::YeoJohnson(lambda) => {
                let fit = YeoJohnson::fit(train, lambda)?;
                if inverse {
                    fit.inverse_transform(y)?
                } else {
                    fit.transform(y)
                }
            }
            Self::Detrend(degree) => apply_fit!(Detrender::fit(train, degree)?),
            Self::Deseasonalize(period, mode) => {
                apply_fit!(Deseasonalizer::fit(train, period, mode)?)
            }
        })
    }

    pub(super) fn fitted(self, input: TimeExpr, reference: Expr, inverse: bool) -> Expr {
        input.apply_rows(Some(reference),
            move |columns| {
                let s = numeric(&columns[0])?;
                let y = s.f64()?.cont_slice()?;
                let train = if inverse {
                    numeric(&columns[1])?
                } else {
                    let mask = columns[1].bool()?;
                    polars_ensure!(mask.len() == y.len() || mask.len() == 1,
                        ShapeMismatch: "training mask length must match the series");
                    let selected = s.filter(mask)?;
                    if matches!(self, Self::Detrend(_) | Self::Deseasonalize(_, _)) {
                        polars_ensure!(mask.iter().take(selected.len()).all(|m| m == Some(true)),
                            ComputeError: "training mask must select a contiguous prefix for time-dependent transforms");
                    }
                    selected
                };
                polars_ensure!(!train.is_empty(), ComputeError: "training selection is empty");
                let out = self
                    .apply(y, train.f64()?.cont_slice()?, inverse)
                    .map_err(|e| polars_err!(ComputeError: "{self:?}: {e}"))?;
                Ok(same_name(&s, out).into_column())
            },
            move |_, fields| {
                require_numeric("transform", &fields[0])?;
                if inverse {
                    require_numeric("reference", &fields[1])?;
                } else {
                    polars_ensure!(fields[1].dtype() == &DataType::Boolean, InvalidOperation: "training mask must be Boolean");
                }
                Ok(Field::new(fields[0].name().clone(), DataType::Float64))
            },
        )
    }
}
