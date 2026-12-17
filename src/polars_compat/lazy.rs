use super::{ArimaExpr, series_to_vec, values};
use crate::{ArimaOpts, Decomposition, Missing, MstlOpts, SeasonalDecomposeOpts, StlOpts};
use polars::prelude::*;
use std::borrow::Cow;

/// Time-series operations for Polars expressions. Supply numeric observations
/// in chronological order within each series. Periods count rows.
///
/// Decompositions return a struct per observation. Use `.over([col("store")])?`
/// to retain the original rows, or `.group_by(...).agg(...)` for a list of
/// structs per group. The missing-value policy applies within each group.
///
/// ```
/// use gannet::{StlOpts, polars_compat::GannetExpr};
/// use polars::prelude::*;
/// # fn main() -> PolarsResult<()> {
/// let history = df!("store" => vec![1; 24], "sales" => (0..24).collect::<Vec<_>>())?;
/// let parts = col("sales").stl(StlOpts::new(4)).over([col("store")])?;
/// let out = history.lazy().with_column(parts.alias("parts")).collect()?;
/// let trend = out.column("parts")?.struct_()?.field_by_name("trend")?;
/// assert_eq!(trend.len(), 24);
/// # Ok(()) }
/// ```
pub trait GannetExpr {
    /// Configure an ARIMA model fitted separately to each group.
    fn arima(self, opts: ArimaOpts) -> ArimaExpr;

    /// Return `trend`, `seasonal` and `residual` as Float64 fields.
    fn stl(self, opts: StlOpts) -> Expr;

    /// Return `trend`, one `seasonal_<period>` per period in ascending
    /// order, and `residual`. Periods must be distinct.
    fn mstl(self, opts: MstlOpts) -> Expr;

    /// Classical decomposition. Trend and residual are NaN at the edges
    /// where the centered moving average cannot be computed.
    fn seasonal_decompose(self, opts: SeasonalDecomposeOpts) -> Expr;
}

impl GannetExpr for Expr {
    fn arima(self, opts: ArimaOpts) -> ArimaExpr {
        ArimaExpr::new(self, opts)
    }

    fn stl(self, opts: StlOpts) -> Expr {
        decompose(self, "stl", opts.missing(), None, move |y| {
            crate::stl(y, opts.clone()).map(components)
        })
    }

    fn mstl(self, opts: MstlOpts) -> Expr {
        let mut periods = opts.periods().to_vec();
        periods.sort_unstable();
        decompose(self, "mstl", opts.missing(), Some(periods), move |y| {
            let d = crate::mstl(y, opts.clone())?;
            let mut columns = Vec::with_capacity(d.seasonal.len() + 2);
            columns.push(d.trend);
            columns.extend(d.seasonal);
            columns.push(d.residual);
            Ok::<_, crate::MstlError>(columns)
        })
    }

    fn seasonal_decompose(self, opts: SeasonalDecomposeOpts) -> Expr {
        decompose(self, "seasonal_decompose", opts.missing(), None, move |y| {
            crate::seasonal_decompose(y, opts.clone()).map(components)
        })
    }
}

fn components(d: Decomposition) -> Vec<Vec<f64>> {
    vec![d.trend, d.seasonal, d.residual]
}

// Share the field order between schema inference and execution. Polars needs
// the schema before it has any groups, including for an empty input.
fn decompose<E: std::fmt::Display>(
    input: Expr,
    operation: &'static str,
    missing: Missing,
    periods: Option<Vec<u32>>,
    fit: impl Fn(&[f64]) -> Result<Vec<Vec<f64>>, E> + Send + Sync + 'static,
) -> Expr {
    let mut names = vec![PlSmallStr::from_static("trend")];
    if let Some(periods) = &periods {
        names.extend(periods.iter().map(|p| format!("seasonal_{p}").into()));
    } else {
        names.push("seasonal".into());
    }
    names.push("residual".into());
    let fields: Vec<_> = names
        .iter()
        .map(|n| Field::new(n.clone(), DataType::Float64))
        .collect();
    input.apply_with_fmt_str(
        move |column| {
            let numeric = column.strict_cast(&DataType::Float64)?;
            let series = numeric.as_materialized_series();
            let y = if missing == Missing::Interpolate && series.null_count() > 0 {
                series_to_vec(series, missing).map(Cow::Owned)
            } else {
                values(series)
            }
            .map_err(|e| polars_err!(ComputeError: "{operation}: {e}"))?;
            let values = fit(&y).map_err(|e| polars_err!(ComputeError: "{operation}: {e}"))?;
            let parts: Vec<_> = names
                .iter()
                .cloned()
                .zip(values)
                .map(|(name, v)| Series::new(name, v))
                .collect();
            Ok(StructChunked::from_series(column.name().clone(), y.len(), parts.iter())?.into_column())
        },
        move |_, field| {
            polars_ensure!(
                field.dtype().is_primitive_numeric(),
                InvalidOperation: "{operation} requires numeric input"
            );
            if let Some(periods) = &periods {
                polars_ensure!(!periods.is_empty(), ComputeError: "{}", crate::MstlError::NoPeriods);
                if let Some(pair) = periods.windows(2).find(|p| p[0] == p[1]) {
                    polars_bail!(ComputeError: "{}", crate::MstlError::DuplicatePeriod(pair[0]));
                }
            }
            Ok(Field::new(field.name().clone(), DataType::Struct(fields.clone())))
        },
        operation,
    )
}
