use super::expressions::{require_numeric, scalar};
use super::{ArimaExpr, series_to_vec, values};
use crate::metrics;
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
///
/// Metrics take the actual values on the left and return a single Float64
/// per group, named after the metric. Use an alias when comparing models.
/// Nulls are errors. Filter actuals and forecasts with the same mask.
///
/// ```
/// use gannet::polars_compat::GannetExpr;
/// use polars::prelude::*;
/// # fn main() -> PolarsResult<()> {
/// let df = df!("y" => [10, 12], "pred" => [9, 15])?;
/// let out = df.lazy().select([col("y").mae(col("pred"))]).collect()?;
/// assert_eq!(out.column("mae")?.f64()?.get(0), Some(2.0));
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

    /// Mean absolute error in the units of the observations.
    fn mae(self, forecast: Expr) -> Expr;

    /// Mean squared error.
    fn mse(self, forecast: Expr) -> Expr;

    /// Root mean squared error.
    fn rmse(self, forecast: Expr) -> Expr;

    /// Mean absolute percentage error, in percent.
    fn mape(self, forecast: Expr) -> Expr;

    /// Symmetric mean absolute percentage error, in percent.
    fn smape(self, forecast: Expr) -> Expr;

    /// Coefficient of determination. Constant actuals yield NaN.
    fn r2_score(self, forecast: Expr) -> Expr;

    /// Pinball loss for quantile `q` in the inclusive range 0 to 1.
    fn pinball_loss(self, forecast: Expr, q: f64) -> Expr;

    /// Mean absolute scaled error. Supply training observations in time order.
    /// The training expression can have a different length from the test data.
    fn mase(self, forecast: Expr, train: Expr, period: usize) -> Expr;

    /// Root mean squared scaled error. As with `mase`, `period` counts rows.
    fn rmsse(self, forecast: Expr, train: Expr, period: usize) -> Expr;

    /// Fraction of observations inside the inclusive prediction interval, from 0 to 1.
    fn coverage(self, lower: Expr, upper: Expr) -> Expr;

    /// Winkler score for a nominal coverage percentage, e.g. `95.0` for a 95% interval.
    /// This matches Python Polars. The slice function takes the tail probability.
    fn winkler_score(self, lower: Expr, upper: Expr, level_percent: f64) -> Expr;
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

    fn mae(self, forecast: Expr) -> Expr {
        scalar("mae", [self, forecast], move |[actual, forecast]| {
            metrics::try_mae(actual, forecast)
        })
    }

    fn mse(self, forecast: Expr) -> Expr {
        scalar("mse", [self, forecast], move |[actual, forecast]| {
            metrics::try_mse(actual, forecast)
        })
    }

    fn rmse(self, forecast: Expr) -> Expr {
        scalar("rmse", [self, forecast], move |[actual, forecast]| {
            metrics::try_rmse(actual, forecast)
        })
    }

    fn mape(self, forecast: Expr) -> Expr {
        scalar("mape", [self, forecast], move |[actual, forecast]| {
            metrics::try_mape(actual, forecast)
        })
    }

    fn smape(self, forecast: Expr) -> Expr {
        scalar("smape", [self, forecast], move |[actual, forecast]| {
            metrics::try_smape(actual, forecast)
        })
    }

    fn r2_score(self, forecast: Expr) -> Expr {
        scalar("r2_score", [self, forecast], move |[actual, forecast]| {
            metrics::try_r2_score(actual, forecast)
        })
    }

    fn pinball_loss(self, forecast: Expr, q: f64) -> Expr {
        scalar(
            "pinball_loss",
            [self, forecast],
            move |[actual, forecast]| {
                if !(0.0..=1.0).contains(&q) {
                    return Err(format!("q must be between 0 and 1, got {q}"));
                }
                metrics::try_pinball_loss(actual, forecast, q).map_err(|e| e.to_string())
            },
        )
    }

    fn mase(self, forecast: Expr, train: Expr, period: usize) -> Expr {
        scalar(
            "mase",
            [self, forecast, train],
            move |[actual, forecast, train]| metrics::try_mase(actual, forecast, train, period),
        )
    }

    fn rmsse(self, forecast: Expr, train: Expr, period: usize) -> Expr {
        scalar(
            "rmsse",
            [self, forecast, train],
            move |[actual, forecast, train]| metrics::try_rmsse(actual, forecast, train, period),
        )
    }

    fn coverage(self, lower: Expr, upper: Expr) -> Expr {
        scalar(
            "coverage",
            [self, lower, upper],
            move |[actual, lower, upper]| metrics::try_coverage(actual, lower, upper),
        )
    }

    fn winkler_score(self, lower: Expr, upper: Expr, level_percent: f64) -> Expr {
        scalar(
            "winkler_score",
            [self, lower, upper],
            move |[actual, lower, upper]| {
                if !(level_percent > 0.0 && level_percent < 100.0) {
                    return Err(format!(
                        "level_percent must be strictly between 0 and 100, got {level_percent}"
                    ));
                }
                metrics::try_winkler_score(actual, lower, upper, 1.0 - level_percent / 100.0)
                    .map_err(|e| e.to_string())
            },
        )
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
            require_numeric(operation, field)?;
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
