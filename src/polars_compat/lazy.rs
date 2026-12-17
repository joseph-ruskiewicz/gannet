use super::expressions::{require_numeric, scalar};
use super::time::{Axis, TimeExpr};
use super::transforms::{self, Transform, transform};
use super::{ArimaExpr, series_to_vec, values};
use crate::{ArimaOpts, Decomposition, Missing, MstlOpts, SeasonalDecomposeOpts, StlOpts};
use crate::{DecomposeMode, Lambda, OutputDistribution, metrics};
use polars::prelude::*;
use std::borrow::Cow;

/// Time-series operations for Polars expressions. Use `by` to sort observations within
/// each series or supply them in chronological order. Periods count rows.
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
    /// Order observations by a non-null key before computation. Use
    /// `.by(col("date")).every("1d")` to check spacing as well.
    fn by(self, key: Expr) -> TimeExpr;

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

    /// Subtract the group mean.
    fn center(self) -> Expr;

    /// Subtract the mean and divide by the sample standard deviation.
    fn standardize(self) -> Expr;

    /// Scale each group into the unit interval.
    fn min_max_scale(self) -> Expr;

    /// Subtract the median and divide by the interquartile range.
    fn robust_scale(self) -> Expr;

    /// Map empirical quantiles to a uniform or normal distribution.
    fn quantile_transform(self, output: OutputDistribution) -> Expr;

    /// Apply Box-Cox with a fixed or estimated power.
    fn box_cox(self, lambda: impl Into<Lambda>) -> Expr;

    /// Undo Box-Cox with a known power.
    fn inv_box_cox(self, lambda: f64) -> Expr;

    /// Return the fitted Box-Cox power as one Float64 per group.
    fn box_cox_lambda(self, lambda: Lambda) -> Expr;

    /// Apply Yeo-Johnson with a fixed or estimated power.
    fn yeo_johnson(self, lambda: impl Into<Lambda>) -> Expr;

    /// Undo Yeo-Johnson with a known power.
    fn inv_yeo_johnson(self, lambda: f64) -> Expr;

    /// Return the fitted Yeo-Johnson power as one Float64 per group.
    fn yeo_johnson_lambda(self, lambda: Lambda) -> Expr;

    /// Fit on rows selected by a Boolean mask, then transform every row.
    /// Null mask entries are false. Trend and seasonal fits require a leading block.
    fn transform_on(self, method: Transform, train: Expr) -> Expr;

    /// Fit on the reference expression and undo the transform. Pass a filtered
    /// reference to reuse training rows. Time-dependent transforms start at row zero.
    fn inverse_transform(self, method: Transform, reference: Expr) -> Expr;

    /// Difference at lag one, padding the first order rows with nulls.
    fn difference(self, order: usize) -> Expr;

    /// Difference at the given period, padding unavailable leading values with nulls.
    fn seasonal_difference(self, period: usize, order: usize) -> Expr;

    /// Fill gaps from the last finite value. Leading gaps remain unchanged.
    fn forward_fill(self) -> Expr;

    /// Fill gaps from the next finite value. Trailing gaps remain unchanged.
    fn backward_fill(self) -> Expr;

    /// Interpolate gaps linearly, extending the nearest finite value at either end.
    fn linear_interpolate(self) -> Expr;

    /// Centered moving average. Positions without a full window are null.
    fn sma(self, window: usize) -> Expr;

    /// Exponentially weighted moving average with smoothing factor in (0, 1].
    fn ewma(self, alpha: f64) -> Expr;

    /// Local polynomial smoothing with degree 0, 1 or 2.
    fn loess(self, span: f64, degree: u8) -> Expr;

    /// Remove a least-squares polynomial trend.
    fn detrend(self, degree: usize) -> Expr;

    /// Remove a repeating seasonal pattern.
    fn deseasonalize(self, period: u32, mode: DecomposeMode) -> Expr;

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
    fn by(self, key: Expr) -> TimeExpr {
        TimeExpr {
            input: self,
            axis: Some(Axis {
                by: key,
                every: None,
            }),
        }
    }

    fn arima(self, opts: ArimaOpts) -> ArimaExpr {
        TimeExpr::plain(self).arima(opts)
    }

    fn stl(self, opts: StlOpts) -> Expr {
        TimeExpr::plain(self).stl(opts)
    }

    fn mstl(self, opts: MstlOpts) -> Expr {
        TimeExpr::plain(self).mstl(opts)
    }

    fn seasonal_decompose(self, opts: SeasonalDecomposeOpts) -> Expr {
        TimeExpr::plain(self).seasonal_decompose(opts)
    }

    fn center(self) -> Expr {
        TimeExpr::plain(self).center()
    }

    fn standardize(self) -> Expr {
        TimeExpr::plain(self).standardize()
    }

    fn min_max_scale(self) -> Expr {
        TimeExpr::plain(self).min_max_scale()
    }

    fn robust_scale(self) -> Expr {
        TimeExpr::plain(self).robust_scale()
    }

    fn quantile_transform(self, output: OutputDistribution) -> Expr {
        TimeExpr::plain(self).quantile_transform(output)
    }

    fn box_cox(self, lambda: impl Into<Lambda>) -> Expr {
        TimeExpr::plain(self).box_cox(lambda)
    }

    fn inv_box_cox(self, lambda: f64) -> Expr {
        TimeExpr::plain(self).inv_box_cox(lambda)
    }

    fn box_cox_lambda(self, lambda: Lambda) -> Expr {
        scalar("box_cox_lambda", [self], move |[y]| {
            crate::BoxCox::fit(y, lambda).map(|fit| fit.lambda())
        })
    }

    fn yeo_johnson(self, lambda: impl Into<Lambda>) -> Expr {
        TimeExpr::plain(self).yeo_johnson(lambda)
    }

    fn inv_yeo_johnson(self, lambda: f64) -> Expr {
        TimeExpr::plain(self).inv_yeo_johnson(lambda)
    }

    fn yeo_johnson_lambda(self, lambda: Lambda) -> Expr {
        scalar("yeo_johnson_lambda", [self], move |[y]| {
            crate::YeoJohnson::fit(y, lambda).map(|fit| fit.lambda())
        })
    }

    fn transform_on(self, method: Transform, train: Expr) -> Expr {
        TimeExpr::plain(self).transform_on(method, train)
    }

    fn inverse_transform(self, method: Transform, reference: Expr) -> Expr {
        TimeExpr::plain(self).inverse_transform(method, reference)
    }

    fn difference(self, order: usize) -> Expr {
        TimeExpr::plain(self).difference(order)
    }

    fn seasonal_difference(self, period: usize, order: usize) -> Expr {
        TimeExpr::plain(self).seasonal_difference(period, order)
    }

    fn forward_fill(self) -> Expr {
        TimeExpr::plain(self).forward_fill()
    }

    fn backward_fill(self) -> Expr {
        TimeExpr::plain(self).backward_fill()
    }

    fn linear_interpolate(self) -> Expr {
        TimeExpr::plain(self).linear_interpolate()
    }

    fn sma(self, window: usize) -> Expr {
        TimeExpr::plain(self).sma(window)
    }

    fn ewma(self, alpha: f64) -> Expr {
        TimeExpr::plain(self).ewma(alpha)
    }

    fn loess(self, span: f64, degree: u8) -> Expr {
        TimeExpr::plain(self).loess(span, degree)
    }

    fn detrend(self, degree: usize) -> Expr {
        TimeExpr::plain(self).detrend(degree)
    }

    fn deseasonalize(self, period: u32, mode: DecomposeMode) -> Expr {
        TimeExpr::plain(self).deseasonalize(period, mode)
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

impl TimeExpr {
    /// Configure an ARIMA model. A dated forecast requires `every`.
    pub fn arima(self, opts: ArimaOpts) -> ArimaExpr {
        ArimaExpr::new(self, opts)
    }

    /// Return `trend`, `seasonal` and `residual` as Float64 fields.
    pub fn stl(self, opts: StlOpts) -> Expr {
        decompose(self, "stl", opts.missing(), None, move |y| {
            crate::stl(y, opts.clone()).map(components)
        })
    }

    /// Return `trend`, one `seasonal_<period>` per period in ascending
    /// order, and `residual`. Periods must be distinct.
    pub fn mstl(self, opts: MstlOpts) -> Expr {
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

    /// Classical decomposition. Trend and residual are NaN at the edges
    /// where the centered moving average cannot be computed.
    pub fn seasonal_decompose(self, opts: SeasonalDecomposeOpts) -> Expr {
        decompose(self, "seasonal_decompose", opts.missing(), None, move |y| {
            crate::seasonal_decompose(y, opts.clone()).map(components)
        })
    }

    /// Subtract the group mean.
    pub fn center(self) -> Expr {
        transform(self, "center", super::center)
    }

    /// Subtract the mean and divide by the sample standard deviation.
    pub fn standardize(self) -> Expr {
        transform(self, "standardize", super::standardize)
    }

    /// Scale each group into the unit interval.
    pub fn min_max_scale(self) -> Expr {
        transform(self, "min_max_scale", super::min_max_scale)
    }

    /// Subtract the median and divide by the interquartile range.
    pub fn robust_scale(self) -> Expr {
        transform(self, "robust_scale", super::robust_scale)
    }

    /// Map empirical quantiles to a uniform or normal distribution.
    pub fn quantile_transform(self, output: OutputDistribution) -> Expr {
        transform(self, "quantile_transform", move |s| {
            super::quantile_transform(s, output)
        })
    }

    /// Apply Box-Cox with a fixed or estimated power.
    pub fn box_cox(self, lambda: impl Into<Lambda>) -> Expr {
        let lambda = lambda.into();
        transform(self, "box_cox", move |s| {
            Ok(super::box_cox(s, lambda)?.transformed)
        })
    }

    /// Undo Box-Cox with a known power.
    pub fn inv_box_cox(self, lambda: f64) -> Expr {
        transform(self, "inv_box_cox", move |s| super::inv_box_cox(s, lambda))
    }

    /// Apply Yeo-Johnson with a fixed or estimated power.
    pub fn yeo_johnson(self, lambda: impl Into<Lambda>) -> Expr {
        let lambda = lambda.into();
        transform(self, "yeo_johnson", move |s| {
            Ok(super::yeo_johnson(s, lambda)?.transformed)
        })
    }

    /// Undo Yeo-Johnson with a known power.
    pub fn inv_yeo_johnson(self, lambda: f64) -> Expr {
        transform(self, "inv_yeo_johnson", move |s| {
            super::inv_yeo_johnson(s, lambda)
        })
    }

    /// Fit on rows selected by a Boolean mask, then transform every row.
    /// Null mask entries are false. Trend and seasonal fits require a leading block.
    pub fn transform_on(self, method: Transform, train: Expr) -> Expr {
        method.fitted(self, train, false)
    }

    /// Undo a transform using a reference aligned one-to-one with the time key.
    /// The reference and values are sorted together before fitting.
    pub fn inverse_transform(self, method: Transform, reference: Expr) -> Expr {
        method.fitted(self, reference, true)
    }

    /// Difference at lag one, padding the first order rows with nulls.
    pub fn difference(self, order: usize) -> Expr {
        transforms::difference(self, 1, order)
    }

    /// Difference at the given period, padding unavailable leading values with nulls.
    pub fn seasonal_difference(self, period: usize, order: usize) -> Expr {
        transforms::difference(self, period, order)
    }

    /// Fill gaps from the last finite value. Leading gaps remain unchanged.
    pub fn forward_fill(self) -> Expr {
        transform(self, "forward_fill", super::forward_fill)
    }

    /// Fill gaps from the next finite value. Trailing gaps remain unchanged.
    pub fn backward_fill(self) -> Expr {
        transform(self, "backward_fill", super::backward_fill)
    }

    /// Interpolate gaps linearly, extending the nearest finite value at either end.
    pub fn linear_interpolate(self) -> Expr {
        transform(self, "linear_interpolate", super::linear_interpolate)
    }

    /// Centered moving average. Positions without a full window are null.
    pub fn sma(self, window: usize) -> Expr {
        transforms::sma(self, window)
    }

    /// Exponentially weighted moving average with smoothing factor in (0, 1].
    pub fn ewma(self, alpha: f64) -> Expr {
        transform(self, "ewma", move |s| {
            if !(alpha > 0.0 && alpha <= 1.0) {
                return Err(polars_err!(ComputeError: "alpha must be in (0, 1]").into());
            }
            super::ewma(s, alpha)
        })
    }

    /// Local polynomial smoothing with degree 0, 1 or 2.
    pub fn loess(self, span: f64, degree: u8) -> Expr {
        transform(self, "loess", move |s| {
            super::loess(s, span, degree, Missing::Error)
        })
    }

    /// Remove a least-squares polynomial trend.
    pub fn detrend(self, degree: usize) -> Expr {
        transform(self, "detrend", move |s| super::detrend(s, degree))
    }

    /// Remove a repeating seasonal pattern.
    pub fn deseasonalize(self, period: u32, mode: DecomposeMode) -> Expr {
        transform(self, "deseasonalize", move |s| {
            super::deseasonalize(s, period, mode)
        })
    }
}

fn components(d: Decomposition) -> Vec<Vec<f64>> {
    vec![d.trend, d.seasonal, d.residual]
}

// Share the field order between schema inference and execution. Polars needs
// the schema before it has any groups, including for an empty input.
fn decompose<E: std::fmt::Display>(
    input: TimeExpr,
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
