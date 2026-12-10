//! Polars expression plugins.
//!
//! Every expression takes the value column as its first input and,
//! optionally, a date or datetime column as its second (`by`). With
//! `by`, rows are put in time order before the model sees them. With
//! `every` as well, the spacing is checked: a duplicate or missing
//! timestamp is an error, because either one silently shifts every lag
//! and seasonal position after it.

use polars::prelude::*;
use polars::time::Duration as Every;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::core;

const MS_PER_DAY: i64 = 86_400_000;

fn compute_error(message: String) -> PolarsError {
    polars_err!(ComputeError: "{message}")
}

/// The time axis of a series with a checked, regular spacing.
struct Axis {
    name: PlSmallStr,
    dtype: DataType,
    every: Every,
    /// The last timestamp, in the column's physical unit.
    last: i64,
}

impl Axis {
    /// One step forward from `t`.
    fn advance(&self, t: i64) -> PolarsResult<i64> {
        advance(&self.dtype, &self.every, t)
    }

    /// The next `steps` timestamps after the end of the series.
    fn future(&self, steps: usize) -> PolarsResult<Series> {
        let mut t = self.last;
        let mut out = Vec::with_capacity(steps);
        for _ in 0..steps {
            t = self.advance(t)?;
            out.push(t);
        }
        timestamps(self.name.clone(), &self.dtype, out)
    }
}

fn advance(dtype: &DataType, every: &Every, t: i64) -> PolarsResult<i64> {
    match dtype {
        DataType::Date => Ok(every.add_ms(t * MS_PER_DAY, None)?.div_euclid(MS_PER_DAY)),
        DataType::Datetime(TimeUnit::Milliseconds, _) => every.add_ms(t, None),
        DataType::Datetime(TimeUnit::Microseconds, _) => every.add_us(t, None),
        DataType::Datetime(TimeUnit::Nanoseconds, _) => every.add_ns(t, None),
        other => polars_bail!(
            InvalidOperation: "`every` needs a Date or Datetime `by` column, got {other}"
        ),
    }
}

/// A date or datetime column from physical values.
fn timestamps(name: PlSmallStr, dtype: &DataType, values: Vec<i64>) -> PolarsResult<Series> {
    let physical = Series::new(name, values);
    match dtype {
        DataType::Date => physical.cast(&DataType::Int32)?.cast(dtype),
        _ => physical.cast(dtype),
    }
}

/// How a timestamp prints, for error messages.
fn label(dtype: &DataType, t: i64) -> String {
    timestamps(PlSmallStr::EMPTY, dtype, vec![t])
        .ok()
        .and_then(|s| s.get(0).ok().map(|v| v.to_string()))
        .unwrap_or_else(|| t.to_string())
}

/// A series ready for gannet: values in time order, the permutation
/// that put them there, and the time axis if one was checked.
struct Prepared {
    y: Vec<f64>,
    /// `order[i]` is the input row that holds the `i`-th value in time.
    /// `None` when the input was already taken as given.
    order: Option<Vec<IdxSize>>,
    axis: Option<Axis>,
}

fn prepare(inputs: &[Series], every: Option<&str>) -> PolarsResult<Prepared> {
    let values = inputs[0].cast(&DataType::Float64)?;
    polars_ensure!(
        values.null_count() == 0,
        ComputeError: "column `{}` has nulls; fill or drop them first", values.name()
    );
    let Some(by) = inputs.get(1) else {
        polars_ensure!(every.is_none(), ComputeError: "`every` needs a `by` column");
        let y = values.f64()?.into_no_null_iter().collect();
        return Ok(Prepared {
            y,
            order: None,
            axis: None,
        });
    };
    polars_ensure!(
        by.null_count() == 0,
        ComputeError: "`by` column `{}` has nulls", by.name()
    );

    let order = by.arg_sort(SortOptions::default());
    let y: Vec<f64> = values.take(&order)?.f64()?.into_no_null_iter().collect();
    let axis = match every {
        None => None,
        Some(every) => {
            let dtype = by.dtype().clone();
            let every = Every::try_parse(every)?;
            let sorted = by.take(&order)?.to_physical_repr().cast(&DataType::Int64)?;
            let times: Vec<i64> = sorted.i64()?.into_no_null_iter().collect();
            for pair in times.windows(2) {
                let expected = advance(&dtype, &every, pair[0])?;
                polars_ensure!(
                    pair[1] != pair[0],
                    ComputeError: "`{}` has the timestamp {} more than once",
                    by.name(), label(&dtype, pair[0])
                );
                polars_ensure!(
                    pair[1] == expected,
                    ComputeError:
                    "`{}` is not regular: after {} expected {} but found {}. \
                     Fill the gap first, for example with `DataFrame.upsample`",
                    by.name(),
                    label(&dtype, pair[0]),
                    label(&dtype, expected),
                    label(&dtype, pair[1])
                );
            }
            times.last().map(|&last| Axis {
                name: by.name().clone(),
                dtype,
                every,
                last,
            })
        }
    };
    Ok(Prepared {
        y,
        order: Some(order.into_no_null_iter().collect()),
        axis,
    })
}

fn struct_series(name: &str, fields: &[Series]) -> PolarsResult<Series> {
    let len = fields.first().map_or(0, |s| s.len());
    Ok(StructChunked::from_series(name.into(), len, fields.iter())?.into_series())
}

#[derive(Deserialize)]
struct ForecastKwargs {
    every: Option<String>,
    /// Name for the timestamp field of the output: the `by` column's
    /// name. Inside `group_by` the input series arrive unnamed, so the
    /// name travels here.
    index: Option<String>,
    /// Seasonal period. Unused by the lag regression, which sends 0.
    period: u32,
    steps: usize,
    level: f64,
    /// The lag regression's terms. Only that expression sends it.
    #[serde(default)]
    lag: Option<core::LagSpec>,
}

/// One row per step ahead. The first field is the future timestamp when
/// `by` was given, and the step number (1, 2, …) when it was not.
fn forecast_fields(input_fields: &[Field], kwargs: ForecastKwargs) -> PolarsResult<Field> {
    let index = match input_fields.get(1) {
        Some(by) => Field::new(index_name(&kwargs, by.name()), by.dtype().clone()),
        None => Field::new("step".into(), DataType::UInt32),
    };
    let fields = vec![
        index,
        Field::new("mean".into(), DataType::Float64),
        Field::new("lower".into(), DataType::Float64),
        Field::new("upper".into(), DataType::Float64),
    ];
    Ok(Field::new("forecast".into(), DataType::Struct(fields)))
}

fn index_name(kwargs: &ForecastKwargs, fallback: &PlSmallStr) -> PlSmallStr {
    match &kwargs.index {
        Some(name) => name.as_str().into(),
        None => fallback.clone(),
    }
}

fn forecast_series(
    prepared: &Prepared,
    kwargs: &ForecastKwargs,
    forecast: gannet::ForecastResult,
) -> PolarsResult<Series> {
    let steps = kwargs.steps;
    let index = match &prepared.axis {
        Some(axis) => axis
            .future(steps)?
            .with_name(index_name(kwargs, &axis.name)),
        None => Series::new("step".into(), (1..=steps as u32).collect::<Vec<u32>>()),
    };
    struct_series(
        "forecast",
        &[
            index,
            Series::new("mean".into(), forecast.mean),
            Series::new("lower".into(), forecast.lower),
            Series::new("upper".into(), forecast.upper),
        ],
    )
}

#[polars_expr(output_type_func_with_kwargs=forecast_fields)]
fn auto_arima_forecast(inputs: &[Series], kwargs: ForecastKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let forecast =
        core::auto_arima_forecast(&prepared.y, kwargs.period, kwargs.steps, kwargs.level)
            .map_err(compute_error)?;
    forecast_series(&prepared, &kwargs, forecast)
}

#[polars_expr(output_type_func_with_kwargs=forecast_fields)]
fn seasonal_naive_forecast(inputs: &[Series], kwargs: ForecastKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let forecast =
        core::seasonal_naive_forecast(&prepared.y, kwargs.period, kwargs.steps, kwargs.level)
            .map_err(compute_error)?;
    forecast_series(&prepared, &kwargs, forecast)
}

#[polars_expr(output_type_func_with_kwargs=forecast_fields)]
fn lag_regression_forecast(inputs: &[Series], kwargs: ForecastKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let spec = kwargs
        .lag
        .as_ref()
        .ok_or_else(|| compute_error("missing the lag regression's terms".into()))?;
    let forecast = core::lag_regression(&prepared.y, &[], spec)
        .and_then(|fit| core::lag_forecast(&fit, &[], kwargs.steps, kwargs.level))
        .map_err(compute_error)?;
    forecast_series(&prepared, &kwargs, forecast)
}

#[derive(Deserialize)]
struct StlKwargs {
    every: Option<String>,
    period: u32,
}

fn stl_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = ["trend", "seasonal", "residual"]
        .map(|name| Field::new(name.into(), DataType::Float64))
        .to_vec();
    Ok(Field::new("stl".into(), DataType::Struct(fields)))
}

/// One row per input row, in the input's own order.
#[polars_expr(output_type_func=stl_fields)]
fn stl(inputs: &[Series], kwargs: StlKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let d = core::stl(&prepared.y, kwargs.period).map_err(compute_error)?;
    // Undo the time sort so each component lines up with its row.
    let restore = |component: Vec<f64>| -> Vec<f64> {
        match &prepared.order {
            None => component,
            Some(order) => {
                let mut out = vec![f64::NAN; component.len()];
                for (value, &row) in component.into_iter().zip(order) {
                    out[row as usize] = value;
                }
                out
            }
        }
    };
    struct_series(
        "stl",
        &[
            Series::new("trend".into(), restore(d.trend)),
            Series::new("seasonal".into(), restore(d.seasonal)),
            Series::new("residual".into(), restore(d.residual)),
        ],
    )
}

#[derive(Deserialize)]
struct AdfKwargs {
    every: Option<String>,
}

fn adf_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("p_value".into(), DataType::Float64),
        Field::new("lags_used".into(), DataType::UInt32),
        Field::new("reject_unit_root".into(), DataType::Boolean),
    ];
    Ok(Field::new("adf".into(), DataType::Struct(fields)))
}

/// A single row holding the test result.
#[polars_expr(output_type_func=adf_fields)]
fn adf(inputs: &[Series], kwargs: AdfKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let r = core::adf(&prepared.y);
    struct_series(
        "adf",
        &[
            Series::new("statistic".into(), [r.statistic]),
            Series::new("p_value".into(), [r.p_value]),
            Series::new("lags_used".into(), [r.lags_used as u32]),
            Series::new("reject_unit_root".into(), [r.reject_unit_root]),
        ],
    )
}

#[derive(Deserialize)]
struct DetectPeriodKwargs {
    every: Option<String>,
    max_period: Option<usize>,
}

/// A single row holding the period, or null when none was found.
#[polars_expr(output_type=UInt32)]
fn detect_period(inputs: &[Series], kwargs: DetectPeriodKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let period = core::detect_period(&prepared.y, kwargs.max_period).map(|m| m as u32);
    Ok(Series::new("period".into(), [period]))
}

#[derive(Deserialize)]
struct OcsbKwargs {
    every: Option<String>,
    period: usize,
}

fn ocsb_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("statistic".into(), DataType::Float64),
        Field::new("critical_5pct".into(), DataType::Float64),
        Field::new("lags_used".into(), DataType::UInt32),
        Field::new("seasonal_unit_root".into(), DataType::Boolean),
    ];
    Ok(Field::new("ocsb".into(), DataType::Struct(fields)))
}

/// A single row holding the test result.
#[polars_expr(output_type_func=ocsb_fields)]
fn ocsb(inputs: &[Series], kwargs: OcsbKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let r =
        core::ocsb(&prepared.y, kwargs.period).map_err(|e| PolarsError::ComputeError(e.into()))?;
    struct_series(
        "ocsb",
        &[
            Series::new("statistic".into(), [r.statistic]),
            Series::new("critical_5pct".into(), [r.critical_5pct]),
            Series::new("lags_used".into(), [r.lags_used as u32]),
            Series::new("seasonal_unit_root".into(), [r.seasonal_unit_root]),
        ],
    )
}

/// A one-row list column.
fn list_of(name: &str, values: Series) -> Series {
    Series::new(name.into(), [values])
}

fn floats(name: &str, values: &[f64]) -> Series {
    list_of(name, Series::new(PlSmallStr::EMPTY, values))
}

fn float_list(name: &str) -> Field {
    Field::new(name.into(), DataType::List(Box::new(DataType::Float64)))
}

/// A column as finite-or-not floats, refusing nulls.
fn column(series: &Series) -> PolarsResult<Vec<f64>> {
    let values = series.cast(&DataType::Float64)?;
    polars_ensure!(
        values.null_count() == 0,
        ComputeError: "column `{}` has nulls; fill or drop them first", values.name()
    );
    Ok(values.f64()?.into_no_null_iter().collect())
}

#[derive(Deserialize)]
struct RegressionKwargs {
    method: String,
    penalty: f64,
    fit_intercept: bool,
}

fn regression_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        float_list("coefficients"),
        float_list("std_errors"),
        float_list("p_values"),
        Field::new("r_squared".into(), DataType::Float64),
        Field::new("sigma2".into(), DataType::Float64),
        Field::new("df_residual".into(), DataType::UInt32),
    ];
    Ok(Field::new("regression".into(), DataType::Struct(fields)))
}

/// A single row holding the fit. The first input is the target, the
/// rest are the regressors.
#[polars_expr(output_type_func=regression_fields)]
fn regression(inputs: &[Series], kwargs: RegressionKwargs) -> PolarsResult<Series> {
    let y = column(&inputs[0])?;
    let x: Vec<Vec<f64>> = inputs[1..]
        .iter()
        .map(column)
        .collect::<PolarsResult<_>>()?;
    let x: Vec<&[f64]> = x.iter().map(|c| c.as_slice()).collect();
    let fit = core::regression(&y, &x, &kwargs.method, kwargs.penalty, kwargs.fit_intercept)
        .map_err(compute_error)?;
    struct_series(
        "regression",
        &[
            Series::new("intercept".into(), [fit.intercept]),
            floats("coefficients", &fit.coefficients),
            floats("std_errors", &fit.std_errors),
            floats("p_values", &fit.p_values()),
            Series::new("r_squared".into(), [fit.r_squared]),
            Series::new("sigma2".into(), [fit.sigma2]),
            Series::new("df_residual".into(), [fit.df_residual as u32]),
        ],
    )
}

#[derive(Deserialize)]
struct LagRegressionKwargs {
    every: Option<String>,
    lag: core::LagSpec,
}

fn lag_regression_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = vec![
        Field::new("intercept".into(), DataType::Float64),
        Field::new("terms".into(), DataType::List(Box::new(DataType::String))),
        float_list("coefficients"),
        Field::new("r_squared".into(), DataType::Float64),
        Field::new("sigma2".into(), DataType::Float64),
        Field::new("df_residual".into(), DataType::UInt32),
    ];
    Ok(Field::new(
        "lag_regression".into(),
        DataType::Struct(fields),
    ))
}

/// A single row holding the fitted lag regression.
#[polars_expr(output_type_func=lag_regression_fields)]
fn lag_regression(inputs: &[Series], kwargs: LagRegressionKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let fit = core::lag_regression(&prepared.y, &[], &kwargs.lag).map_err(compute_error)?;
    let r = &fit.regression;
    let terms = Series::new(PlSmallStr::EMPTY, kwargs.lag.term_names(0));
    struct_series(
        "lag_regression",
        &[
            Series::new("intercept".into(), [r.intercept]),
            list_of("terms", terms),
            floats("coefficients", &r.coefficients),
            Series::new("r_squared".into(), [r.r_squared]),
            Series::new("sigma2".into(), [r.sigma2]),
            Series::new("df_residual".into(), [r.df_residual as u32]),
        ],
    )
}
