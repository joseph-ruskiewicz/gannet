//! Polars expression plugins.
//!
//! Every expression takes the value column as its first input and,
//! optionally, a date or datetime column as its second (`by`). With
//! `by`, rows are put in time order before the model sees them. With
//! `every` as well, the spacing is checked: a duplicate or missing
//! timestamp is an error, because either one silently shifts every lag
//! and seasonal position after it.

use crate::core::TransformBinding;
use polars::prelude::*;
use polars_time::Duration as Every;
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
    timezone: Option<chrono_tz::Tz>,
    /// The last timestamp, in the column's physical unit.
    last: i64,
}

impl Axis {
    /// One step forward from `t`.
    fn advance(&self, t: i64) -> PolarsResult<i64> {
        advance(&self.dtype, &self.every, t, self.timezone.as_ref())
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

fn advance(
    dtype: &DataType,
    every: &Every,
    t: i64,
    timezone: Option<&chrono_tz::Tz>,
) -> PolarsResult<i64> {
    match dtype {
        DataType::Date => Ok(every.add_ms(t * MS_PER_DAY, None)?.div_euclid(MS_PER_DAY)),
        DataType::Datetime(TimeUnit::Milliseconds, _) => every.add_ms(t, timezone),
        DataType::Datetime(TimeUnit::Microseconds, _) => every.add_us(t, timezone),
        DataType::Datetime(TimeUnit::Nanoseconds, _) => every.add_ns(t, timezone),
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
        DataType::Datetime(unit, zone) => Ok(physical.into_datetime(*unit, zone.clone())),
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

/// A Float64 column with no nulls, held in one chunk so it reads as a
/// slice. A column that already has that shape is borrowed, not copied.
struct Values(Series);

impl Values {
    fn from_vec(values: Vec<f64>) -> Self {
        Values(Float64Chunked::from_vec(PlSmallStr::EMPTY, values).into_series())
    }

    /// Read a column, refusing nulls.
    fn strict(series: &Series) -> PolarsResult<Self> {
        polars_ensure!(
            series.null_count() == 0,
            ComputeError: "column `{}` has nulls; fill or drop them first", series.name()
        );
        let floats = match series.dtype() {
            DataType::Float64 => series.clone(),
            _ => series.cast(&DataType::Float64)?,
        };
        // A cast can turn a value into a null.
        polars_ensure!(
            floats.null_count() == 0,
            ComputeError: "column `{}` does not cast to Float64", series.name()
        );
        Ok(Values(if floats.n_chunks() == 1 {
            floats
        } else {
            floats.rechunk()
        }))
    }

    /// Read a column, turning nulls into NaN. Also returns which rows
    /// were null, if any were.
    fn lenient(series: &Series) -> PolarsResult<(Self, Option<Vec<bool>>)> {
        if series.null_count() == 0 {
            return Ok((Self::strict(series)?, None));
        }
        let floats = series.cast(&DataType::Float64)?;
        let floats = floats.f64()?;
        let nulls = floats.iter().map(|v| v.is_none()).collect();
        let values = floats.iter().map(|v| v.unwrap_or(f64::NAN)).collect();
        Ok((Self::from_vec(values), Some(nulls)))
    }
}

impl std::ops::Deref for Values {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        self.0
            .f64()
            .and_then(|values| values.cont_slice())
            .expect("a Float64 column in one chunk with no nulls")
    }
}

/// Whether each key is greater than the one before it.
fn strictly_ascending<T>(keys: &ChunkedArray<T>) -> bool
where
    T: PolarsNumericType,
    T::Native: PartialOrd,
{
    let mut previous: Option<T::Native> = None;
    keys.into_no_null_iter().all(|key| {
        let ok = previous.is_none_or(|p| p < key);
        previous = Some(key);
        ok
    })
}

/// The row order that puts a frame in time order, and the time axis
/// when its spacing was checked.
struct Plan {
    /// `order[i]` is the input row that holds the `i`-th value in time.
    /// `None` when the rows are taken as given: there is no `by`, or
    /// `by` is already in order.
    order: Option<Vec<IdxSize>>,
    axis: Option<Axis>,
}

impl Plan {
    fn new(by: Option<&Series>, every: Option<&str>, rows: usize) -> PolarsResult<Plan> {
        let Some(by) = by else {
            polars_ensure!(every.is_none(), ComputeError: "`every` needs a `by` column");
            return Ok(Plan {
                order: None,
                axis: None,
            });
        };
        polars_ensure!(
            by.null_count() == 0,
            ComputeError: "`by` column `{}` has nulls", by.name()
        );
        polars_ensure!(
            by.len() == rows,
            ComputeError: "`by` column `{}` has {} rows but the values have {}",
            by.name(), by.len(), rows
        );

        // Rows usually arrive in time order. One pass over the keys
        // finds that out, and skips the sort when they do.
        let keys = by.to_physical_repr();
        let ascending = match keys.dtype() {
            DataType::Int64 => keys.i64().ok().map(strictly_ascending),
            DataType::Int32 => keys.i32().ok().map(strictly_ascending),
            _ => None,
        };
        let (order, in_order) = match ascending {
            Some(true) => (None, true),
            _ => {
                let order = by.arg_sort(SortOptions::default());
                let in_order = order
                    .into_no_null_iter()
                    .enumerate()
                    .all(|(i, row)| i == row as usize);
                (Some(order), in_order)
            }
        };
        let axis = match every {
            None => None,
            Some(every) => {
                let dtype = by.dtype().clone();
                let every = Every::try_parse(every)?;
                let timezone = match &dtype {
                    DataType::Datetime(_, Some(zone)) => Some(zone.to_chrono()?),
                    _ => None,
                };
                let sorted = match &order {
                    Some(order) if !in_order => by.take(order)?,
                    _ => by.clone(),
                };
                let sorted = sorted.to_physical_repr().cast(&DataType::Int64)?;
                let times: Vec<i64> = sorted.i64()?.into_no_null_iter().collect();
                for pair in times.windows(2) {
                    let expected = advance(&dtype, &every, pair[0], timezone.as_ref())?;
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
                    timezone,
                    last,
                })
            }
        };
        Ok(Plan {
            order: order
                .filter(|_| !in_order)
                .map(|order| order.into_no_null_iter().collect()),
            axis,
        })
    }

    /// A column's values in time order.
    fn sorted(&self, series: &Series) -> PolarsResult<Series> {
        match &self.order {
            None => Ok(series.clone()),
            Some(order) => series.take_slice(order),
        }
    }

    /// Put values computed in time order back in the input's row order.
    fn restore<T: Copy>(&self, values: Vec<T>) -> Vec<T> {
        match &self.order {
            None => values,
            Some(order) => {
                let mut out = values.clone();
                for (value, &row) in values.into_iter().zip(order) {
                    out[row as usize] = value;
                }
                out
            }
        }
    }
}

/// A series ready for gannet: values in time order, the permutation
/// that put them there, and the time axis if one was checked.
struct Prepared {
    y: Values,
    plan: Plan,
}

/// The value column is the first input and `by`, if given, the second.
fn prepare(inputs: &[Series], every: Option<&str>) -> PolarsResult<Prepared> {
    let plan = Plan::new(inputs.get(1), every, inputs[0].len())?;
    let y = Values::strict(&plan.sorted(&inputs[0])?)?;
    Ok(Prepared { y, plan })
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
    /// The model, for the general `forecast` expression.
    #[serde(default)]
    model: Option<core::ModelSpec>,
    /// One future column per historical predictor, in the same order.
    #[serde(default)]
    future_predictors: Vec<Vec<f64>>,
    /// Number of per-group schedules after the historical inputs and optional time axis.
    #[serde(default)]
    schedules: usize,
}

impl ForecastKwargs {
    /// True when the model has no prediction intervals, so the output
    /// has no `lower` and `upper`.
    fn point_only(&self) -> bool {
        self.model.as_ref().is_some_and(|m| m.point_only())
    }
}

/// One row per step ahead. The first field is the future timestamp when
/// `by` was given, and the step number (1, 2, …) when it was not.
fn forecast_fields(input_fields: &[Field], kwargs: ForecastKwargs) -> PolarsResult<Field> {
    let index = match kwargs
        .index
        .as_ref()
        .and_then(|_| input_fields.get(1 + kwargs.future_predictors.len() + kwargs.schedules))
    {
        Some(by) => Field::new(index_name(&kwargs, by.name()), by.dtype().clone()),
        None => Field::new("step".into(), DataType::UInt32),
    };
    let mut fields = vec![index, Field::new("mean".into(), DataType::Float64)];
    if !kwargs.point_only() {
        fields.push(Field::new("lower".into(), DataType::Float64));
        fields.push(Field::new("upper".into(), DataType::Float64));
    }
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
    let index = match &prepared.plan.axis {
        Some(axis) => axis
            .future(steps)?
            .with_name(index_name(kwargs, &axis.name)),
        None => Series::new("step".into(), (1..=steps as u32).collect::<Vec<u32>>()),
    };
    let mut fields = vec![index, floats_series("mean", forecast.mean)];
    if !kwargs.point_only() {
        fields.push(floats_series("lower", forecast.lower));
        fields.push(floats_series("upper", forecast.upper));
    }
    struct_series("forecast", &fields)
}

/// A Float64 column that takes over `values` without copying.
fn floats_series(name: &str, values: Vec<f64>) -> Series {
    Float64Chunked::from_vec(name.into(), values).into_series()
}

/// Forecast with the model the kwargs name.
#[polars_expr(output_type_func_with_kwargs=forecast_fields)]
fn forecast(inputs: &[Series], kwargs: ForecastKwargs) -> PolarsResult<Series> {
    let arity = 1 + kwargs.future_predictors.len() + kwargs.schedules;
    polars_ensure!(inputs.len() == arity + usize::from(kwargs.every.is_some()) + kwargs.schedules,
        ComputeError: "expected one historical column per future predictor");
    let (inputs, schedules) = inputs.split_at(inputs.len() - kwargs.schedules);
    polars_ensure!(schedules.iter().all(|c| c.len() == kwargs.steps && c.null_count() == 0),
            ComputeError: "each history group must match one future schedule");
    let plan = Plan::new(inputs.get(arity), kwargs.every.as_deref(), inputs[0].len())?;
    let y = Values::strict(&plan.sorted(&inputs[0])?)?;
    let prepared = Prepared { y, plan };
    let model = kwargs
        .model
        .as_ref()
        .ok_or_else(|| compute_error("missing the model".into()))?;
    let forecast = if arity == 1 {
        model.forecast(&prepared.y, kwargs.steps, kwargs.level)
    } else {
        let columns = inputs[1..arity]
            .iter()
            .map(|column| Values::strict(&prepared.plan.sorted(column)?))
            .collect::<PolarsResult<Vec<_>>>()?;
        let predictors: Vec<&[f64]> = columns.iter().map(|c| &**c).collect();
        let grouped = schedules
            .iter()
            .map(Values::strict)
            .collect::<PolarsResult<Vec<_>>>()?;
        let future: Vec<&[f64]> = if grouped.is_empty() {
            kwargs.future_predictors.iter().map(Vec::as_slice).collect()
        } else {
            grouped.iter().map(|c| &**c).collect()
        };
        model.arima_with_predictors(
            &prepared.y,
            &predictors,
            &future,
            kwargs.steps,
            kwargs.level,
        )
    }
    .map_err(compute_error)?;
    forecast_series(&prepared, &kwargs, forecast)
}

#[polars_expr(output_type_func_with_kwargs=forecast_fields)]
fn auto_arima_forecast(inputs: &[Series], kwargs: ForecastKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let forecast = kwargs
        .model
        .as_ref()
        .ok_or_else(|| compute_error("missing auto_arima model".into()))?
        .forecast(&prepared.y, kwargs.steps, kwargs.level)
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
    let width = kwargs.future_predictors.len();
    polars_ensure!(inputs.len()==1+width+usize::from(kwargs.every.is_some()),ShapeMismatch:"expected one history column per future predictor");
    let plan = Plan::new(
        inputs.get(1 + width),
        kwargs.every.as_deref(),
        inputs[0].len(),
    )?;
    let prepared = Prepared {
        y: Values::strict(&plan.sorted(&inputs[0])?)?,
        plan,
    };
    let data = inputs[1..1 + width]
        .iter()
        .map(|c| Values::strict(&prepared.plan.sorted(c)?))
        .collect::<PolarsResult<Vec<_>>>()?;
    let predictors: Vec<&[f64]> = data.iter().map(|v| &**v).collect();
    let future: Vec<_> = kwargs.future_predictors.iter().map(Vec::as_slice).collect();
    let spec = kwargs
        .lag
        .as_ref()
        .ok_or_else(|| compute_error("missing the lag regression's terms".into()))?;
    let forecast = core::lag_regression(&prepared.y, &predictors, spec)
        .and_then(|fit| core::lag_forecast(&fit, &future, kwargs.steps, kwargs.level))
        .map_err(compute_error)?;
    forecast_series(&prepared, &kwargs, forecast)
}

#[derive(Deserialize)]
struct StlKwargs {
    options: core::numeric::StlSettings,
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
    let prepared = if kwargs.options.missing.as_deref() == Some("interpolate") {
        let plan = Plan::new(inputs.get(1), kwargs.every.as_deref(), inputs[0].len())?;
        let y = Values::lenient(&plan.sorted(&inputs[0])?)?.0;
        Prepared { plan, y }
    } else {
        prepare(inputs, kwargs.every.as_deref())?
    };
    let d = core::stl(&prepared.y, kwargs.period, &kwargs.options).map_err(compute_error)?;
    let plan = &prepared.plan;
    struct_series(
        "stl",
        &[
            component("trend", d.trend, plan, false),
            component("seasonal", d.seasonal, plan, false),
            component("residual", d.residual, plan, false),
        ],
    )
}

/// One part of a decomposition, back in the input's row order. With
/// `nan_as_null`, positions with no value become nulls.
fn component(name: &str, values: Vec<f64>, plan: &Plan, nan_as_null: bool) -> Series {
    let values = plan.restore(values);
    if nan_as_null && values.iter().any(|v| v.is_nan()) {
        let column: Float64Chunked = values
            .into_iter()
            .map(|v| (!v.is_nan()).then_some(v))
            .collect();
        column.with_name(name.into()).into_series()
    } else {
        floats_series(name, values)
    }
}

#[derive(Deserialize)]
struct DecomposeKwargs {
    missing: String,
    every: Option<String>,
    period: u32,
    mode: String,
}

fn seasonal_decompose_fields(_input_fields: &[Field]) -> PolarsResult<Field> {
    let fields = ["trend", "seasonal", "residual"]
        .map(|name| Field::new(name.into(), DataType::Float64))
        .to_vec();
    Ok(Field::new(
        "seasonal_decompose".into(),
        DataType::Struct(fields),
    ))
}

/// One row per input row, in the input's own order. The trend and the
/// residual are null at the ends, where the moving average has no
/// full window.
#[polars_expr(output_type_func=seasonal_decompose_fields)]
fn seasonal_decompose(inputs: &[Series], kwargs: DecomposeKwargs) -> PolarsResult<Series> {
    let prepared = if kwargs.missing == "interpolate" {
        let plan = Plan::new(inputs.get(1), kwargs.every.as_deref(), inputs[0].len())?;
        let y = Values::lenient(&plan.sorted(&inputs[0])?)?.0;
        Prepared { plan, y }
    } else {
        prepare(inputs, kwargs.every.as_deref())?
    };
    let d = core::seasonal_decompose(&prepared.y, kwargs.period, &kwargs.mode, &kwargs.missing)
        .map_err(compute_error)?;
    let plan = &prepared.plan;
    struct_series(
        "seasonal_decompose",
        &[
            component("trend", d.trend, plan, true),
            component("seasonal", d.seasonal, plan, true),
            component("residual", d.residual, plan, true),
        ],
    )
}

#[derive(Deserialize)]
struct MstlKwargs {
    every: Option<String>,
    spec: core::MstlSpec,
}

fn mstl_fields(_input_fields: &[Field], kwargs: MstlKwargs) -> PolarsResult<Field> {
    let mut fields = vec![Field::new("trend".into(), DataType::Float64)];
    for period in kwargs.spec.sorted_periods() {
        fields.push(Field::new(
            format!("seasonal_{period}").into(),
            DataType::Float64,
        ));
    }
    fields.push(Field::new("residual".into(), DataType::Float64));
    Ok(Field::new("mstl".into(), DataType::Struct(fields)))
}

/// One row per input row, with a seasonal field per period.
#[polars_expr(output_type_func_with_kwargs=mstl_fields)]
fn mstl(inputs: &[Series], kwargs: MstlKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let d = core::mstl(&prepared.y, &kwargs.spec).map_err(compute_error)?;
    let plan = &prepared.plan;
    let mut fields = vec![component("trend", d.trend, plan, false)];
    for (period, seasonal) in d.periods.iter().zip(d.seasonal) {
        fields.push(component(
            &format!("seasonal_{period}"),
            seasonal,
            plan,
            false,
        ));
    }
    fields.push(component("residual", d.residual, plan, false));
    struct_series("mstl", &fields)
}

#[derive(Deserialize)]
struct TransformKwargs {
    every: Option<String>,
    spec: core::TransformSpec,
}

/// One value per input row, in the input's own order. Positions a
/// transform has no value for (the start of a difference, the ends of
/// a moving average) are null.
#[polars_expr(output_type=Float64)]
fn transform(inputs: &[Series], kwargs: TransformKwargs) -> PolarsResult<Series> {
    let mut spec = kwargs.spec;
    spec.pad = true;
    let plan = Plan::new(inputs.get(1), kwargs.every.as_deref(), inputs[0].len())?;
    let sorted = plan.sorted(&inputs[0])?;
    let (y, nulls) = if spec.fills() {
        Values::lenient(&sorted)?
    } else {
        (Values::strict(&sorted)?, None)
    };
    let out = core::transform(&spec, &y).map_err(compute_error)?.values;

    let n = out.len();
    let (lead, trail) = spec.lost(n);
    let valid: Option<Vec<bool>> = if lead + trail > 0 {
        Some((0..n).map(|i| i >= lead && i + trail < n).collect())
    } else {
        // A fill leaves a row null only when it was null and nothing
        // could fill it.
        nulls.map(|nulls| {
            out.iter()
                .zip(nulls)
                .map(|(v, was_null)| v.is_finite() || !was_null)
                .collect()
        })
    };
    let out = plan.restore(out);
    let name = inputs[0].name().clone();
    Ok(match valid {
        None => Float64Chunked::from_vec(name, out).into_series(),
        Some(valid) => {
            let validity: pyo3_polars::export::polars_arrow::bitmap::Bitmap =
                plan.restore(valid).into_iter().collect();
            Float64Chunked::from_vec_validity(name, out, Some(validity)).into_series()
        }
    })
}

/// Which rows a transform learns from, in the order given. A null
/// counts as false.
fn train_mask(series: &Series, rows: usize) -> PolarsResult<Vec<bool>> {
    polars_ensure!(
        series.dtype() == &DataType::Boolean,
        ComputeError: "`train` must be a boolean column, got {}", series.dtype()
    );
    // A literal arrives as one row and stands for every row.
    polars_ensure!(
        series.len() == rows || series.len() == 1,
        ComputeError: "`train` has {} rows and the column it selects from has {}",
        series.len(),
        rows
    );
    let mut mask: Vec<bool> = series.bool()?.iter().map(|v| v == Some(true)).collect();
    if mask.len() != rows {
        mask = vec![mask[0]; rows];
    }
    polars_ensure!(
        mask.iter().any(|&m| m),
        ComputeError: "`train` selects no rows"
    );
    Ok(mask)
}

/// Fit `spec` on the rows of `y` that `mask` keeps. Transforms that
/// depend on position need those rows to be the leading ones.
fn fit_on(
    spec: &core::TransformSpec,
    y: &[f64],
    mask: Option<&[bool]>,
) -> PolarsResult<core::Fitted> {
    let Some(mask) = mask else {
        return core::Fitted::fit(spec, y).map_err(compute_error);
    };
    let kept = mask.iter().filter(|&&m| m).count();
    if matches!(spec.op.as_str(), "detrend" | "deseasonalize") {
        polars_ensure!(
            mask[..kept].iter().all(|&m| m),
            ComputeError:
                "{} depends on position, so `train` must select the earliest rows and no others",
            spec.op
        );
    }
    let train: Vec<f64> = y
        .iter()
        .zip(mask)
        .filter(|&(_, &m)| m)
        .map(|(v, _)| *v)
        .collect();
    core::Fitted::fit(spec, &train).map_err(compute_error)
}

#[derive(Deserialize)]
struct FittedTransformKwargs {
    every: Option<String>,
    spec: core::TransformSpec,
    /// Whether a `train` column follows the first input.
    masked: bool,
    /// Whether a `by` column is the last input.
    ordered: bool,
}

/// A transform whose parameters come from the `train` rows and which is
/// then applied to every row. Inputs: the value, `train`, and `by` if
/// there is one.
#[polars_expr(output_type=Float64)]
fn fitted_transform(inputs: &[Series], kwargs: FittedTransformKwargs) -> PolarsResult<Series> {
    let by = if kwargs.ordered { inputs.last() } else { None };
    let plan = Plan::new(by, kwargs.every.as_deref(), inputs[0].len())?;
    let y = Values::strict(&plan.sorted(&inputs[0])?)?;
    let mask = train_mask(&plan.sorted(&inputs[1])?, y.len())?;
    let fitted = fit_on(&kwargs.spec, &y, Some(&mask))?;
    let out = fitted.transform(&y).map_err(compute_error)?;
    Ok(Float64Chunked::from_vec(inputs[0].name().clone(), plan.restore(out)).into_series())
}

/// Undo a transform. Inputs: the values to map back, the column the
/// transform was fitted on, then `train` and `by` when the flags say
/// so. The output has one row per value, which need not match the
/// reference's length.
#[polars_expr(output_type=Float64)]
fn inverse_transform(inputs: &[Series], kwargs: FittedTransformKwargs) -> PolarsResult<Series> {
    let by = if kwargs.ordered { inputs.last() } else { None };
    let plan = Plan::new(by, kwargs.every.as_deref(), inputs[1].len())?;
    let reference = Values::strict(&plan.sorted(&inputs[1])?)?;
    let mask = if kwargs.masked {
        Some(train_mask(&plan.sorted(&inputs[2])?, reference.len())?)
    } else {
        None
    };
    let fitted = fit_on(&kwargs.spec, &reference, mask.as_deref())?;
    let z = Values::strict(&inputs[0])?;
    let out = fitted.inverse_transform(&z).map_err(compute_error)?;
    Ok(Float64Chunked::from_vec(inputs[0].name().clone(), out).into_series())
}

#[derive(Deserialize)]
struct BacktestKwargs {
    every: Option<String>,
    /// Name for the timestamp field: the `by` column's name.
    index: Option<String>,
    model: core::ModelSpec,
    horizon: usize,
    initial_train: usize,
    step: Option<usize>,
    gap: usize,
    window: String,
    level: Option<f64>,
}

/// One row per fold and step ahead. With `by`, each row also carries
/// the timestamp it forecasts.
fn backtest_fields(input_fields: &[Field], kwargs: BacktestKwargs) -> PolarsResult<Field> {
    let mut fields = vec![
        Field::new("fold".into(), DataType::UInt32),
        Field::new("step".into(), DataType::UInt32),
        Field::new("lead".into(), DataType::UInt32),
    ];
    if let (Some(name), Some(by)) = (&kwargs.index, input_fields.get(1)) {
        fields.push(Field::new(name.as_str().into(), by.dtype().clone()));
    }
    fields.push(Field::new("actual".into(), DataType::Float64));
    fields.push(Field::new("forecast".into(), DataType::Float64));
    if kwargs.level.is_some() {
        fields.push(Field::new("lower".into(), DataType::Float64));
        fields.push(Field::new("upper".into(), DataType::Float64));
    }
    Ok(Field::new("backtest".into(), DataType::Struct(fields)))
}

/// Refit the model on each cross-validation fold and keep its
/// forecasts beside what happened.
#[polars_expr(output_type_func_with_kwargs=backtest_fields)]
fn backtest(inputs: &[Series], kwargs: BacktestKwargs) -> PolarsResult<Series> {
    // The optional time key precedes the predictors. Apply its permutation
    // once to every column before slicing the folds.
    let width = 1 + usize::from(kwargs.index.is_some());
    polars_ensure!(inputs.len() >= width, ShapeMismatch: "missing backtest inputs");
    let (inputs, predictors) = inputs.split_at(width);
    let Prepared { y, plan } = prepare(inputs, kwargs.every.as_deref())?;
    let data = predictors.iter().map(|col| {
        polars_ensure!(col.len() == y.len(), ShapeMismatch: "predictor length must match target");
        Values::strict(&plan.sorted(col)?)
    }).collect::<PolarsResult<Vec<_>>>()?;
    let columns: Vec<&[f64]> = data.iter().map(|v| &**v).collect();
    let folds = core::splits(
        y.len(),
        kwargs.initial_train,
        kwargs.horizon,
        kwargs.step,
        kwargs.gap,
        &kwargs.window,
    )
    .map_err(compute_error)?;
    let run = core::backtest_with_predictors(&y, &columns, &kwargs.model, folds, kwargs.level)
        .map_err(compute_error)?;

    let rows = run.folds.len() * kwargs.horizon;
    let mut fold = Vec::with_capacity(rows);
    let mut step = Vec::with_capacity(rows);
    let mut lead = Vec::with_capacity(rows);
    let mut at: Vec<IdxSize> = Vec::with_capacity(rows);
    let pool = |pick: fn(&gannet::BacktestFold) -> &Vec<f64>| -> Vec<f64> {
        run.folds
            .iter()
            .flat_map(|f| pick(f).iter().copied())
            .collect()
    };
    for (i, f) in run.folds.iter().enumerate() {
        for (h, row) in f.split.test.clone().enumerate() {
            fold.push(i as u32);
            step.push(h as u32 + 1);
            lead.push((row - f.split.train.end + 1) as u32);
            at.push(row as IdxSize);
        }
    }
    let mut fields = vec![
        Series::new("fold".into(), fold),
        Series::new("step".into(), step),
        Series::new("lead".into(), lead),
    ];
    if let (Some(name), Some(by)) = (&kwargs.index, inputs.get(1)) {
        fields.push(
            plan.sorted(by)?
                .take_slice(&at)?
                .with_name(name.as_str().into()),
        );
    }
    fields.push(floats_series("actual", pool(|f| &f.actual)));
    fields.push(floats_series("forecast", pool(|f| &f.forecast)));
    if kwargs.level.is_some() {
        fields.push(floats_series("lower", pool(|f| &f.lower)));
        fields.push(floats_series("upper", pool(|f| &f.upper)));
    }
    struct_series("backtest", &fields)
}

fn dtype(kind: core::Kind) -> DataType {
    match kind {
        core::Kind::Float => DataType::Float64,
        core::Kind::Int => DataType::UInt32,
        core::Kind::Bool => DataType::Boolean,
        core::Kind::Floats => DataType::List(Box::new(DataType::Float64)),
        core::Kind::Ints => DataType::List(Box::new(DataType::UInt32)),
    }
}

/// A one-row column holding `value`.
fn value_series(name: &str, value: core::Value) -> Series {
    match value {
        core::Value::Float(v) => Series::new(name.into(), [v]),
        core::Value::Int(v) => Series::new(name.into(), [v as u32]),
        core::Value::Bool(v) => Series::new(name.into(), [v]),
        core::Value::Floats(v) => list_of(name, floats_series("", v)),
        core::Value::Ints(v) => {
            let values: Vec<u32> = v.into_iter().map(|v| v as u32).collect();
            list_of(name, Series::new(PlSmallStr::EMPTY, values))
        }
    }
}

#[derive(Deserialize)]
struct TestKwargs {
    every: Option<String>,
    spec: core::TestSpec,
}

/// A struct with the test's fields, or the bare value when the result
/// is a single number or list.
fn test_fields(_input_fields: &[Field], kwargs: TestKwargs) -> PolarsResult<Field> {
    let schema = kwargs.spec.schema().map_err(compute_error)?;
    if let [(core::VALUE, kind)] = schema[..] {
        return Ok(Field::new(kwargs.spec.test.as_str().into(), dtype(kind)));
    }
    let fields = schema
        .into_iter()
        .map(|(name, kind)| Field::new(name.into(), dtype(kind)))
        .collect();
    Ok(Field::new(
        kwargs.spec.test.as_str().into(),
        DataType::Struct(fields),
    ))
}

/// A single row holding a statistic or a test result. The value
/// columns come first, then `by` if given.
#[polars_expr(output_type_func_with_kwargs=test_fields)]
fn run_test(inputs: &[Series], kwargs: TestKwargs) -> PolarsResult<Series> {
    let spec = &kwargs.spec;
    let arity = spec.arity();
    polars_ensure!(
        inputs.len() >= arity,
        ComputeError: "{} takes {} value columns", spec.test, arity
    );
    let plan = Plan::new(inputs.get(arity), kwargs.every.as_deref(), inputs[0].len())?;
    let columns: Vec<Values> = inputs[..arity]
        .iter()
        .map(|column| Values::strict(&plan.sorted(column)?))
        .collect::<PolarsResult<_>>()?;
    let series: Vec<&[f64]> = columns.iter().map(|c| &**c).collect();
    let mut result = core::test(spec, &series).map_err(compute_error)?;
    if let [(core::VALUE, _)] = result[..] {
        let (_, value) = result.remove(0);
        return Ok(value_series(&spec.test, value));
    }
    let fields: Vec<Series> = result
        .into_iter()
        .map(|(name, value)| value_series(name, value))
        .collect();
    struct_series(&spec.test, &fields)
}

#[derive(Deserialize)]
struct FitKwargs {
    every: Option<String>,
    model: core::ModelSpec,
}

#[derive(Deserialize)]
struct LeaderboardKwargs {
    every: Option<String>,
    model: core::ModelSpec,
    labels: Vec<String>,
    metrics: Vec<String>,
}

fn leaderboard_fields(_: &[Field], kwargs: LeaderboardKwargs) -> PolarsResult<Field> {
    let mut fields = vec![
        Field::new("candidate".into(), DataType::UInt32),
        Field::new("model".into(), DataType::String),
    ];
    fields.extend(
        kwargs
            .metrics
            .into_iter()
            .map(|key| Field::new(key.into(), DataType::Float64)),
    );
    Ok(Field::new("leaderboard".into(), DataType::Struct(fields)))
}

#[polars_expr(output_type_func_with_kwargs=leaderboard_fields)]
fn leaderboard(inputs: &[Series], kwargs: LeaderboardKwargs) -> PolarsResult<Series> {
    let Prepared { y, .. } = prepare(inputs, kwargs.every.as_deref())?;
    let core::Fit::Workflow(fit) = kwargs.model.fit(&y).map_err(compute_error)? else {
        polars_bail!(ComputeError:"expected a model search");
    };
    let core::workflow::Trained::Search(search) = *fit else {
        polars_bail!(ComputeError:"expected search scores");
    };
    polars_ensure!(kwargs.labels.len()==search.ranking.len() && kwargs.metrics.len()==search.scores[0].len(),ComputeError:"inconsistent leaderboard labels");
    let mut fields = vec![
        Series::new(
            "candidate".into(),
            search.ranking.iter().map(|&i| i as u32).collect::<Vec<_>>(),
        ),
        Series::new(
            "model".into(),
            search
                .ranking
                .iter()
                .map(|&i| kwargs.labels[i].as_str())
                .collect::<Vec<_>>(),
        ),
    ];
    for (j, key) in kwargs.metrics.iter().enumerate() {
        fields.push(floats_series(
            key,
            search
                .ranking
                .iter()
                .map(|&i| search.scores[i][j])
                .collect(),
        ));
    }
    struct_series("leaderboard", &fields)
}

fn fit_fields(_input_fields: &[Field], kwargs: FitKwargs) -> PolarsResult<Field> {
    let fields = kwargs
        .model
        .fit_schema()
        .map_err(compute_error)?
        .into_iter()
        .map(|(name, kind)| Field::new(name.into(), dtype(kind)))
        .collect();
    Ok(Field::new("fit".into(), DataType::Struct(fields)))
}

/// A single row holding what a model estimated: its coefficients,
/// smoothing weights, and fit statistics.
#[polars_expr(output_type_func_with_kwargs=fit_fields)]
fn model_fit(inputs: &[Series], kwargs: FitKwargs) -> PolarsResult<Series> {
    let Prepared { y, .. } = prepare(inputs, kwargs.every.as_deref())?;
    let fit = kwargs.model.fit(&y).map_err(compute_error)?;
    let fields: Vec<Series> = fit
        .details()
        .into_iter()
        .map(|(name, value)| value_series(name, value))
        .collect();
    struct_series("fit", &fields)
}

/// A model's one-step-ahead fitted values, one per input row in the
/// input's own order. Rows the model has no value for are null.
#[polars_expr(output_type=Float64)]
fn model_fitted(inputs: &[Series], kwargs: FitKwargs) -> PolarsResult<Series> {
    let Prepared { y, plan } = prepare(inputs, kwargs.every.as_deref())?;
    let fit = kwargs.model.fit(&y).map_err(compute_error)?;
    fitted_series(inputs, plan, fit.fitted(y.len()))
}

#[polars_expr(output_type=Float64)]
fn model_residuals(inputs: &[Series], kwargs: FitKwargs) -> PolarsResult<Series> {
    let Prepared { y, plan } = prepare(inputs, kwargs.every.as_deref())?;
    let fit = kwargs.model.fit(&y).map_err(compute_error)?;
    fitted_series(inputs, plan, fit.residuals(&y))
}

fn fitted_series(inputs: &[Series], plan: Plan, fitted: Vec<f64>) -> PolarsResult<Series> {
    let name = inputs[0].name().clone();
    if fitted.iter().all(|v| !v.is_nan()) {
        return Ok(Float64Chunked::from_vec(name, plan.restore(fitted)).into_series());
    }
    let valid: Vec<bool> = fitted.iter().map(|v| !v.is_nan()).collect();
    let validity: pyo3_polars::export::polars_arrow::bitmap::Bitmap =
        plan.restore(valid).into_iter().collect();
    Ok(Float64Chunked::from_vec_validity(name, plan.restore(fitted), Some(validity)).into_series())
}

#[derive(Deserialize)]
struct MetricKwargs {
    spec: core::MetricSpec,
}

/// A single row holding the score. The inputs are the metric's series
/// in order: `actual` and `forecast`, then `train`, or `actual`,
/// `lower`, and `upper`.
#[polars_expr(output_type=Float64)]
fn metric(inputs: &[Series], kwargs: MetricKwargs) -> PolarsResult<Series> {
    let columns: Vec<Values> = inputs
        .iter()
        .map(Values::strict)
        .collect::<PolarsResult<_>>()?;
    let series: Vec<&[f64]> = columns.iter().map(|c| &**c).collect();
    let score = core::metric(&kwargs.spec, &series).map_err(compute_error)?;
    Ok(Series::new(kwargs.spec.metric.as_str().into(), [score]))
}

#[derive(Deserialize)]
struct AdfKwargs {
    options: core::TestSpec,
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
    let r = core::adf(&prepared.y, &kwargs.options).map_err(compute_error)?;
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
    let y = Values::strict(&inputs[0])?;
    let x: Vec<Values> = inputs[1..]
        .iter()
        .map(Values::strict)
        .collect::<PolarsResult<_>>()?;
    let x: Vec<&[f64]> = x.iter().map(|c| &**c).collect();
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

/// The list column as a list of `Float64`. The Python side casts first,
/// so this only refuses columns that are not lists at all.
fn float_lists(series: &Series) -> PolarsResult<ListChunked> {
    polars_ensure!(
        matches!(series.dtype(), DataType::List(_)),
        ComputeError:
        "column `{}` must hold one series per row, as a List or Array of numbers; got {}",
        series.name(), series.dtype()
    );
    Ok(series
        .cast(&DataType::List(Box::new(DataType::Float64)))?
        .list()?
        .clone())
}

/// The values of one row, refusing nulls inside it.
fn row_values(row: &Series, column: &PlSmallStr) -> PolarsResult<Vec<f64>> {
    polars_ensure!(
        row.null_count() == 0,
        ComputeError: "a series in `{column}` has nulls; fill or drop them first"
    );
    Ok(row.f64()?.into_no_null_iter().collect())
}

/// Every row of a list column as one series. A null row is an error.
fn list_rows(series: &Series) -> PolarsResult<Vec<Vec<f64>>> {
    let name = series.name().clone();
    float_lists(series)?
        .series_iter()
        .map(|row| match row {
            Some(row) => row_values(&row, &name),
            None => polars_bail!(
                ComputeError: "`{name}` has a null row; drop it or fill it with a series first"
            ),
        })
        .collect()
}

/// One label per row, from a model fitted to all the rows.
fn cluster_labels(
    inputs: &[Series],
    spec: &core::ClusterSpec,
    fitter: fn(&[&[f64]], &core::ClusterSpec) -> Result<core::ClusterFit, String>,
) -> PolarsResult<Series> {
    let name = inputs[0].name().clone();
    let rows = list_rows(&inputs[0])?;
    if rows.is_empty() {
        return Ok(Series::new_empty(name, &DataType::UInt32));
    }
    let views: Vec<&[f64]> = rows.iter().map(|r| r.as_slice()).collect();
    let fit = fitter(&views, spec).map_err(compute_error)?;
    let labels: Vec<u32> = fit.labels().iter().map(|&l| l as u32).collect();
    Ok(Series::new(name, labels))
}

/// k-means over the rows of a list column. One label per row.
#[polars_expr(output_type=UInt32)]
fn kmeans(inputs: &[Series], kwargs: core::ClusterSpec) -> PolarsResult<Series> {
    cluster_labels(inputs, &kwargs, core::kmeans)
}

/// k-Shape over the rows of a list column. One label per row.
#[polars_expr(output_type=UInt32)]
fn kshape(inputs: &[Series], kwargs: core::ClusterSpec) -> PolarsResult<Series> {
    cluster_labels(inputs, &kwargs, core::kshape)
}

/// k-medoids over the rows of a list column. One label per row.
#[polars_expr(output_type=UInt32)]
fn kmedoids(inputs: &[Series], kwargs: core::ClusterSpec) -> PolarsResult<Series> {
    cluster_labels(inputs, &kwargs, core::kmedoids)
}

#[derive(Deserialize)]
struct PairDistanceKwargs {
    metric: String,
    window: Option<usize>,
    gamma: f64,
}

/// The distance between the two series on each row. A null row gives
/// null. A one-row side is compared with every row of the other.
#[polars_expr(output_type=Float64)]
fn pair_distance(inputs: &[Series], kwargs: PairDistanceKwargs) -> PolarsResult<Series> {
    let extra = matches!(kwargs.metric.as_str(), "lb_keogh" | "soft_dtw_divergence");
    let metric = if extra {
        gannet::stats::Metric::Euclidean
    } else {
        core::distance_metric(&kwargs.metric, kwargs.window, kwargs.gamma).map_err(compute_error)?
    };
    let (a_name, b_name) = (inputs[0].name().clone(), inputs[1].name().clone());
    let a: Vec<Option<Series>> = float_lists(&inputs[0])?.series_iter().collect();
    let b: Vec<Option<Series>> = float_lists(&inputs[1])?.series_iter().collect();
    let n = match (a.len(), b.len()) {
        (1, n) | (n, 1) => n,
        (na, nb) => {
            polars_ensure!(
                na == nb,
                ShapeMismatch: "`{a_name}` has {na} rows but `{b_name}` has {nb}"
            );
            na
        }
    };
    let pick =
        |side: &[Option<Series>], i: usize| side[if side.len() == 1 { 0 } else { i }].clone();
    let out = (0..n)
        .map(|i| match (pick(&a, i), pick(&b, i)) {
            (Some(x), Some(y)) => {
                let (x, y) = (row_values(&x, &a_name)?, row_values(&y, &b_name)?);
                match kwargs.metric.as_str() {
                    "lb_keogh" => gannet::stats::lb_keogh(&x, &y, kwargs.window.unwrap_or(0))
                        .map_err(|e| e.to_string()),
                    "soft_dtw_divergence" => {
                        gannet::stats::soft_dtw_divergence(&x, &y, kwargs.gamma)
                            .map_err(|e| e.to_string())
                    }
                    _ => core::pair_distance(&x, &y, metric),
                }
                .map(Some)
                .map_err(compute_error)
            }
            _ => Ok(None),
        })
        .collect::<PolarsResult<Vec<Option<f64>>>>()?;
    Ok(Series::new(a_name, out))
}

#[derive(Deserialize)]
struct ChangeKwargs {
    method: String,
    penalty: f64,
    min_size: usize,
    every: Option<String>,
}

#[polars_expr(output_type=UInt64)]
fn change_points(inputs: &[Series], kwargs: ChangeKwargs) -> PolarsResult<Series> {
    let prepared = prepare(inputs, kwargs.every.as_deref())?;
    let points = core::change_points(&prepared.y, &kwargs.method, kwargs.penalty, kwargs.min_size)
        .map_err(compute_error)?;
    Ok(Series::new(
        "change_points".into(),
        points.into_iter().map(|i| i as u64).collect::<Vec<_>>(),
    ))
}

#[derive(Deserialize)]
struct KnnKwargs {
    train: Vec<Vec<f64>>,
    labels: Vec<usize>,
    k: usize,
    window: Option<usize>,
    weighted: bool,
}

#[polars_expr(output_type=UInt32)]
fn dtw_knn(inputs: &[Series], kwargs: KnnKwargs) -> PolarsResult<Series> {
    let train: Vec<_> = kwargs.train.iter().map(Vec::as_slice).collect();
    let model = gannet::DtwKnn::fit(
        &train,
        &kwargs.labels,
        kwargs.k,
        kwargs.window,
        kwargs.weighted,
    )
    .map_err(compute_error)?;
    let labels = list_rows(&inputs[0])?
        .iter()
        .map(|q| model.predict(q).map(|l| l as u32).map_err(compute_error))
        .collect::<PolarsResult<Vec<_>>>()?;
    Ok(Series::new(inputs[0].name().clone(), labels))
}

#[derive(Deserialize)]
struct DtwRegressionKwargs {
    train: Vec<Vec<f64>>,
    targets: Vec<f64>,
    k: usize,
    window: Option<usize>,
    weighted: bool,
}

#[polars_expr(output_type=Float64)]
fn dtw_knn_regression(inputs: &[Series], kwargs: DtwRegressionKwargs) -> PolarsResult<Series> {
    let train: Vec<_> = kwargs.train.iter().map(Vec::as_slice).collect();
    let model = gannet::DtwKnnRegressor::fit(
        &train,
        &kwargs.targets,
        kwargs.k,
        kwargs.window,
        kwargs.weighted,
    )
    .map_err(compute_error)?;
    let values = list_rows(&inputs[0])?
        .iter()
        .map(|q| model.predict(q).map_err(compute_error))
        .collect::<PolarsResult<Vec<_>>>()?;
    Ok(Series::new(inputs[0].name().clone(), values))
}

#[derive(Deserialize)]
struct TimedLoess {
    span: f64,
    degree: u8,
    query: Option<f64>,
}

#[polars_expr(output_type=Float64)]
fn timed_loess(inputs: &[Series], kwargs: TimedLoess) -> PolarsResult<Series> {
    let y = Values::strict(&inputs[0])?;
    let t = Values::strict(&inputs[1])?;
    let result = match kwargs.query {
        Some(q) => gannet::loess_timed_at(&y, &t, q, kwargs.span, kwargs.degree).map(|v| vec![v]),
        None => gannet::loess_timed(&y, &t, kwargs.span, kwargs.degree),
    }
    .map_err(|e| compute_error(e.to_string()))?;
    Ok(Series::new(inputs[0].name().clone(), result))
}

#[derive(Deserialize)]
struct NumericKwargs {
    settings: String,
}

#[polars_expr(output_type=Float64)]
fn numeric_series(inputs: &[Series], kwargs: NumericKwargs) -> PolarsResult<Series> {
    let op: core::numeric::Numeric =
        serde_json::from_str(&kwargs.settings).map_err(|e| compute_error(e.to_string()))?;
    let y = Values::strict(&inputs[0])?;
    Ok(Series::new(
        inputs[0].name().clone(),
        op.run(&y).map_err(compute_error)?,
    ))
}

#[path = "expressions_panel.rs"]
mod panel;
