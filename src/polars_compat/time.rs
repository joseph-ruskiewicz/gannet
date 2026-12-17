//! Group-local ordering, spacing checks and forecast dates.
use polars::prelude::*;
use polars_time::Duration;

#[derive(Clone)]
pub(super) struct Axis {
    pub by: Expr,
    pub every: Option<String>,
}

/// A lazy series ordered within each group. Row-wise results are returned in
/// the original row order. Equal keys retain input order unless spacing is checked.
#[derive(Clone)]
#[must_use]
pub struct TimeExpr {
    pub(super) input: Expr,
    pub(super) axis: Option<Axis>,
}

impl TimeExpr {
    pub(super) fn plain(input: Expr) -> Self {
        Self { input, axis: None }
    }

    /// Require regular Date or Datetime keys, for example "15m", "1d" or "1mo".
    /// Missing and duplicate timestamps are errors. No rows are inserted.
    pub fn every(mut self, interval: impl Into<String>) -> Self {
        if let Some(axis) = &mut self.axis {
            axis.every = Some(interval.into());
        }
        self
    }

    pub(super) fn apply_with_fmt_str(
        self,
        run: impl Fn(Column) -> PolarsResult<Column> + Send + Sync + 'static,
        schema: impl Fn(&Schema, &Field) -> PolarsResult<Field> + Send + Sync + 'static,
        name: &'static str,
    ) -> Expr {
        if self.axis.is_none() {
            return self.input.apply_with_fmt_str(run, schema, name);
        }
        self.apply_rows(
            None,
            move |cols| run(cols[0].clone()),
            move |s, f| schema(s, &f[0]),
        )
    }

    pub(super) fn apply_rows(
        self,
        extra: Option<Expr>,
        run: impl Fn(&mut [Column]) -> PolarsResult<Column> + Send + Sync + 'static,
        schema: impl Fn(&Schema, &[Field]) -> PolarsResult<Field> + Send + Sync + 'static,
    ) -> Expr {
        let mut inputs = vec![self.input];
        inputs.extend(extra);
        let Some(axis) = self.axis else {
            return apply_multiple(run, inputs, schema, false);
        };
        inputs.push(axis.by);
        apply_multiple(
            move |cols| {
                let (key, data) = cols.split_last_mut().unwrap();
                let order = order_inputs(key, data)?;
                if let Some(every) = &axis.every {
                    check_frequency(key, every, None)?;
                }
                let Some(order) = order else { return run(data) };
                let result = run(data)?;
                let mut inverse = vec![0; order.len()];
                for (i, row) in order.into_no_null_iter().enumerate() {
                    inverse[row as usize] = i as IdxSize;
                }
                result.take_slice(&inverse)
            },
            inputs,
            move |s, fields| schema(s, &fields[..fields.len() - 1]),
            false,
        )
    }
}

// Sort the key once. The same permutation applies to values, masks and predictors.
pub(super) fn order_inputs(key: &mut Column, data: &mut [Column]) -> PolarsResult<Option<IdxCa>> {
    let rows = data[0].len();
    for column in &data[1..] {
        let scalar_mask = column.len() == 1 && column.dtype() == &DataType::Boolean;
        polars_ensure!(scalar_mask || column.len() == rows, ShapeMismatch:
            "ordered input {} must match the length of by", column.name());
    }

    polars_ensure!(key.len() == rows, ShapeMismatch: "by column {} must have {} rows", key.name(), rows);
    polars_ensure!(key.null_count() == 0, ComputeError: "by column {} has nulls", key.name());
    let physical = key.as_materialized_series().to_physical_repr();
    let sorted = match physical.dtype() {
        DataType::Int32 => physical.i32()?.into_no_null_iter().is_sorted(),
        DataType::Int64 => physical.i64()?.into_no_null_iter().is_sorted(),
        _ => false,
    };
    if sorted {
        return Ok(None);
    }
    let order = key.arg_sort(SortOptions {
        maintain_order: true,
        ..Default::default()
    });
    if order.into_no_null_iter().eq(0..rows as IdxSize) {
        return Ok(None);
    }
    *key = key.take(&order)?;
    for column in data {
        if column.len() == rows {
            *column = column.take(&order)?;
        }
    }
    Ok(Some(order))
}

pub(super) fn check_frequency(
    key: &Column,
    interval: &str,
    steps: Option<usize>,
) -> PolarsResult<Option<Series>> {
    let every = Duration::try_parse(interval)?;
    polars_ensure!(!every.negative() && !every.is_zero() && !every.parsed_int,
        InvalidOperation: "every must be a positive temporal interval");
    let dtype = key.dtype();
    let zone = match dtype {
        DataType::Datetime(_, Some(zone)) => Some(zone.to_chrono()?),
        _ => None,
    };
    const DAY_MS: i64 = 86_400_000;
    let precision = match dtype {
        DataType::Date => DAY_MS * 1_000_000,
        DataType::Datetime(TimeUnit::Milliseconds, _) => 1_000_000,
        DataType::Datetime(TimeUnit::Microseconds, _) => 1_000,
        DataType::Datetime(TimeUnit::Nanoseconds, _) => 1,
        _ => {
            polars_bail!(InvalidOperation: "every needs a Date or Datetime by column, got {dtype}")
        }
    };
    polars_ensure!(every.nanoseconds() % precision == 0, InvalidOperation: "every must match the precision of {dtype}");
    let advance = |t: i64| match dtype {
        DataType::Date => every.add_ms(t * DAY_MS, None).map(|v| v.div_euclid(DAY_MS)),
        DataType::Datetime(TimeUnit::Milliseconds, _) => every.add_ms(t, zone.as_ref()),
        DataType::Datetime(TimeUnit::Microseconds, _) => every.add_us(t, zone.as_ref()),
        _ => every.add_ns(t, zone.as_ref()),
    };
    let physical = key
        .as_materialized_series()
        .to_physical_repr()
        .strict_cast(&DataType::Int64)?;
    let mut times = physical.i64()?.into_no_null_iter();
    let Some(mut last) = times.next() else {
        polars_ensure!(steps.is_none(), ComputeError: "cannot forecast without timestamps");
        return Ok(None);
    };
    for (i, t) in times.enumerate() {
        polars_ensure!(t != last, ComputeError: "duplicate timestamp in {} at sorted row {}", key.name(), i + 1);
        polars_ensure!(advance(last)? == t, ComputeError: "{} is not regular at sorted row {}, expected spacing {interval}", key.name(), i + 1);
        last = t;
    }
    let Some(steps) = steps else { return Ok(None) };
    let mut dates = Vec::with_capacity(steps);
    for _ in 0..steps {
        last = advance(last)?;
        dates.push(last);
    }
    let dates = Series::new(key.name().clone(), dates);
    Ok(Some(match dtype {
        DataType::Date => dates.strict_cast(&DataType::Int32)?.strict_cast(dtype)?,
        DataType::Datetime(unit, zone) => dates.into_datetime(*unit, zone.clone()),
        _ => unreachable!(),
    }))
}
