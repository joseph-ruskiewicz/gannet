use crate::{ArimaOpts, arima_with_predictors};
use polars::prelude::*;
use std::collections::HashMap;

/// Gannet methods on Polars expressions. Sort history before fitting.
pub trait GannetExpr {
    /// Configure a model fitted separately to each group.
    fn arima(self, opts: ArimaOpts) -> ArimaExpr;
}

impl GannetExpr for Expr {
    fn arima(self, opts: ArimaOpts) -> ArimaExpr {
        ArimaExpr {
            inputs: vec![self],
            opts,
            future: DataFrame::default(),
            group: None,
        }
    }
}

/// A lazy ARIMA forecast. The default prediction interval is 95%.
#[must_use]
pub struct ArimaExpr {
    inputs: Vec<Expr>,
    opts: ArimaOpts,
    future: DataFrame,
    group: Option<PlSmallStr>,
}

fn numeric(column: &Column) -> PolarsResult<Series> {
    let series = column
        .strict_cast(&DataType::Float64)?
        .as_materialized_series()
        .rechunk();
    polars_ensure!(series.null_count() == 0, ComputeError: "column {} has nulls", column.name());
    Ok(series)
}

fn slices(columns: &[Series]) -> PolarsResult<Vec<&[f64]>> {
    columns.iter().map(|s| s.f64()?.cont_slice()).collect()
}

// Index once when constructing the expression, preserving the input row
// order even when future rows for different groups are interleaved.
struct Schedules {
    dtype: DataType,
    rows: HashMap<AnyValue<'static>, Vec<IdxSize>>,
}

impl Schedules {
    fn new(keys: &Column, steps: usize) -> PolarsResult<Self> {
        polars_ensure!(keys.null_count() == 0, ComputeError: "future group keys cannot be null");
        // These owned keys stay immutable throughout the schedule's lifetime.
        #[allow(clippy::mutable_key_type)]
        let mut rows = HashMap::<_, Vec<_>>::new();
        for (row, key) in keys.as_materialized_series().iter().enumerate() {
            rows.entry(key.into_static())
                .or_default()
                .push(row as IdxSize);
        }
        for (key, indices) in &rows {
            polars_ensure!(indices.len() == steps, ComputeError:
                "expected {} future rows for group {}, got {}", steps, key, indices.len());
        }
        Ok(Self {
            dtype: keys.dtype().clone(),
            rows,
        })
    }

    fn select(&self, keys: &Column, future: &[Series]) -> PolarsResult<Vec<Series>> {
        polars_ensure!(keys.dtype() == &self.dtype, ComputeError: "history and future group key types differ");
        polars_ensure!(keys.null_count() == 0 && keys.n_unique()? == 1,
            ComputeError: "each history group needs exactly one non-null schedule key");
        let key = keys.get(0)?.into_static();
        let rows = self.rows.get(&key).ok_or_else(|| {
            polars_err!(ComputeError:
            "no future schedule for group {}", key)
        })?;
        future.iter().map(|s| s.take_slice(rows)).collect()
    }
}

impl ArimaExpr {
    /// Match the grouping column in history to the same column in the
    /// future frame. Use the same key type and one row per forecast step.
    pub fn group_by(mut self, key: impl Into<PlSmallStr>) -> Self {
        self.group = Some(key.into());
        self
    }

    /// Match each expression's output name to a column in the future frame.
    /// Rows must be in forecast order. Groups share a schedule unless you call `group_by`.
    pub fn with_predictors(
        mut self,
        predictors: impl IntoIterator<Item = Expr>,
        future: &DataFrame,
    ) -> Self {
        self.inputs.truncate(1);
        self.inputs.extend(predictors);
        self.future = future.clone();
        self
    }

    /// Return a struct with step (one-based), mean, lower and upper.
    /// In a grouped aggregation each group returns a list of structs.
    pub fn forecast(self, steps: usize) -> Expr {
        let opts = self.opts;
        let future = self.inputs[1..]
            .iter()
            .map(|e| {
                let name = match e {
                    Expr::Column(name) | Expr::Alias(_, name) => name,
                    _ => polars_bail!(ComputeError: "use .alias() to name a computed predictor"),
                };
                numeric(self.future.column(name)?)
            })
            .collect::<PolarsResult<Vec<_>>>();
        let mut inputs = self.inputs;
        let schedules = self.group.map(|key| {
            inputs.push(col(key.clone()));
            polars_ensure!(inputs.len() > 2, ComputeError: "group_by requires predictors");
            if let Ok(columns) = &future {
                polars_ensure!(columns.iter().all(|c| c.name() != &key),
                    ComputeError: "group_by must name a separate column in future predictors");
            }
            Schedules::new(self.future.column(&key)?, steps)
        });
        apply_multiple(
            move |columns| {
                let future = future.as_ref().map_err(Clone::clone)?;
                let selected;
                let (columns, future) = if let Some(index) = &schedules {
                    let (keys, history) = columns
                        .split_last()
                        .ok_or_else(|| polars_err!(ComputeError: "missing group key"))?;
                    selected = index.as_ref().map_err(Clone::clone)?.select(keys, future)?;
                    (history, &selected)
                } else {
                    (&*columns, future)
                };
                polars_ensure!(columns.len() == future.len() + 1, ComputeError: "expected one column per predictor");
                let data = columns
                    .iter()
                    .map(numeric)
                    .collect::<PolarsResult<Vec<_>>>()?;
                let history = slices(&data)?;
                let fit = arima_with_predictors(history[0], &history[1..], opts)
                    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                let fc = fit
                    .try_forecast_with_intervals(steps, &slices(future)?, 0.05)
                    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                let fields = [
                    Series::new("step".into(), (1..=steps as u64).collect::<Vec<_>>()),
                    Series::new("mean".into(), fc.mean),
                    Series::new("lower".into(), fc.lower),
                    Series::new("upper".into(), fc.upper),
                ];
                Ok(
                    StructChunked::from_series(columns[0].name().clone(), steps, fields.iter())?
                        .into_column(),
                )
            },
            inputs,
            |_, fields| {
                Ok(Field::new(
                    fields[0].name().clone(),
                    DataType::Struct(vec![
                        Field::new("step".into(), DataType::UInt64),
                        Field::new("mean".into(), DataType::Float64),
                        Field::new("lower".into(), DataType::Float64),
                        Field::new("upper".into(), DataType::Float64),
                    ]),
                ))
            },
            false,
        )
    }
}
