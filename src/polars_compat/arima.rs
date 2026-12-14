use crate::{arima_with_predictors, ArimaOpts};
use polars::prelude::*;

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
        }
    }
}

/// A lazy ARIMA forecast. The default prediction interval is 95%.
#[must_use]
pub struct ArimaExpr {
    inputs: Vec<Expr>,
    opts: ArimaOpts,
    future: DataFrame,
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

impl ArimaExpr {
    /// Match each expression's output name to a column in the future frame.
    /// Rows must be in forecast order. Groups share the same schedule.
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
        apply_multiple(
            move |columns| {
                let future = future.as_ref().map_err(Clone::clone)?;
                polars_ensure!(columns.len() == future.len()+1, ComputeError: "expected one column per predictor");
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
            self.inputs,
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
