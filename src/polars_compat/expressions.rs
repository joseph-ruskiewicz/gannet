//! Numeric inputs and scalar reductions shared by lazy expressions.

use polars::prelude::*;

pub(super) fn numeric(column: &Column) -> PolarsResult<Series> {
    let series = column
        .strict_cast(&DataType::Float64)?
        .as_materialized_series()
        .rechunk();
    polars_ensure!(series.null_count() == 0, ComputeError: "column {} has nulls", column.name());
    Ok(series)
}

pub(super) fn slices(columns: &[Series]) -> PolarsResult<Vec<&[f64]>> {
    columns.iter().map(|s| s.f64()?.cont_slice()).collect()
}

pub(super) fn require_numeric(operation: &str, field: &Field) -> PolarsResult<()> {
    polars_ensure!(
        field.dtype().is_primitive_numeric(),
        InvalidOperation: "{operation} requires numeric input, got {} for {}", field.dtype(), field.name()
    );
    Ok(())
}

// Apply once per group. Keep each input's length, since filtered training
// data for a scaled score can have a different length from the forecast.
pub(super) fn scalar<const N: usize, E: std::fmt::Display>(
    name: &'static str,
    inputs: [Expr; N],
    compute: impl Fn([&[f64]; N]) -> Result<f64, E> + Send + Sync + 'static,
) -> Expr {
    apply_multiple(
        move |columns| {
            let data = columns
                .iter()
                .map(numeric)
                .collect::<PolarsResult<Vec<_>>>()?;
            let args = slices(&data)?
                .try_into()
                .map_err(|_| polars_err!(ComputeError: "{name} expects {N} inputs"))?;
            let score = compute(args).map_err(|e| polars_err!(ComputeError: "{name}: {e}"))?;
            Ok(Series::new(name.into(), [score]).into_column())
        },
        inputs,
        move |_, fields| {
            for field in fields {
                require_numeric(name, field)?;
            }
            Ok(Field::new(name.into(), DataType::Float64))
        },
        true,
    )
    .alias(name)
}
