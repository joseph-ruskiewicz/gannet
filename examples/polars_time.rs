use gannet::polars_compat::GannetExpr;
use polars::prelude::{DataType, IntoLazy, NamedFrom, PolarsResult, Series, col, df};

fn main() -> PolarsResult<()> {
    // Date values count days since 1970-01-01.
    let day = Series::new("day".into(), [2, 1, 0, 0, 1, 2]).cast(&DataType::Date)?;
    let history = df!(
        "store" => ["A", "B", "A", "B", "A", "B"],
        "day" => day,
        "sales" => [19, 30, 10, 21, 13, 35],
    )?;
    let change = col("sales")
        .by(col("day"))
        .every("1d")
        .difference(1)
        .over([col("store")])?;
    let out = history
        .lazy()
        .with_column(change.alias("change"))
        .collect()?;
    let changes: Vec<_> = out.column("change")?.f64()?.iter().collect();
    assert_eq!(
        changes,
        [Some(6.), Some(9.), None, None, Some(3.), Some(5.)]
    );
    println!("Daily changes in input order: {changes:?}");
    Ok(())
}
