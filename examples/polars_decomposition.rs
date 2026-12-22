//! Decompose hourly demand separately for two sites.
//! Run with cargo run --no-default-features --features polars-lazy --example polars_decomposition

use gannet::{MstlOpts, StlOpts, polars_compat::GannetExpr};
use polars::prelude::{IntoLazy, PolarsResult, col, df};

fn main() -> PolarsResult<()> {
    // Four weeks of hourly data, interleaved but chronological within each site.
    let rows = 2 * 4 * 168;
    let site: Vec<_> = (0..rows).map(|i| i % 2).collect();
    let demand: Vec<_> = (0..rows)
        .map(|i| {
            let hour = i / 2;
            let weekend = hour / 24 % 7 >= 5;
            30.0 + (i % 2) as f64 * 20.0 + (hour % 24) as f64 - if weekend { 8.0 } else { 0.0 }
        })
        .collect();
    let history = df!("site" => site, "demand" => demand)?;
    let daily = col("demand").stl(StlOpts::new(24));
    let multi = col("demand").mstl(MstlOpts::new(&[24, 168]));

    // Window expressions return one struct for each input row.
    let out = history
        .lazy()
        .with_columns([
            daily.over([col("site")])?.alias("daily"),
            multi.over([col("site")])?.alias("multi"),
        ])
        .collect()?;
    let parts = out.column("multi")?.struct_()?;
    let weekly = parts.field_by_name("seasonal_168")?;
    println!(
        "First weekly effect for site 0: {:.2}",
        weekly.f64()?.get(0).unwrap()
    );
    Ok(())
}
