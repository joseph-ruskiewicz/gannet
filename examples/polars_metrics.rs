//! Score two stores separately with a chronological training split.
//! Run with cargo run --no-default-features --features polars-lazy --example polars_metrics

use gannet::polars_compat::GannetExpr;
use polars::prelude::{IntoLazy, PolarsResult, col, df};

fn main() -> PolarsResult<()> {
    // Each store has three training rows and two test rows.
    let frame = df!(
        "store" => ["A","A","A","A","A","B","B","B","B","B"],
        "actual" => [8,10,9,12,15, 20,25,24,28,30],
        "forecast" => [0,0,0,11,13, 0,0,0,29,30],
        "test" => [false,false,false,true,true, false,false,false,true,true],
    )?;
    let train = col("actual").filter(col("test").not());
    let actual = col("actual").filter(col("test"));
    let forecast = col("forecast").filter(col("test"));
    let scores = frame
        .lazy()
        .group_by_stable([col("store")])
        .agg([
            actual.clone().mae(forecast.clone()),
            actual.clone().rmse(forecast.clone()),
            actual.clone().smape(forecast.clone()),
            actual.mase(forecast, train, 1),
        ])
        .collect()?;

    for i in 0..scores.height() {
        let store = scores.column("store")?.str()?.get(i).unwrap();
        let mae = scores.column("mae")?.f64()?.get(i).unwrap();
        let mase = scores.column("mase")?.f64()?.get(i).unwrap();
        println!("Store {store}  MAE {mae:.2}  MASE {mase:.2}");
    }
    Ok(())
}
