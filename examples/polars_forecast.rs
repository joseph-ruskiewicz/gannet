//! Forecast three days of demand with a lazy expression.
//! Run with cargo run --no-default-features --features polars-lazy --example polars_forecast

use gannet::{ArimaOpts, polars_compat::GannetExpr};
use polars::prelude::{IntoLazy, PolarsResult, col, df};

fn main() -> PolarsResult<()> {
    // Supply observations in chronological order before fitting.
    let sales: Vec<_> = (0..84)
        .map(|day| 50.0 + 0.2 * day as f64 + (day % 7) as f64)
        .collect();
    let history = df!("sales" => sales)?;
    let forecast = col("sales").arima(ArimaOpts::new(1, 1, 0)).forecast(3);
    let result = history
        .lazy()
        .select([forecast.alias("demand")])
        .collect()?;

    // One struct per future day holds step, mean, lower and upper.
    let fields = result.column("demand")?.struct_()?;
    let mean = fields.field_by_name("mean")?;
    assert_eq!(mean.len(), 3);
    for (day, value) in mean.f64()?.into_no_null_iter().enumerate() {
        println!("Day +{}  {value:.2} units", day + 1);
    }
    Ok(())
}
