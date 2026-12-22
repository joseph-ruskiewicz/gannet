//! Fill a missing observation before smoothing a Polars series.
//! Run with cargo run --no-default-features --features polars --example polars_gaps

use gannet::polars_compat::{ewma, linear_interpolate};
use polars::prelude::{NamedFrom, Series};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let readings = Series::new(
        "temperature".into(),
        [Some(18.0), None, Some(22.0), Some(21.0)],
    );
    // Interpolation keeps the timestamps evenly spaced.
    let filled = linear_interpolate(&readings)?;
    assert_eq!(filled.f64()?.get(1), Some(20.0));
    let smooth = ewma(&filled, 0.5)?;
    for (hour, value) in smooth.f64()?.into_no_null_iter().enumerate() {
        println!("Hour {hour}  {value:.2} °C");
    }
    Ok(())
}
