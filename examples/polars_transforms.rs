use gannet::polars_compat::{GannetExpr, Transform};
use polars::prelude::{IntoLazy, PolarsResult, col, df};

fn main() -> PolarsResult<()> {
    // Each store's readings are already in time order.
    let readings = df!(
        "store" => ["A", "B", "A", "B", "A", "B", "A", "B"],
        "sales" => [Some(2), Some(10), None, Some(12), Some(4), Some(14), Some(8), Some(16)],
        "train" => [true, true, true, true, true, true, false, false],
    )?;
    let filled = col("sales").forward_fill();
    let out = readings
        .lazy()
        .select([
            filled
                .clone()
                .ewma(0.5)
                .over([col("store")])?
                .alias("smooth"),
            filled
                .transform_on(Transform::MinMaxScale, col("train"))
                .over([col("store")])?
                .alias("scaled"),
        ])
        .collect()?;

    // Store A's last sale is above its training range of 2 to 4.
    let scaled = out.column("scaled")?.f64()?.get(6);
    assert_eq!(scaled, Some(3.0));
    println!(
        "Store A's last smoothed value is {:?}",
        out.column("smooth")?.f64()?.get(6)
    );
    Ok(())
}
