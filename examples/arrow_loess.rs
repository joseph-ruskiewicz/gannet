//! Smooth two sensors on the same time grid.
//! Run with cargo run --no-default-features --features arrow --example arrow_loess

use arrow::array::{ArrayRef, Float64Array};
use arrow::record_batch::RecordBatch;
use gannet::arrow_compat::loess_batch;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Each column is one series. Rows must already be in time order.
    let north: ArrayRef = Arc::new(Float64Array::from(vec![10., 11., 15., 13., 14.]));
    let south: ArrayRef = Arc::new(Float64Array::from(vec![20., 21., 22., 23., 24.]));
    let batch = RecordBatch::try_from_iter([("north", north), ("south", south)])?;
    let smooth = loess_batch(&batch, 0.8, 1)?;
    assert_eq!(smooth.schema(), batch.schema());
    assert_eq!(smooth.num_rows(), batch.num_rows());
    let north = smooth
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    println!(
        "North sensor at hour 2, raw 15.0, smoothed {:.2}",
        north.value(2)
    );
    Ok(())
}
