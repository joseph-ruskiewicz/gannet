//! Batch calls use Arrow columns and preserve their column order.
use crate::{Array, value_error};
use ::arrow::array::{ArrayRef, Float64Array};
use ::arrow::record_batch::RecordBatch;
use gannet::{KShapeOpts, StlOpts, arrow_compat as adapter};
use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::prelude::*;
use std::sync::Arc;

fn arrays<'py>(py: Python<'py>, batch: RecordBatch) -> Vec<Array<'py>> {
    batch
        .columns()
        .iter()
        .map(|col| {
            col.as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .values()
                .to_vec()
                .into_pyarray(py)
        })
        .collect()
}

#[allow(clippy::too_many_arguments)] // Keep the Python binding signature stable.
#[pyfunction]
fn arrow_batch<'py>(
    py: Python<'py>,
    columns: Vec<PyReadonlyArray1<'py, f64>>,
    op: &str,
    period: u32,
    span: f64,
    degree: u8,
    k: usize,
    seed: u64,
) -> PyResult<Vec<Array<'py>>> {
    let cols = columns
        .iter()
        .enumerate()
        .map(|(i, col)| {
            let array: ArrayRef = Arc::new(Float64Array::from(col.as_slice()?.to_vec()));
            Ok((i.to_string(), array))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let batch = RecordBatch::try_from_iter(cols).map_err(|e| value_error(e.to_string()))?;
    let err = |e: adapter::ArrowError| value_error(e.to_string());
    match op {
        "loess" => Ok(arrays(
            py,
            py.detach(|| adapter::loess_batch(&batch, span, degree))
                .map_err(err)?,
        )),
        "stl" => {
            let d = py
                .detach(|| adapter::stl_batch(&batch, StlOpts::new(period)))
                .map_err(err)?;
            let mut parts = arrays(py, d.trend);
            parts.extend(arrays(py, d.seasonal));
            parts.extend(arrays(py, d.residual));
            Ok(parts)
        }
        "standardize" => batch
            .columns()
            .iter()
            .map(|a| {
                let z = adapter::standardize(a.as_any().downcast_ref::<Float64Array>().unwrap())
                    .map_err(err)?;
                Ok(z.values().to_vec().into_pyarray(py))
            })
            .collect(),
        "kshape" => {
            let fit = py
                .detach(|| adapter::kshape_batch(&batch, KShapeOpts::new(k).with_seed(seed)))
                .map_err(err)?;
            Ok(vec![
                fit.labels
                    .into_iter()
                    .map(|v| v as f64)
                    .collect::<Vec<_>>()
                    .into_pyarray(py),
            ])
        }
        _ => Err(value_error(format!("unknown Arrow operation {op}"))),
    }
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arrow_batch, m)?)
}
