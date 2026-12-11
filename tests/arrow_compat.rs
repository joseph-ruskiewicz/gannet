//! Tests for the optional `arrow` feature. Compiles to nothing when the
//! feature is off so `cargo test` stays clean for users who haven't opted in.

#![cfg(feature = "arrow")]

use std::sync::Arc;

use arrow::array::{Array, Float64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};

use gannet::arrow_compat::{
    self, loess, loess_batch, seasonal_decompose, seasonal_decompose_batch, stl, stl_batch,
    ArrowError,
};
use gannet::{DecomposeMode, SeasonalDecomposeOpts, StlOpts};

// ── LOESS ───────────────────────────────────────────────────────────────

#[test]
fn loess_matches_slice_api() {
    let n = 50;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y_arr = Float64Array::from(y.clone());

    let out_arr = loess(&y_arr, 0.5, 1).unwrap();
    let out_slice = gannet::transforms::smoothing::loess(&y, 0.5, 1).unwrap();

    assert_eq!(out_arr.len(), n);
    for i in 0..n {
        assert!((out_arr.value(i) - out_slice[i]).abs() < 1e-12);
    }
}

#[test]
fn loess_rejects_nulls() {
    let mut vals: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64)).collect();
    vals[7] = None;
    let y_arr = Float64Array::from(vals);
    let err = loess(&y_arr, 0.5, 1).unwrap_err();
    assert!(matches!(err, ArrowError::HasNulls { .. }));
}

// ── STL ─────────────────────────────────────────────────────────────────

#[test]
fn stl_returns_record_batch_with_expected_schema() {
    let period = 4u32;
    let n = 32usize;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64;
            let s = [1.0, 2.0, 3.0, 2.0][i % 4];
            10.0 + 0.1 * t + s
        })
        .collect();
    let y_arr = Float64Array::from(y.clone());

    let batch = stl(&y_arr, StlOpts::new(period)).unwrap();
    assert_eq!(batch.num_rows(), n);
    assert_eq!(batch.num_columns(), 3);
    let schema = batch.schema();
    assert_eq!(schema.field(0).name(), "trend");
    assert_eq!(schema.field(1).name(), "seasonal");
    assert_eq!(schema.field(2).name(), "residual");

    let trend = batch
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let seas = batch
        .column(1)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let resid = batch
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..n {
        let recon = trend.value(i) + seas.value(i) + resid.value(i);
        assert!((recon - y[i]).abs() < 1e-9);
    }
}

// ── seasonal_decompose ──────────────────────────────────────────────────

#[test]
fn seasonal_decompose_returns_record_batch_with_nan_edges() {
    let period = 4u32;
    let half = (period as usize) / 2;
    let n = 24usize;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let y_arr = Float64Array::from(y);

    let mut opts = SeasonalDecomposeOpts::new(period);
    opts = opts.with_mode(DecomposeMode::Additive);
    let batch = seasonal_decompose(&y_arr, opts).unwrap();
    assert_eq!(batch.num_rows(), n);
    assert_eq!(batch.num_columns(), 3);

    let trend = batch
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    let resid = batch
        .column(2)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    for i in 0..half {
        assert!(trend.value(i).is_nan());
        assert!(resid.value(i).is_nan());
    }
    for i in (n - half)..n {
        assert!(trend.value(i).is_nan());
        assert!(resid.value(i).is_nan());
    }
}

#[test]
fn module_surface() {
    let _: fn(&Float64Array, f64, u8) -> Result<Float64Array, ArrowError> = arrow_compat::loess;
    let _: fn(&Float64Array, StlOpts) -> Result<RecordBatch, ArrowError> = arrow_compat::stl;
    let _: fn(&Float64Array, SeasonalDecomposeOpts) -> Result<RecordBatch, ArrowError> =
        arrow_compat::seasonal_decompose;
}

// ── Batched (multi-column) adapters ────────────────────────────────────

fn series_with_seasonality(n: usize, period: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s as f64 / u64::MAX as f64) - 0.5
    };
    (0..n)
        .map(|i| {
            let t = i as f64;
            let ph = 2.0 * std::f64::consts::PI * (i % period) as f64 / period as f64;
            10.0 + 0.05 * t + 3.0 * ph.sin() + 0.5 * next()
        })
        .collect()
}

fn floatcol(batch: &RecordBatch, j: usize) -> &Float64Array {
    batch
        .column(j)
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap()
}

fn batch_of_series(names: &[&str], series: Vec<Vec<f64>>) -> RecordBatch {
    assert_eq!(names.len(), series.len());
    let mut fields = Vec::with_capacity(names.len());
    let mut cols: Vec<Arc<dyn Array>> = Vec::with_capacity(names.len());
    for (name, s) in names.iter().zip(series.into_iter()) {
        fields.push(Field::new(*name, DataType::Float64, true));
        cols.push(Arc::new(Float64Array::from(s)));
    }
    RecordBatch::try_new(Arc::new(Schema::new(fields)), cols).unwrap()
}

#[test]
fn loess_batch_matches_scalar_column_by_column() {
    let n = 200;
    let series: Vec<Vec<f64>> = (0..5)
        .map(|s| series_with_seasonality(n, 12, 1234 + s as u64))
        .collect();
    let names = ["s0", "s1", "s2", "s3", "s4"];
    let batch = batch_of_series(&names, series.clone());

    let out_batch = loess_batch(&batch, 0.3, 1).unwrap();
    assert_eq!(out_batch.schema(), batch.schema());
    assert_eq!(out_batch.num_rows(), n);

    for j in 0..5 {
        let scalar = gannet::transforms::smoothing::loess(&series[j], 0.3, 1).unwrap();
        let arr = floatcol(&out_batch, j);
        for i in 0..n {
            assert!(
                (arr.value(i) - scalar[i]).abs() < 1e-12,
                "col {j}, row {i}: batch={} scalar={}",
                arr.value(i),
                scalar[i]
            );
        }
    }
}

#[test]
fn stl_batch_matches_scalar_column_by_column() {
    let n = 144;
    let period = 12u32;
    let series: Vec<Vec<f64>> = (0..3)
        .map(|s| series_with_seasonality(n, period as usize, 9000 + s as u64))
        .collect();
    let names = ["a", "b", "c"];
    let batch = batch_of_series(&names, series.clone());

    let res = stl_batch(&batch, StlOpts::new(period)).unwrap();
    assert_eq!(res.trend.schema(), batch.schema());
    assert_eq!(res.seasonal.schema(), batch.schema());
    assert_eq!(res.residual.schema(), batch.schema());

    for j in 0..3 {
        let d = gannet::transforms::stl(&series[j], StlOpts::new(period)).unwrap();
        let t = floatcol(&res.trend, j);
        let s = floatcol(&res.seasonal, j);
        let r = floatcol(&res.residual, j);
        for i in 0..n {
            assert!((t.value(i) - d.trend[i]).abs() < 1e-12);
            assert!((s.value(i) - d.seasonal[i]).abs() < 1e-12);
            assert!((r.value(i) - d.residual[i]).abs() < 1e-12);
        }
    }
}

#[test]
fn seasonal_decompose_batch_preserves_nan_edges_per_column() {
    let period = 4u32;
    let half = (period as usize) / 2;
    let n = 24usize;
    let s1: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let s2: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let batch = batch_of_series(&["s1", "s2"], vec![s1.clone(), s2.clone()]);

    let mut opts = SeasonalDecomposeOpts::new(period);
    opts = opts.with_mode(DecomposeMode::Additive);
    let res = seasonal_decompose_batch(&batch, opts).unwrap();

    for j in 0..2 {
        let t = floatcol(&res.trend, j);
        let r = floatcol(&res.residual, j);
        for i in 0..half {
            assert!(
                t.value(i).is_nan() && r.value(i).is_nan(),
                "col {j} edge {i}"
            );
        }
        for i in (n - half)..n {
            assert!(
                t.value(i).is_nan() && r.value(i).is_nan(),
                "col {j} edge {i}"
            );
        }
    }
}

#[test]
fn batched_fns_reject_nulls_in_any_column() {
    let n = 144;
    let good = series_with_seasonality(n, 12, 7);
    let mut maybe: Vec<Option<f64>> = good.iter().map(|v| Some(*v)).collect();
    maybe[10] = None;

    let schema = Arc::new(Schema::new(vec![
        Field::new("good", DataType::Float64, true),
        Field::new("hasnan", DataType::Float64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Float64Array::from(good)),
            Arc::new(Float64Array::from(maybe)),
        ],
    )
    .unwrap();

    assert!(matches!(
        loess_batch(&batch, 0.3, 1),
        Err(ArrowError::HasNulls { col, .. }) if col == "hasnan"
    ));
    assert!(matches!(
        stl_batch(&batch, StlOpts::new(12)),
        Err(ArrowError::HasNulls { col, .. }) if col == "hasnan"
    ));
}

#[test]
fn batched_fns_reject_wrong_column_type() {
    let n = 144;
    let f = series_with_seasonality(n, 12, 11);
    let schema = Arc::new(Schema::new(vec![
        Field::new("good", DataType::Float64, true),
        Field::new("ints", DataType::Int64, true),
    ]));
    let ints: arrow::array::Int64Array = (0..n as i64).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![Arc::new(Float64Array::from(f)), Arc::new(ints)],
    )
    .unwrap();

    assert!(matches!(
        loess_batch(&batch, 0.3, 1),
        Err(ArrowError::WrongType { col, .. }) if col == "ints"
    ));
}

// ── Same-length transforms ──────────────────────────────────────────────

fn wavy(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 20.0 + 0.1 * i as f64 + [1.0, 3.0, -2.0, 0.5][i % 4] + ((i * 7) % 5) as f64 * 0.1)
        .collect()
}

fn close(got: &Float64Array, want: &[f64]) {
    assert_eq!(got.len(), want.len());
    assert_eq!(got.null_count(), 0);
    for (g, w) in got.values().iter().zip(want) {
        if w.is_nan() {
            assert!(g.is_nan());
        } else {
            assert!((g - w).abs() < 1e-12, "{g} != {w}");
        }
    }
}

#[test]
fn transforms_match_the_slice_api() {
    use gannet::transforms as t;
    let y = wavy(48);
    let a = Float64Array::from(y.clone());

    close(&arrow_compat::center(&a).unwrap(), &t::center(&y));
    close(&arrow_compat::standardize(&a).unwrap(), &t::standardize(&y));
    close(
        &arrow_compat::min_max_scale(&a).unwrap(),
        &t::min_max_scale(&y),
    );
    close(
        &arrow_compat::robust_scale(&a).unwrap(),
        &t::robust_scale(&y),
    );
    close(
        &arrow_compat::quantile_transform(&a, gannet::OutputDistribution::Uniform).unwrap(),
        &t::quantile_transform(&y, gannet::OutputDistribution::Uniform),
    );
    close(&arrow_compat::sma(&a, 4).unwrap(), &t::sma(&y, 4));
    close(&arrow_compat::ewma(&a, 0.2).unwrap(), &t::ewma(&y, 0.2));
    close(
        &arrow_compat::detrend(&a, 1).unwrap(),
        &t::detrend(&y, 1).unwrap(),
    );
    close(
        &arrow_compat::deseasonalize(&a, 4, DecomposeMode::Multiplicative).unwrap(),
        &t::deseasonalize(&y, 4, DecomposeMode::Multiplicative).unwrap(),
    );
}

#[test]
fn power_transforms_round_trip() {
    let y = wavy(48);
    let a = Float64Array::from(y.clone());

    let bc = arrow_compat::box_cox(&a, gannet::Lambda::Guerrero { period: 4 }).unwrap();
    let want = gannet::box_cox(&y, gannet::Lambda::Guerrero { period: 4 }).unwrap();
    assert_eq!(bc.lambda, want.lambda);
    close(&bc.transformed, &want.transformed);
    let back = arrow_compat::inv_box_cox(&bc.transformed, bc.lambda).unwrap();
    for (b, v) in back.values().iter().zip(&y) {
        assert!((b - v).abs() < 1e-9);
    }

    let yj = arrow_compat::yeo_johnson(&a, gannet::Lambda::Mle).unwrap();
    let back = arrow_compat::inv_yeo_johnson(&yj.transformed, yj.lambda).unwrap();
    for (b, v) in back.values().iter().zip(&y) {
        assert!((b - v).abs() < 1e-9);
    }

    let negative = Float64Array::from(vec![1.0, -1.0, 2.0]);
    assert!(matches!(
        arrow_compat::box_cox(&negative, 0.5).unwrap_err(),
        ArrowError::BoxCox(_)
    ));
}

#[test]
fn transforms_reject_nulls() {
    let a = Float64Array::from(vec![Some(1.0), None, Some(3.0), Some(4.0)]);
    assert!(matches!(
        arrow_compat::standardize(&a).unwrap_err(),
        ArrowError::HasNulls { nulls: 1, .. }
    ));
    assert!(matches!(
        arrow_compat::sma(&a, 3).unwrap_err(),
        ArrowError::HasNulls { .. }
    ));
    assert!(matches!(
        arrow_compat::detrend(&a, 1).unwrap_err(),
        ArrowError::HasNulls { .. }
    ));
}

#[test]
fn fills_take_nulls_and_leave_what_they_cannot_reach() {
    let nan = f64::NAN;
    let a = Float64Array::from(vec![None, Some(1.0), None, Some(nan), Some(4.0), None]);
    let ff: Vec<Option<f64>> = arrow_compat::forward_fill(&a).iter().collect();
    assert_eq!(
        ff,
        [None, Some(1.0), Some(1.0), Some(1.0), Some(4.0), Some(4.0)]
    );
    let bf: Vec<Option<f64>> = arrow_compat::backward_fill(&a).iter().collect();
    assert_eq!(
        bf,
        [Some(1.0), Some(1.0), Some(4.0), Some(4.0), Some(4.0), None]
    );
    let li: Vec<Option<f64>> = arrow_compat::linear_interpolate(&a).iter().collect();
    assert_eq!(
        li,
        [
            Some(1.0),
            Some(1.0),
            Some(2.0),
            Some(3.0),
            Some(4.0),
            Some(4.0)
        ]
    );

    // An unreachable NaN stays a NaN, not a null.
    let a = Float64Array::from(vec![Some(nan), None, Some(2.0)]);
    let ff = arrow_compat::forward_fill(&a);
    assert!(ff.is_valid(0) && ff.value(0).is_nan());
    assert!(ff.is_null(1));
    assert_eq!(ff.value(2), 2.0);

    // With no nulls the fill is the core function.
    let a = Float64Array::from(vec![nan, 1.0, nan, 3.0]);
    close(&arrow_compat::linear_interpolate(&a), &[1.0, 1.0, 2.0, 3.0]);
}
