//! Tests for the optional `polars` feature.

#![cfg(feature = "polars")]

use polars::prelude::*;

use gannet::models::clustering::{KMeansOpts, KMedoidsOpts, KShapeOpts, kmeans, kmedoids, kshape};
use gannet::polars_compat::{
    self, PolarsCompatError, centroids_frame, kmeans_columns, kmeans_series, kmedoids_columns,
    kmedoids_series, kshape_columns, kshape_series, labels_series, loess, loess_batch,
    pairwise_distances_columns, pairwise_distances_series, seasonal_decompose,
    seasonal_decompose_batch, stl, stl_batch,
};
use gannet::stats::{Metric, pairwise_distances};
use gannet::{DecomposeMode, Missing, SeasonalDecomposeOpts, StlOpts};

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

fn float_col<'a>(df: &'a DataFrame, name: &str) -> &'a Float64Chunked {
    df.column(name).unwrap().f64().unwrap()
}

fn f64s(s: &Series) -> &Float64Chunked {
    s.f64().unwrap()
}

// ── LOESS ───────────────────────────────────────────────────────────────

#[test]
fn loess_matches_slice_api() {
    let n = 50;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let s = Series::new("y".into(), y.clone());

    let out = loess(&s, 0.5, 1, Missing::Error).unwrap();
    let scalar = gannet::transforms::smoothing::loess(&y, 0.5, 1).unwrap();

    assert_eq!(out.name().as_str(), "y");
    let ca = out.f64().unwrap();
    for (i, v) in ca.into_no_null_iter().enumerate() {
        assert!((v - scalar[i]).abs() < 1e-12);
    }
}

#[test]
fn loess_rejects_nulls() {
    let mut vals: Vec<Option<f64>> = (0..20).map(|i| Some(i as f64)).collect();
    vals[7] = None;
    let s = Series::new("y".into(), vals);
    let err = loess(&s, 0.5, 1, Missing::Error).unwrap_err();
    assert!(matches!(err, PolarsCompatError::HasNulls { .. }));
}

#[test]
fn loess_rejects_non_float64() {
    let s = Series::new("y".into(), (0..10i64).collect::<Vec<_>>());
    let err = loess(&s, 0.5, 1, Missing::Error).unwrap_err();
    assert!(matches!(err, PolarsCompatError::NotFloat64(name) if name == "y"));
}

// ── STL ─────────────────────────────────────────────────────────────────

#[test]
fn stl_returns_dataframe_with_expected_schema() {
    let period = 4u32;
    let n = 32usize;
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let s = [1.0, 2.0, 3.0, 2.0][i % 4];
            10.0 + 0.1 * i as f64 + s
        })
        .collect();
    let series = Series::new("y".into(), y.clone());

    let d = stl(&series, StlOpts::new(period)).unwrap();
    assert_eq!(d.trend.len(), n);
    assert_eq!(d.trend.name().as_str(), "trend");
    assert_eq!(d.seasonal.name().as_str(), "seasonal");
    assert_eq!(d.residual.name().as_str(), "residual");

    let trend = f64s(&d.trend);
    let seasonal = f64s(&d.seasonal);
    let residual = f64s(&d.residual);
    assert_eq!(y.len(), n);
    for (i, &expected) in y.iter().enumerate() {
        let recon = trend.get(i).unwrap() + seasonal.get(i).unwrap() + residual.get(i).unwrap();
        assert!((recon - expected).abs() < 1e-9);
    }
}

// ── seasonal_decompose ──────────────────────────────────────────────────

#[test]
fn seasonal_decompose_preserves_nan_edges() {
    let period = 4u32;
    let half = (period as usize) / 2;
    let n = 24usize;
    let y: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let series = Series::new("y".into(), y);

    let mut opts = SeasonalDecomposeOpts::new(period);
    opts = opts.with_mode(DecomposeMode::Additive);
    let d = seasonal_decompose(&series, opts).unwrap();
    assert_eq!(d.trend.len(), n);

    let trend = f64s(&d.trend);
    let residual = f64s(&d.residual);
    for i in 0..half {
        assert!(trend.get(i).unwrap().is_nan());
        assert!(residual.get(i).unwrap().is_nan());
    }
    for i in (n - half)..n {
        assert!(trend.get(i).unwrap().is_nan());
        assert!(residual.get(i).unwrap().is_nan());
    }
}

// ── Batched ─────────────────────────────────────────────────────────────

fn df_of_series(names: &[&str], series: Vec<Vec<f64>>) -> DataFrame {
    let columns: Vec<Column> = names
        .iter()
        .zip(series)
        .map(|(name, vals)| Series::new((*name).into(), vals).into_column())
        .collect();
    let h = columns[0].len();
    DataFrame::new(h, columns).unwrap()
}

#[test]
fn loess_batch_matches_scalar_column_by_column() {
    let n = 200;
    let series: Vec<Vec<f64>> = (0..5)
        .map(|s| series_with_seasonality(n, 12, 1234 + s as u64))
        .collect();
    let names = ["s0", "s1", "s2", "s3", "s4"];
    let df = df_of_series(&names, series.clone());

    let out_df = loess_batch(&df, 0.3, 1, Missing::Error).unwrap();
    assert_eq!(out_df.height(), n);
    for (j, name) in names.iter().enumerate() {
        let scalar = gannet::transforms::smoothing::loess(&series[j], 0.3, 1).unwrap();
        let ca = float_col(&out_df, name);
        for (i, v) in ca.into_no_null_iter().enumerate() {
            assert!(
                (v - scalar[i]).abs() < 1e-12,
                "col {name}, row {i}: batch={v} scalar={}",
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
    let df = df_of_series(&names, series.clone());

    let res = stl_batch(&df, StlOpts::new(period)).unwrap();
    for (j, name) in names.iter().enumerate() {
        let d = gannet::transforms::stl(&series[j], StlOpts::new(period)).unwrap();
        let t = float_col(&res.trend, name);
        let s = float_col(&res.seasonal, name);
        let r = float_col(&res.residual, name);
        for i in 0..n {
            assert!((t.get(i).unwrap() - d.trend[i]).abs() < 1e-12);
            assert!((s.get(i).unwrap() - d.seasonal[i]).abs() < 1e-12);
            assert!((r.get(i).unwrap() - d.residual[i]).abs() < 1e-12);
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
    let df = df_of_series(&["s1", "s2"], vec![s1, s2]);

    let mut opts = SeasonalDecomposeOpts::new(period);
    opts = opts.with_mode(DecomposeMode::Additive);
    let res = seasonal_decompose_batch(&df, opts).unwrap();

    for name in ["s1", "s2"] {
        let t = float_col(&res.trend, name);
        let r = float_col(&res.residual, name);
        for i in 0..half {
            assert!(t.get(i).unwrap().is_nan() && r.get(i).unwrap().is_nan());
        }
        for i in (n - half)..n {
            assert!(t.get(i).unwrap().is_nan() && r.get(i).unwrap().is_nan());
        }
    }
}

#[test]
fn batched_rejects_nulls_in_any_column() {
    let n = 144;
    let good = series_with_seasonality(n, 12, 7);
    let mut maybe: Vec<Option<f64>> = good.iter().map(|v| Some(*v)).collect();
    maybe[10] = None;
    let df = DataFrame::new(
        n,
        vec![
            Series::new("good".into(), good).into_column(),
            Series::new("hasnan".into(), maybe).into_column(),
        ],
    )
    .unwrap();

    assert!(matches!(
        loess_batch(&df, 0.3, 1, Missing::Error),
        Err(PolarsCompatError::HasNulls { col, .. }) if col == "hasnan"
    ));
    assert!(matches!(
        stl_batch(&df, StlOpts::new(12)),
        Err(PolarsCompatError::HasNulls { col, .. }) if col == "hasnan"
    ));
}

#[test]
fn module_surface() {
    use gannet::polars_compat::PolarsDecomposition;
    let _: fn(&Series, f64, u8, Missing) -> Result<Series, PolarsCompatError> =
        polars_compat::loess;
    let _: fn(&Series, StlOpts) -> Result<PolarsDecomposition, PolarsCompatError> =
        polars_compat::stl;
    let _: fn(&Series, SeasonalDecomposeOpts) -> Result<PolarsDecomposition, PolarsCompatError> =
        polars_compat::seasonal_decompose;
}

#[test]
fn loess_interpolate_handles_polars_nulls() {
    let n = 200;
    let mut y: Vec<Option<f64>> = (0..n)
        .map(|i| Some((i as f64 * 0.05).sin() + 0.1 * i as f64))
        .collect();
    y[40] = None;
    y[41] = None;
    y[150] = None;
    let s = Series::new("y".into(), y.clone());

    let out = loess(&s, 0.3, 1, Missing::Interpolate).unwrap();
    assert_eq!(out.len(), n);

    // Every output value is finite — the polars adapter linear-fills
    // the nulls before calling LOESS, so the smoother sees a complete
    // series and emits a smoothed value at every position.
    let ca = out.f64().unwrap();
    for i in 0..n {
        let v = ca.get(i).unwrap();
        assert!(
            v.is_finite(),
            "loess output at i={i} should be finite, got {v}"
        );
    }
}

#[test]
fn loess_batch_interpolate_handles_polars_nulls() {
    let n = 200;
    let a: Vec<Option<f64>> = (0..n).map(|i| Some((i as f64 * 0.05).sin())).collect();
    let mut b = a.clone();
    b[80] = None;
    let df = DataFrame::new(
        n,
        vec![
            Series::new("clean".into(), a).into_column(),
            Series::new("gappy".into(), b).into_column(),
        ],
    )
    .unwrap();

    let out = loess_batch(&df, 0.3, 1, Missing::Interpolate).unwrap();
    for name in ["clean", "gappy"] {
        let ca = out.column(name).unwrap().f64().unwrap();
        for i in 0..n {
            assert!(
                ca.get(i).unwrap().is_finite(),
                "{name}[{i}] should be finite"
            );
        }
    }
}

// ── Missing::Interpolate via the polars layer ──────────────────────────

fn airpassengers_like(n: usize, period: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * (i % period) as f64 / period as f64;
            100.0 + 0.5 * i as f64 + 30.0 * phase.sin()
        })
        .collect()
}

#[test]
fn stl_interpolate_handles_polars_nulls() {
    let period = 12;
    let n = 144;
    let raw = airpassengers_like(n, period);
    let mut with_nulls: Vec<Option<f64>> = raw.iter().map(|v| Some(*v)).collect();
    with_nulls[20] = None;
    with_nulls[21] = None;
    with_nulls[80] = None;

    let s = Series::new("y".into(), with_nulls);

    let opts = StlOpts::new(period as u32).with_missing(Missing::Interpolate);
    let d = stl(&s, opts).unwrap();
    assert_eq!(d.trend.len(), n);

    let trend = f64s(&d.trend);
    let seasonal = f64s(&d.seasonal);
    let residual = f64s(&d.residual);

    let null_positions = [20usize, 21, 80];
    for i in 0..n {
        assert!(
            trend.get(i).unwrap().is_finite(),
            "trend at i={i} should be finite"
        );
        assert!(
            seasonal.get(i).unwrap().is_finite(),
            "seasonal at i={i} should be finite"
        );

        let was_null = null_positions.contains(&i);
        let r = residual.get(i).unwrap();
        if was_null {
            assert!(
                r.is_nan(),
                "residual at originally-null i={i} should be NaN; got {r}"
            );
        } else {
            assert!(r.is_finite(), "residual at i={i} should be finite");
        }
    }
}

#[test]
fn stl_error_default_still_rejects_polars_nulls() {
    // With Missing::Error (the default) the polars adapter must still
    // fail fast on any null.
    let mut v: Vec<Option<f64>> = airpassengers_like(48, 4).iter().map(|x| Some(*x)).collect();
    v[3] = None;
    let s = Series::new("y".into(), v);
    let err = stl(&s, StlOpts::new(4)).unwrap_err();
    assert!(matches!(err, PolarsCompatError::HasNulls { col, .. } if col == "y"));
}

#[test]
fn stl_batch_interpolate_handles_polars_nulls() {
    let n = 144;
    let period = 12u32;

    let a = airpassengers_like(n, period as usize);
    let mut b: Vec<Option<f64>> = a.iter().map(|v| Some(*v)).collect();
    b[40] = None;
    b[41] = None;

    let df = DataFrame::new(
        n,
        vec![
            Series::new("clean".into(), a).into_column(),
            Series::new("gappy".into(), b).into_column(),
        ],
    )
    .unwrap();

    let opts = StlOpts::new(period).with_missing(Missing::Interpolate);
    let res = stl_batch(&df, opts).unwrap();

    // Clean column: finite residual everywhere.
    let r_clean = float_col(&res.residual, "clean");
    for i in 0..n {
        assert!(r_clean.get(i).unwrap().is_finite());
    }

    // Gappy column: NaN residual at originally-null positions only.
    let r_gappy = float_col(&res.residual, "gappy");
    for i in 0..n {
        let was_null = i == 40 || i == 41;
        if was_null {
            assert!(r_gappy.get(i).unwrap().is_nan(), "i={i}");
        } else {
            assert!(r_gappy.get(i).unwrap().is_finite(), "i={i}");
        }
    }
}

// ── Same-length transforms ──────────────────────────────────────────────

fn close(a: &Series, b: &[f64]) {
    let a = f64s(a);
    assert_eq!(a.len(), b.len());
    for (got, want) in a.iter().zip(b) {
        match got {
            Some(v) if want.is_nan() => assert!(v.is_nan()),
            Some(v) => assert!((v - want).abs() < 1e-12, "{v} != {want}"),
            None => panic!("unexpected null"),
        }
    }
}

#[test]
fn transforms_match_the_slice_api_and_keep_the_name() {
    use gannet::transforms as t;
    let y = series_with_seasonality(60, 12, 5);
    let s = Series::new("sales".into(), y.clone());

    let cases: Vec<(Series, Vec<f64>)> = vec![
        (polars_compat::center(&s).unwrap(), t::center(&y)),
        (polars_compat::standardize(&s).unwrap(), t::standardize(&y)),
        (
            polars_compat::min_max_scale(&s).unwrap(),
            t::min_max_scale(&y),
        ),
        (
            polars_compat::robust_scale(&s).unwrap(),
            t::robust_scale(&y),
        ),
        (
            polars_compat::quantile_transform(&s, gannet::OutputDistribution::Normal).unwrap(),
            t::quantile_transform(&y, gannet::OutputDistribution::Normal),
        ),
        (polars_compat::sma(&s, 12).unwrap(), t::sma(&y, 12)),
        (polars_compat::ewma(&s, 0.3).unwrap(), t::ewma(&y, 0.3)),
        (
            polars_compat::detrend(&s, 1).unwrap(),
            t::detrend(&y, 1).unwrap(),
        ),
        (
            polars_compat::deseasonalize(&s, 12, DecomposeMode::Additive).unwrap(),
            t::deseasonalize(&y, 12, DecomposeMode::Additive).unwrap(),
        ),
    ];
    for (got, want) in &cases {
        assert_eq!(got.name().as_str(), "sales");
        assert_eq!(got.null_count(), 0);
        close(got, want);
    }
}

#[test]
fn power_transforms_round_trip() {
    let y = series_with_seasonality(60, 12, 9);
    let s = Series::new("y".into(), y.clone());

    let bc = polars_compat::box_cox(&s, gannet::Lambda::Mle).unwrap();
    let want = gannet::box_cox(&y, gannet::Lambda::Mle).unwrap();
    assert_eq!(bc.lambda, want.lambda);
    close(&bc.transformed, &want.transformed);
    let back = polars_compat::inv_box_cox(&bc.transformed, bc.lambda).unwrap();
    for (b, v) in f64s(&back).into_no_null_iter().zip(&y) {
        assert!((b - v).abs() < 1e-9);
    }

    let shifted: Vec<f64> = y.iter().map(|v| v - 12.0).collect();
    let s = Series::new("y".into(), shifted.clone());
    let yj = polars_compat::yeo_johnson(&s, 0.5).unwrap();
    assert_eq!(yj.lambda, 0.5);
    let back = polars_compat::inv_yeo_johnson(&yj.transformed, 0.5).unwrap();
    for (b, v) in f64s(&back).into_no_null_iter().zip(&shifted) {
        assert!((b - v).abs() < 1e-9);
    }

    // Box-Cox needs positive data, and the core error comes through.
    let err = polars_compat::box_cox(&s, 0.5).unwrap_err();
    assert!(matches!(err, PolarsCompatError::BoxCox(_)));
}

#[test]
fn transforms_reject_nulls_and_other_types() {
    let s = Series::new("y".into(), [Some(1.0), None, Some(3.0)]);
    assert!(matches!(
        polars_compat::standardize(&s).unwrap_err(),
        PolarsCompatError::HasNulls { nulls: 1, .. }
    ));
    assert!(matches!(
        polars_compat::ewma(&s, 0.5).unwrap_err(),
        PolarsCompatError::HasNulls { .. }
    ));
    let ints = Series::new("y".into(), [1i64, 2, 3]);
    assert!(matches!(
        polars_compat::detrend(&ints, 1).unwrap_err(),
        PolarsCompatError::NotFloat64(_)
    ));
    assert!(matches!(
        polars_compat::forward_fill(&ints).unwrap_err(),
        PolarsCompatError::NotFloat64(_)
    ));
}

#[test]
fn transforms_read_a_multi_chunk_series() {
    let y = series_with_seasonality(40, 4, 2);
    let mut s = Series::new("y".into(), y[..25].to_vec());
    s.append(&Series::new("y".into(), y[25..].to_vec()))
        .unwrap();
    assert!(s.n_chunks() > 1);
    close(
        &polars_compat::center(&s).unwrap(),
        &gannet::transforms::center(&y),
    );
}

#[test]
fn fills_take_nulls_and_leave_what_they_cannot_reach() {
    let nan = f64::NAN;
    let s = Series::new(
        "y".into(),
        [None, Some(1.0), None, Some(nan), Some(4.0), None],
    );
    let ff = polars_compat::forward_fill(&s).unwrap();
    assert_eq!(ff.name().as_str(), "y");
    assert_eq!(
        f64s(&ff).iter().collect::<Vec<_>>(),
        [None, Some(1.0), Some(1.0), Some(1.0), Some(4.0), Some(4.0)]
    );
    let bf = polars_compat::backward_fill(&s).unwrap();
    assert_eq!(
        f64s(&bf).iter().collect::<Vec<_>>(),
        [Some(1.0), Some(1.0), Some(4.0), Some(4.0), Some(4.0), None]
    );
    let li = polars_compat::linear_interpolate(&s).unwrap();
    assert_eq!(
        f64s(&li).iter().collect::<Vec<_>>(),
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
    let s = Series::new("y".into(), [Some(nan), None, Some(2.0)]);
    let ff = polars_compat::forward_fill(&s).unwrap();
    let got: Vec<Option<f64>> = f64s(&ff).iter().collect();
    assert!(got[0].unwrap().is_nan());
    assert_eq!(got[1..], [None, Some(2.0)]);

    // With no nulls the fill is the core function.
    let s = Series::new("y".into(), [nan, 1.0, nan, 3.0]);
    close(
        &polars_compat::linear_interpolate(&s).unwrap(),
        &[1.0, 1.0, 2.0, 3.0],
    );
}

// ── Clustering ──────────────────────────────────────────────────────────

/// Two shapes (a rise and a peak), `per` of each, with lengths
/// `len, len + step, ...` and a little noise.
fn two_shapes(per: usize, len: usize, step: usize) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for i in 0..per {
        let n = len + i * step;
        let noise = series_with_seasonality(n, 4, i as u64);
        out.push(
            (0..n)
                .map(|t| t as f64 / n as f64 + 0.02 * noise[t])
                .collect(),
        );
        out.push(
            (0..n)
                .map(|t| 1.0 - (2.0 * t as f64 / n as f64 - 1.0).abs() + 0.02 * noise[t])
                .collect(),
        );
    }
    out
}

fn wide_df(series: &[Vec<f64>]) -> DataFrame {
    let names: Vec<String> = (0..series.len()).map(|j| format!("s{j}")).collect();
    let refs: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    df_of_series(&refs, series.to_vec())
}

fn list_series(series: &[Vec<f64>]) -> Series {
    let rows: Vec<Series> = series
        .iter()
        .map(|s| Series::new("".into(), s.clone()))
        .collect();
    Series::new("curves".into(), rows)
}

#[test]
fn clustering_columns_match_core() {
    let series = two_shapes(4, 30, 0);
    let df = wide_df(&series);

    let opts = KMeansOpts::new(2).with_seed(3);
    assert_eq!(
        kmeans_columns(&df, opts).unwrap().labels,
        kmeans(&series, opts).unwrap().labels
    );

    let opts = KShapeOpts::new(2).with_seed(3);
    assert_eq!(
        kshape_columns(&df, opts).unwrap().labels,
        kshape(&series, opts).unwrap().labels
    );

    let opts = KMedoidsOpts::new(2).with_seed(3);
    let fit = kmedoids_columns(&df, opts).unwrap();
    let core = kmedoids(&series, opts).unwrap();
    assert_eq!(fit.labels, core.labels);
    assert_eq!(fit.medoid_indices, core.medoid_indices);
}

#[test]
fn clustering_series_match_core() {
    let series = two_shapes(4, 20, 3);
    let s = list_series(&series);
    let metric = Metric::Dtw { window: Some(5) };

    let opts = KMeansOpts::new(2).with_metric(metric).with_seed(1);
    let fit = kmeans_series(&s, opts).unwrap();
    assert_eq!(fit.labels, kmeans(&series, opts).unwrap().labels);
    // Unequal lengths: the shapes still separate.
    for i in (0..series.len()).step_by(2) {
        assert_eq!(fit.labels[i], fit.labels[0]);
        assert_eq!(fit.labels[i + 1], fit.labels[1]);
    }
    assert_ne!(fit.labels[0], fit.labels[1]);

    let opts = KMedoidsOpts::new(2).with_metric(metric).with_seed(1);
    assert_eq!(
        kmedoids_series(&s, opts).unwrap().labels,
        kmedoids(&series, opts).unwrap().labels
    );

    // k-Shape on a list of equal-length rows.
    let equal = two_shapes(3, 24, 0);
    let opts = KShapeOpts::new(2).with_seed(1);
    assert_eq!(
        kshape_series(&list_series(&equal), opts).unwrap().labels,
        kshape(&equal, opts).unwrap().labels
    );
}

#[test]
fn clustering_same_seed_same_labels() {
    let series = two_shapes(5, 18, 2);
    let s = list_series(&series);
    let opts = KMeansOpts::new(3).with_metric(Metric::dtw()).with_seed(42);
    let a = kmeans_series(&s, opts).unwrap();
    let b = kmeans_series(&s, opts).unwrap();
    assert_eq!(a.labels, b.labels);
}

#[test]
fn clustering_rejects_nulls() {
    let n = 20;
    let good: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut maybe: Vec<Option<f64>> = good.iter().map(|v| Some(*v)).collect();
    maybe[3] = None;
    let df = DataFrame::new(
        n,
        vec![
            Series::new("good".into(), good.clone()).into_column(),
            Series::new("hasnull".into(), maybe.clone()).into_column(),
        ],
    )
    .unwrap();
    assert!(matches!(
        kmeans_columns(&df, KMeansOpts::new(1)),
        Err(PolarsCompatError::HasNulls { col, nulls: 1 }) if col == "hasnull"
    ));

    // A null inside a row.
    let rows = vec![
        Series::new("".into(), good.clone()),
        Series::new("".into(), maybe),
    ];
    let s = Series::new("curves".into(), rows);
    assert!(matches!(
        kmedoids_series(&s, KMedoidsOpts::new(1)),
        Err(PolarsCompatError::HasNulls { col, nulls: 1 }) if col == "curves"
    ));

    // A null row.
    let rows = vec![Some(Series::new("".into(), good)), None];
    let s = Series::new("curves".into(), rows);
    assert!(matches!(
        kmeans_series(&s, KMeansOpts::new(1)),
        Err(PolarsCompatError::HasNulls { nulls: 1, .. })
    ));
}

#[test]
fn clustering_rejects_wrong_dtypes() {
    let df = DataFrame::new(
        3,
        vec![
            Series::new("a".into(), vec![1.0, 2.0, 3.0]).into_column(),
            Series::new("ints".into(), vec![1i64, 2, 3]).into_column(),
        ],
    )
    .unwrap();
    assert!(matches!(
        kshape_columns(&df, KShapeOpts::new(1)),
        Err(PolarsCompatError::NotFloat64(name)) if name == "ints"
    ));

    // A flat Float64 series is not a list.
    let flat = Series::new("flat".into(), vec![1.0, 2.0, 3.0]);
    assert!(matches!(
        kmeans_series(&flat, KMeansOpts::new(1)),
        Err(PolarsCompatError::NotFloat64List(name)) if name == "flat"
    ));

    // A list of integers.
    let rows = vec![Series::new("".into(), vec![1i64, 2, 3])];
    let ints = Series::new("ints".into(), rows);
    assert!(matches!(
        kmedoids_series(&ints, KMedoidsOpts::new(1)),
        Err(PolarsCompatError::NotFloat64List(name)) if name == "ints"
    ));
}

#[test]
fn clustering_core_errors_pass_through() {
    // Euclidean k-means on rows of different lengths.
    let s = list_series(&two_shapes(2, 10, 1));
    assert!(matches!(
        kmeans_series(&s, KMeansOpts::new(2)),
        Err(PolarsCompatError::Clustering(_))
    ));
}

#[test]
fn pairwise_distances_frames_match_core() {
    let series = two_shapes(2, 16, 0);
    let df = wide_df(&series);
    let core = pairwise_distances(&series, Metric::Euclidean).unwrap();

    let out = pairwise_distances_columns(&df, Metric::Euclidean).unwrap();
    assert_eq!(out.shape(), (4, 4));
    assert_eq!(out.get_column_names(), df.get_column_names());
    for (j, name) in ["s0", "s1", "s2", "s3"].iter().enumerate() {
        let got: Vec<f64> = float_col(&out, name).into_no_null_iter().collect();
        let want: Vec<f64> = core.iter().map(|row| row[j]).collect();
        assert_eq!(got, want);
    }

    let ragged = two_shapes(2, 16, 3);
    let core = pairwise_distances(&ragged, Metric::dtw()).unwrap();
    let out = pairwise_distances_series(&list_series(&ragged), Metric::dtw()).unwrap();
    assert_eq!(out.shape(), (4, 4));
    let got: Vec<f64> = float_col(&out, "2").into_no_null_iter().collect();
    let want: Vec<f64> = core.iter().map(|row| row[2]).collect();
    assert_eq!(got, want);
}

#[test]
fn labels_and_centroids_convert() {
    let series = two_shapes(3, 20, 0);
    let fit = kmeans_columns(&wide_df(&series), KMeansOpts::new(2)).unwrap();

    let labels = labels_series(&fit.labels);
    assert_eq!(labels.name().as_str(), "cluster");
    assert_eq!(labels.dtype(), &DataType::UInt32);
    let got: Vec<usize> = labels
        .u32()
        .unwrap()
        .into_no_null_iter()
        .map(|l| l as usize)
        .collect();
    assert_eq!(got, fit.labels);

    let cents = centroids_frame(&fit.centroids).unwrap();
    assert_eq!(cents.shape(), (20, 2));
    let c1 = float_col(&cents, "cluster_1");
    for (i, v) in c1.into_no_null_iter().enumerate() {
        assert_eq!(v, fit.centroids[1][i]);
    }

    // Centroids of different lengths cannot share a frame.
    let ragged = vec![vec![0.0; 3], vec![0.0; 4]];
    assert!(matches!(
        centroids_frame(&ragged),
        Err(PolarsCompatError::Distance(_))
    ));
}

#[test]
fn zero_column_transforms_preserve_height() {
    for rows in [0, 7] {
        let df = DataFrame::new(rows, vec![]).unwrap();
        let smooth = loess_batch(&df, 0.5, 1, Missing::Error).unwrap();
        assert_eq!(smooth.shape(), (rows, 0));
        for parts in [
            stl_batch(&df, StlOpts::new(4)).unwrap(),
            seasonal_decompose_batch(&df, SeasonalDecomposeOpts::new(4)).unwrap(),
        ] {
            for component in [parts.trend, parts.seasonal, parts.residual] {
                assert_eq!(component.shape(), (rows, 0));
            }
        }
    }
}

#[cfg(feature = "polars-lazy")]
#[test]
fn arima_expressions() -> PolarsResult<()> {
    use gannet::{ArimaOpts, polars_compat::GannetExpr};
    let history = df!(
        "sales" => (0..120).map(|i| i%7 + 10*(i%2)).collect::<Vec<_>>(),
        "promo" => (0..120).map(|i| i%2).collect::<Vec<_>>(),
        "store" => (0..120).map(|i| i/60).collect::<Vec<_>>()
    )?;
    let future = df!("promo" => [0,1])?;
    let fc = col("sales")
        .arima(ArimaOpts::new(0, 0, 0))
        .with_predictors([col("promo")], &future)
        .forecast(2)
        .alias("fc");
    let out = history.clone().lazy().select([fc.clone()]).collect()?;
    let means = out.column("fc")?.struct_()?.field_by_name("mean")?;
    let m = means.f64()?.cont_slice()?;
    assert_eq!(m.len(), 2);
    assert!((m[1] - m[0] - 10.).abs() < 0.2);
    let groups = history
        .clone()
        .lazy()
        .group_by([col("store")])
        .agg([fc])
        .collect()?;
    assert_eq!(groups.height(), 2);
    for group in groups.column("fc")?.list()?.iter() {
        assert_eq!(group.unwrap().len(), 2);
    }
    let plain = col("sales").arima(ArimaOpts::new(1, 1, 1)).forecast(3);
    assert_eq!(history.lazy().select([plain]).collect()?.height(), 3);
    Ok(())
}

#[cfg(feature = "polars-lazy")]
#[test]
fn arima_expression_matches_slice_forecast() -> PolarsResult<()> {
    use gannet::{ArimaOpts, arima_with_predictors, polars_compat::GannetExpr};
    let sales = series_with_seasonality(96, 12, 42);
    let holiday: Vec<_> = (0..96).map(|i| (i % 11 == 0) as u8 as f64).collect();
    let promo: Vec<_> = (0..96).map(|i| (i % 5) as f64).collect();
    let history = df!("sales" => &sales, "holiday" => &holiday, "discount" => &promo)?;
    let future = df!("promo" => [1,2,0], "holiday" => [0,0,1])?;
    let opts = ArimaOpts::new(1, 1, 1);
    let forecast = |frame: &DataFrame, steps| {
        history
            .clone()
            .lazy()
            .select([col("sales")
                .arima(opts)
                .with_predictors([col("holiday"), col("discount").alias("promo")], frame)
                .forecast(steps)
                .alias("fc")])
            .collect()
    };
    let fit = arima_with_predictors(&sales, &[&holiday, &promo], opts).unwrap();
    let expected = fit
        .try_forecast_with_intervals(3, &[&[0., 0., 1.], &[1., 2., 0.]], 0.05)
        .unwrap();
    let out = forecast(&future, 3)?;
    let fc = out.column("fc")?.struct_()?;
    for (field, values) in [
        ("mean", expected.mean),
        ("lower", expected.lower),
        ("upper", expected.upper),
    ] {
        assert_eq!(fc.field_by_name(field)?.f64()?.cont_slice()?, values);
    }
    let duplicate = history
        .clone()
        .lazy()
        .select([col("sales")
            .arima(opts)
            .with_predictors([col("holiday"), col("discount").alias("holiday")], &future)
            .forecast(3)])
        .collect()
        .unwrap_err();
    assert!(duplicate.to_string().contains("distinct"));
    assert!(forecast(&future, 2).is_err());
    assert!(forecast(&df!("promo" => [0,1,0])?, 3).is_err());
    Ok(())
}

#[cfg(feature = "polars-lazy")]
#[test]
fn arima_group_schedules() -> PolarsResult<()> {
    use gannet::{ArimaOpts, polars_compat::GannetExpr};
    let history = df!(
        "sales" => (0..240).map(|i| (i%120)%7 + 10*(i%2)).collect::<Vec<_>>(),
        "promo" => (0..240).map(|i| i%2).collect::<Vec<_>>(),
        "store" => (0..240).map(|i| if i<120 {"a"} else {"b"}).collect::<Vec<_>>()
    )?;
    let future = df!("store"=>["b","a","b","a"], "promo"=>[1,0,0,1])?;
    let forecast = |schedule: &DataFrame| {
        col("sales")
            .arima(ArimaOpts::new(0, 0, 0))
            .with_predictors([col("promo")], schedule)
            .group_by("store")
            .forecast(2)
            .alias("fc")
    };
    let grouped = |schedule: &DataFrame| {
        history
            .clone()
            .lazy()
            .group_by([col("store")])
            .agg([forecast(schedule)])
            .collect()
    };
    let result = grouped(&future)?;
    assert_eq!(result.height(), 2);
    for row in 0..result.height() {
        let means = result
            .column("fc")?
            .list()?
            .get_as_series(row)
            .unwrap()
            .struct_()?
            .field_by_name("mean")?;
        let m = means.f64()?.cont_slice()?;
        let effect = if result.column("store")?.str()?.get(row) == Some("a") {
            10.
        } else {
            -10.
        };
        assert!((m[1] - m[0] - effect).abs() < 0.2);
    }
    assert!(grouped(&df!("store"=>[Some("a"),None], "promo"=>[0,1])?).is_err());
    assert!(grouped(&future.head(Some(3))).is_err());
    assert!(grouped(&df!("store"=>["a","a"], "promo"=>[0,1])?).is_err());
    assert!(
        history
            .lazy()
            .select([forecast(&future)])
            .collect()
            .is_err()
    );
    Ok(())
}
