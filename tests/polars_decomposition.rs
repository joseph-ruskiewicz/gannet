#![cfg(feature = "polars-lazy")]

use gannet::{Missing, MstlOpts, SeasonalDecomposeOpts, StlOpts, polars_compat::GannetExpr};
use polars::prelude::*;

fn history() -> PolarsResult<DataFrame> {
    // Interleaved stores with different lengths and distinct signals.
    let stores: Vec<i32> = (0..95).map(|i| i % 2).collect();
    let sales: Vec<i32> = (0..95)
        .map(|i| 10 + 50 * (i % 2) + (i / 2) % 4 + (i / 2) % 12)
        .collect();
    df!("store" => stores, "sales" => sales)
}

#[test]
fn windows_match_independent_fits_in_original_row_order() -> PolarsResult<()> {
    let frame = history()?;
    let stl = StlOpts::new(12).with_outer_iters(2);
    let mstl = MstlOpts::new(&[12, 4]).with_windows(&[11, 9]);
    let mut query = frame.clone().lazy().with_columns([
        col("sales")
            .stl(stl.clone())
            .over([col("store")])?
            .alias("s"),
        col("sales")
            .mstl(mstl.clone())
            .over([col("store")])?
            .alias("m"),
    ]);
    let schema = query.collect_schema()?;
    let out = query.collect()?;
    assert_eq!(out.height(), frame.height());
    assert_eq!(out.schema(), &schema);
    let s = out.column("s")?.struct_()?;
    let m = out.column("m")?.struct_()?;
    let names: Vec<_> = m
        .struct_fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(names, ["trend", "seasonal_4", "seasonal_12", "residual"]);
    for group in 0..2 {
        let y: Vec<_> = frame
            .column("sales")?
            .i32()?
            .into_no_null_iter()
            .skip(group)
            .step_by(2)
            .map(f64::from)
            .collect();
        let a = gannet::stl(&y, stl.clone()).unwrap();
        let b = gannet::mstl(&y, mstl.clone()).unwrap();
        for (parts, name, expected) in [
            (s, "trend", &a.trend),
            (s, "seasonal", &a.seasonal),
            (s, "residual", &a.residual),
            (m, "trend", &b.trend),
            (m, "seasonal_4", &b.seasonal[0]),
            (m, "seasonal_12", &b.seasonal[1]),
            (m, "residual", &b.residual),
        ] {
            let field = parts.field_by_name(name)?;
            let got: Vec<_> = field
                .f64()?
                .into_no_null_iter()
                .skip(group)
                .step_by(2)
                .collect();
            assert_eq!(&got, expected);
        }
    }
    Ok(())
}

#[test]
fn aggregation_returns_a_list_per_group() -> PolarsResult<()> {
    let out = history()?
        .lazy()
        .group_by([col("store")])
        .agg([
            col("sales").stl(StlOpts::new(4)).alias("s"),
            col("sales").mstl(MstlOpts::new(&[4, 12])).alias("m"),
            col("sales")
                .seasonal_decompose(SeasonalDecomposeOpts::new(4))
                .alias("c"),
        ])
        .collect()?;
    assert_eq!(out.height(), 2);
    for name in ["s", "m", "c"] {
        let grouped = out.column(name)?.list()?;
        for (i, store) in out.column("store")?.i32()?.into_no_null_iter().enumerate() {
            let parts = grouped.get_as_series(i).unwrap();
            assert_eq!(parts.len(), if store == 0 { 48 } else { 47 });
            assert!(
                parts
                    .struct_()?
                    .field_by_name("trend")?
                    .f64()?
                    .get(4)
                    .unwrap()
                    .is_finite()
            );
        }
    }
    Ok(())
}

#[test]
fn interpolation_preserves_gaps_in_residuals() -> PolarsResult<()> {
    let mut y: Vec<_> = (0..48).map(|i| Some(i as f64)).collect();
    y[5] = None;
    let frame = df!("y" => y)?;
    assert!(
        frame
            .clone()
            .lazy()
            .select([col("y").stl(StlOpts::new(4))])
            .collect()
            .is_err()
    );
    let out = frame
        .lazy()
        .select([
            col("y").stl(StlOpts::new(4).with_missing(Missing::Interpolate)),
            col("y")
                .mstl(MstlOpts::new(&[4, 12]).with_missing(Missing::Interpolate))
                .alias("m"),
        ])
        .collect()?;
    for name in ["y", "m"] {
        let parts = out.column(name)?.struct_()?;
        assert!(
            parts
                .field_by_name("residual")?
                .f64()?
                .get(5)
                .unwrap()
                .is_nan()
        );
        assert!(
            parts
                .field_by_name("trend")?
                .f64()?
                .get(5)
                .unwrap()
                .is_finite()
        );
    }
    Ok(())
}

#[test]
fn invalid_periods_and_inputs_fail_cleanly() -> PolarsResult<()> {
    for periods in [&[][..], &[4, 4], &[1], &[60]] {
        assert!(
            history()?
                .lazy()
                .select([col("sales").mstl(MstlOpts::new(periods))])
                .collect()
                .is_err()
        );
    }
    assert!(
        df!("s"=>["bad"; 12])?
            .lazy()
            .select([col("s").stl(StlOpts::new(4))])
            .collect()
            .is_err()
    );
    // Only the second store is too short for two complete cycles.
    assert!(
        history()?
            .lazy()
            .select([col("sales").stl(StlOpts::new(24)).over([col("store")])?])
            .collect()
            .is_err()
    );
    Ok(())
}
