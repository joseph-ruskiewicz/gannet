#![cfg(feature = "polars-lazy")]
use gannet::polars_compat::analysis as ga;
use polars::prelude::*;

#[test]
fn grouped_analysis_resets_history() -> PolarsResult<()> {
    let df = df!("id"=>[0,0,0,1,1,1], "y"=>[1,3,5,10,20,60])?;
    let out = df
        .lazy()
        .group_by_stable([col("id")])
        .agg([
            ga::mean(col("y")).alias("avg"),
            ga::rolling_mean(col("y"), 2).alias("smooth"),
            ga::naive(col("y"), 2).alias("fc"),
        ])
        .collect()?;
    assert_eq!(out.column("avg")?.f64()?.cont_slice()?, &[3., 30.]);
    for (i, (smoothed, last)) in [(2., 5.), (15., 60.)].into_iter().enumerate() {
        let series = out.column("smooth")?.list()?.get_as_series(i).unwrap();
        assert!(series.f64()?.get(0).unwrap().is_nan());
        assert_eq!(series.f64()?.get(1), Some(smoothed));
        let forecast = out.column("fc")?.list()?.get_as_series(i).unwrap();
        assert_eq!(forecast.f64()?.cont_slice()?, &[last, last]);
    }
    Ok(())
}

#[test]
fn invalid_quantile_is_a_query_error() {
    let df = df!("value"=>[1.,2.,3.]).unwrap();
    assert!(
        df.lazy()
            .select([ga::quantiles(col("value"), vec![1.1])])
            .collect()
            .is_err()
    );
}
