#![cfg(feature = "polars-lazy")]

use gannet::{
    ArimaOpts, StlOpts,
    polars_compat::{GannetExpr, Transform},
};
use polars::prelude::*;

fn dated(mut df: DataFrame) -> PolarsResult<DataFrame> {
    let dates = df.column("day")?.cast(&DataType::Date)?;
    df.with_column(dates)?;
    Ok(df)
}

#[test]
fn order_each_store_and_restore_rows() -> PolarsResult<()> {
    let df = dated(
        df!("store"=>[0,1,0,1,0,1],"day"=>[2,10,0,12,1,11],"y"=>[9,20,1,27,3,22],
        "gap"=>[None,Some(20),Some(1),Some(27),Some(3),None],"train"=>[false,true,true,false,true,true])?,
    )?;
    let timed = col("y").by(col("day")).every("1d");
    let mut plan = df.lazy().select([
        timed
            .clone()
            .difference(1)
            .over([col("store")])?
            .alias("diff"),
        col("gap")
            .by(col("day"))
            .forward_fill()
            .over([col("store")])?
            .alias("fill"),
        timed
            .transform_on(Transform::Detrend(1), col("train"))
            .over([col("store")])?
            .alias("resid"),
    ]);
    let schema = plan.collect_schema()?;
    let out = plan.collect()?;
    assert_eq!(out.schema(), &schema);
    assert_eq!(
        out.column("diff")?.f64()?.iter().collect::<Vec<_>>(),
        [Some(6.), None, None, Some(5.), Some(2.), Some(2.)]
    );
    assert_eq!(
        out.column("fill")?.f64()?.cont_slice()?,
        [3., 20., 1., 27., 3., 20.]
    );
    for (actual, expected) in out
        .column("resid")?
        .f64()?
        .into_no_null_iter()
        .zip([4., 0., 0., 3., 0., 0.])
    {
        assert!((actual - expected).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn stable_order_without_every() -> PolarsResult<()> {
    let df = df!("key"=>[2,1,1],"y"=>[10,2,5])?;
    let out = df
        .lazy()
        .select([col("y").by(col("key")).difference(1)])
        .collect()?;
    assert_eq!(
        out.column("y")?.f64()?.iter().collect::<Vec<_>>(),
        [Some(5.), None, Some(3.)]
    );
    Ok(())
}

#[test]
fn calendar_months_and_dst() -> PolarsResult<()> {
    // March, January and February 1970.
    let df = dated(df!("day"=>[59,0,31],"y"=>[4,1,2])?)?;
    let out = df
        .lazy()
        .select([col("y").by(col("day")).every("1mo").difference(1)])
        .collect()?;
    assert_eq!(
        out.column("y")?.f64()?.iter().collect::<Vec<_>>(),
        [Some(2.), None, Some(1.)]
    );
    // Local midnights in Los Angeles, March 10 and 11, 2024, are 23 hours apart.
    let zone = TimeZone::opt_try_new(Some("America/Los_Angeles"))?;
    for (unit, mult) in [
        (TimeUnit::Milliseconds, 1000i64),
        (TimeUnit::Microseconds, 1_000_000),
        (TimeUnit::Nanoseconds, 1_000_000_000),
    ] {
        let time = Series::new("time".into(), [1710140400 * mult, 1710057600 * mult])
            .into_datetime(unit, zone.clone());
        let df = df!("time"=>time,"y"=>[2,1])?;
        let expr = col("y").by(col("time"));
        df.clone()
            .lazy()
            .select([expr.clone().every("1d").ewma(0.5)])
            .collect()?;
        assert!(
            df.lazy()
                .select([expr.every("24h").ewma(0.5)])
                .collect()
                .is_err()
        );
    }
    Ok(())
}

#[test]
fn invalid_keys_and_intervals_fail() -> PolarsResult<()> {
    for (days, interval, msg) in [
        ([Some(2), Some(0)], "1d", "not regular"),
        ([Some(0), Some(0)], "1d", "duplicate"),
        ([Some(0), None], "1d", "nulls"),
        ([Some(0), Some(1)], "0d", "positive"),
        ([Some(0), Some(1)], "-1d", "positive"),
        ([Some(0), Some(1)], "1i", "positive"),
        ([Some(0), Some(1)], "25h", "precision"),
    ] {
        let df = dated(df!("day"=>days,"y"=>[5,8])?)?;
        let err = df
            .lazy()
            .select([col("y").by(col("day")).every(interval).difference(1)])
            .collect()
            .unwrap_err();
        assert!(err.to_string().contains(msg), "{err}");
    }
    let df = df!("key"=>[1,2],"y"=>[3,4])?;
    let y = col("y").by(col("key"));
    for expr in [
        y.clone().every("1d").sma(1),
        y.arima(ArimaOpts::new(0, 0, 0)).forecast(1),
    ] {
        assert!(df.clone().lazy().select([expr]).collect().is_err());
    }
    Ok(())
}

#[test]
fn ordered_stl_restores_struct_fields() -> PolarsResult<()> {
    let days = (0..48).rev().collect::<Vec<i32>>();
    let y = days
        .iter()
        .map(|i| f64::from(i + i % 4))
        .collect::<Vec<_>>();
    let df = dated(df!("day"=>days,"y"=>&y)?)?;
    let opts = StlOpts::new(4);
    let expected = gannet::stl(&y.into_iter().rev().collect::<Vec<_>>(), opts.clone()).unwrap();
    let out = df
        .lazy()
        .select([col("y").by(col("day")).every("1d").stl(opts)])
        .collect()?;
    let trend = out.column("y")?.struct_()?.field_by_name("trend")?;
    assert_eq!(
        trend.f64()?.into_no_null_iter().collect::<Vec<_>>(),
        expected.trend.into_iter().rev().collect::<Vec<_>>()
    );
    Ok(())
}

#[test]
fn forecast_dates_and_predictors_follow_history() -> PolarsResult<()> {
    let days = (0..60).rev().collect::<Vec<i32>>();
    let promo = days.iter().map(|i| i % 3).collect::<Vec<_>>();
    let y = days
        .iter()
        .map(|i| 10 * (i % 3) + i / 4)
        .collect::<Vec<_>>();
    let df = dated(df!("day"=>days,"y"=>y,"promo"=>promo)?)?;
    let future = df!("promo"=>[0,1])?;
    let opts = ArimaOpts::new(0, 1, 0);
    let fc = col("y")
        .by(col("day"))
        .every("1d")
        .arima(opts)
        .with_predictors([col("promo")], &future)
        .forecast(2);
    let mut plan = df.clone().lazy().select([fc]);
    let schema = plan.collect_schema()?;
    let out = plan.collect()?;
    assert_eq!(out.schema(), &schema);
    let result = out.column("y")?.struct_()?;
    let dates = result.field_by_name("day")?;
    assert_eq!(dates.dtype(), &DataType::Date);
    assert_eq!(dates.cast(&DataType::Int32)?.i32()?.cont_slice()?, [60, 61]);
    let sorted = df
        .lazy()
        .sort(["day"], Default::default())
        .select([col("y")
            .arima(opts)
            .with_predictors([col("promo")], &future)
            .forecast(2)])
        .collect()?;
    assert_eq!(
        result.field_by_name("mean")?,
        sorted.column("y")?.struct_()?.field_by_name("mean")?
    );
    Ok(())
}

#[test]
fn dated_group_forecasts_keep_time_zone_and_group_endpoints() -> PolarsResult<()> {
    let zone = TimeZone::opt_try_new(Some("America/Los_Angeles"))?;
    let unit = TimeUnit::Milliseconds;
    // Local midnight at the spring transition and a week later.
    let endpoints = [1_710_057_600_000i64, 1_710_658_800_000];
    let times: Vec<_> = (0..40)
        .map(|i| {
            endpoints[i % 2] - (i / 2) as i64 * 86_400_000
                + if i % 2 == 1 && i / 2 >= 7 {
                    3_600_000
                } else {
                    0
                }
        })
        .collect();
    let time = Series::new("time".into(), times).into_datetime(unit, zone.clone());
    // The second group crosses the spring transition in its history.
    let y: Vec<_> = (0..40).map(|i| i % 7).collect();
    let groups: Vec<_> = (0..40).map(|i| i % 2).collect();
    let df = df!("time"=>time,"y"=>y,"store"=>groups)?;
    let fc = col("y")
        .by(col("time"))
        .every("1d")
        .arima(ArimaOpts::new(0, 0, 0))
        .forecast(2);
    let out = df
        .lazy()
        .group_by_stable([col("store")])
        .agg([fc])
        .collect()?;
    // Exploding the list preserves logical datetimes. get_as_series yields physical integers.
    let forecasts = out.column("y")?.explode(ExplodeOptions {
        empty_as_null: true,
        keep_nulls: true,
    })?;
    let dates = forecasts.struct_()?.field_by_name("time")?;
    assert_eq!(dates.dtype(), &DataType::Datetime(unit, zone));
    let first = endpoints[0] + 82_800_000;
    let second = endpoints[1] + 86_400_000;
    assert_eq!(
        dates.to_physical_repr().i64()?.cont_slice()?,
        [first, first + 86_400_000, second, second + 86_400_000]
    );
    Ok(())
}
