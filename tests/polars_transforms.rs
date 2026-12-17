#![cfg(feature = "polars-lazy")]

use gannet::{
    DecomposeMode, Lambda, OutputDistribution,
    polars_compat::{GannetExpr, Transform},
    transforms as t,
};
use polars::prelude::*;

fn vals(frame: &DataFrame, name: &str) -> PolarsResult<Vec<Option<f64>>> {
    Ok(frame.column(name)?.f64()?.iter().collect())
}

#[test]
fn differences_and_centered_windows_keep_rows_across_chunks() -> PolarsResult<()> {
    let mut df = df!("y"=>[1,2])?;
    df.vstack_mut(&df!("y"=>[4,7,11])?)?;
    let mut plan = df.lazy().select([
        col("y").difference(2),
        col("y").seasonal_difference(2, 1).alias("lag"),
        col("y").difference(0).alias("identity"),
        col("y").difference(5).alias("short"),
        col("y").sma(3).alias("odd"),
        col("y").sma(4).alias("even"),
        col("y").sma(8).alias("wide"),
    ]);
    let schema = plan.collect_schema()?;
    let out = plan.collect()?;
    assert_eq!(out.schema(), &schema);
    assert_eq!(vals(&out, "y")?, [None, None, Some(1.), Some(1.), Some(1.)]);
    assert_eq!(
        vals(&out, "lag")?,
        [None, None, Some(3.), Some(5.), Some(7.)]
    );
    assert_eq!(vals(&out, "identity")?, [1., 2., 4., 7., 11.].map(Some));
    assert_eq!(vals(&out, "short")?, [None; 5]);
    assert_eq!(
        vals(&out, "odd")?,
        [None, Some(7. / 3.), Some(13. / 3.), Some(22. / 3.), None]
    );
    assert_eq!(vals(&out, "even")?, [None, None, Some(4.75), None, None]);
    assert_eq!(vals(&out, "wide")?, [None; 5]);
    Ok(())
}

#[test]
fn fills_and_smoothing_stay_inside_groups() -> PolarsResult<()> {
    let df =
        df!("id"=>[0,1,0,1,0,1],"y"=>[Some(1.),None,Some(f64::NAN),Some(8.),Some(5.),Some(6.)])?;
    let out = df
        .lazy()
        .select([
            col("y").forward_fill().over([col("id")])?.alias("ff"),
            col("y").backward_fill().over([col("id")])?.alias("bf"),
            col("y").linear_interpolate().over([col("id")])?.alias("li"),
            col("y")
                .backward_fill()
                .ewma(0.5)
                .over([col("id")])?
                .alias("smooth"),
        ])
        .collect()?;
    assert_eq!(
        vals(&out, "ff")?,
        [Some(1.), None, Some(1.), Some(8.), Some(5.), Some(6.)]
    );
    assert_eq!(vals(&out, "bf")?, [1., 8., 5., 8., 5., 6.].map(Some));
    assert_eq!(
        vals(&out, "li")?,
        [Some(1.), Some(8.), Some(3.), Some(8.), Some(5.), Some(6.)]
    );
    assert_eq!(vals(&out, "smooth")?, [1., 8., 3., 8., 4., 7.].map(Some));
    Ok(())
}

#[test]
fn lazy_transforms_match_core() -> PolarsResult<()> {
    let y = [1., 4., 2., 5., 3., 6., 4., 7.];
    let df = df!("y"=>y)?;
    let q = OutputDistribution::Normal;
    let mode = DecomposeMode::Additive;
    for (expr, expected) in [
        (col("y").center(), t::center(&y)),
        (col("y").standardize(), t::standardize(&y)),
        (col("y").min_max_scale(), t::min_max_scale(&y)),
        (col("y").robust_scale(), t::robust_scale(&y)),
        (col("y").quantile_transform(q), t::quantile_transform(&y, q)),
        (col("y").detrend(1), t::detrend(&y, 1).unwrap()),
        (
            col("y").deseasonalize(2, mode),
            t::deseasonalize(&y, 2, mode).unwrap(),
        ),
        (col("y").loess(0.75, 1), t::loess(&y, 0.75, 1).unwrap()),
        (col("y").box_cox(0.).inv_box_cox(0.), y.to_vec()),
        (col("y").yeo_johnson(0.5).inv_yeo_johnson(0.5), y.to_vec()),
    ] {
        let out = df.clone().lazy().select([expr]).collect()?;
        assert_eq!(out.height(), expected.len());
        for (actual, want) in vals(&out, "y")?.iter().zip(expected) {
            assert!((actual.unwrap() - want).abs() < 1e-10);
        }
    }
    Ok(())
}

#[test]
fn fit_only_on_training_rows_per_group() -> PolarsResult<()> {
    let df = df!("id"=>[0,1,0,1,0,1],"y"=>[1,10,3,14,101,-30],"train"=>[true,true,true,true,false,false])?;
    let method = Transform::MinMaxScale;
    let out = df
        .lazy()
        .with_column(
            col("y")
                .transform_on(method, col("train"))
                .over([col("id")])?
                .alias("scaled"),
        )
        .with_column(
            col("scaled")
                .inverse_transform(method, col("y").filter(col("train")))
                .over([col("id")])?
                .alias("original"),
        )
        .collect()?;
    assert_eq!(vals(&out, "scaled")?, [0., 0., 1., 1., 50., -10.].map(Some));
    assert_eq!(
        vals(&out, "original")?,
        [1., 10., 3., 14., 101., -30.].map(Some)
    );
    Ok(())
}

#[test]
fn lambda_is_scalar_per_group() -> PolarsResult<()> {
    let df = df!("id"=>[0,1,0,1,0,1],"y"=>[1,2,3,4,9,5])?;
    let out = df
        .lazy()
        .group_by_stable([col("id")])
        .agg([
            col("y").box_cox_lambda(Lambda::Mle).alias("bc"),
            col("y").yeo_johnson_lambda(Lambda::Mle).alias("yj"),
        ])
        .collect()?;
    for (i, y) in [[1., 3., 9.], [2., 4., 5.]].iter().enumerate() {
        assert_eq!(
            vals(&out, "bc")?[i],
            Some(gannet::BoxCox::fit(y, Lambda::Mle).unwrap().lambda())
        );
        assert_eq!(
            vals(&out, "yj")?[i],
            Some(gannet::YeoJohnson::fit(y, Lambda::Mle).unwrap().lambda())
        );
    }
    Ok(())
}

#[test]
fn invalid_inputs_fail() -> PolarsResult<()> {
    let df = df!("y"=>[1,2,3],"gap"=>[Some(1),None,Some(3)],"train"=>[false,true,true],"label"=>["a","b","c"])?;
    for expr in [
        col("y").sma(0),
        col("y").detrend(usize::MAX),
        col("y").ewma(f64::NAN),
        col("y").loess(0., 1),
        col("y").seasonal_difference(0, 1),
        col("gap").center(),
        col("label").forward_fill(),
        col("y").transform_on(Transform::Detrend(1), col("train")),
        col("y").transform_on(Transform::Standardize, col("y")),
        col("y").transform_on(Transform::Standardize, lit(false)),
    ] {
        assert!(
            df.clone().lazy().select([expr.clone()]).collect().is_err(),
            "{expr:?}"
        );
    }
    Ok(())
}

#[test]
fn fitted_transforms_round_trip_with_a_shorter_reference() -> PolarsResult<()> {
    let df = df!("y"=>[1,4,2,5,3,6,4,7],"train"=>[Some(true),Some(true),Some(true),Some(true),Some(true),Some(true),None,Some(false)])?;
    for method in [
        Transform::Standardize,
        Transform::RobustScale,
        Transform::BoxCox(Lambda::Mle),
        Transform::YeoJohnson(Lambda::Mle),
        Transform::Detrend(1),
        Transform::Deseasonalize(2, DecomposeMode::Additive),
    ] {
        let scaled = col("y").transform_on(method, col("train"));
        let restored = scaled.inverse_transform(method, col("y").filter(col("train")));
        let out = df.clone().lazy().select([restored]).collect()?;
        assert_eq!(out.height(), 8);
        for (actual, want) in vals(&out, "y")?
            .iter()
            .zip([1., 4., 2., 5., 3., 6., 4., 7.])
        {
            assert!(
                (actual.unwrap() - want).abs() < 1e-9,
                "{method:?}: {actual:?} vs {want}"
            );
        }
    }
    Ok(())
}
