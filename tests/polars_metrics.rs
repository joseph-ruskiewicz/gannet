#![cfg(feature = "polars-lazy")]

use gannet::{metrics as m, polars_compat::GannetExpr};
use polars::prelude::*;

fn panel() -> PolarsResult<DataFrame> {
    df!(
        "store" => [0, 1, 0, 1, 0, 1],
        "y" => [2, 9, 4, 5, 8, 1],
        "p" => [1.0, 11.0, 4.5, 6.0, 8.0, 4.0],
        "train" => [1, 3, 2, 6, 5, 7],
        "lo" => [1, 10, 4, 5, 7, 3],
        "hi" => [2, 12, 5, 7, 9, 5],
    )
}

fn scores() -> [Expr; 11] {
    [
        col("y").mae(col("p")),
        col("y").mse(col("p")),
        col("y").rmse(col("p")),
        col("y").mape(col("p")),
        col("y").smape(col("p")),
        col("y").r2_score(col("p")),
        col("y").pinball_loss(col("p"), 0.9),
        col("y").mase(col("p"), col("train"), 2),
        col("y").rmsse(col("p"), col("train"), 2),
        col("y").coverage(col("lo"), col("hi")),
        col("y").winkler_score(col("lo"), col("hi"), 90.0),
    ]
}

fn check_scores(data: &DataFrame, out: &DataFrame, row: usize) -> PolarsResult<()> {
    let numbers = |name: &str| -> PolarsResult<Vec<f64>> {
        Ok(data
            .column(name)?
            .cast(&DataType::Float64)?
            .f64()?
            .into_no_null_iter()
            .collect())
    };
    let (y, p, t, lo, hi) = (
        numbers("y")?,
        numbers("p")?,
        numbers("train")?,
        numbers("lo")?,
        numbers("hi")?,
    );
    for (name, expected) in [
        ("mae", m::mae(&y, &p)),
        ("mse", m::mse(&y, &p)),
        ("rmse", m::rmse(&y, &p)),
        ("mape", m::mape(&y, &p)),
        ("smape", m::smape(&y, &p)),
        ("r2_score", m::r2_score(&y, &p)),
        ("pinball_loss", m::pinball_loss(&y, &p, 0.9)),
        ("mase", m::mase(&y, &p, &t, 2)),
        ("rmsse", m::rmsse(&y, &p, &t, 2)),
        ("coverage", m::coverage(&y, &lo, &hi)),
        ("winkler_score", m::winkler_score(&y, &lo, &hi, 0.1)),
    ] {
        let got = out.column(name)?.f64()?.get(row).unwrap();
        assert!(
            (got - expected).abs() < 1e-12,
            "{name}: {got} vs {expected}"
        );
    }
    Ok(())
}

#[test]
fn all_scores_match_slices_for_whole_and_grouped_data() -> PolarsResult<()> {
    let data = panel()?;
    let mut plan = data.clone().lazy().select(scores());
    let schema = plan.collect_schema()?;
    let out = plan.collect()?;
    assert_eq!(out.schema(), &schema);
    assert_eq!(out.shape(), (1, 11));
    check_scores(&data, &out, 0)?;

    let grouped = data
        .clone()
        .lazy()
        .group_by([col("store")])
        .agg(scores())
        .collect()?;
    assert_eq!(grouped.shape(), (2, 12));
    for (row, key) in grouped
        .column("store")?
        .i32()?
        .into_no_null_iter()
        .enumerate()
    {
        let group = data.filter(&data.column("store")?.i32()?.equal(key))?;
        check_scores(&group, &grouped, row)?;
    }
    Ok(())
}

#[test]
fn filtered_training_data_can_differ_in_length_per_group() -> PolarsResult<()> {
    let data = df!(
        "id"=>[1,2,1,2,1,2,1,2,1,2],
        "y"=>[1,2,2,4,3,8,6,16,10,32],
        "pred"=>[0,0,0,0,0,0,5,0,9,30],
        "test"=>[false,false,false,false,false,false,true,false,true,true],
    )?;
    let y = col("y").filter(col("test"));
    let p = col("pred").filter(col("test"));
    let train = col("y").filter(col("test").not());
    let exprs = [
        y.clone().mase(p.clone(), train.clone(), 1),
        y.rmsse(p, train, 1),
    ];
    let out = data
        .lazy()
        .group_by_stable([col("id")])
        .agg(exprs)
        .collect()?;
    let t = &[2., 4., 8., 16.];
    assert_eq!(
        out.column("mase")?.f64()?.cont_slice()?,
        &[1., m::mase(&[32.], &[30.], t, 1)]
    );
    assert_eq!(
        out.column("rmsse")?.f64()?.cont_slice()?,
        &[1., m::rmsse(&[32.], &[30.], t, 1)]
    );
    Ok(())
}

#[test]
fn windows_broadcast_scores_and_allow_computed_inputs() -> PolarsResult<()> {
    let out = panel()?
        .lazy()
        .with_column(
            col("y")
                .mae(col("p") + lit(1.0))
                .over([col("store")])?
                .alias("by_store"),
        )
        .collect()?;
    assert_eq!(
        out.column("by_store")?.f64()?.cont_slice()?,
        &[2.5 / 3., 3., 2.5 / 3., 3., 2.5 / 3., 3.]
    );
    Ok(())
}

#[test]
fn bad_inputs_return_errors() -> PolarsResult<()> {
    let short = col("p").filter(col("store").eq(lit(0)));
    for expr in [
        col("y").mae(short.clone()),
        col("y").coverage(col("lo"), short),
        col("y").pinball_loss(col("p"), f64::NAN),
        col("y").pinball_loss(col("p"), 1.1),
        col("y").winkler_score(col("lo"), col("hi"), 100.0),
        col("y").winkler_score(col("lo"), col("hi"), 0.0),
        col("y").mae(lit("text")),
    ] {
        assert!(panel()?.lazy().select([expr]).collect().is_err());
    }
    let nulls = df!("y"=>[1,2],"p"=>[None,Some(2)])?;
    assert!(
        nulls
            .lazy()
            .select([col("y").mae(col("p"))])
            .collect()
            .is_err()
    );
    Ok(())
}

#[test]
fn undefined_scores_keep_core_nan_semantics() -> PolarsResult<()> {
    let out = df!("y"=>[1,1], "p"=>[1,2])?
        .lazy()
        .select([
            col("y").r2_score(col("p")),
            col("y").mase(col("p"), col("y"), 2),
            col("y").rmse(col("p")).alias("error"),
        ])
        .collect()?;
    for name in ["r2_score", "mase"] {
        assert!(out.column(name)?.f64()?.get(0).unwrap().is_nan());
    }
    assert_eq!(out.column("error")?.f64()?.get(0), Some(0.5_f64.sqrt()));
    Ok(())
}

#[test]
fn empty_and_chunked_inputs_keep_the_scalar_schema() -> PolarsResult<()> {
    let mut data = panel()?;
    let empty = data.head(Some(0)).lazy().select(scores()).collect()?;
    assert_eq!(empty.shape(), (1, 11));
    for col in empty.materialized_column_iter() {
        assert!(col.f64()?.get(0).unwrap().is_nan());
    }

    data.vstack_mut(&panel()?)?;
    assert!(data.column("y")?.i32()?.chunks().len() > 1);
    let out = data.clone().lazy().select(scores()).collect()?;
    check_scores(&data, &out, 0)
}

#[test]
fn percentages_quantile_endpoints_and_overflow_are_preserved() -> PolarsResult<()> {
    let out = df!("y"=>[0., f64::MAX], "p"=>[0., -f64::MAX])?
        .lazy()
        .select([col("y").smape(col("p"))])
        .collect()?;
    assert_eq!(out.column("smape")?.f64()?.get(0), Some(100.0));
    let out = df!("y"=>[5, 7], "p"=>[7, 3])?
        .lazy()
        .select([
            col("y").pinball_loss(col("p"), 0.).alias("q0"),
            col("y").pinball_loss(col("p"), 1.).alias("q1"),
        ])
        .collect()?;
    assert_eq!(out.column("q0")?.f64()?.get(0), Some(1.0));
    assert_eq!(out.column("q1")?.f64()?.get(0), Some(2.0));
    Ok(())
}
