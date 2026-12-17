//! Group-level panel, distance and validation kernels.
use super::*;
use gannet::{models::clustering as cluster, stats};

#[derive(Deserialize)]
struct Panel {
    op: String,
    offsets: Option<Vec<usize>>,
    features: Option<Vec<String>>,
    k: Option<usize>,
    seed: Option<u64>,
    metric: Option<String>,
    gamma: Option<f64>,
    window: Option<usize>,
    weights: Option<Vec<f64>>,
    init: Option<Vec<f64>>,
    train: Option<usize>,
    horizon: Option<usize>,
    step: Option<usize>,
    gap: Option<usize>,
    model: Option<core::ModelSpec>,
    lags: Option<usize>,
    lag: Option<core::LagSpec>,
    method: Option<String>,
    penalty: Option<f64>,
}
fn list_field(fields: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        fields[0].name().clone(),
        DataType::List(Box::new(DataType::Float64)),
    ))
}
fn lists(name: PlSmallStr, rows: Vec<Vec<f64>>) -> Series {
    if rows.is_empty() {
        return Series::new_empty(name, &DataType::List(Box::new(DataType::Float64)));
    }
    let rows: Vec<_> = rows
        .into_iter()
        .map(|row| Series::new(PlSmallStr::EMPTY, row))
        .collect();
    Series::new(name, rows)
}
fn err(e: impl std::fmt::Display) -> PolarsError {
    compute_error(e.to_string())
}
fn labels(col: &Series) -> PolarsResult<Vec<usize>> {
    let col = col.strict_cast(&DataType::UInt32)?;
    polars_ensure!(col.null_count()==0,ComputeError:"labels cannot contain nulls");
    Ok(col.u32()?.into_no_null_iter().map(|v| v as usize).collect())
}

#[polars_expr(output_type_func=list_field)]
fn panel_matrix(inputs: &[Series], kwargs: Panel) -> PolarsResult<Series> {
    let name = inputs[0].name().clone();
    let rows = match kwargs.op.as_str() {
        "lag_matrix" => {
            let y = Values::strict(&inputs[0])?;
            let m = gannet::transforms::features::lag_matrix(
                &y,
                kwargs.offsets.as_deref().unwrap_or_default(),
            )
            .map_err(err)?;
            m.target
                .iter()
                .enumerate()
                .map(|(i, &value)| {
                    std::iter::once(value)
                        .chain(m.columns.iter().map(|col| col[i]))
                        .collect()
                })
                .collect()
        }
        "catch22_batch" => {
            use gannet::transforms::features::catch22::{Feature, catch22_batch, features_batch};
            let rows = list_rows(&inputs[0])?;
            if let Some(names) = kwargs.features {
                let selected = names
                    .iter()
                    .map(|name| {
                        Feature::from_name(name)
                            .ok_or_else(|| err(format!("unknown feature {name}")))
                    })
                    .collect::<PolarsResult<Vec<_>>>()?;
                features_batch(&rows, &selected)
            } else {
                catch22_batch(&rows)
                    .into_iter()
                    .map(|row| row.to_vec())
                    .collect()
            }
        }
        "expanding" | "sliding" => {
            let splits = core::splits(
                inputs[0].len(),
                kwargs.train.unwrap_or(0),
                kwargs.horizon.unwrap_or(0),
                kwargs.step,
                kwargs.gap.unwrap_or(0),
                &kwargs.op,
            )
            .map_err(err)?;
            splits
                .iter()
                .map(|s| {
                    vec![
                        s.train.start as f64,
                        s.train.end as f64,
                        s.test.start as f64,
                        s.test.end as f64,
                    ]
                })
                .collect()
        }
        "pairwise" | "cross" => {
            let x = list_rows(&inputs[0])?;
            let metric = core::distance_metric(
                kwargs.metric.as_deref().unwrap_or("euclidean"),
                kwargs.window,
                kwargs.gamma.unwrap_or(1.),
            )
            .map_err(err)?;
            if kwargs.op == "cross" {
                stats::cross_distances(&x, &list_rows(&inputs[1])?, metric).map_err(err)?
            } else {
                stats::pairwise_distances(&x, metric).map_err(err)?
            }
        }
        _ => polars_bail!(ComputeError:"unknown matrix operation"),
    };
    Ok(lists(name, rows))
}

#[polars_expr(output_type=Float64)]
fn panel_vector(inputs: &[Series], kwargs: Panel) -> PolarsResult<Series> {
    let name = inputs[0].name().clone();
    let k = kwargs.k.unwrap_or(2);
    let opts = cluster::BarycenterOpts::new();
    let values = match kwargs.op.as_str() {
        "euclidean_barycenter" => {
            cluster::euclidean_barycenter(&list_rows(&inputs[0])?).map_err(err)?
        }
        "shape_extraction" => {
            cluster::shape_extraction(&list_rows(&inputs[0])?, None).map_err(err)?
        }
        "dba" | "soft_dtw_barycenter" => {
            let x = list_rows(&inputs[0])?;
            let gamma = kwargs.gamma.unwrap_or(1.);
            let weights = kwargs.weights.as_deref();
            match (kwargs.op.as_str(), kwargs.init) {
                ("dba", Some(init)) => cluster::dba_with_init(&x, &init, weights, opts),
                ("dba", None) => cluster::dba(&x, opts),
                (_, Some(init)) => {
                    cluster::soft_dtw_barycenter_with_init(&x, &init, weights, gamma, opts)
                }
                (_, None) => cluster::soft_dtw_barycenter(&x, gamma, opts),
            }
            .map_err(err)?
        }
        "kmeans_predict" => {
            let metric = core::distance_metric(
                kwargs.metric.as_deref().unwrap_or("euclidean"),
                kwargs.window,
                kwargs.gamma.unwrap_or(1.),
            )
            .map_err(err)?;
            let opts = cluster::KMeansOpts::new(k)
                .with_seed(kwargs.seed.unwrap_or(0))
                .with_metric(metric);
            let fit = cluster::kmeans(&list_rows(&inputs[0])?, opts).map_err(err)?;
            fit.predict(&list_rows(&inputs[1])?)
                .map_err(err)?
                .into_iter()
                .map(|x| x as f64)
                .collect()
        }
        "kmedoids_precomputed" => {
            cluster::kmedoids_precomputed(&list_rows(&inputs[0])?, cluster::KMedoidsOpts::new(k))
                .map_err(err)?
                .labels
                .into_iter()
                .map(|x| x as f64)
                .collect()
        }
        "silhouette_score" => vec![
            cluster::silhouette_score(&list_rows(&inputs[0])?, &labels(&inputs[1])?)
                .map_err(err)?,
        ],
        "silhouette_samples" => {
            cluster::silhouette_samples(&list_rows(&inputs[0])?, &labels(&inputs[1])?)
                .map_err(err)?
        }
        "adjusted_rand_index" => vec![
            cluster::adjusted_rand_index(&labels(&inputs[0])?, &labels(&inputs[1])?)
                .map_err(err)?,
        ],
        "arima_ljung_box" => {
            let y = Values::strict(&inputs[0])?;
            let fit = kwargs
                .model
                .ok_or_else(|| err("missing model"))?
                .fit(&y)
                .map_err(err)?;
            let core::Fit::Arima(f) = fit else {
                polars_bail!(ComputeError:"expected ARIMA")
            };
            let lb = f.ljung_box(kwargs.lags.unwrap_or(10));
            vec![lb.q, lb.p_value, lb.df as f64]
        }
        "regression_fitted" | "regression_residuals" | "lag_backtest" => {
            let data = inputs
                .iter()
                .map(Values::strict)
                .collect::<PolarsResult<Vec<_>>>()?;
            let columns: Vec<&[f64]> = data[1..].iter().map(|c| &**c).collect();
            let y = &data[0];
            if kwargs.op == "lag_backtest" {
                let lag = kwargs.lag.ok_or_else(|| err("missing lag terms"))?;
                let folds = core::splits(
                    y.len(),
                    kwargs.train.unwrap_or(0),
                    kwargs.horizon.unwrap_or(0),
                    kwargs.step,
                    kwargs.gap.unwrap_or(0),
                    "expanding",
                )
                .map_err(err)?;
                polars_ensure!(columns.iter().all(|x|x.len()==y.len()),ShapeMismatch:"predictor length must match target");
                let mut scores = Vec::new();
                for fold in folds {
                    let training: Vec<_> = columns.iter().map(|x| &x[fold.train.clone()]).collect();
                    let future: Vec<_> = columns
                        .iter()
                        .map(|x| &x[fold.train.end..fold.test.end])
                        .collect();
                    let fit = core::lag_regression(&y[fold.train.clone()], &training, &lag)
                        .map_err(err)?;
                    let pred =
                        core::lag_forecast(&fit, &future, fold.test.end - fold.train.end, 95.)
                            .map_err(err)?;
                    scores.push(gannet::metrics::mae(
                        &y[fold.test.clone()],
                        &pred.mean[fold.test.start - fold.train.end..],
                    ));
                }
                scores
            } else {
                let fit = core::regression(
                    y,
                    &columns,
                    kwargs.method.as_deref().unwrap_or("ols"),
                    kwargs.penalty.unwrap_or(0.),
                    true,
                )
                .map_err(err)?;
                if kwargs.op == "regression_fitted" {
                    fit.fitted
                } else {
                    fit.residuals
                }
            }
        }
        "dtw_path" | "sbd_with_shift" => {
            let a = Values::strict(&inputs[0])?;
            let b = Values::strict(&inputs[1])?;
            if kwargs.op == "dtw_path" {
                let (cost, path) = stats::dtw_path(&a, &b, kwargs.window).map_err(err)?;
                std::iter::once(cost)
                    .chain(path.into_iter().flat_map(|(i, j)| [i as f64, j as f64]))
                    .collect()
            } else {
                let (cost, shift) = stats::sbd_with_shift(&a, &b).map_err(err)?;
                vec![cost, shift as f64]
            }
        }
        _ => polars_bail!(ComputeError:"unknown panel operation"),
    };
    Ok(Series::new(name, values))
}
