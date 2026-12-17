//! Shared NumPy and Polars workflow specifications.
use super::*;
use gannet::models::workflow::{Aggregation, Pipeline, WorkflowFit, compare_models};

#[derive(Debug, Clone, Deserialize)]
pub struct Cv {
    initial_train: usize,
    horizon: usize,
    step: Option<usize>,
    gap: usize,
    window: String,
}

impl Cv {
    fn folds(&self, n: usize) -> Result<Vec<Split>, String> {
        splits(
            n,
            self.initial_train,
            self.horizon,
            self.step,
            self.gap,
            &self.window,
        )
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Workflow {
    Pipeline {
        transforms: Vec<TransformSpec>,
        inner: Box<ModelSpec>,
    },
    Ensemble {
        models: Vec<ModelSpec>,
        method: String,
        weights: Vec<f64>,
        cv: Option<Cv>,
    },
    Search {
        models: Vec<ModelSpec>,
        metrics: Vec<MetricSpec>,
        cv: Cv,
    },
    Conformal {
        inner: Box<ModelSpec>,
        cv: Cv,
    },
}

pub type Trained = WorkflowFit<Fit>;

pub trait TrainedDetails {
    fn schema(&self) -> Schema;
    fn values(&self) -> Vec<Value>;
    fn fitted(&self, n: usize) -> Vec<f64>;
}

fn ensemble_schema() -> Schema {
    vec![("weights", Kind::Floats)]
}
fn search_schema() -> Schema {
    vec![
        ("best_index", Kind::Int),
        ("ranking", Kind::Ints),
        ("scores", Kind::Floats),
    ]
}
fn calibration_schema() -> Schema {
    vec![("calibration_folds", Kind::Int)]
}

impl Workflow {
    pub fn point_only(&self) -> bool {
        match self {
            Self::Pipeline { transforms, inner } => {
                inner.point_only()
                    || transforms
                        .iter()
                        .any(|t| matches!(t.op.as_str(), "difference" | "seasonal_difference"))
            }
            Self::Ensemble { .. } => true,
            Self::Search { models, .. } => models.iter().any(ModelSpec::point_only),
            Self::Conformal { .. } => false,
        }
    }

    pub fn schema(&self) -> Result<Schema, String> {
        Ok(match self {
            Self::Pipeline { inner, .. } => inner.fit_schema()?,
            Self::Ensemble { .. } => ensemble_schema(),
            Self::Search { .. } => search_schema(),
            Self::Conformal { .. } => calibration_schema(),
        })
    }

    pub fn fit(&self, y: &[f64]) -> Result<Trained, String> {
        Ok(match self {
            Self::Pipeline { transforms, inner } => {
                let mut pipeline = Pipeline::new(y);
                for t in transforms {
                    pipeline = pipeline.then(|x| Fitted::fit(t, x))?;
                }
                let model = inner.fit(pipeline.series())?;
                Trained::Pipeline(pipeline, model)
            }
            Self::Ensemble {
                models,
                method,
                weights,
                cv,
            } => {
                let rule = match method.as_str() {
                    "mean" => Aggregation::Mean(weights.clone()),
                    "median" => Aggregation::Median,
                    "inverse_error" => {
                        let folds = cv
                            .as_ref()
                            .ok_or("inverse_error needs cross-validation")?
                            .folds(y.len())?;
                        let losses = models
                            .iter()
                            .map(|m| {
                                Ok(backtest(y, m, folds.clone(), None)?
                                    .mean_score(gannet::metrics::mae))
                            })
                            .collect::<Result<Vec<_>, String>>()?;
                        Aggregation::inverse_error(&losses)?
                    }
                    _ => return Err(format!("unknown ensemble method {method}")),
                };
                rule.weights(models.len())?;
                Trained::Ensemble(
                    rule,
                    models.iter().map(|m| m.fit(y)).collect::<Result<_, _>>()?,
                )
            }
            Self::Search {
                models,
                metrics,
                cv,
            } => {
                let maximize = metrics.first().ok_or("need a ranking metric")?.metric == "r2_score";
                let result = compare_models(
                    y,
                    &cv.folds(y.len())?,
                    models,
                    ModelSpec::fit,
                    |train, fold| {
                        metrics
                            .iter()
                            .map(|m| {
                                let mut columns =
                                    vec![fold.actual.as_slice(), fold.forecast.as_slice()];
                                if matches!(m.metric.as_str(), "mase" | "rmsse") {
                                    columns.push(train);
                                }
                                metric(m, &columns)
                            })
                            .collect()
                    },
                    maximize,
                )?;
                Trained::Search(result)
            }
            Self::Conformal { inner, cv } => {
                let bt = backtest(y, inner, cv.folds(y.len())?, None)?;
                Trained::conformal(&bt, inner.fit(y)?)?
            }
        })
    }
}

impl TrainedDetails for Trained {
    fn schema(&self) -> Schema {
        match self {
            Self::Pipeline(_, model) => model.schema(),
            Self::Ensemble(..) => ensemble_schema(),
            Self::Search(_) => search_schema(),
            Self::Conformal(..) => calibration_schema(),
        }
    }

    fn values(&self) -> Vec<Value> {
        use Value::*;
        match self {
            Self::Pipeline(_, model) => model.values(),
            Self::Ensemble(rule, models) => vec![Floats(
                rule.weights(models.len()).expect("validated weights"),
            )],
            Self::Search(r) => vec![
                Int(r.ranking[0]),
                Ints(r.ranking.clone()),
                Floats(r.scores.concat()),
            ],
            Self::Conformal(cal, _) => vec![Int(cal.folds())],
        }
    }

    fn fitted(&self, n: usize) -> Vec<f64> {
        match self {
            Self::Pipeline(p, m) => p
                .inverse_fitted(m.fitted(p.series().len()))
                .unwrap_or_else(|_| vec![f64::NAN; n]),
            Self::Ensemble(rule, models) => rule
                .combine(&models.iter().map(|m| m.fitted(n)).collect::<Vec<_>>())
                .expect("aligned fits"),
            Self::Search(r) => r.best.fitted(n),
            Self::Conformal(_, m) => m.fitted(n),
        }
    }
}
