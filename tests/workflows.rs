#![cfg(feature = "models")]
use gannet::{drift, metrics::mae, models::workflow::*, naive, splitters::ExpandingWindowSplit};
#[test]
fn search_refits_and_calibrates() {
    let y: Vec<_> = (0..12).map(f64::from).collect();
    let folds = ExpandingWindowSplit::new(6, 2).split(y.len());
    let result = compare_models(
        &y,
        &folds,
        &[false, true],
        |trend, train| if *trend { drift(train) } else { naive(train) }.map_err(|e| e.to_string()),
        |_, f| Ok(vec![mae(&f.actual, &f.forecast)]),
        false,
    )
    .unwrap();
    assert_eq!(result.ranking, [1, 0]);
    assert_eq!(result.scores, [vec![1.5], vec![0.]]);
    assert_eq!(result.best.forecast(2), [12., 13.]);
    let bt = gannet::backtest(&y, folds, naive).unwrap();
    assert_eq!(conformal_radii(&bt, 0.75).unwrap(), [1., 2.]);
}

#[test]
fn pipeline_extends_the_training_tail() {
    let y = [1., 3., 6., 10.];
    let p = Pipeline::new(&y)
        .then(|x| {
            Ok(Transform::Difference(
                gannet::Differencer::fit(x, 1).unwrap(),
            ))
        })
        .unwrap();
    let model = naive(p.series()).unwrap();
    assert_eq!(p.inverse_forecast(model.forecast(2)).unwrap(), [14., 18.]);
}

#[test]
fn workflows_are_backtestable_forecasters() {
    use gannet::Forecaster;
    let y: Vec<_> = (0..12).map(f64::from).collect();
    let folds = ExpandingWindowSplit::new(6, 2).split(y.len());
    let fit = |train: &[f64]| {
        let models = vec![naive(train).unwrap(), drift(train).unwrap()];
        WorkflowFit::ensemble(Aggregation::Mean(vec![]), models)
    };
    let bt = gannet::backtest(&y, folds, fit).unwrap();
    assert_eq!(bt.folds[0].forecast, [5.5, 6.]);
    let model = WorkflowFit::conformal(&bt, fit(&y).unwrap()).unwrap();
    let f = model.try_forecast_with_intervals(2, &[], 0.25).unwrap();
    assert_eq!(f.lower, [11., 11.]);
    assert_eq!(f.upper, [12., 13.]);
    assert!(model.try_forecast_with_intervals(3, &[], 0.25).is_err());
    assert!(model.try_forecast_with_intervals(2, &[], 0.05).is_err());
}

#[test]
fn grid_visits_each_combination_once_in_input_order() {
    let settings = parameter_grid(&[2, 3]).unwrap().collect::<Vec<_>>();
    assert_eq!(settings, [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]);
    assert!(parameter_grid(&[1, 0]).is_err());
    assert!(parameter_grid(&[usize::MAX, 2]).is_err());
}
