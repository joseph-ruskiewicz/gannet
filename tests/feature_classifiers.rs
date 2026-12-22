#![cfg(feature = "models")]
use gannet::MiniRocketClassifier;

fn wave(label: usize, phase: f64) -> Vec<f64> {
    (0..64)
        .map(|t| (t as f64 * label as f64 * 0.07 + phase).sin())
        .collect()
}

fn training(n: usize) -> (Vec<Vec<f64>>, Vec<usize>) {
    let labels: Vec<_> = (0..n).map(|i| [17, 3, 9][i % 3]).collect();
    let rows = labels
        .iter()
        .enumerate()
        .map(|(i, &c)| wave(c, i as f64 * 0.03))
        .collect();
    (rows, labels)
}

#[test]
fn rocket_primal_and_dual() {
    for n in [24, 96] {
        let (x, y) = training(n);
        let fit = MiniRocketClassifier::fit(&x, &y, 84, 1., 42).unwrap();
        assert_eq!(fit.classes(), &[3, 9, 17]);
        for c in [3, 9, 17] {
            let row = wave(c, 0.41);
            assert_eq!(fit.predict(&row).unwrap(), c);
            assert!((fit.predict_proba(&row).unwrap().iter().sum::<f64>() - 1.).abs() < 1e-12);
        }
        assert!(fit.predict(&[1.; 63]).is_err());
        assert!(MiniRocketClassifier::fit(&x, &y, 84, 0., 42).is_err());
    }
}

#[test]
#[cfg(feature = "catch22")]
fn forest_ragged_and_repeatable() {
    use gannet::Catch22Classifier;
    let (mut x, y) = training(36);
    x[0].truncate(42);
    let fit = Catch22Classifier::fit(&x, &y, 50, 0).unwrap();
    let again = Catch22Classifier::fit(&x, &y, 50, 0).unwrap();
    assert_eq!(fit.classes(), &[3, 9, 17]);
    for c in [3, 9, 17] {
        let row = wave(c, 0.41);
        assert_eq!(fit.predict(&row).unwrap(), c);
        let p = fit.predict_proba(&row).unwrap();
        assert_eq!(p, again.predict_proba(&row).unwrap());
        assert!((p.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    assert!(fit.predict(&[f64::NAN]).is_err());
    assert!(Catch22Classifier::fit(&x, &y, 0, 0).is_err());
    assert!(fit.predict(&[1.; 32]).is_ok());
}
