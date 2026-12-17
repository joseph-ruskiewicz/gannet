#![cfg(feature = "models")]
use gannet::*;

#[test]
fn spike_and_mean_shifts() {
    let y = [1., 1., 1., 20., 1., 1., 1.];
    assert_eq!(
        detect_anomalies(&y, AnomalyMethod::Hampel(5), 3.).unwrap(),
        [false, false, false, true, false, false, false]
    );
    let y = [0., 0., 0., 10., 10., 10., 0., 0., 0.];
    for method in [ChangeMethod::Pelt, ChangeMethod::Binary] {
        assert_eq!(change_points(&y, method, 5., 3).unwrap(), [3, 6]);
    }
}

#[test]
fn seasonal_ets_and_direct() {
    let y: Vec<_> = (0..48).map(|i| [1., 5., 2., 10.][i % 4]).collect();
    let m = auto_ets(&y, 4).unwrap();
    assert_eq!(m.period, 4);
    assert!(m.aicc.is_finite());
    for (p, a) in m.forecast(4).iter().zip(&y) {
        assert!((p - a).abs() < 1e-6);
    }
    let y: Vec<_> = (0..24).map(f64::from).collect();
    for strategy in [Strategy::Direct, Strategy::MultiOutput] {
        let m = multi_step(&y, &[1], 3, strategy, 0.).unwrap();
        for (p, a) in m.forecast(3).iter().zip(24..27) {
            assert!((p - f64::from(a)).abs() < 1e-8);
        }
        assert!(m.try_forecast(4, &[]).is_err());
    }
}

#[test]
fn warped_neighbor_wins() {
    let m = DtwKnn::fit(&[&[1., 2., 3.], &[3., 2., 1.]], &[7, 9], 1, None, false).unwrap();
    assert_eq!(m.predict(&[1., 1., 2., 3.]).unwrap(), 7);
}
