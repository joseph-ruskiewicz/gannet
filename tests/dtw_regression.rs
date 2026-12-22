#![cfg(feature = "models")]
use gannet::DtwKnnRegressor;

#[test]
fn regression_uses_the_k_closest_series() {
    let rows: &[&[f64]] = &[&[0.], &[3.], &[10.]];
    let m = DtwKnnRegressor::fit(rows, &[1., 7., 20.], 2, None, true).unwrap();
    assert!((m.predict(&[1.]).unwrap() - 3.).abs() < 1e-12);
    assert_eq!(m.predict(&[3., 3.]).unwrap(), 7.);
    assert!(m.predict(&[]).is_err());
    assert!(DtwKnnRegressor::fit(rows, &[1., f64::NAN, 3.], 1, None, false).is_err());
    assert!(DtwKnnRegressor::fit(rows, &[1.], 1, None, false).is_err());
}
