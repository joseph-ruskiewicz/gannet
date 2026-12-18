use gannet::{LoessError, loess, loess_timed, loess_timed_at};

#[test]
fn timed_polynomial_and_units() {
    let t = [0., 0.2, 1., 4., 4.5, 7., 10.];
    let y = t.map(|v| 3.0 + 2.0 * v - v * v);
    let fit = loess_timed(&y, &t, 0.7, 2).unwrap();
    let ms = t.map(|v| 1.7e12 + 1000. * v);
    let shifted = loess_timed(&y, &ms, 0.7, 2).unwrap();
    for i in 0..t.len() {
        assert!((fit[i] - y[i]).abs() < 1e-9);
        assert!((fit[i] - shifted[i]).abs() < 1e-9);
    }
    for x in [-0.5, 2.0, 11.0] {
        let predicted = loess_timed_at(&y, &t, x, 0.7, 2).unwrap();
        assert!((predicted - (3. + 2. * x - x * x)).abs() < 1e-8);
    }
}

#[test]
fn timed_neighbors_and_regular_grid() {
    let y = [1., 2., 5., 9., 10., 12.];
    let t = [0., 1., 2., 3., 4., 5.];
    for degree in 0..=2 {
        let regular = loess(&y, 0.6, degree).unwrap();
        let timed = loess_timed(&y, &t, 0.6, degree).unwrap();
        for (a, b) in regular.iter().zip(timed) {
            assert!((a - b).abs() < 1e-10);
        }
    }
    let t = [0., 1., 2., 100., 101., 102.];
    let y = [0., 0., 0., 10., 10., 10.];
    assert_eq!(loess_timed(&y, &t, 0.5, 1).unwrap()[2], 0.);
    assert!(loess(&y, 0.5, 1).unwrap()[2] > 0.);
    assert_eq!(loess_timed(&[3.], &[99.], 1., 2).unwrap(), [3.]);
}

#[test]
fn invalid_times() {
    for t in [[0., 0.], [2., 1.], [0., f64::NAN], [f64::NEG_INFINITY, 1.]] {
        assert_eq!(
            loess_timed(&[1., 2.], &t, 1., 1),
            Err(LoessError::InvalidTimestamps)
        );
    }
    assert_eq!(
        loess_timed(&[1.], &[], 1., 1),
        Err(LoessError::LengthMismatch)
    );
    assert!(loess_timed_at(&[1.], &[0.], f64::NAN, 1., 1).is_err());
}

#[cfg(feature = "datasets")]
#[test]
fn timed_sources() {
    use gannet::datasets::*;
    for (d, n) in [
        (old_faithful(), 272),
        (bike_sharing_hourly(), 17379),
        (online_retail(), 19052),
        (co2_observed(), 465),
    ] {
        assert_eq!(d.timestamps.len(), n);
        assert_eq!(d.values.len(), n);
        assert_eq!(d.timestamps[0], 0.);
        assert!(d.timestamps.windows(2).all(|w| w[1] > w[0]));
        assert!(d.values.iter().all(|x| x.is_finite()));
    }
    assert_eq!(&old_faithful().timestamps[..3], &[0., 79., 133.]);
    assert_eq!(&co2_observed().timestamps[60..62], &[60., 64.]);
    assert_eq!(co2_observed().values[61], co2().values[64]);
    let s = irregular_sampling(120, 7).unwrap();
    assert_eq!(s, irregular_sampling(120, 7).unwrap());
    assert_ne!(s, irregular_sampling(120, 8).unwrap());
    assert!(irregular_sampling(0, 7).is_err());
    let fit = loess_timed(&s.values, &s.timestamps, 0.09, 2).unwrap();
    let truth = s.truth.unwrap();
    assert!(gannet::metrics::rmse(&truth, &fit) < gannet::metrics::rmse(&truth, &s.values));
}
