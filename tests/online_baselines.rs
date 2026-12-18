#![cfg(feature = "models")]
use gannet::models::{Baseline, OnlineBaseline, seasonal_naive};
#[test]
fn rotated_seasons_match_batch() {
    let mut m = OnlineBaseline::new(Baseline::SeasonalNaive { period: 3 }).unwrap();
    let y = [1., 4., 8., 2., 7., 3., 0., 3.];
    for (i, &v) in y.iter().enumerate() {
        m.update(v).unwrap();
        if i < 3 {
            assert!(m.forecast(4, 0.05).is_err());
            continue;
        }
        let f = m.forecast(5, 0.05).unwrap();
        let b = seasonal_naive(&y[..=i], 3)
            .unwrap()
            .forecast_with_intervals(5, 0.05);
        assert_eq!(f.mean, b.mean);
        assert_eq!(f.upper, b.upper);
    }
    assert!(m.update(f64::NAN).is_err());
    assert_eq!(m.count(), 8);
}
