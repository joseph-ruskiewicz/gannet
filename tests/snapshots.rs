#![cfg(feature = "serde")]

use gannet::StandardScaler;

#[test]
fn scaler_snapshot_preserves_training_statistics() {
    let fit = StandardScaler::fit(&[1., 2., 3.]);
    let snapshot = serde_json::to_vec(&fit).unwrap();
    let restored: StandardScaler = serde_json::from_slice(&snapshot).unwrap();
    assert_eq!(restored.transform(&[2., 4.]), [0., 2.]);
}

#[cfg(feature = "models")]
#[test]
fn forecasting_snapshots_support_owned_deserialization() {
    fn assert_snapshot<T: serde::Serialize + serde::de::DeserializeOwned>() {}
    assert_snapshot::<gannet::LagRegressionFit>();
    assert_snapshot::<gannet::ArimaFit>();
}
