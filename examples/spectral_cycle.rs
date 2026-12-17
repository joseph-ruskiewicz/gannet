//! Recover a daily cycle from a week of hourly readings.
//! Run with cargo run --no-default-features --features spectral --example spectral_cycle

use gannet::stats::{irfft, periodogram, rfft};
use std::f64::consts::TAU;

fn main() {
    let readings: Vec<_> = (0..7 * 24)
        .map(|hour| 18.0 + 4.0 * (TAU * hour as f64 / 24.0).sin())
        .collect();

    // One sample per hour gives frequencies in cycles per hour.
    let (frequency, _) = periodogram(&readings, 1.0).peak().unwrap();
    let hours = 1.0 / frequency;
    assert!((hours - 24.0).abs() < 1e-9);
    println!("Strongest cycle lasts {hours:.1} hours");

    // The inverse needs the original length to distinguish odd and even inputs.
    let recovered = irfft(&rfft(&readings), readings.len());
    assert_eq!(recovered.len(), readings.len());
    assert!(
        readings
            .iter()
            .zip(recovered)
            .all(|(x, y)| (x - y).abs() < 1e-10)
    );
}
