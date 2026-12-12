//! Print the catch22 features of a few fixed series as raw bits, one
//! `series feature bits` line each.
//!
//! CI runs this on every platform and compares the output, to see
//! where platforms disagree. The series are built from integers alone,
//! so every platform starts from the same input. Three of them are
//! exactly regular, which is where ties in the two `SC_FluctAnal`
//! features can break differently.
//!
//! Run with:
//!
//!   cargo run --release --example catch22_fingerprint

use gannet::transforms::features::catch22::{catch22, CATCH22_NAMES};

/// A uniform draw in [0, 1) from a fixed stream.
fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

fn main() {
    let mut state = 2024u64;
    let noise: Vec<f64> = (0..1000).map(|_| uniform(&mut state) - 0.5).collect();
    let mut level = 0.0;
    let walk: Vec<f64> = noise
        .iter()
        .map(|e| {
            level += e;
            level
        })
        .collect();
    let mut prev = 0.0;
    let ar1: Vec<f64> = noise
        .iter()
        .map(|e| {
            prev = 0.75 * prev + e;
            prev
        })
        .collect();
    let ramp: Vec<f64> = (0..1000).map(|t| t as f64).collect();
    let sawtooth: Vec<f64> = (0..1000).map(|t| (t % 12) as f64).collect();
    let square: Vec<f64> = (0..1000).map(|t| ((t / 25) % 2) as f64).collect();
    let short: Vec<f64> = noise[..97].to_vec();

    for (name, y) in [
        ("noise", &noise),
        ("walk", &walk),
        ("ar1", &ar1),
        ("short", &short),
        ("ramp", &ramp),
        ("sawtooth", &sawtooth),
        ("square", &square),
    ] {
        for (feature, value) in CATCH22_NAMES.iter().zip(catch22(y)) {
            println!("{name} {feature} {:016x} {value:e}", value.to_bits());
        }
    }
}
