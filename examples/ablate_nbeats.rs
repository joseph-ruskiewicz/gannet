//! Compare generic N-BEATS options. See benchmarks/neural/ABLATION.md.
use gannet::{
    datasets,
    metrics::{mae, rmse},
    models::neural::{NBeatsOptions, NeuralConfig},
};
use rayon::prelude::*;

fn main() {
    let masks: Vec<u8> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().expect("expected mask 0..15"))
        .collect();
    let (series, masks) = if masks.is_empty() {
        (
            vec![datasets::air_passengers(), datasets::a10(), datasets::co2()],
            (0..16).collect(),
        )
    } else {
        (
            vec![
                datasets::elecequip(),
                datasets::ausbeer(),
                datasets::sunspots(),
                datasets::bike_sharing(),
            ],
            masks,
        )
    };
    println!("series,mask,seed,rmse,mae");
    for mask in masks {
        assert!(mask < 16);
        let options = NBeatsOptions {
            last_value: mask & 1 != 0,
            reverse: mask & 2 != 0,
            linear_first: mask & 4 != 0,
            random_bias: mask & 8 != 0,
        };
        for data in &series {
            let rows: Vec<_> = (42..=46)
                .into_par_iter()
                .map(|seed| {
                    let cfg = NeuralConfig {
                        seed,
                        ..NeuralConfig::new(36, 12)
                    };
                    let y = &data.values;
                    let mut predictions = Vec::new();
                    let start = y.len() - 36;
                    for end in (start..y.len()).step_by(12) {
                        let train = &y[..end];
                        let fit = cfg.fit_nbeats(train, 2, 32, options).unwrap();
                        predictions.extend(fit.forecast(train).unwrap());
                    }
                    let actual = &y[start..];
                    format!(
                        "{},{mask},{seed},{},{}",
                        data.name,
                        rmse(actual, &predictions),
                        mae(actual, &predictions)
                    )
                })
                .collect();
            for row in rows {
                println!("{row}");
            }
        }
    }
}
