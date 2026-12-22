//! Emit matched rolling forecasts as JSON lines for benchmarks/neural/compare.py.
use gannet::{
    AutoHoltWintersOpts, ThetaOpts, auto_holt_winters, datasets,
    models::neural::{Architecture, NeuralConfig},
    seasonal_naive, theta,
};
use serde_json::json;
use std::time::Instant;

fn main() {
    let seeds: Vec<u32> = std::env::args()
        .skip(1)
        .map(|arg| arg.parse().expect("expected unsigned integer seeds"))
        .collect();
    if seeds.is_empty() {
        benchmark(42);
    } else {
        for seed in seeds {
            benchmark(seed);
        }
    }
}

fn benchmark(seed: u32) {
    let cfg = NeuralConfig {
        seed,
        ..NeuralConfig::new(36, 12)
    };
    let kernel = 13;
    let blocks = 2;
    let width = 32;
    for series in [datasets::air_passengers(), datasets::a10(), datasets::co2()] {
        for fold in (1..=3).rev() {
            let end = series.values.len() - fold * cfg.horizon;
            let train = &series.values[..end];
            let actual = &series.values[end..end + cfg.horizon];
            let mut results = Vec::new();
            let mut first_step = serde_json::Map::new();
            let mut run = |name: &str, predict: &dyn Fn() -> Vec<f64>| {
                let mut values = Vec::new();
                let mut samples = [0.; 3];
                for ms in &mut samples {
                    let start = Instant::now();
                    values = predict();
                    *ms = start.elapsed().as_secs_f64() * 1000.;
                }
                samples.sort_by(f64::total_cmp);
                let ms = samples[1];
                assert_eq!(values.len(), cfg.horizon);
                assert!(values.iter().all(|v| v.is_finite()));
                results.push(json!({"name":name,"ms":ms,"values":values}));
            };
            run("Seasonal naive", &|| {
                seasonal_naive(train, 12).unwrap().forecast(cfg.horizon)
            });
            run("Theta", &|| {
                theta(train, ThetaOpts::default().with_seasonal_periods(12))
                    .unwrap()
                    .forecast(cfg.horizon)
            });
            run("Holt-Winters", &|| {
                auto_holt_winters(
                    train,
                    AutoHoltWintersOpts::default()
                        .with_trend(true)
                        .with_seasonal_periods(12),
                )
                .unwrap()
                .forecast(cfg.horizon)
            });
            for (name, arch) in [
                ("DLinear", Architecture::DLinear { kernel }),
                ("N-BEATS", Architecture::NBeats { blocks, width }),
            ] {
                let one = NeuralConfig { epochs: 1, ..cfg };
                first_step.insert(
                    name.into(),
                    json!(one.fit(train, arch).unwrap().forecast(train).unwrap()),
                );
                let predict = || cfg.fit(train, arch).unwrap().forecast(train).unwrap();
                if fold == 3 {
                    predict();
                }
                run(name, &predict);
            }
            println!(
                "{}",
                json!({"series":series.name,"train":train,"actual":actual,"results":results,"first_step":first_step,
                "context":cfg.context,"epochs":cfg.epochs,"lr":cfg.learning_rate,"seed":cfg.seed,
                "kernel":kernel,"blocks":blocks,"width":width})
            );
        }
    }
}
