//! Compile this same probe against both release libraries. See README.md.
use gannet::metrics::{coverage, r2_score, smape};
use gannet::splitters::SlidingWindowSplit;
use gannet::stats::{acf_confint, rfft, rolling_var};
use gannet::{backtest_with_intervals, naive, standardize};
use std::hint::black_box;
use std::time::Instant;

fn series(n: usize, mut seed: u64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            seed = (seed * 1103515245 + 12345) % 2147483648;
            seed as f64 / 2147483648.0 - 0.5
        })
        .collect()
}

fn time<T>(name: &str, batch: usize, mut f: impl FnMut() -> T) {
    black_box(f());
    let mut samples = [0.0; 31];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..batch {
            black_box(f());
        }
        *sample = start.elapsed().as_secs_f64() * 1e6 / batch as f64;
    }
    samples.sort_by(f64::total_cmp);
    println!("{name} {}", samples[samples.len() / 2]);
}

fn main() {
    let check = std::env::args().nth(1).as_deref() == Some("check");
    let n = if check { 1025 } else { 1_000_000 };
    let a = series(n, 11);
    let b = series(n, 12);
    let lo: Vec<_> = b.iter().map(|v| v - 0.4).collect();
    let hi: Vec<_> = b.iter().map(|v| v + 0.4).collect();
    let cv = SlidingWindowSplit::new(256, 12).with_gap(3);
    let fit = naive(&a).unwrap();
    if check {
        println!("r2 {}", r2_score(&a, &b));
        println!("smape {}", smape(&a, &b));
        println!("coverage {}", coverage(&a, &lo, &hi));
        println!("rolling {:?}", &rolling_var(&a, 32, 1)[31..]);
        println!("standardize {:?}", standardize(&a));
        let bins = rfft(&a);
        println!(
            "fft {:?}",
            bins.iter().flat_map(|z| [z.re, z.im]).collect::<Vec<_>>()
        );
        println!(
            "acf {:?}",
            acf_confint(&a, 24, 0.05)
                .iter()
                .flat_map(|&(l, u)| [l, u])
                .collect::<Vec<_>>()
        );
        for alpha in [0.05, 1e-18] {
            let f = fit.forecast_with_intervals(24, alpha);
            println!("interval_{alpha:e} {:?}", [f.lower, f.upper].concat());
        }
        let bt = backtest_with_intervals(&a, cv.split_iter(n), 0.05, naive).unwrap();
        println!(
            "backtest {:?}",
            bt.folds
                .iter()
                .flat_map(|f| &f.forecast)
                .collect::<Vec<_>>()
        );
        println!("constant_r2 {}", r2_score(&[0.1; 3], &[0.1; 3]));
        println!("large_smape {}", smape(&[1e308], &[9e307]));
        println!("large_coverage {}", coverage(&[1e308], &[1e308], &[1e308]));
        return;
    }
    time("r2", 1, || r2_score(&a, &b));
    time("smape", 1, || smape(&a, &b));
    time("coverage", 1, || coverage(&a, &lo, &hi));
    time("rolling", 1, || rolling_var(&a, 32, 1));
    time("standardize", 1, || standardize(&a));
    time("fft", 4, || rfft(&a[..16384]));
    time("interval", 500, || fit.forecast_with_intervals(24, 0.05));
    time("backtest", 1, || {
        backtest_with_intervals(&a[..10000], cv.split_iter(10000), 0.05, naive).unwrap()
    });
}
