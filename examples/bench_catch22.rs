//! Benchmark gannet catch22 / catch24 on synthetic Gaussian data and print
//! the median wall-clock time per call. Pair with
//! `tests/golden/bench_catch22_pycatch22.py` for parity.
//!
//! Run with:
//!   cargo run --release --example bench_catch22              # single series
//!   cargo run --release --example bench_catch22 -- batch     # many series
//!   cargo run --release --example bench_catch22 -- features  # one feature at a time
//!   cargo run --release --example bench_catch22 -- all

use gannet::transforms::features::catch22::{
    catch22, catch22_batch, catch24, catch24_batch, Catch22, Feature, Workspace,
};
use std::hint::black_box;
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn normal(&mut self) -> f64 {
        let u1 = (self.next_u64() as f64 / u64::MAX as f64).max(1e-300);
        let u2 = self.next_u64() as f64 / u64::MAX as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn gaussian(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.normal()).collect()
}

/// Median seconds per call over `iters` calls, after one warm-up call.
fn time_iters<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    f();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let start = Instant::now();
        f();
        samples.push(start.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

const SINGLE: [(usize, usize); 6] = [
    (200, 2_000),
    (1_000, 500),
    (5_000, 100),
    (20_000, 30),
    (50_000, 15),
    (100_000, 9),
];

fn single() {
    println!("\nOne series: catch22, catch24, and a reused workspace on one thread\n");
    println!(
        "{:>8}  {:>12}  {:>12}  {:>14}",
        "n", "catch22 ms", "catch24 ms", "workspace ms"
    );
    println!("{}", "-".repeat(52));
    let mut ws = Workspace::new();
    for &(n, iters) in &SINGLE {
        let y = gaussian(n, 0xCAFEBABE);
        let t22 = time_iters(iters, || {
            black_box(catch22(black_box(&y)));
        });
        let t24 = time_iters(iters, || {
            black_box(catch24(black_box(&y)));
        });
        let tws = time_iters(iters, || {
            black_box(Catch22::with_workspace(black_box(&y), &mut ws).catch24());
        });
        println!(
            "{:>8}  {:>12.4}  {:>12.4}  {:>14.4}",
            n,
            t22 * 1e3,
            t24 * 1e3,
            tws * 1e3
        );
    }
}

fn batch() {
    println!("\nMany series: a loop of catch22 calls, catch22_batch, and catch24_batch\n");
    println!(
        "{:>8}  {:>8}  {:>12}  {:>12}  {:>12}",
        "series", "n", "loop22 ms", "batch22 ms", "batch24 ms"
    );
    println!("{}", "-".repeat(60));
    for &(count, n, iters) in &[
        (5_000usize, 100usize, 15usize),
        (5_000, 200, 15),
        (2_000, 1_000, 11),
        (500, 5_000, 9),
        (200, 20_000, 7),
        (50, 100_000, 5),
    ] {
        let series: Vec<Vec<f64>> = (0..count)
            .map(|k| gaussian(n, 0xCAFEBABE + k as u64))
            .collect();
        let tloop = time_iters(iters.min(5), || {
            for y in &series {
                black_box(catch22(black_box(y)));
            }
        });
        let t22 = time_iters(iters, || {
            black_box(catch22_batch(black_box(&series)));
        });
        let t24 = time_iters(iters, || {
            black_box(catch24_batch(black_box(&series)));
        });
        println!(
            "{:>8}  {:>8}  {:>12.2}  {:>12.2}  {:>12.2}",
            count,
            n,
            tloop * 1e3,
            t22 * 1e3,
            t24 * 1e3
        );
    }
}

/// Each feature alone on a freshly loaded series, so its time includes
/// whatever shared work it needs.
fn features() {
    let sizes = [
        (200usize, 2_000usize),
        (2_000, 300),
        (20_000, 40),
        (100_000, 9),
    ];
    println!("\nOne feature at a time, single thread, microseconds\n");
    print!("{:<46}", "feature");
    for &(n, _) in &sizes {
        print!("  {:>10}", format!("n={n}"));
    }
    println!();
    println!("{}", "-".repeat(46 + 12 * sizes.len()));
    let inputs: Vec<Vec<f64>> = sizes
        .iter()
        .map(|&(n, _)| gaussian(n, 0xCAFEBABE))
        .collect();
    let mut ws = Workspace::new();
    let mut totals = vec![0.0f64; sizes.len()];
    for feature in Feature::CATCH24 {
        print!("{:<46}", feature.name());
        for (k, (&(_, iters), y)) in sizes.iter().zip(&inputs).enumerate() {
            let t = time_iters(iters, || {
                black_box(Catch22::with_workspace(black_box(y), &mut ws).feature(feature));
            });
            totals[k] += t;
            print!("  {:>10.2}", t * 1e6);
        }
        println!();
    }
    print!("{:<46}", "sum (shared work counted once per feature)");
    for t in &totals {
        print!("  {:>10.2}", t * 1e6);
    }
    println!();
    print!("{:<46}", "full panel");
    for (&(_, iters), y) in sizes.iter().zip(&inputs) {
        let t = time_iters(iters, || {
            black_box(Catch22::with_workspace(black_box(y), &mut ws).catch24());
        });
        print!("  {:>10.2}", t * 1e6);
    }
    println!();
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "single".into());
    match mode.as_str() {
        "single" => single(),
        "batch" => batch(),
        "features" => features(),
        "all" => {
            single();
            batch();
            features();
        }
        other => {
            eprintln!("unknown mode {other:?}: expected single, batch, features, or all");
            std::process::exit(2);
        }
    }
}
