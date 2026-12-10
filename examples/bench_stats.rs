//! Time gannet's statistics, diagnostics, evaluation, and exponential
//! smoothing functions, for comparison with the Python libraries that
//! offer the same thing.
//!
//! Prints one tab-separated line per measurement: `group  op  n  ms`.
//!
//!   cargo run --release --example bench_stats > gannet.tsv
//!   python3 tests/golden/bench_stats_reference.py gannet.tsv
//!
//! The Python script builds the same series from the same generator,
//! times the reference libraries, and prints the merged table.

use std::hint::black_box;
use std::time::Instant;

use gannet::diagnostics::*;
use gannet::metrics::*;
use gannet::splitters::*;
use gannet::stats::*;
use gannet::{auto_arima, auto_holt_winters, AutoArimaOpts, AutoHoltWintersOpts};

/// Uniform noise in [-0.5, 0.5). The Python script repeats this exactly.
fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = (x * 1103515245 + 12345) % 2147483648;
            x as f64 / 2147483648.0 - 0.5
        })
        .collect()
}

fn ar1(n: usize, seed: u64) -> Vec<f64> {
    let u = noise(n, seed);
    let mut y = vec![0.0; n];
    for t in 1..n {
        y[t] = 0.6 * y[t - 1] + u[t];
    }
    y
}

fn walk(n: usize, seed: u64) -> Vec<f64> {
    let u = noise(n, seed);
    let mut y = vec![0.0; n];
    for t in 1..n {
        y[t] = y[t - 1] + u[t];
    }
    y
}

fn seasonal(n: usize, seed: u64, m: usize) -> Vec<f64> {
    let u = noise(n, seed);
    (0..n)
        .map(|t| {
            let phase = 2.0 * std::f64::consts::PI * (t % m) as f64 / m as f64;
            10.0 + 0.01 * t as f64 + 3.0 * phase.sin() + u[t]
        })
        .collect()
}

/// Median seconds per call. One warm-up call, then at least 5 timed
/// calls and at least a quarter second of them, capped at 300 calls.
/// Calls slower than two seconds are timed three times.
fn time<R>(mut f: impl FnMut() -> R) -> f64 {
    let start = Instant::now();
    black_box(f());
    let first = start.elapsed().as_secs_f64();
    let (min_iters, budget) = if first > 2.0 { (3, 0.0) } else { (5, 0.25) };
    let mut samples = Vec::new();
    let mut total = 0.0;
    while samples.len() < min_iters || (total < budget && samples.len() < 300) {
        let start = Instant::now();
        black_box(f());
        let s = start.elapsed().as_secs_f64();
        samples.push(s);
        total += s;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn report(group: &str, op: &str, n: usize, secs: f64) {
    println!("{group}\t{op}\t{n}\t{:.6}", secs * 1e3);
}

fn main() {
    // ---- stats ---------------------------------------------------------
    for n in [1_000, 10_000, 100_000, 1_000_000] {
        let y = ar1(n, 1);
        report("stats", "acf (40 lags)", n, time(|| acf(&y, 40)));
        report("stats", "pacf (40 lags)", n, time(|| pacf(&y, 40)));
    }
    for n in [1_000, 10_000, 100_000] {
        let (x, y) = (ar1(n, 1), ar1(n, 2));
        report("stats", "ccf (40 lags)", n, time(|| ccf(&x, &y, 40)));
    }
    {
        let n = 1_000_000;
        let y = ar1(n, 1);
        report("stats", "skewness", n, time(|| skewness(&y)));
        report("stats", "kurtosis", n, time(|| kurtosis(&y)));
        report(
            "stats",
            "quantiles (0.1, 0.5, 0.9)",
            n,
            time(|| quantiles(&y, &[0.1, 0.5, 0.9])),
        );
        report(
            "stats",
            "rolling_mean (window 50)",
            n,
            time(|| rolling_mean(&y, 50)),
        );
        report(
            "stats",
            "rolling_std (window 50)",
            n,
            time(|| rolling_std(&y, 50, 1)),
        );
        report(
            "stats",
            "rolling_max (window 50)",
            n,
            time(|| rolling_max(&y, 50)),
        );
        report("stats", "rfft", n, time(|| rfft(&y)));
        report(
            "stats",
            "welch (nperseg 256)",
            n,
            time(|| welch(&y, WelchOpts::new(256))),
        );
        let y = &y[..100_000];
        report(
            "stats",
            "periodogram",
            y.len(),
            time(|| periodogram(y, 1.0)),
        );
    }

    // ---- diagnostics ---------------------------------------------------
    for n in [10_000, 100_000] {
        let y = ar1(n, 1);
        report(
            "diagnostics",
            "ljung_box (20 lags)",
            n,
            time(|| ljung_box(&y, 20, 0)),
        );
    }
    for n in [1_000, 10_000, 100_000] {
        let y = walk(n, 3);
        report(
            "diagnostics",
            "adf",
            n,
            time(|| adf(&y, AdfOpts::default())),
        );
        report(
            "diagnostics",
            "kpss",
            n,
            time(|| kpss(&y, KpssRegression::Constant)),
        );
        report(
            "diagnostics",
            "phillips_perron",
            n,
            time(|| phillips_perron(&y, PhillipsPerronOpts::default())),
        );
    }
    for n in [500, 2_000] {
        let y = walk(n, 3);
        report(
            "diagnostics",
            "zivot_andrews",
            n,
            time(|| zivot_andrews(&y, ZivotAndrewsOpts::default())),
        );
    }
    {
        let y = ar1(100_000, 1);
        report(
            "diagnostics",
            "jarque_bera",
            y.len(),
            time(|| jarque_bera(&y)),
        );
        report(
            "diagnostics",
            "kolmogorov_smirnov",
            y.len(),
            time(|| kolmogorov_smirnov(&y, 0.0, 0.36)),
        );
        let y = &y[..10_000];
        report("diagnostics", "lilliefors", y.len(), time(|| lilliefors(y)));
        let y = &y[..5_000];
        report(
            "diagnostics",
            "shapiro_wilk",
            y.len(),
            time(|| shapiro_wilk(y)),
        );
        let y = &y[..1_000];
        report(
            "diagnostics",
            "kolmogorov_smirnov",
            y.len(),
            time(|| kolmogorov_smirnov(y, 0.0, 0.36)),
        );
    }
    {
        let n = 10_000;
        let e = noise(n, 4);
        let (a, b, c) = (noise(n, 5), noise(n, 6), noise(n, 7));
        let exog: [&[f64]; 3] = [&a, &b, &c];
        report(
            "diagnostics",
            "arch_lm (10 lags)",
            n,
            time(|| arch_lm(&e, Some(10))),
        );
        report(
            "diagnostics",
            "breusch_pagan (3 regressors)",
            n,
            time(|| breusch_pagan(&e, &exog, BreuschPaganForm::Koenker)),
        );
        report(
            "diagnostics",
            "white (3 regressors)",
            n,
            time(|| white(&e, &exog)),
        );
    }
    {
        let y = seasonal(12_000, 8, 12);
        report(
            "diagnostics",
            "friedman_test (period 12)",
            y.len(),
            time(|| friedman_test(&y, 12)),
        );
        report(
            "diagnostics",
            "kruskal_wallis_test (period 12)",
            y.len(),
            time(|| kruskal_wallis_test(&y, 12)),
        );
        let y = &y[..1_200];
        report(
            "diagnostics",
            "canova_hansen (period 12)",
            y.len(),
            time(|| canova_hansen(y, 12)),
        );
    }
    for n in [1_000, 10_000] {
        let (x, y) = (ar1(n, 1), ar1(n, 2));
        report(
            "diagnostics",
            "granger_causality (4 lags)",
            n,
            time(|| granger_causality(&y, &x, 4)),
        );
        let (a, b, c) = (walk(n, 3), walk(n, 9), walk(n, 10));
        report(
            "diagnostics",
            "engle_granger",
            n,
            time(|| engle_granger(&a, &[&b], EngleGrangerOpts::default())),
        );
        report(
            "diagnostics",
            "johansen (3 series)",
            n,
            time(|| johansen(&[&a, &b, &c], JohansenTrend::Constant, 1)),
        );
    }

    // ---- evaluation ----------------------------------------------------
    {
        let n = 1_000_000;
        let actual: Vec<f64> = noise(n, 11).iter().map(|v| v + 2.0).collect();
        let forecast: Vec<f64> = noise(n, 12).iter().map(|v| v + 2.0).collect();
        let train: Vec<f64> = noise(n, 13).iter().map(|v| v + 2.0).collect();
        report("evaluation", "mae", n, time(|| mae(&actual, &forecast)));
        report("evaluation", "rmse", n, time(|| rmse(&actual, &forecast)));
        report("evaluation", "mape", n, time(|| mape(&actual, &forecast)));
        report(
            "evaluation",
            "pinball_loss (q 0.9)",
            n,
            time(|| pinball_loss(&actual, &forecast, 0.9)),
        );
        report(
            "evaluation",
            "mase",
            n,
            time(|| mase(&actual, &forecast, &train, 1)),
        );
        report(
            "evaluation",
            "expanding_window_split (900 folds)",
            10_000,
            time(|| expanding_window_split(10_000, 1_000, 10)),
        );
    }

    // ---- models --------------------------------------------------------
    for n in [240, 2_400, 24_000] {
        let y = seasonal(n, 8, 12);
        report(
            "models",
            "auto_holt_winters (additive, period 12)",
            n,
            time(|| auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12)).unwrap()),
        );
    }
    for n in [720, 2_880] {
        let y = walk(n, 3);
        report(
            "models",
            "auto_arima",
            n,
            time(|| auto_arima(&y, AutoArimaOpts::new()).unwrap()),
        );
    }
    {
        let y = seasonal(288, 8, 12);
        let opts = AutoArimaOpts::new().with_seasonal_period(12);
        report(
            "models",
            "auto_arima (period 12)",
            y.len(),
            time(|| auto_arima(&y, opts.clone()).unwrap()),
        );
    }
}
