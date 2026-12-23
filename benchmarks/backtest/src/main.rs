use gannet::{
    LagRegressionOpts, backtest, backtest_with_intervals, backtest_with_predictors,
    lag_regression_with_predictors, metrics::mae, naive, splitters::SlidingWindowSplit,
};
use std::hint::black_box;

fn main() {
    #[cfg(not(feature = "allocations"))]
    let mut runner = criterion::Criterion::default()
        .warm_up_time(std::time::Duration::from_millis(400))
        .measurement_time(std::time::Duration::from_secs(2))
        .sample_size(30)
        .configure_from_args();

    #[cfg(feature = "allocations")]
    println!("case,allocations,bytes,peak_live_bytes");
    macro_rules! bench {
        ($name:literal, $expr:expr) => {{
            #[cfg(feature = "allocations")]
            {
                let stats = allocation_counter::measure(|| {
                    black_box($expr);
                });
                assert_eq!(stats.bytes_current, 0);
                println!(
                    "{},{},{},{}",
                    $name, stats.count_total, stats.bytes_total, stats.bytes_max
                );
            }
            #[cfg(not(feature = "allocations"))]
            runner.bench_function($name, |b| b.iter(|| black_box($expr)));
        }};
    }

    let y: Vec<_> = (0..100_000)
        .map(|i| (i as f64 * 0.17).sin() + f64::from(i % 17))
        .collect();
    let columns: Vec<Vec<_>> = (1..=10)
        .map(|k| {
            (0..y.len())
                .map(|i| ((i * k) as f64 * 0.031).cos())
                .collect()
        })
        .collect();
    let x: Vec<_> = columns.iter().map(Vec::as_slice).collect();
    let splits = |gap| {
        SlidingWindowSplit::new(128, 30)
            .with_step(99)
            .with_gap(gap)
            .split_iter(y.len())
            .take(1000)
    };
    let intervals = |gap| backtest_with_intervals(&y, splits(gap), 0.05, naive).unwrap();
    let bt = intervals(0);
    assert_eq!(bt.folds.len(), 1000);
    bench!("points", backtest(&y, splits(0), naive).unwrap());
    bench!("intervals", intervals(0));
    bench!("intervals_gap7", intervals(7));
    bench!(
        "lag10",
        backtest_with_predictors(&y, &x, splits(7), Some(0.05), |train, cols| {
            lag_regression_with_predictors(train, cols, LagRegressionOpts::ar(2).with_ridge(0.1))
        })
        .unwrap()
    );
    bench!("mean_mae", bt.mean_score(mae));
    bench!("horizon_mae", bt.scores_by_horizon(mae));
    bench!("lead_mae", bt.scores_by_lead(mae));
    bench!("interval_scores", (bt.coverage(), bt.winkler_score()));
    #[cfg(not(feature = "allocations"))]
    runner.final_summary();
}
