# Backtesting benchmarks

Run from this directory on an idle machine. This standalone Cargo package
keeps Criterion and the allocation counter out of the library's dependencies.

```sh
cargo run --release --no-default-features --features allocations
cargo run --release -- --bench --save-baseline before
# After changing the library, repeat the allocation run and compare timings.
cargo run --release --no-default-features --features allocations
cargo run --release -- --bench --baseline before
```

The allocation build counts requests, cumulative bytes and peak live bytes
on the calling thread for one invocation, including its result. Data generation
and the existing backtest used for scoring are outside the measurement.
Peak live bytes exclude allocator overhead and other threads. The timing
build uses the normal allocator. Criterion takes 30 samples after a 400 ms
warmup and targets two seconds per case.

## December 22, 2026

[Raw results](results.csv) compare Gannet at `3dddea0` with the optimized
implementation on the same ARM64 Mac, macOS 27.2.1 and Rust 1.100.1.
Both builds used only the `models` feature. To reproduce the older run,
copy this benchmark directory without its target directory into the
same location in a source export of `3dddea0`. Use the same Cargo.lock
for both runs. The CSV reports Criterion's time estimate in microseconds.

The data has 100,000 observations. Each backtest runs 1,000 sliding
windows with 128 training rows, stride 99 and horizon 30. The naive
model supplies point forecasts and 95% intervals. The lag case fits
ridge regression (penalty 0.1) with two lags, ten predictors, a seven-step
gap and 95% intervals. Scoring uses the completed zero-gap naive intervals.

| Case | Allocations before | After | Cumulative bytes change | Peak live bytes change | Time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive points | 6,009 | 5,001 | −12.3% | −0.5% | −6.2% |
| Naive intervals | 11,009 | 7,001 | −25.8% | −0.3% | −10.8% |
| Naive intervals with gap 7 | 11,009 | 11,001 | −3.0% | −0.3% | +0.7% |
| Lag regression | 70,009 | 37,002 | −64.1% | −1.5% | −12.1% |
| Mean fold MAE | 1 | 0 | −100% | −100% | −5.5% |
| MAE by horizon | 541 | 3 | −98.3% | −21.6% | −32.8% |
| MAE by lead | 546 | 3 | −98.3% | −96.7% | −64.7% |
| Coverage and Winkler score | 66 | 1 | −91.9% | −72.1% | −81.9% |

The runner still retains every fold. That limits peak memory savings even
when fitting uses far fewer temporary bytes. Gaps require trimming the
forecast. The runner copies the retained slice to avoid storing unused
capacity in every fold. The seven-step naive case showed no speedup.
Lead scoring uses reusable buffers when all gaps match. Mixed gaps still
use ordered buckets. Timings depend on hardware and workload.
