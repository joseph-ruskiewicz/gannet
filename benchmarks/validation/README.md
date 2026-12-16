# Numerical checks and release timings, December 16, 2026

Compared `05a57dc` (before the metric fixes) with `db97959` (after the
property tests). Both used default features, the same runtime dependency
versions, Rust 1.100.1 and Cargo's release profile on the same ARM64 Mac
running macOS 27.2.1. The comparison covers several commits.

## Numerical checks

The candidate passed all 13 checks. The baseline failed four. A constant
series of three 0.1 values produced R² of 1 instead of NaN. For inputs
1e308 and 9e307, sMAPE returned 0% instead of 10.5263%. Coverage at equal
bounds of 1e308 returned NaN instead of 1. Naive forecast bounds at
alpha = 1e-18 were NaN. All four now match their references.

The probe uses two reproducible series of 1,025 samples. Maximum absolute
errors below are for the candidate. Each comparison also checks shape.

| Output | Reference | Max absolute error |
| --- | --- | ---: |
| R² | scikit-learn | 4.45e-16 |
| sMAPE and coverage on ordinary inputs | NumPy formulas | 0 |
| Rolling sample variance, window 32 | NumPy sliding windows | 6.94e-17 |
| Standardization | NumPy, sample SD | 4.45e-16 |
| Real FFT, real and imaginary parts | NumPy FFT | 7.11e-15 |
| ACF bounds, lags 0–24 | statsmodels | 5.05e-11 |
| Naive 95% forecast bounds, 24 steps | SciPy normal quantile | 3.25e-9 |
| Naive bounds at alpha = 1e-18 | SciPy normal quantile | 4.53e-9 |
| Backtest point forecasts, three-step gap | Last training value per fold | 0 |

Errors are rounded up. Absolute tolerances are 1e-7 for interval and ACF
bounds and 1e-10 elsewhere. The extreme metric cases use mathematical
expectations and Gannet's documented convention for constant series.

## Performance

Times are microseconds per call. Each run alternates which build goes first
over eight pairs. Each process warms up once per operation and reports the
median of 31 samples. FFT samples batch four calls and interval samples
batch 500. Other samples time one call. The table shows the median of
the eight process medians per build. Positive changes mean longer runtimes.
[Raw process medians](timings.csv) include both runs.

| Operation | Baseline, run 1 | Candidate, run 1 | Change, run 1 | Change, run 2 |
| --- | ---: | ---: | ---: | ---: |
| R² | 435.062 | 422.416 | −2.9% | −2.5% |
| sMAPE | 691.771 | 921.583 | +33.2% | +27.6% |
| Coverage | 552.000 | 940.646 | +70.4% | +74.9% |
| Rolling sample variance, window 32 | 7063.459 | 6539.312 | −7.4% | −8.2% |
| Standardization | 1086.812 | 1082.854 | −0.4% | −0.3% |
| Real FFT, 16,384 points | 30.427 | 30.490 | +0.2% | −0.2% |
| Naive 95% intervals, 24 steps | 0.131 | 0.132 | +0.4% | +0.4% |
| Sliding backtest with intervals | 652.562 | 656.146 | +0.5% | +0.1% |

Metrics, rolling variance and standardization use one million observations.
Backtests use 10,000 observations, 256 training points, a gap of three and
12 steps per fold. Inputs and the standalone naive fit are prepared outside
the timer. Backtests include refitting. These local measurements don't
establish speed on other CPUs or with other data distributions.

## Follow-up on coverage and sMAPE

Rechecked the optimized metrics against `05a57dc` with the same probe and
settings. Both runs passed all 13 reference checks. Both metrics beat the
original times on this machine. The target was at most 5% slower.

| Metric | Run | Baseline (µs) | Optimized (µs) | Change |
| --- | ---: | ---: | ---: | ---: |
| Coverage | 1 | 554.625 | 489.521 | −11.7% |
| Coverage | 2 | 542.292 | 491.042 | −9.5% |
| sMAPE | 1 | 705.354 | 535.605 | −24.1% |
| sMAPE | 2 | 695.167 | 538.604 | −22.5% |

Coverage counts hits and finite rows independently. sMAPE divides before
applying the percentage factor and retries with scaled operands when the
first pass produces a non-finite result. The timings cover ordinary finite
inputs. An overflow can require a second pass over the entire series.

[Process medians](metrics-optimized.csv) use `current` for the optimized
build. To repeat this comparison, replace both occurrences of `db97959`
in the commands below with the commit that added this CSV.

## Reproduce

Run from the repository root with a Python environment containing NumPy
2.4.4, SciPy 1.17.1, scikit-learn 1.10.0 and statsmodels 0.14.6. Use
`cargo generate-lockfile` first if there is no local Cargo.lock.
The temporary sources use the same probe and start from the same lockfile.

```sh
set -eu
work=$(mktemp -d)
for rev in 05a57dc db97959; do
    mkdir "$work/$rev"
    git archive "$rev" Cargo.toml src examples | tar -xf - -C "$work/$rev"
    cp Cargo.lock "$work/$rev/"
    cp benchmarks/validation/probe.rs "$work/$rev/examples/validation_probe.rs"
    cargo build --release --example validation_probe --manifest-path "$work/$rev/Cargo.toml"
done
python3 benchmarks/validation/compare.py \
    "$work/05a57dc/target/release/examples/validation_probe" \
    "$work/db97959/target/release/examples/validation_probe"
```

The driver prints failures for historical comparison and exits with an error
if the candidate misses a reference. Run it twice to repeat the timing check.
