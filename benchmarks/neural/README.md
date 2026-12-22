# CPU forecasting with Burn and PyTorch

Enable `neural` to train either model in Rust. Both learn a fixed number of
future values from a single series. The fitted model accepts a new history
and uses only its final context window, with the original training scale.

```rust
use gannet::models::neural::{Architecture, NeuralConfig};

let y = gannet::datasets::air_passengers().values; // also enable datasets
let train = &y[..y.len() - 12];
let config = NeuralConfig::new(36, 12);
for model in [
    Architecture::DLinear { kernel: 13 },
    Architecture::NBeats { blocks: 2, width: 32 },
] {
    let fit = config.fit(train, model).unwrap();
    let forecast = fit.forecast(train).unwrap();
    println!("{model:?} {forecast:?}");
}
```

## N-BEATS options

The [architecture experiments](ABLATION.md) found that learning corrections
to the latest observation helped CO₂ forecasts. Enable it per fit with
`NBeatsOptions`. The original defaults remain available through `config.fit`.

```rust
use gannet::models::neural::{NBeatsOptions, NeuralConfig};

let y = gannet::datasets::co2().values;
let train = &y[..y.len() - 12];
let options = NBeatsOptions { last_value: true, ..Default::default() };
let fit = NeuralConfig::new(36, 12).fit_nbeats(train, 2, 32, options).unwrap();
let forecast = fit.forecast(train).unwrap();
```

## Compare with [Nixtla NeuralForecast](NIXTLA.md)

Run these commands from the repository root. Each seed gets the same nine
forecast origins. The script uses the installed [DLinear](https://nixtlaverse.nixtla.io/neuralforecast/models.dlinear.html)
and [NBEATS](https://nixtlaverse.nixtla.io/neuralforecast/models.nbeats.html)
modules directly. A shared PyTorch loop controls window selection, Adam
and MSE, bypassing the Lightning trainer and data loader.

```sh
RAYON_NUM_THREADS=1 cargo run --release --features neural,datasets --example bench_neural -- 42 43 44 45 46 > /tmp/neural-seeds.jsonl
uv run --isolated --with neuralforecast==3.4.1 --with torch==2.16.0 python benchmarks/neural/reference.py < /tmp/neural-seeds.jsonl
```

The protocol below applies with two differences. Each library uses its own
weight initialization, and Nixtla's generic N-BEATS reverses the input and
adds the last observation to its forecast. Its two independent identity
blocks use four width-32 hidden linear layers with three ReLUs. Gannet
uses four ReLUs and forecasts directly. DLinear has a 13-month smoothing
window in both libraries. Nixtla recomputes the decomposition on each
forward pass. Gannet caches it during training.

## Reproduce the [matched PyTorch results](RESULTS.md)

Run from the repository root. Python is only needed for the comparison.

```sh
RAYON_NUM_THREADS=1 cargo run --release --features neural,datasets --example bench_neural > /tmp/neural.jsonl
uv run --isolated --with torch==2.16.0 --with numpy python benchmarks/neural/compare.py < /tmp/neural.jsonl
```

The Rust example exports training prefixes, targets, settings, predictions
and timings. The Python script trains independent PyTorch implementations
and checks each prediction after one Adam update with relative and absolute
tolerances of 1e-5. It reports the final differences without assuming
identical floating-point training trajectories.

## Protocol

- Each monthly series reserves its final three years for evaluation. Refit
  on an expanding prefix and predict the next 12 months at each of three
  origins. RMSE and MAE pool the 36 errors per series in original units.
- All models see the same prefixes. Seasonal naïve, Theta and automatic
  Holt-Winters use a 12-month period. Neural models use every overlapping
  36-to-12 window, standardized using that prefix's mean and population
  standard deviation. Each model trains from scratch.
- [DLinear](https://arxiv.org/abs/2205.13504) smooths each input window
  separately with replicated endpoints. Two linear maps forecast the
  trend and remainder. [Generic N-BEATS](https://arxiv.org/abs/1905.10437)
  sums two forecast heads. The first block subtracts a learned backcast
  before the second. Each block has four 32-unit ReLU layers.
- Both frameworks use float32, the same initial weights (seed 42), zero
  biases, mean squared error and 100 full-batch Adam updates at 0.003
  with epsilon 1e-8. No tuning or early stopping.
- Local arm64 macOS run with Burn 0.18 NdArray, release Rust and one
  Rayon and PyTorch intra-op thread. Timings include preprocessing,
  initialization, fitting and forecasting. Each neural model gets a warmup
  per series. Report the median of three runs per origin, then the median
  across nine origins. Startup, compilation and JSON transfer are excluded.
  These timings compare the implementations, including Python weight
  initialization and Rust's extra validation forecast.

Holt-Winters had the lowest RMSE on air passengers and CO₂. N-BEATS led
on a10, where DLinear had slightly lower MAE. These short series and one
seed give a starting point for comparison. Full-batch training keeps all
windows in memory. This version supports CPU point forecasts only.
