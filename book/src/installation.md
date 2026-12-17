# Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
gannet = "0.1"
```

Everything ships in one crate, and Cargo features choose the parts.
The transforms in `gannet::transforms` (scalers, power transforms,
differencing, LOESS and moving-average smoothing, and the STL, MSTL,
and classical decompositions), the descriptive statistics and correlation
functions in `gannet::stats`, the forecast metrics in
`gannet::metrics`, the cross-validation splitters in
`gannet::splitters`, and the tests in `gannet::diagnostics`
(Ljung-Box, KPSS, `ndiffs`) are always available.

## Features

| Feature | Default | Pulls in | Enables |
| --- | --- | --- | --- |
| `models` | yes | nothing | `gannet::models`: ARIMA, Holt-Winters, Theta, STL forecasting, baselines, and regression. |
| `catch22` | yes | `realfft` | `gannet::transforms::features::catch22`: the [catch22 / catch24](./catch22.md) feature set. |
| `spectral` | yes | `realfft` | The [periodogram, Welch PSD, and FFT helpers](./spectral.md) in `gannet::stats`. |
| `arrow` | no | `arrow ^59` | The [`arrow_compat`](./arrow.md) adapters (`Float64Array` / `RecordBatch` in, same out) and the SIMD batched-LOESS kernel used by `loess_batch`. Turns on `models`. |
| `polars-lazy` | no | `polars ^0.54` | [Time ordering](./polars.md#time-ordering-and-frequency), [lazy transforms and smoothing](./polars.md#lazy-transforms-and-smoothing), [grouped decomposition](./polars.md#lazy-decomposition), [ARIMA forecasts](./polars.md#lazy-arima-forecasts) and [forecast metrics](./polars.md#forecast-metrics). Enables `polars`. |
| `polars` | no | `polars ^0.54` | The [`polars_compat`](./polars.md) adapters (`Series` / `DataFrame` in, same out). Turns on `models`. |
| `datasets` | no | nothing | [`gannet::datasets`](./datasets.md): small classic series and a labeled generator, compiled into the crate. |

To build only one part, switch the defaults off:

```toml
[dependencies]
gannet = { version = "0.1", default-features = false, features = ["catch22"] }
```

Enable one or both adapters:

```toml
[dependencies]
gannet = { version = "0.1", features = ["arrow", "polars"] }
```

When **both** are enabled, `polars_compat::loess_batch` routes through
the shared SIMD kernel instead of the scalar rayon fallback.

## Run one example per feature

From a checkout of the [Gannet repository](https://github.com/joseph-ruskiewicz/gannet),
run an example with only its required features. For example, `spectral_cycle`
finds a daily cycle in hourly observations, and `polars_forecast` returns
three rows of forecast values.

```sh
cargo run --no-default-features --example stationarity
cargo run --no-default-features --features models --example arima_workflow
cargo run --no-default-features --features catch22 --example catch22_features
cargo run --no-default-features --features spectral --example spectral_cycle
cargo run --no-default-features --features datasets --example decomposition
cargo run --no-default-features --features arrow --example arrow_loess
cargo run --no-default-features --features polars --example polars_gaps
cargo run --no-default-features --features polars-lazy --example polars_decomposition
cargo run --no-default-features --features polars-lazy --example polars_forecast
cargo run --no-default-features --features polars-lazy --example polars_metrics
cargo run --no-default-features --features polars-lazy --example polars_transforms
cargo run --no-default-features --features polars-lazy --example polars_time
```

For the [Holt-Winters example](https://github.com/joseph-ruskiewicz/gannet/blob/main/examples/holt_winters.rs),
enable both `models` and `datasets` with
`cargo run --no-default-features --features models,datasets --example holt_winters`.

## Toolchain

The development version uses Rust 2024. The minimum supported Rust
version (MSRV) depends on the features you build.

| Build | Minimum Rust |
| --- | --- |
| Core, default features, `datasets` and `arrow` | 1.88 |
| `polars` or `polars-lazy` | 1.91 |
| Python bindings from source | 1.95 |

The default build uses `slice::as_chunks` in catch22. Polars 0.54.4
uses `strict_abs`, and the Python build depends on `sysinfo` 0.39.6.
Prebuilt Python wheels don't require a Rust toolchain.

## Verifying the install

```rust
use gannet::stl;
use gannet::StlOpts;

fn main() {
    let y: Vec<f64> = (0..144).map(|i| (i as f64 * 0.5).sin()).collect();
    let d = stl(&y, StlOpts::new(12)).unwrap();
    assert_eq!(d.trend.len(), 144);
    assert_eq!(d.seasonal.len(), 144);
    assert_eq!(d.residual.len(), 144);
    println!("ok — y[0] = {}, trend[0] = {:.4}", y[0], d.trend[0]);
}
```

If `cargo run` prints a line like `ok — y[0] = 0, trend[0] = 0.0312`,
you're set.
