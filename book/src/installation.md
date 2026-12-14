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
| `polars-lazy` | no | `polars ^0.54` | [Lazy ARIMA expressions](./polars.md#lazy-arima-forecasts) for `select` and grouped forecasts. Enables `polars`. |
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

## Toolchain

`gannet` builds on stable Rust (MSRV is whatever the latest
`thiserror` and `rayon` require — currently 1.74). No nightly
features, no BLAS, no C deps. The SIMD kernels in `transforms` and
`loess_batch` use hand-rolled `core::arch` intrinsics (`unsafe`
inside the dispatch boundary, runtime-gated on CPUID).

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
