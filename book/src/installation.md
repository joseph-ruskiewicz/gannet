# Installation

Add the crate to your `Cargo.toml`:

```toml
[dependencies]
gannet-stats = "0.1"
```

The default feature set is empty — no optional dependencies are
pulled in unless you ask for them.

## Optional features

| Feature | Pulls in | Enables |
| --- | --- | --- |
| `arrow` | `arrow ^58` | The [`arrow_compat`](./arrow.md) adapters (`Float64Array` / `RecordBatch` in, same out) and the SIMD batched-LOESS kernel used by `loess_batch`. |
| `polars` | `polars ^0.53` | The [`polars_compat`](./polars.md) adapters (`Series` / `DataFrame` in, same out). |

Enable one or both:

```toml
[dependencies]
gannet-stats = { version = "0.1", features = ["arrow", "polars"] }
```

When **both** are enabled, `polars_compat::loess_batch` routes through
the shared SIMD kernel instead of the scalar rayon fallback.

## Toolchain

`gannet-stats` builds on stable Rust (MSRV is whatever the latest
`thiserror` and `rayon` require — currently 1.74). No nightly
features, no BLAS, no C deps. The SIMD kernels in `transforms` and
`loess_batch` use hand-rolled `core::arch` intrinsics (`unsafe`
inside the dispatch boundary, runtime-gated on CPUID).

## Verifying the install

```rust
use gannet_stats::stl;
use gannet_stats::StlOpts;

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
