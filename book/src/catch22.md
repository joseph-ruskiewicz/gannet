# catch22 / catch24

[catch22](https://github.com/DynamicsAndNeuralSystems/catch22) is
22 canonical time-series features distilled by Lubba, Sethi, Knaute,
Schultz, Fulcher, & Jones (2019) from a screen of ~7700 hctsa features.
It's the go-to feature vector for time-series classification and
clustering. `catch24` is `catch22` plus the mean and standard deviation
(restored after the original screen excluded them).

## Compute the whole vector

```rust,no_run
use gannet_stats::catch22::{catch22, catch24, catch22_named, catch24_named};

let v22: [f64; 22] = catch22(&y);            // unnamed, fastest
let v24: [f64; 24] = catch24(&y);            // adds mean + std

let named22: [(&'static str, f64); 22] = catch22_named(&y);
let named24: [(&'static str, f64); 24] = catch24_named(&y);

for (name, value) in named24 {
    println!("{name:<48} {value:.6}");
}
```

The names match the canonical C kernel's output exactly, so you can
swap gannet-stats in as a drop-in replacement for `pycatch22`.

## Speed

| n | gannet-stats `catch24` | canonical C kernel | pycatch22 | speedup vs C |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 0.075 ms | 0.466 ms | 0.449 ms | 6× |
| 1 000 | 0.139 ms | 2.311 ms | 2.524 ms | 17× |
| 5 000 | 0.629 ms | 26.6 ms | 27.4 ms | 42× |
| 20 000 | 2.050 ms | 202.6 ms | 205.4 ms | 99× |
| 100 000 | 10.520 ms | 3 007 ms | 3 035 ms | 286× |

The speedup widens with `n` because the C reference scales
superlinearly (~3.5× per 2× data at large `n`) while we stay close to
linear. The mechanics:

- The 22 features fan out across `rayon` workers.
- One FFT-based autocorrelation pass is shared across five features.
- The `DN_OutlierInclude` threshold scan uses an order-statistic
  Fenwick tree — `O((N + n_thresh) log N)` instead of
  `O(n_thresh × N)`.

## Parity

Bit-for-bit against the canonical C kernel at `~1e-6` relative
tolerance. Goldens are committed; cargo test runs without Python or C.

## Individual features

If you only want one feature (e.g. for a custom pipeline), each kernel
is `pub` in `gannet_stats::catch22::features`:

```rust,no_run
use gannet_stats::catch22::features::{
    dn_histogram_mode,
    co_f1ecac,
    sb_motifthree_quantile_hh,
    sp_summaries_welch_rect_centroid,
};

let mode_5  = dn_histogram_mode(&y, 5);
let centroid = sp_summaries_welch_rect_centroid(&y);
```

See [the API reference](https://docs.rs/gannet-stats/latest/gannet_stats/catch22/features/)
for the full list of 22 features and their signatures.

## Name lookup tables

```rust,no_run
use gannet_stats::catch22::{CATCH22_NAMES, CATCH22_SHORT_NAMES,
                          CATCH24_EXTRA_NAMES, CATCH24_EXTRA_SHORT_NAMES};

assert_eq!(CATCH22_NAMES.len(), 22);
assert_eq!(CATCH22_SHORT_NAMES.len(), 22);
assert_eq!(CATCH24_EXTRA_NAMES,       ["DN_Mean", "DN_Spread_Std"]);
assert_eq!(CATCH24_EXTRA_SHORT_NAMES, ["mean",    "SD"]);
```

Use these when you need to label columns in a DataFrame or report.
