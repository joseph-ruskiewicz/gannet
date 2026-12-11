# catch22 / catch24

[catch22](https://github.com/DynamicsAndNeuralSystems/catch22) is
22 canonical time-series features distilled by Lubba, Sethi, Knaute,
Schultz, Fulcher, & Jones (2019) from a screen of ~7700 hctsa features.
It's the go-to feature vector for time-series classification and
clustering. `catch24` is `catch22` plus the mean and standard deviation
(restored after the original screen excluded them).

## Compute the whole vector

```rust,no_run
use gannet::transforms::features::catch22::{catch22, catch24, catch22_named, catch24_named};

let v22: [f64; 22] = catch22(&y);            // unnamed, fastest
let v24: [f64; 24] = catch24(&y);            // adds mean + std

let named22: [(&'static str, f64); 22] = catch22_named(&y);
let named24: [(&'static str, f64); 24] = catch24_named(&y);

for (name, value) in named24 {
    println!("{name:<48} {value:.6}");
}
```

The names match the canonical C kernel's output exactly, so you can
swap gannet in as a drop-in replacement for `pycatch22`.

## Many series at once

For a collection of series, `catch22_batch` gives each series its own
thread and returns one row per series:

```rust,no_run
use gannet::transforms::features::catch22::{catch22_batch, catch24_batch};

let series: Vec<Vec<f64>> = load_all();      // lengths may differ

let rows22: Vec<[f64; 22]> = catch22_batch(&series);
let rows24: Vec<[f64; 24]> = catch24_batch(&series);
```

Each row equals what `catch22` returns for that series. The difference
is where the threads go. `catch22` spreads the 22 features of one
series across the pool, which tops out around 3× because a few features
dominate. The batch functions run whole series side by side, so the
gain grows with the number of cores. On a 12-thread laptop, against a
loop of `catch22` calls:

| series | n | loop of `catch22` | `catch22_batch` | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 5 000 | 100 | 322 ms | 24 ms | 13.6× |
| 5 000 | 200 | 351 ms | 40 ms | 8.9× |
| 2 000 | 1 000 | 250 ms | 57 ms | 4.4× |
| 500 | 5 000 | 236 ms | 77 ms | 3.1× |
| 200 | 20 000 | 294 ms | 131 ms | 2.2× |
| 50 | 100 000 | 311 ms | 172 ms | 1.8× |

With fewer series than threads, the batch functions fall back to
`catch22` per series, which is the better use of the cores there.

## A subset of features

`Feature` names each feature. `Catch22` holds one series and computes
features on request:

```rust,no_run
use gannet::transforms::features::catch22::{Catch22, Feature};

let mut c = Catch22::new(&y);
let trev      = c.feature(Feature::Trev);
let timescale = c.feature(Feature::AcfTimescale);
let first_min = c.feature(Feature::AcfFirstMin);   // reuses the autocorrelation
```

Work that several features share is done once, the first time one of
them asks, and not at all if none does. The autocorrelation serves six
features, a sort of the series three, its spectrum two, its prefix sums
two, and one scan produces seven. Two cheap features over 2 000 series
of 1 000 points take about 2 ms, against 58 ms for the full panel:

```rust,no_run
use gannet::transforms::features::catch22::{features_batch, Feature};

let rows: Vec<Vec<f64>> =
    features_batch(&series, &[Feature::Trev, Feature::HighFluctuation]);
```

`Feature` also replaces positions in the result arrays, and converts to
and from names:

```rust,no_run
use gannet::transforms::features::catch22::{catch22, Feature};

let panel = catch22(&y);
let dfa = panel[Feature::Dfa.index()];

assert_eq!(Feature::Dfa.name(), "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1");
assert_eq!(Feature::Dfa.short_name(), "dfa");
assert_eq!(Feature::from_name("dfa"), Some(Feature::Dfa));

for feature in Feature::CATCH22 {
    println!("{feature}: {}", panel[feature.index()]);
}
```

## Reusing a workspace

A `Workspace` owns the buffers and FFT plans a `Catch22` needs. Pass
one in when you loop over series yourself, and it allocates only when a
series is longer than any before it:

```rust,no_run
use gannet::transforms::features::catch22::{Catch22, Workspace};

let mut ws = Workspace::new();
for y in &series {
    let panel = Catch22::with_workspace(y, &mut ws).catch22();
    // ...
}
```

The batch functions do this for you, with one workspace per thread.

## Speed

| n | gannet `catch24` | canonical C kernel | pycatch22 | speedup vs C |
| ---: | ---: | ---: | ---: | ---: |
| 200 | 0.075 ms | 0.466 ms | 0.449 ms | 6× |
| 1 000 | 0.139 ms | 2.311 ms | 2.524 ms | 17× |
| 5 000 | 0.629 ms | 26.6 ms | 27.4 ms | 42× |
| 20 000 | 2.050 ms | 202.6 ms | 205.4 ms | 99× |
| 100 000 | 10.520 ms | 3 007 ms | 3 035 ms | 286× |

The speedup widens with `n` because the C reference scales
superlinearly (~3.5× per 2× data at large `n`) while we stay close to
linear. The mechanics:

- The 22 features of a long series fan out across `rayon` workers. A
  series under 256 points runs on the calling thread, which is faster
  at that size.
- One FFT-based autocorrelation pass is shared across six features.
- The `DN_OutlierInclude` threshold scan uses an order-statistic
  Fenwick tree — `O((N + n_thresh) log N)` instead of
  `O(n_thresh × N)`.

## Parity

Bit-for-bit against the canonical C kernel at `~1e-6` relative
tolerance. Goldens are committed; cargo test runs without Python or C.

## Individual kernels

The kernels behind the features are `pub` in
`gannet::transforms::features::catch22::features`, for callers who want to run one on
data of their own. They take the series as given and do not z-score it,
so prefer `Catch22::feature` unless that is what you need:

```rust,no_run
use gannet::transforms::features::catch22::features::{
    dn_histogram_mode,
    co_f1ecac,
    sb_motifthree_quantile_hh,
    sp_summaries_welch_rect_centroid,
};

let mode_5  = dn_histogram_mode(&y, 5);
let centroid = sp_summaries_welch_rect_centroid(&y);
```

See [the API reference](https://docs.rs/gannet/latest/gannet/features/catch22/features/)
for the full list of 22 features and their signatures.

## Name lookup tables

```rust,no_run
use gannet::transforms::features::catch22::{CATCH22_NAMES, CATCH22_SHORT_NAMES,
                          CATCH24_EXTRA_NAMES, CATCH24_EXTRA_SHORT_NAMES};

assert_eq!(CATCH22_NAMES.len(), 22);
assert_eq!(CATCH22_SHORT_NAMES.len(), 22);
assert_eq!(CATCH24_EXTRA_NAMES,       ["DN_Mean", "DN_Spread_Std"]);
assert_eq!(CATCH24_EXTRA_SHORT_NAMES, ["mean",    "SD"]);
```

Use these when you need to label columns in a DataFrame or report.
They hold the same strings as `Feature::name` and `Feature::short_name`.
