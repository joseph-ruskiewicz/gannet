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
is where the threads go. `catch22` spreads the feature groups of one
long series across the pool, which tops out around 4× because the
groups are few and uneven. The batch functions run whole series side by
side, so the gain grows with the number of cores. On a 12-thread laptop
(Apple M2), against a loop of `catch22` calls:

| series | n | loop of `catch22` | `catch22_batch` | speedup |
| ---: | ---: | ---: | ---: | ---: |
| 5 000 | 100 | 82 ms | 14 ms | 6.0× |
| 5 000 | 200 | 143 ms | 21 ms | 6.8× |
| 2 000 | 1 000 | 224 ms | 33 ms | 6.8× |
| 500 | 5 000 | 103 ms | 46 ms | 2.2× |
| 200 | 20 000 | 138 ms | 80 ms | 1.7× |
| 50 | 100 000 | 145 ms | 108 ms | 1.3× |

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
them asks, and not at all if none does. One pass over the values gives
seven features. One FFT gives the power spectrum, which serves two
features directly and six more through the autocorrelation. Two cheap
features over 2 000 series of 1 000 points take about 2 ms, against
32 ms for the full panel:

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

`catch22()` and `catch24()` on a `Catch22` stay on the calling thread.
For one long series, `par_catch22()` and `par_catch24()` spread the
feature groups across the pool and return the same values:

```rust,no_run
use gannet::transforms::features::catch22::{Catch22, Workspace};

let mut ws = Workspace::new();
let panel = Catch22::with_workspace(&long_series, &mut ws).par_catch24();
```

## Speed

One series, `catch24`, on a 12-thread Apple M2. pycatch22 wraps the
canonical C library.

| n | gannet `catch24` | pycatch22 | speedup |
| ---: | ---: | ---: | ---: |
| 200 | 0.025 ms | 0.437 ms | 17× |
| 1 000 | 0.101 ms | 2.56 ms | 25× |
| 5 000 | 0.208 ms | 28.3 ms | 136× |
| 20 000 | 0.630 ms | 211 ms | 335× |
| 100 000 | 2.78 ms | 3 274 ms | 1 180× |

On one thread with a reused `Workspace`, the same panel takes 0.025 ms
at 200 points, 0.53 ms at 5 000, and 11.4 ms at 100 000.

The gap widens with `n` because the C library grows faster than
linearly, about 3.5× per doubling at large `n`, while gannet stays close
to linear. Where the time goes, and what keeps it down:

- The features are grouped by the intermediate result they read, and
  each intermediate is built once. One pass over the values gives seven
  features.
- One forward FFT gives the power spectrum. Every second bin of it is
  the Welch spectrum behind two features. Its inverse is the
  autocorrelation behind six more.
- The two `DN_OutlierInclude` features raise a threshold in steps of
  0.01. A counting pass groups the points by the step they drop out at.
  A linked list of the survivors then keeps their median position
  current at constant cost per point, with no sort.
- The motif feature needs tercile edges, which selection finds without
  sorting the series.
- The two `SC_FluctAnal` features fit a line to every window of a
  running sum at up to 50 window lengths. Those fits run through NEON
  kernels on aarch64 and AVX2 on x86-64, with a portable fallback. All
  three add in the same order.
- A series of 1 024 points or more runs its feature groups on `rayon`
  workers. A shorter one stays on the calling thread, which is faster at
  that size.

To measure on your machine:

```bash
cargo run --release --example bench_catch22              # one series
cargo run --release --example bench_catch22 -- batch     # many series
cargo run --release --example bench_catch22 -- features  # one feature at a time
python3 tests/golden/bench_catch22_pycatch22.py          # pycatch22
```

## Parity

Values match pycatch22 and the canonical C library to a relative
tolerance of `1e-6` on the committed reference inputs. The goldens are
committed, so `cargo test` needs neither Python nor C. Every route
(`catch22`, `Catch22`, the batch functions, the kernels) returns the
same bits for the same series, whatever the thread count.

The two `SC_FluctAnal` features have no stable value on an exactly
regular series such as a square wave or a sawtooth. They report the
best place to split a curve in two, and on those series several splits
tie to within rounding. One platform always gives the same value for
the same series, so comparisons on one platform are consistent. Values
from different platforms may differ on these tied series, and they also
differ from pycatch22 there. Noisy series are not affected.

Across platforms, 20 of the 22 features come out bit for bit the same.
CI compares aarch64 macOS with x86-64 Linux and Windows on seven fixed
series. `CO_f1ecac` and `SP_Summaries_welch_rect_area_5_1` can differ
in the last bit between aarch64 and x86-64, because both run through
the FFT, which uses different SIMD code on each. The two x86-64
platforms agree with each other everywhere.

Three conventions of the reference look odd and are kept on purpose:

- `PD_PeriodicityWang_th0_01` reports the peak's lag minus one. A sine
  with period 20 scores 19.
- The longest-stretch features count the gap between the points that
  end a stretch, so a run of four above the mean scores five.
- pycatch22's short names for the two Welch features are swapped:
  `centroid_freq` is the low-band area and `low_freq_power` is the
  centroid. `Feature::short_name` follows pycatch22.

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
