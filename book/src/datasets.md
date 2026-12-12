# Bundled datasets

`gannet::datasets` holds a few classic time series and one labeled
generator, for examples, docs, and tests. The series are compiled into
the crate, so loading one needs no file and no network. Turn the module
on with the `datasets` feature:

```toml
gannet = { version = "0.1", features = ["datasets"] }
```

| Loader | Series | Length | Period | Good for |
| --- | --- | --- | --- | --- |
| `air_passengers` | Monthly airline passengers, thousands, 1949–1960 | 144 | 12 | Seasonal swings that grow with the level: Box-Cox, multiplicative decomposition, Holt-Winters, SARIMA |
| `co2` | Monthly CO2 at Mauna Loa, ppm, 1959–1997 | 468 | 12 | A smooth trend with a steady cycle: STL, additive decomposition |
| `sunspots` | Yearly mean sunspot numbers, 1700–2008 | 309 | – | Cycles of varying length: ACF, spectral estimates, AR models |
| `lynx` | Yearly Canadian lynx trappings, 1821–1934 | 114 | – | Sharp ten-year cycles: period detection, log transforms |
| `nile` | Yearly flow of the Nile at Aswan, 10⁸ m³, 1871–1970 | 100 | – | A level shift with no trend or season: baselines, structural-break tests |

## Loading a series

Each loader returns a `Dataset`: the values and the details you would
otherwise look up.

```rust,no_run
use gannet::datasets;

let air = datasets::air_passengers();
air.values;       // Vec<f64>, oldest first
air.period;       // Some(12); None when there is no fixed season
air.frequency;    // Frequency::Monthly
air.start;        // "1949-01"; yearly series give "1871"
air.description;  // what it measures, with the unit
air.source;       // where it was published
```

The period feeds the seasonal models directly:

```rust,no_run
use gannet::{datasets, stl, StlOpts};

let co2 = datasets::co2();
let period = co2.period.unwrap() as u32;
let parts = stl(&co2.values, StlOpts::new(period))?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`datasets::load("nile")` finds a series by name and returns `None` for a
name it doesn't know. `datasets::list()` returns every series.

Sunspots and lynx have `period: None`. They cycle, but the cycle length
drifts, so no fixed seasonal period fits them.

## Labeled series: Cylinder-Bell-Funnel

`datasets::cbf(n_per_class, seed)` generates the Cylinder-Bell-Funnel
set (Saito, 1994), a standard test for clustering and classification.
Every series is 128 points of noise with one raised stretch at a random
place:

- a **cylinder** holds its height across the stretch,
- a **bell** ramps up to it,
- a **funnel** starts at it and ramps down.

```rust,no_run
use gannet::datasets;

let d = datasets::cbf(30, 0);   // 30 series per class, seed 0
d.x;            // 90 series, grouped by class
d.y;            // their classes: 0, 1, or 2
d.class_names;  // ["cylinder", "bell", "funnel"]
```

The same seed gives the same series on every platform. The noise has a
standard deviation of 1 against a stretch about 6 high, so the classes
overlap.

## In Python

The same loaders are in `gannet_ts.datasets`, with the values as a NumPy
array:

```python
import gannet_ts as gt
import gannet_ts.datasets as gd

air = gd.air_passengers()
gt.stl(air.values, air.period)

d = gd.cbf(30, seed=0)   # d.x has shape (90, 128)
```

## Sources

| Series | Published in |
| --- | --- |
| `air_passengers` | Box, Jenkins and Reinsel (1976), *Time Series Analysis: Forecasting and Control*, Series G |
| `co2` | Keeling and Whorf (1997), Scripps Institution of Oceanography. February to April 1964 are interpolated. |
| `sunspots` | NOAA National Geophysical Data Center |
| `lynx` | Campbell and Walker (1977), *Journal of the Royal Statistical Society A* 140, 411–431 |
| `nile` | Cobb (1978), *Biometrika* 65, 243–251 |

`src/datasets/data/SOURCES.md` in the repository records where each
file's values were taken from.
