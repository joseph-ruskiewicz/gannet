# Distances between series

`gannet::stats` measures how far apart two series are. Euclidean
distance compares them point by point, so two copies of one shape a
few steps apart look far from each other. The elastic distances
forgive that. They're always built, with no Cargo features needed, and
they're what the [clustering models](./clustering.md) run on.

| Function | Measures | Lengths | Cost |
| --- | --- | --- | --- |
| `euclidean` | point-by-point difference | must agree | `O(n)` |
| `dtw`, `dtw_with_window`, `dtw_path` | difference after the best stretching of the time axis | may differ | `O(n·m)`, or `O(n·w)` with a window |
| `soft_dtw`, `soft_dtw_divergence` | a smooth DTW that has a gradient | may differ | `O(n·m)` |
| `sbd`, `sbd_with_shift` | one minus the best normalised cross-correlation over all shifts | may differ | `O(n log n)` by FFT |
| `lb_keogh` | a lower bound on windowed DTW | must agree | `O(n)` |

Here `n` and `m` are the two lengths and `w` the window radius.

```rust,no_run
use gannet::stats::{dtw, euclidean, sbd};

// The same bump, six steps apart.
let bump = |at: usize| -> Vec<f64> {
    (0..60)
        .map(|t| {
            let u = t as f64 - at as f64;
            if (0.0..12.0).contains(&u) { (std::f64::consts::PI * u / 12.0).sin() } else { 0.0 }
        })
        .collect()
};
let (x, y) = (bump(20), bump(26));

println!("{:.3}", euclidean(&x, &y)?); // 2.875
println!("{:.3}", dtw(&x, &y)?);       // 0.000
println!("{:.3}", sbd(&x, &y)?);       // 0.000
# Ok::<(), gannet::DistanceError>(())
```

`cargo run --example distances` walks through every function here on
one shifted, stretched, and rescaled shape.

## Euclidean

`euclidean(x, y)` is the square root of the summed squared differences.
Both series must be the same length, or it returns `LengthMismatch`.
Use it when the series are already aligned in time: the same calendar
days, the same phase of a cycle, events lined up at index 0.

## Dynamic time warping

DTW lines the two series up before measuring. Each point of one series
may match several consecutive points of the other, and DTW finds the
alignment with the smallest summed squared difference. Use it when the
series share a shape but run at different speeds or start at different
times.

```rust,no_run
use gannet::stats::{dtw, dtw_with_window};

let x = [0.0, 0.0, 1.0, 2.0, 1.0, 0.0];
let y = [0.0, 1.0, 2.0, 1.0, 0.0, 0.0];

let d = dtw(&x, &y)?;                         // 0.0: one step late costs nothing
let banded = dtw_with_window(&x, &y, Some(1))?;
# Ok::<(), gannet::DistanceError>(())
```

The value is the square root of the summed squared differences along
the best alignment. That is the convention of `tslearn` and
`dtaidistance`, and it puts DTW in the same units as `euclidean`.
Square it to get the cost that DTW k-means adds up in its inertia.

`dtw` costs `O(n·m)` time and `O(m)` memory. The two series may have
different lengths.

### The window

`dtw_with_window(x, y, Some(w))` limits the warping to a Sakoe-Chiba
band. `w` is a radius: point `i` of `x` may only match points
`i − w ..= i + w` of `y`. `None` is unconstrained DTW, and `Some(0)` on
equal lengths is the Euclidean distance.

A window does two jobs. It stops the alignment from pairing times that
are far apart, which often gives better clusters, and it cuts the cost
to `O(n·w)`. Set it to the largest shift you expect between two series
of the same kind. Ten percent of the length is a common start.

When the lengths differ, the band is slanted so it runs from corner to
corner of the cost table. For `x` longer than `y` by `d`, point `i` of
`x` may match points `i − d − w ..= i + w` of `y`: the band reaches
`d` further on the side of the longer series. `tslearn` and
`dtaidistance` use the same band, so a given radius gives the same
distance in all three.

`dtw` fills the cost table two rows at a time, the second row one
column behind the first, so the two chains of dependent cells overlap
in the processor. The arithmetic and its order are those of the plain
row-by-row loop, and the result is the same to the bit.

### The alignment

`dtw_path` returns the distance and the alignment as `(i, j)` pairs,
meaning `x[i]` is matched with `y[j]`.

```rust,no_run
use gannet::stats::dtw_path;

let x = [0.0, 1.0, 3.0, 1.0, 0.0];
let y = [0.0, 0.0, 1.0, 3.0, 3.0, 1.0, 0.0];

let (d, path) = dtw_path(&x, &y, None)?;
// d = 0.0
// path = [(0, 0), (0, 1), (1, 2), (2, 3), (2, 4), (3, 5), (4, 6)]
# Ok::<(), gannet::DistanceError>(())
```

The path starts at `(0, 0)`, ends at `(n − 1, m − 1)`, and each step
advances `i`, `j`, or both by one. A run of pairs with the same `i` is
one point of `x` stretched over several points of `y`. When several
alignments tie, the diagonal step wins. The path needs one byte per
cell inside the band, not a full matrix of floats.

## Soft-DTW

Soft-DTW (Cuturi and Blondel, 2017) replaces the hard minimum inside
DTW with a smooth one. The result is differentiable in both series,
which is what lets the [soft-DTW barycenter](./clustering.md#averaging-on-its-own)
average a cluster by gradient descent.

```rust,no_run
use gannet::stats::{dtw, soft_dtw, soft_dtw_divergence};

let x = [1.0, 2.0, 4.0, 3.0];
let y = [1.0, 3.0, 4.0, 2.0];

let hard = dtw(&x, &y)?.powi(2);
let soft = soft_dtw(&x, &y, 1e-3)?;          // within 1e-2 of `hard`
let div = soft_dtw_divergence(&x, &y, 1.0)?; // >= 0, and 0 when x == y
# Ok::<(), gannet::DistanceError>(())
```

`gamma > 0` sets the smoothing. As it shrinks, soft-DTW approaches the
squared DTW distance from below. Larger values blend in more of the
near-best alignments and give a smoother surface.

Read the value with care:

- It is left unrooted, in squared units, as in the paper. Compare it
  with `dtw(x, y).powi(2)`, not with `dtw(x, y)`.
- It can be negative, and a series is not at zero from itself. On
  series with long flat stretches, many alignments tie, and at
  `gamma = 1` the value can sit far below zero.
- `soft_dtw_divergence` subtracts the self-similarity terms:
  `soft_dtw(x, y) − (soft_dtw(x, x) + soft_dtw(y, y)) / 2`. It is zero
  when the series are equal and non-negative otherwise (Blondel,
  Mensch and Vert, 2021). Use it when you need a true dissimilarity.

Soft-DTW has no window. It costs `O(n·m)` time and `O(m)` memory, and
the lengths may differ. A `gamma` that is zero, negative, or not
finite returns `InvalidGamma`.

## Shape-based distance

The shape-based distance (Paparrizos and Gravano, 2015) slides `y`
along `x`, computes the cross-correlation at every shift, divides by
the two norms, and returns one minus the largest value. It is what
[k-Shape](./clustering.md#k-shape) clusters by.

```rust,no_run
use gannet::stats::sbd_with_shift;

let x = [0.0, 0.0, 0.0, 1.0, 2.0, 1.0];
let y = [1.0, 2.0, 1.0, 0.0, 0.0, 0.0];

let (d, shift) = sbd_with_shift(&x, &y)?;
// d ≈ 0, shift = 3: move y three steps right to line it up with x.
# Ok::<(), gannet::DistanceError>(())
```

The result lies in `[0, 2]`. It is `0` for the same shape at any shift
and any positive scale, and grows the less the two can be made to
overlap. A negated shape is a different shape: a single bump and its
negation score `1`. A long sine wave and its negation score low,
since a half-period shift lines most of them up. If either series is all zeros
there is no shape to compare, and the distance is `1`.

SBD ignores scale but not level. Adding a constant to one series
changes the distance, because the cross-correlation is taken on the raw
values. Standardise both first unless the level is part of what you
want compared:

```rust,no_run
use gannet::standardize;
use gannet::stats::sbd;

# let (x, y) = (vec![1.0, 3.0, 2.0, 5.0], vec![11.0, 13.0, 12.0, 15.0]);
let d = sbd(&standardize(&x), &standardize(&y))?;
# Ok::<(), gannet::DistanceError>(())
```

`kshape` does this for you.

With the `spectral` feature (on by default) the cross-correlation runs
through an FFT, at `O((n + m) log(n + m))`. For short pairs, where
`n · m` is at most 2 304, and without the feature, it is a direct
`O(n·m)` sum. Unlike DTW, SBD doesn't stretch: two copies of a shape
at different speeds are still apart.

## Lower bound: LB_Keogh

`lb_keogh(x, y, w)` builds the band that `y` can reach within `±w`
steps and measures how far `x` falls outside it. That is never more
than `dtw_with_window(x, y, Some(w))`, and it costs `O(n)`. Both series
must be the same length.

The use is skipping work in a nearest-neighbour search. A candidate
whose bound already exceeds the best distance found can't win, so DTW
never runs on it:

```rust,no_run
use gannet::stats::{dtw_with_window, lb_keogh};

# let query = vec![0.0, 1.0, 2.0, 1.0, 0.0, 0.0];
# let candidates = vec![vec![0.0, 0.0, 1.0, 2.0, 1.0, 0.0], vec![5.0; 6]];
let w = 2;
let mut best = (usize::MAX, f64::INFINITY);
for (i, c) in candidates.iter().enumerate() {
    if lb_keogh(&query, c, w)? >= best.1 {
        continue; // can't beat the best so far
    }
    let d = dtw_with_window(&query, c, Some(w))?;
    if d < best.1 {
        best = (i, d);
    }
}
# Ok::<(), gannet::DistanceError>(())
```

DTW k-means runs this pruning inside its assignment step, along with
an early exit from DTW once a running cost passes the best found. See
[How this implementation differs](./clustering.md#how-this-implementation-differs).

## Many series at once

`Metric` names one distance, so a matrix function or a clustering
model can be told which to use:

| Value | Distance |
| --- | --- |
| `Metric::Euclidean` | `euclidean` |
| `Metric::dtw()` or `Metric::Dtw { window: None }` | `dtw` |
| `Metric::Dtw { window: Some(w) }` | `dtw_with_window(.., Some(w))` |
| `Metric::SoftDtw { gamma }` | `soft_dtw` |
| `Metric::Sbd` | `sbd` |

`metric.distance(x, y)` measures one pair.

`pairwise_distances(&series, metric)` returns the full `n × n` matrix:
symmetric, with a zero diagonal, each pair computed once, in parallel.
`cross_distances(&a, &b, metric)` returns the `a.len() × b.len()`
matrix from every series in `a` to every series in `b`.

```rust,no_run
use gannet::stats::{cross_distances, pairwise_distances, Metric};

let series = vec![
    vec![0.0, 1.0, 2.0],
    vec![0.0, 0.0, 1.0, 2.0],
    vec![5.0, 5.0, 5.0],
];
let d = pairwise_distances(&series, Metric::dtw())?;
// d[0][1] == 0.0, d[0][2] == d[2][0]

let new = vec![vec![0.0, 1.0, 1.0, 2.0]];
let to_each = cross_distances(&new, &series, Metric::Dtw { window: Some(1) })?;
# Ok::<(), gannet::DistanceError>(())
```

The collection can hold anything that implements `AsRef<[f64]>`:
`Vec<f64>`, `&[f64]`, or fixed-size arrays. Under SBD each series is transformed by FFT once
for the whole matrix, not once per pair. Under soft-DTW the diagonal
holds `soft_dtw(x, x)`, which isn't zero.

The pairwise matrix feeds
[`kmedoids_precomputed`](./clustering.md#k-medoids) and
[`silhouette_score`](./clustering.md#choosing-k), so you compute it once
and reuse it for every `k`. Both reject negative entries, so a soft-DTW
matrix with any negative value won't go in. Use DTW for those, or build
the matrix from `soft_dtw_divergence` yourself.

## Errors

`DistanceError` covers `Empty` (a series with no values), `NonFinite`
(a NaN or infinity), `TooLarge` (a value past 1e140 in magnitude, whose
square could overflow), `LengthMismatch` (`euclidean`, `lb_keogh`, and
`Metric::Euclidean` matrices on series of different lengths), and
`InvalidGamma`.
