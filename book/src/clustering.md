# Time-series clustering

`gannet::models::clustering` groups series by shape, with no labels.
Each model takes a collection of series, one slice per series, and
returns a fit with a label per series and one representative per
cluster. It needs the `models` feature, which is on by default.
`kmeans`, `kshape`, `kmedoids`, and their options and fit types are
also re-exported at the crate root.

```rust,no_run
use gannet::stats::Metric;
use gannet::{kmeans, KMeansOpts};

// Two shapes, each seen at three different speeds.
let rise = |n: usize| -> Vec<f64> { (0..n).map(|t| t as f64 / n as f64).collect() };
let peak = |n: usize| -> Vec<f64> {
    (0..n).map(|t| 1.0 - (2.0 * t as f64 / n as f64 - 1.0).abs()).collect()
};
let series = vec![rise(20), peak(20), rise(25), peak(25), rise(30), peak(30)];

let fit = kmeans(&series, KMeansOpts::new(2).with_metric(Metric::dtw()))?;
// fit.labels: rises in one cluster, peaks in the other.
let new_label = fit.predict(&[rise(22)])?[0];
# Ok::<(), gannet::ClusteringError>(())
```

The distances these models use are covered in
[Distances between series](./distances.md). `cargo run --example
clustering` runs every model in this chapter on synthetic series with
known classes.

## Which one to use

| Your series | Model | Why |
| --- | --- | --- |
| Aligned in time, equal length | `kmeans` with `Metric::Euclidean` | Fastest. A pointwise mean is a fine average when nothing is shifted. |
| One shape at different speeds or offsets | `kmeans` with `Metric::Dtw { window: Some(w) }` | DTW lines the series up and DBA averages them without smearing the shape. |
| As above, and DBA centroids look spiky | `kmeans` with `Metric::SoftDtw { gamma }` | The soft-DTW barycenter is a smoother average. |
| Shapes that differ in shift, scale, and level, equal length | `kshape` | Each comparison is an FFT, so it scales to long series. |
| You want real series as the centres, any distance, or outliers | `kmedoids` | Medoids are inputs, and outliers pull them less than a mean. |
| You already have a distance matrix | `kmedoids_precomputed` | Works on any symmetric non-negative matrix. |

k-Shape doesn't stretch time. Two series that trace one shape at
different speeds belong with DTW. k-medoids computes all `n·(n − 1) / 2`
pairwise distances up front, so it is the costly choice past a few
thousand series.

## k-means

`kmeans` starts from `k` seeds chosen by greedy k-means++, then
repeats two steps: assign each series to its nearest centroid, and
replace each centroid with the average of its members. The metric decides what
"nearest" and "average" mean:

| Metric | Average | Lengths |
| --- | --- | --- |
| `Metric::Euclidean` | pointwise mean | must agree |
| `Metric::Dtw { window }` | DTW barycenter averaging ([`dba`](#averaging-on-its-own)) | may differ |
| `Metric::SoftDtw { gamma }` | soft-DTW barycenter, by L-BFGS | may differ |

```rust,no_run
use gannet::stats::Metric;
use gannet::{kmeans, KMeansOpts};

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
let opts = KMeansOpts::new(3)
    .with_metric(Metric::Dtw { window: Some(6) })
    .with_n_init(5)
    .with_seed(42);
let fit = kmeans(&series, opts)?;

println!("labels   {:?}", fit.labels);
println!("inertia  {:.3}", fit.inertia);
println!("{} iterations, converged: {}", fit.n_iter, fit.converged);
# Ok::<(), gannet::ClusteringError>(())
```

Options:

| Method | Default | Meaning |
| --- | --- | --- |
| `with_metric(m)` | `Metric::Euclidean` | The distance. `Metric::Sbd` is refused: use `kshape`. |
| `with_n_init(n)` | `1` | Random starts. The fit with the lowest inertia is kept. |
| `with_max_iter(n)` | `50` | Most assign-then-average rounds per start. |
| `with_tol(t)` | `1e-6` | Stop once a round lowers the inertia by less than this fraction. |
| `with_seed(s)` | `0` | Seed for the greedy k-means++ draws. |
| `with_barycenter_iter(n)` | `10` | Most DBA passes, or soft-DTW L-BFGS steps, per centroid per round. |

k-means finds a local optimum, and which one depends on the seeds.
Raise `n_init` before anything else when the clusters look wrong.

A start stops once a round lowers the inertia by less than `tol`,
relatively. Under `Metric::Euclidean` it also stops when no label
changes, since unchanged labels mean unchanged means. Under DTW and
soft-DTW it doesn't: each round refines the centroids only a few
passes, so they keep improving after the labels settle, and only the
inertia says when to stop.

The input must hold at least `k` series that differ under the metric.
With fewer, seeding can't find `k` different centres and `kmeans`
returns `TooFewDistinctSeries`.

Under DTW, each round's DBA starts from the previous centroid, so a
few passes per round are enough. A window cuts the cost of each
comparison from `O(n²)` to `O(n·w)`, and often gives better clusters
because it keeps the alignment from pairing far-apart times.

`KMeansFit` holds:

| Field | Meaning |
| --- | --- |
| `labels` | The cluster of each input series, in `0..k`. |
| `centroids` | One per cluster. Under DTW and soft-DTW a centroid has the length of the series it grew from. |
| `inertia` | Summed cost of each series to its centroid: the squared distance under Euclidean and DTW, the soft-DTW value under soft-DTW. |
| `n_iter`, `converged` | Rounds run by the start that was kept, and whether it settled before `max_iter`. |
| `metric` | The distance it was fitted with. |

Under soft-DTW the inertia can be negative, for the reasons given in
[Soft-DTW](./distances.md#soft-dtw). Compare inertias only between
fits with the same metric and the same `gamma`.

## k-Shape

`kshape` clusters by the [shape-based distance](./distances.md#shape-based-distance),
which ignores where in time a shape sits and how large it is. Every
series is standardised to zero mean and unit variance first, so level
and scale drop out too. All series must be the same length.

```rust,no_run
use gannet::{kshape, KShapeOpts};

// A bump and a step, each at three positions.
let bump = |at: usize| -> Vec<f64> {
    (0..32).map(|t| if (at..at + 4).contains(&t) { 1.0 } else { 0.0 }).collect()
};
let step = |at: usize| -> Vec<f64> {
    (0..32).map(|t| if t >= at { 1.0 } else { 0.0 }).collect()
};
let series = vec![bump(4), step(10), bump(12), step(14), bump(20), step(18)];

let fit = kshape(&series, KShapeOpts::new(2).with_n_init(3))?;
// fit.labels groups the bumps together and the steps together.
# Ok::<(), gannet::ClusteringError>(())
```

Each centroid is the shape that correlates best with its members once
they are shifted into line ([`shape_extraction`](#averaging-on-its-own)),
standardised. The inertia is the summed SBD to the centroids.
`KShapeOpts` takes `with_n_init`, `with_max_iter` (default 100), and
`with_seed`. `KShapeFit` has `labels`, `centroids`, `inertia`,
`n_iter`, and `converged`.

k-Shape's inertia can rise from one round to the next. The fit keeps
the best round seen. A start stops when the labels repeat, or after 10
rounds without a new best. Like `kmeans`, it returns
`TooFewDistinctSeries` when fewer than `k` series differ in shape.

## k-medoids

`kmedoids` is k-means with real series as the centres. Each cluster's
medoid is the member with the smallest total distance to the rest. It
works with any `Metric`, the centres are series you can plot and read,
and outliers pull them less than they pull a mean.

```rust,no_run
use gannet::stats::Metric;
use gannet::{kmedoids, KMedoidsOpts};

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
let fit = kmedoids(&series, KMedoidsOpts::new(3).with_metric(Metric::Sbd))?;

println!("medoids are series {:?}", fit.medoid_indices);
let first_centre: &Vec<f64> = &fit.medoids[0]; // a copy of an input
# Ok::<(), gannet::ClusteringError>(())
```

The default metric is unconstrained DTW. `KMedoidsOpts` also takes
`with_n_init`, `with_max_iter` (most swaps per start, default 100), and
`with_seed`, and `with_init`. The inertia is the summed distance to the medoids, not
squared. Under soft-DTW the matrix is shifted so its smallest entry is
zero before the search, which doesn't change which medoids win, and the
inertia is reported on the shifted values.

`with_init(KMedoidsInit::Random)` starts every run from `k` series
drawn uniformly at random instead of from PAM's BUILD step. BUILD costs
about `k` passes over the matrix, so the random start is faster on a
large collection: about half the time at 2000 series and `k = 10`. The
price is a result that depends on the seed. One random start can end
worse than BUILD would, so pair it with `with_n_init`.

The cost is the full pairwise matrix: `n·(n − 1) / 2` distance
evaluations, in parallel, and `O(n²)` memory. After that the search
never touches the series again.

### From a distance matrix

`kmedoids_precomputed` skips the distance step. Pass any square,
symmetric matrix with finite, non-negative entries.

```rust,no_run
use gannet::models::clustering::kmedoids_precomputed;
use gannet::stats::{pairwise_distances, Metric};
use gannet::KMedoidsOpts;

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
let dist = pairwise_distances(&series, Metric::Dtw { window: Some(6) })?;
let fit = kmedoids_precomputed(&dist, KMedoidsOpts::new(3))?;
// fit.medoids holds row indices; fit.labels the cluster of each row.
# Ok::<(), gannet::ClusteringError>(())
```

It returns a `KMedoidsAssignment` with `labels`, `medoids` (row
indices), `inertia`, `n_iter`, and `converged`. The metric in the
options is ignored.

## Averaging on its own

The averaging step of each model is a public function. Use them to
summarise a group of series you already have.

| Function | Minimises | Lengths |
| --- | --- | --- |
| `euclidean_barycenter(&series)` | summed squared Euclidean distance (the pointwise mean) | must agree |
| `dba(&series, opts)` | summed squared DTW distance | may differ |
| `soft_dtw_barycenter(&series, gamma, opts)` | summed soft-DTW | may differ |
| `shape_extraction(&series, reference)` | the k-Shape centroid: largest total squared correlation with the aligned inputs | must agree |

```rust,no_run
use gannet::models::clustering::{dba, euclidean_barycenter, BarycenterOpts};

// One bump, at three different times.
let bump = |at: usize| -> Vec<f64> {
    (0..12).map(|t| if t == at { 1.0 } else { 0.0 }).collect()
};
let series = vec![bump(3), bump(5), bump(7)];

let mean = euclidean_barycenter(&series)?;  // three bumps of height 1/3
let center = dba(&series, BarycenterOpts::new())?; // one bump of height 1
# Ok::<(), gannet::ClusteringError>(())
```

The pointwise mean of series that are out of step smears their common
shape flat. DBA (Petitjean, Ketterlin and Gançarski, 2011) aligns every
input to the current average by DTW, then replaces each point of the
average with the mean of the input points aligned to it. Its cost never
rises from one pass to the next. The soft-DTW barycenter (Cuturi and
Blondel, 2017) runs L-BFGS on the exact soft-DTW gradient. It's
smoother than DBA and less prone to the spikes DBA can produce.

`BarycenterOpts` sets `with_max_iter` (default 30), `with_tol` (default
`1e-5`), and `with_window` (a Sakoe-Chiba radius for DBA's alignments,
ignored by the soft-DTW barycenter). DBA stops when a pass lowers the
cost by less than `tol`, relatively. The soft-DTW barycenter stops when
the gradient norm falls below it.

`dba` and `soft_dtw_barycenter` pick their own start, and the result
takes the start's length. `dba_with_init` and
`soft_dtw_barycenter_with_init` take a start you choose, which also
fixes the length, and optional per-series weights:

```rust,no_run
use gannet::models::clustering::{dba_with_init, BarycenterOpts};

let series = vec![vec![0.0; 10], vec![4.0; 10]];
let init = vec![1.0; 10];
let skewed = dba_with_init(&series, &init, Some(&[3.0, 1.0]), BarycenterOpts::new())?;
// every value is 1.0: the first series counts three times
# Ok::<(), gannet::ClusteringError>(())
```

`shape_extraction` standardises its inputs, shifts each one into line
with `reference` by its best cross-correlation, and returns the
standardised shape that fits them best. With `None` as the reference
the inputs are taken as already aligned.

## Choosing k

`silhouette_score(&dist, &labels)` rates a clustering without ground
truth. For each series, `a` is its mean distance to the rest of its own
cluster and `b` its mean distance to the nearest other cluster. Its
silhouette is `(b − a) / max(a, b)`, and the score is the mean over all
series. Near `1` means tight, well-separated clusters, near `0` means
series sit on boundaries, and below `0` means many are closer to
another cluster than their own.

Fit several values of `k` and keep the one that scores highest. Compute
the distance matrix once and reuse it:

```rust,no_run
use gannet::models::clustering::silhouette_score;
use gannet::stats::{pairwise_distances, Metric};
use gannet::{kmeans, KMeansOpts};

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
let metric = Metric::Dtw { window: Some(6) };
let dist = pairwise_distances(&series, metric)?;

let mut best = (0, f64::NEG_INFINITY);
for k in 2..=8 {
    let fit = kmeans(&series, KMeansOpts::new(k).with_metric(metric).with_n_init(3))?;
    let score = silhouette_score(&dist, &fit.labels)?;
    println!("k = {k}: silhouette {score:.3}");
    if score > best.1 {
        best = (k, score);
    }
}
# Ok::<(), gannet::ClusteringError>(())
```

Measure the silhouette with the distance the model clustered by. It
needs at least two non-empty clusters, and a series alone in its
cluster scores `0`. `silhouette_samples` returns the per-series values,
which show which series sit badly. The matrix must be non-negative, so
use DTW rather than raw soft-DTW for it.

The silhouette is a guide, not a test. It favours compact, round
clusters, and two classes that look alike under the chosen distance can
score better merged than apart.

## Scoring against known classes

When you know the true classes, `adjusted_rand_index(&labels, &classes)`
says how well a clustering recovers them. It counts the pairs of series
that the two labelings treat the same way (together in both, or apart
in both) and corrects for chance.

```rust,no_run
use gannet::models::clustering::adjusted_rand_index;

// The same grouping under different names.
let ari = adjusted_rand_index(&[0, 0, 1, 1, 2], &[2, 2, 0, 0, 1])?;
// ari == 1.0
# Ok::<(), gannet::ClusteringError>(())
```

`1` means the labelings agree up to renaming the clusters. Random labels
score near `0`, and it can go negative. The cluster numbers themselves
carry no meaning, so never compare `labels` with `classes` element by
element.

## Labelling new series

Every fit has `predict`, which returns the nearest cluster for each new
series, and `distances`, which returns the distance from each new series
to every centroid or medoid, one row per series.

```rust,no_run
use gannet::stats::Metric;
use gannet::{kmeans, KMeansOpts};

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
# let new_series: Vec<Vec<f64>> = series[..4].to_vec();
let fit = kmeans(&series, KMeansOpts::new(3).with_metric(Metric::dtw()))?;

let labels = fit.predict(&new_series)?;
let d = fit.distances(&new_series)?; // d[i][c]: series i to centroid c
# Ok::<(), gannet::ClusteringError>(())
```

`KMeansFit::distances` returns distances, not the squared costs summed
in the inertia, and soft-DTW values under soft-DTW. `KShapeFit`
standardises the new series first. Under `Metric::Euclidean` and for
k-Shape the new series must have the length the model was fitted on.

## Seeds and reproducibility

Every model is seeded. The same input and options give the same fit,
bit for bit, on any number of threads. Start `i` of `n_init` uses seed
`seed + i`, so raising `n_init` keeps the earlier starts and can only
lower the inertia of the fit returned.

`kmedoids` is the exception to "random starts": its first start is
PAM's BUILD step, which is deterministic and ignores the seed. With the
default `n_init = 1` the seed has no effect. Later starts use greedy
k-means++ seeds. Under `KMedoidsInit::Random` every start, the first
included, is a random draw from the seed.

## Unequal lengths

DTW and soft-DTW compare series of different lengths, so `kmeans` under
those metrics, `kmedoids` under DTW, soft-DTW, or SBD, `dba`, and
`soft_dtw_barycenter` all accept a ragged collection:

```rust,no_run
use gannet::stats::Metric;
use gannet::{kmeans, KMeansOpts};

# let series: Vec<Vec<f64>> = (0..30)
#     .map(|i| (0..60).map(|t| (t as f64 * 0.1 * (1 + i % 3) as f64).sin()).collect())
#     .collect();
// Trim each series to a different length between 52 and 60.
let ragged: Vec<Vec<f64>> = series
    .iter()
    .enumerate()
    .map(|(i, s)| s[..60 - 2 * (i % 5)].to_vec())
    .collect();
let fit = kmeans(&ragged, KMeansOpts::new(3).with_metric(Metric::dtw()))?;
# Ok::<(), gannet::ClusteringError>(())
```

A k-means centroid takes the length of the series it was seeded from,
so centroids can differ in length from each other. Euclidean k-means,
`kshape`, `shape_extraction`, and `euclidean_barycenter` need equal
lengths and return `LengthMismatch` otherwise. Between series of
different lengths a DTW window is a slanted band, as in `tslearn` and
`dtaidistance`: for `x` longer than `y` by `d`, point `i` may match
`i − d − window ..= i + window`. See [The window](./distances.md#the-window).

## How this implementation differs

The methods are the published ones. These are the choices made in
carrying them out:

- k-means and k-Shape seed with greedy k-means++ under the model's own
  distance: Euclidean, DTW with the chosen window, or SBD. Each centre
  after the first is the best of `2 + floor(ln k)` candidates drawn by
  the k-means++ rule, the one that lowers the total cost most, as in
  scikit-learn. Soft-DTW k-means seeds by unconstrained DTW, because
  soft-DTW values can be negative and k-means++ needs non-negative
  weights. Later k-medoids starts use greedy k-means++ on the distance
  matrix.
- When fewer than `k` series differ under the distance, k-means and
  k-Shape return `TooFewDistinctSeries` instead of fitting duplicate
  centres.
- Euclidean k-means stops when the labels repeat or the inertia stops
  falling. DTW and soft-DTW k-means stop only on the inertia tolerance,
  because their centroids keep improving with the labels fixed.
- DTW fills its cost table two rows at a time, so the two chains of
  dependent cells overlap in the processor. The result is the same, bit
  for bit, as the row-by-row loop.
- DTW k-means assigns each series by first measuring its previous
  centroid, then skipping any centroid whose LB_Keogh bound already
  loses (when all lengths agree), and abandoning a DTW computation as
  soon as its running cost passes the best found. None of this changes
  the costs. A tie keeps the series in its previous cluster.
- `dba` and `soft_dtw_barycenter` start from the better of two
  candidates: the pointwise mean, when the lengths agree, and the input
  with the lowest total DTW cost to the others, chosen among up to 32
  evenly spaced inputs. Inside k-means, DBA starts from the previous
  centroid instead.
- k-Shape returns the best round seen rather than the last, since its
  inertia can rise between rounds. Each series is transformed by FFT
  once for the whole fit, not once per comparison. The centroid's
  leading eigenvector comes from power iteration applied to the aligned
  members directly, so the `m × m` matrix is never built or decomposed.
- k-medoids runs PAM's BUILD step, then swaps eagerly as in FasterPAM
  (Schubert and Rousseeuw, 2021): one `O(n)` pass scores a candidate
  against all `k` medoids at once, and the candidate is swapped in as
  soon as it helps. It stops when a full pass over the candidates finds
  no improving swap, which is a local optimum of the k-medoids cost.
- Soft-DTW evaluates its smooth minimum, `ln(1 + exp(−t))`, from a
  table of degree-7 polynomials on pieces of width 1/8 over `[0, 37)`,
  with interpolation error below `1e-15`, instead of calling `exp` and
  `ln_1p` in every cell. The gradient keeps the weights the forward
  pass already computed for each cell, so the backward pass needs no
  exponentials.
- Parallel work splits into fixed-size pieces and combines them in a
  fixed order, so results don't depend on the thread count.

## Errors

`ClusteringError` covers `Distance` (wrapping a `DistanceError`: an
empty, non-finite or oversized series, a length mismatch, or a bad
`gamma`),
`InvalidK` (`k` of zero), `TooFewSeries` (fewer series than clusters),
`TooFewDistinctSeries` (`kmeans` or `kshape` given fewer than `k`
series that differ under the distance), `UnsupportedMetric` (`kmeans` with `Metric::Sbd`), `InvalidMatrix` (a
distance matrix that isn't square and symmetric with finite,
non-negative entries and a zero diagonal), `InvalidLabels` (labels of the wrong length, or
fewer than two clusters for the silhouette), and `InvalidWeights`.

## Checked against other implementations

Measured on 2026-12-11 on an Apple M2 Pro (12 cores), macOS 27.2.1,
rustc 1.100.1, against tslearn 0.10.0, dtaidistance 2.5.1, aeon 1.6.0,
kshape 1.0.6, kmedoids 0.5.5 and scikit-learn-extra 0.3.1. The full
tables, the raw output and the commands to rerun them are in
[`benchmarks/clustering/RESULTS.md`](https://github.com/joseph-ruskiewicz/gannet/blob/main/benchmarks/clustering/RESULTS.md).
The parity checks are `tests/distances_reference.rs`,
`tests/clustering_reference.rs` and `tests/clustering_upstream_ported.rs`.

### Parity

The fixtures hold reference outputs from the Python libraries, so the
tests run without Python.

| gannet | Reference | Cases | Max abs diff |
| --- | --- | --- | --- |
| `dtw` | tslearn, dtaidistance, aeon | 90 each | 7.1e-15 |
| `dtw_with_window`, equal lengths | tslearn, dtaidistance, aeon | 282 to 318 each | 1.4e-14 |
| `dtw_with_window`, unequal lengths | tslearn, dtaidistance | 282 each | 1.4e-14 |
| `dtw_path` | tslearn (138 of 138 paths identical) | 90 | 7.1e-15 |
| `soft_dtw` | tslearn, aeon | 360 each | 6.2e-11 |
| `sbd` | tslearn, kshape, aeon | 42 to 90 each | 5.6e-16 |
| `lb_keogh` | tslearn | 192 | 2.8e-14 |
| `dba_with_init` | tslearn, aeon | 24, 15 | 3.3e-16 |
| `shape_extraction` | tslearn, kshape (up to sign) | 8 each | 1.3e-10 |
| `silhouette_score`, `adjusted_rand_index` | scikit-learn | 12, 28 | 3.3e-16 |

On top of these, 68 test cases ported from the tslearn, dtaidistance
and aeon test suites pass.

The two optimisers differ. From the same start, the soft-DTW barycenter
reaches a lower objective than tslearn's in 23 of 24 cases. The
exception stops at -5.2682 after 10 iterations where tslearn reaches
-5.2795. On 16 k-medoids problems, the default single start (BUILD,
then swaps) matches `kmedoids.pam` in 15 and beats it in one, and the
best of 10 starts matches FasterPAM's best of 10 in all 16. The single
start is worse than scikit-learn-extra's `alternate` method on two of
them (152.04 vs 149.51, 235.02 vs 227.18).

### Clustering quality

Mean over 10 seeds of one start each on UCR datasets, z-normalised,
inertia scored the same way for every library (lower is better). This
is DTW k-means:

| Dataset | gannet ARI | tslearn ARI | aeon ARI | gannet inertia | tslearn inertia | aeon inertia |
| --- | --- | --- | --- | --- | --- | --- |
| Trace | 0.699 | 0.664 | 0.669 | 104.90 | 100.94 | 234.17 |
| CBF | 0.751 | 0.748 | 0.763 | 11507.36 | 11451.10 | 11760.97 |
| ECG200 | 0.058 | 0.074 | 0.108 | 1056.46 | 1024.33 | 1027.66 |
| GunPoint | -0.004 | -0.005 | -0.005 | 191.48 | 182.04 | 189.19 |
| TwoPatterns | 0.886 | 0.900 | 0.886 | 7909.42 | 8244.49 | 8215.21 |

Over these 10 seeds tslearn's mean single-start inertia is lower than
gannet's on four of the five datasets, and gannet's is lower on
TwoPatterns. Ten seeds can't settle gaps this small. A 50-seed rerun
on ECG200, GunPoint and Trace puts the two within 1% of each other:
1029.4 against 1035.7, 188.7 against 188.2, and 101.7 against 100.7.
One start can land far from the best one, so raise `n_init` before
reading much into a single fit.

k-Shape and k-medoids:

| Dataset | gannet k-Shape inertia | lowest other k-Shape | gannet k-medoids inertia | aeon PAM inertia |
| --- | --- | --- | --- | --- |
| Trace | 4.908 | 8.338 (aeon) | 173.79 | 173.79 |
| CBF | 176.65 | 179.55 (kshape) | 3515.95 | 3515.95 |
| ECG200 | 22.155 | 20.540 (kshape) | 487.20 | 487.94 |
| GunPoint | 10.850 | 10.239 (kshape) | 238.67 | 240.59 |
| TwoPatterns | 280.76 | 280.81 (tslearn) | 2909.76 | 2916.34 |

gannet's k-Shape has the highest mean inertia of the four
implementations on ECG200 and GunPoint, and the lowest on the other
three. Its k-medoids matches or beats aeon's PAM everywhere.

### Speed

Median milliseconds, on one thread unless marked, with the machine idle:

| Task | gannet | Fastest reference |
| --- | --- | --- |
| DTW, two series of 1 000 | 1.11 | 3.93 (aeon) |
| DTW, two series of 5 000, window 500 | 5.32 | 18.67 (aeon) |
| DTW matrix, 200 series of 256 | 1 444, or 167 on 12 threads | 4 799 (aeon), or 697 on 12 threads (dtaidistance) |
| SBD matrix, 1 000 series of 256 | 744, or 89 on 12 threads | 17 268 (aeon) |
| DBA, 100 series of 256, 10 passes | 75 | 460 (tslearn) |
| DTW k-means, 300 x 128, k = 4 | 333 | 3 929 (tslearn) |
| k-Shape, 1 000 x 256, k = 5 | 324 | 4 416 (aeon) |
| k-medoids on a 2 000 x 2 000 matrix, k = 10 | 52.8, or 25.1 on 12 threads | 27.8 (FasterPAM, random start) |

FasterPAM from a random start is faster than gannet's BUILD-then-swap
on one thread, and reaches the same loss on this matrix. The k-means
and k-Shape rows time whole fits, and the libraries ran different
numbers of iterations.
