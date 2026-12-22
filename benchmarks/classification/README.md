# UCR classification benchmarks

[30-dataset results](EXPANDED.md) · [Expanded measurements](expanded.json)
· [Six-dataset results](RESULTS.md) · [Original measurements](results.json)

Compare the Python API of a local release build of Gannet with aeon on
univariate UCR problems. The selection mixes short and long series, binary
and multiclass labels, and different train/test size ratios. These small
problems don't measure scaling to large training sets.

## Expanded comparison

The [expanded list](expanded.txt) includes the six original problems plus
24 more from aeon's UCR2019 list. All have finite, equal-length univariate
series. We selected problems with manageable unrestricted DTW runtimes
and included several long series and larger test splits. PickupGestureWiimoteZ
was excluded because its lengths vary. MedicalImages takes its place.
The six original problems were timed again for this comparison.

After the environment setup below, run from the repository root

```sh
AEON_DATA=/tmp/gt-ucr-data /tmp/gt-ucr-venv/bin/python benchmarks/classification/run.py --expanded
/tmp/gt-ucr-venv/bin/python benchmarks/classification/report.py --expanded
```

Aeon downloads uncached datasets on demand. The expanded run writes
`expanded.json` after each complete dataset and classifier pair. Add
`--resume` to continue an interrupted run with the same build and settings.
The expanded report writes `EXPANDED.md` separately from the six-dataset report.

## Method

Use aeon's original train and test splits without resampling or additional
normalization. Both libraries receive the same contiguous float64 arrays and
integer labels encoded from the training classes. Evaluate the fraction of
correct predictions across each complete test split.

| Model | Matched settings |
|---|---|
| DTW-1NN | One neighbor, unrestricted alignment, uniform voting |
| Catch22 | 22 features, undefined values replaced with zero, 100 bootstrap trees with Gini splits |
| MiniROCKET | 10,000 requested features, 32 maximum dilations per kernel, standardization, ridge penalty 1 |

For aeon, set `catch24=False` and supply a scikit-learn random forest.
Supply `RidgeClassifier` to MiniROCKET to avoid timing penalty selection
against a fixed penalty. The implementations can differ in feature
calculation, sampling, split rules and numerical precision. The same seed
doesn't imply identical forests or kernels.

Set thread limits to one before imports. Warm each classifier on GunPoint
before collecting timings to exclude initial JIT compilation. Time the public
constructor and fit together, then one batch prediction, using wall time.
Include feature processing and API overhead. Exclude imports, data loading,
label encoding, scoring and model disposal. Alternate library order across
datasets and seeds. Use seeds 42, 43 and 44, with three identical configurations
for deterministic DTW. These runs measure timing variation and model
randomness on fixed splits. Small accuracy differences can reflect a single
test case.

## Reproduce

From the repository root with Rust, uv and maturin installed, run

```sh
uv venv --python 3.12 /tmp/gt-ucr-venv
uv pip install --python /tmp/gt-ucr-venv/bin/python aeon==1.7.0 numpy==2.5.5 numba==0.68.1 scipy==1.18.1 scikit-learn==1.9.1
maturin build --release -m gannet-py/Cargo.toml -i /tmp/gt-ucr-venv/bin/python -o /tmp/gt-ucr-wheel
uv pip install --python /tmp/gt-ucr-venv/bin/python /tmp/gt-ucr-wheel/*.whl
AEON_DATA=/tmp/gt-ucr-data /tmp/gt-ucr-venv/bin/python benchmarks/classification/run.py
/tmp/gt-ucr-venv/bin/python benchmarks/classification/report.py
```

The first run downloads Coffee, ECG200 and SyntheticControl through aeon.
GunPoint, ArrowHead and ItalyPowerDemand ship with aeon. Running the scripts
replaces the JSON measurements and generated report in this directory.

## MiniROCKET optimization comparison

`baseline.json` preserves the original run before Gannet cached weighted
inputs, skipped trimmed convolution outputs and grouped ridge dot products
into 2×2 blocks. Both local builds use version 0.1.5. The report compares
the saved baseline with the new measurements in `results.json`. Rerunning
the scripts keeps the baseline intact. Use the aeon timings from the same
run when comparing libraries.

## Expanded run notes

The optimized 0.1.5 wheel produced the same correct counts as the previous
six-dataset run for every classifier and seed. MedicalImages ran after a
checkpoint restart with the same environment and fresh warm-up.

On DistalPhalanxOutlineAgeGroup, aeon's scikit-learn ridge solver warned
about ill-conditioning and used a least-squares fallback on one fit. All
three runs returned predictions and remain in the report. Excluding that
dataset changes MiniROCKET's aggregate speedup from 1.54× to 1.59× and
its mean accuracy gap from −0.02 to −0.05 percentage points.

MedicalImages accounts for about 24% of aeon's total DTW time. The median
per-dataset speedup in the expanded report gives that problem the same
weight as each other dataset.
