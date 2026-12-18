# Forecasting and dataset comparisons

[All model timings and scores](results.csv) · [Loader timings and value checks](loaders.csv)

Measured on 2026-12-17 with an Apple M2 Pro, macOS 27.2.1 arm64,
Python 3.12.11 and rustc 1.100.1. The extension used the release profile
from this working tree, based on Gannet 0.1.3. The installed 0.1.3 wheel
doesn't contain the new code.

## What the numbers mean

Each model row gives median milliseconds per call. Each side gets one
untimed warm-up, then runs alternate order. The CSV records the number
of repetitions. Native thread pools are set to one thread. Timings exclude
imports, JIT compilation, data loading and loading model weights. For
MiniROCKET they include both transforms, scaling, fitting the classifier
and prediction. For AutoETS they include model selection. Small timing
differences can change sign on another run.

For matching calculations, the score is the largest absolute difference
between corresponding outputs. Accuracy is the fraction of held-out
classes predicted correctly. MAE is mean absolute error on unseen quarters
in megalitres. Only the two classification rows and AutoETS measure
predictive performance. Matching another library doesn't establish
general forecast quality.

- **AutoETS** took 14.37 ms versus 296.36 ms for sktime. Its MAE was
  higher, 13.69 versus 13.28. The candidate sets and optimization differ.
- **MiniROCKET** with ridge classified 29 of 30 test cases correctly on
  both sides. The sktime pipeline ran slightly faster. Random training
  rows for thresholds differ across the two implementations.
- **Matrix profile** matched STUMPY distances within 4e-13. This check
  compares distances because equal minima can have different indices.
- **TBATS and Chronos** compare adapters with calls to the same backend.
  Their zero differences cover the point estimates and both interval
  endpoints. These rows measure integration overhead.
- **Online seasonal naive** matched batch point forecasts and bounds
  at all 211 origins while keeping only four observations.

## Inputs and reference choices

| Calculation | Input and setup |
| --- | --- |
| Leaderboard and grid | First 216 beer observations. Expanding window starts at 120 with step and horizon 4. NumPy reproduces ranked MAEs for periods 1 and 4, then 2, 3, 4, 8 and 12. |
| Ensemble, conformal and pipeline | Same beer data. Equal-weight naive and seasonal naive, 80% finite-sample lead-wise intervals, and standardization plus differencing and naive forecasts. NumPy and sklearn reproduce the calculations without Gannet's fit objects. |
| Anomalies and changes | Absolute centered rolling z-scores on 1,355 gasoline readings, window 21. PELT on 100 Nile readings, squared loss, minimum segment 8 and penalty 200,000. |
| AutoETS | Beer observations 1–208 for fitting and 209–216 for testing. Period 4, AICc. |
| Direct and multi-output | 216 beer readings, lags 1–4, four forecast steps. Direct OLS uses all available pairs per lead. Multi-output uses shared origins. |
| DTW and MiniROCKET | Separate seeded CBF samples (8 train and 19 test are RNG seeds). 30 train and 15 test for DTW, 60 and 30 for MiniROCKET. Length 128, 9,996 features, sklearn standardization and ridge classifier with alpha 1. |
| Matrix profile | All 1,355 gasoline observations, window 32, exclusion radius 8. |
| Reconciliation | Tourism summed across travel purpose. National total, eight states and 76 regions. Four columns with seeded noise, OLS projection against the SciPy pseudoinverse. |
| VAR and VECM | 187 quarters. VAR uses all five US change columns. VECM uses cumulative sums of the first two to exercise the rank-one solver. Two level lags, unrestricted constant, eight forecast steps. This doesn't test economic cointegration. |
| GARCH | 1,354 log changes in gasoline supply times 100, zero-mean Gaussian GARCH(1,1), eight forecast variances. The two optimizers differ. |
| TBATS | First 80 beer readings, four future quarters, 95% bounds. No Box-Cox, trend or ARMA errors. |
| Online SES | One update per gasoline reading, alpha 0.2, first observation as initial level, eight forecasts. Reference fits once in batch. |
| Online seasonal naive | 218 beer observations, period 4, four-step forecasts from the eighth observation onward. Reference refits at each origin. |
| Chronos-Bolt-Tiny | First 192 A10 values, 12 predictions, CPU inference with 10th, 50th and 90th percentiles. |

The loader script compares all 79,569 numeric values with binary exports
from R. It also checks the panel keys. Timings compare 25 warm calls to
compiled-in data with NumPy parsing local files. The latter includes
file access and skips tourism labels. This comparison reflects different
storage formats and isn't a parsing speed claim.

## Reproduce

Build from this checkout in a fresh Python 3.12 environment. Install Rust
and R first. Get the [six original R objects](../../src/datasets/data/SOURCES.md#forecasting-principles-and-practice)
and the [Chronos-Bolt-Tiny checkpoint](https://huggingface.co/amazon/chronos-bolt-tiny/tree/main).
Set RDATA and BOLT to their respective directories. The model folder needs
config.json and model.safetensors. The checkpoint SHA-256 used here was
`75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32`.
The scripts don't download data or weights.

```sh
python -m pip install -r benchmarks/fpp/requirements.txt ./gannet-py
python benchmarks/fpp/datasets.py "$RDATA"
python benchmarks/fpp/compare.py "$BOLT"
```

The scripts replace the two CSVs. Update the quoted measurements and the
guide when publishing new numbers.
