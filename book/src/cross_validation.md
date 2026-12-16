# Time-series cross-validation

Ordinary k-fold cross-validation shuffles rows, so a model can train
on the future and test on the past. The splitters in
`gannet::splitters` keep time order: each fold trains on one stretch
of the series and tests on the stretch right after it. They're always
built, with no Cargo features needed.

## Expanding window

The training set starts at the first observation and grows at each
fold. This is rolling-origin evaluation, and it mirrors how you'd use
a forecaster: refit on everything so far, then forecast ahead.

```text
initial_train = 4, horizon = 2, n = 10

fold 0   T T T T x x . . . .
fold 1   T T T T T T x x . .
fold 2   T T T T T T T T x x        T = train, x = test
```

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
use gannet::metrics::mase;
use gannet::splitters::ExpandingWindowSplit;
use gannet::{arima, ArimaOpts};

let cv = ExpandingWindowSplit::new(48, 12);   // 48 to start, forecast 12

let mut scores = Vec::new();
for fold in cv.split(y.len()) {
    let (train, test) = fold.slices(&y);
    let fit = arima(train, ArimaOpts::new(1, 1, 1)).unwrap();
    scores.push(mase(test, &fit.forecast(test.len()), train, 12));
}
let cv_mase = scores.iter().sum::<f64>() / scores.len() as f64;
```

{{#endtab }}
{{#tab name="Python" }}

```python
import numpy as np
import gannet_ts as gt

scores = []
for train, test in gt.expanding_window_split(y, 48, 12):   # 48 to start, forecast 12
    fc = gt.arima_forecast(y[train], 12, order=(1, 1, 1))
    scores.append(gt.mase(y[test], fc.mean, y[train], period=12))
cv_mase = np.mean(scores)
```

{{#endtab }}
{{#endtabs }}

## Sliding window

The training set keeps a fixed length and slides forward, dropping the
oldest points. Use it when old data stops being relevant, or to keep
the fitting cost the same at every fold.

```text
train_size = 4, horizon = 2, n = 10

fold 0   T T T T x x . . . .
fold 1   . . T T T T x x . .
fold 2   . . . . T T T T x x
```

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
use gannet::splitters::SlidingWindowSplit;

let cv = SlidingWindowSplit::new(48, 12);
```

{{#endtab }}
{{#tab name="Python" }}

```python
folds = gt.sliding_window_split(y, 48, 12)
```

{{#endtab }}
{{#endtabs }}

## One-call shorthand

If the defaults suit you (step equal to the horizon, no gap), skip the
struct:

```rust,no_run
use gannet::splitters::{expanding_window_split, sliding_window_split};

for fold in expanding_window_split(y.len(), 48, 12) {
    let (train, test) = fold.slices(&y);
}

let folds = sliding_window_split(y.len(), 48, 12);
```

The arguments are the series length, the training size, and the
horizon. These return the same folds as
`ExpandingWindowSplit::new(48, 12).split(y.len())` and its sliding
twin.

## Step and gap

Both splitters take the same two extra settings:

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
# use gannet::splitters::ExpandingWindowSplit;
let cv = ExpandingWindowSplit::new(48, 12)
    .with_step(1)    // move one point per fold: many overlapping folds
    .with_gap(2);    // skip 2 points between train and test
```

{{#endtab }}
{{#tab name="Python" }}

```python
folds = gt.expanding_window_split(
    y, 48, 12,
    step=1,   # move one point per fold: many overlapping folds
    gap=2,    # skip 2 points between train and test
)
```

{{#endtab }}
{{#endtabs }}

`step` is how far the split point moves between folds. It defaults to
the horizon, so the test windows sit end to end. A smaller step gives
more folds, and their test windows overlap, so the fold scores are
correlated.

`gap` skips points between the end of training and the start of
testing. Set it when the newest observations aren't in hand at
forecast time, such as data that arrives two periods late.

## Backtesting a model

`backtest` runs the whole loop: it refits a model on each fold's
training range, forecasts the test range, and keeps the forecasts next
to what happened. It needs the `models` feature.

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
use gannet::metrics::{mae, rmse};
use gannet::splitters::ExpandingWindowSplit;
use gannet::{backtest, backtest_with_intervals, theta, ThetaOpts};

let cv = ExpandingWindowSplit::new(48, 12);

let bt = backtest(&y, cv.split_iter(y.len()), |train| theta(train, ThetaOpts::new()))?;
let per_fold = bt.scores(mae);              // one score per fold
let overall = bt.mean_score(rmse);
let by_lead = bt.scores_by_lead(mae);       // (steps from training cutoff, score)

let bt = backtest_with_intervals(&y, cv.split_iter(y.len()), 0.05, |train| {
    theta(train, ThetaOpts::new())
})?;
let hit_rate = bt.coverage();               // want about 0.95
let interval_score = bt.winkler_score();
# Ok::<(), gannet::BacktestError<gannet::ThetaError>>(())
```

{{#endtab }}
{{#tab name="Python" }}

```python
import gannet_ts as gt

bt = gt.backtest(y, "theta", horizon=12, initial_train=48)
per_fold = bt.scores("mae")               # one score per fold
overall = bt.mean_score("rmse")
by_step = bt.scores_by_horizon("mae")     # entry h: position h + 1 in the test window

bt = gt.backtest(y, "theta", horizon=12, initial_train=48, level=95)
hit_rate = bt.coverage()                  # want about 0.95
interval_score = bt.winkler_score()
```

The model is a name, with its settings as keyword arguments. A fit
error raises `ValueError`.

{{#endtab }}
{{#tab name="Python + Polars" }}

```python
import polars as pl
import gannet_ts.polars as gp

bt = (
    df.group_by("store")
    .agg(bt=gp.backtest("sales", "theta", horizon=12, initial_train=48, level=95))
    .explode("bt")
    .unnest("bt")
)
# store | fold | step | lead | actual | forecast | lower | upper

per_fold = bt.group_by("store", "fold").agg(mae=gp.mae("actual", "forecast"))
overall = bt.group_by("store").agg(rmse=gp.rmse("actual", "forecast"))
by_lead = bt.group_by("lead").agg(mae=gp.mae("actual", "forecast"))
hit_rate = bt.group_by("store").agg(coverage=gp.coverage("actual", "lower", "upper"))
```

One backtest runs per group, and Polars works on the groups in
parallel. Pass `by` and `every` to label each row with its timestamp.

{{#endtab }}
{{#endtabs }}

The closure takes the training slice and returns any fitted model that
implements `Forecaster`: ARIMA, Holt-Winters, Theta, a baseline, or an
`stl_forecast`. A plain function such as `drift` works too. The first
fit error ends the run as `BacktestError::Fit`. Invalid predictors return
`BacktestError::Predictors`.

`scores` and `mean_score` take any metric of `(actual, forecast)`. For
one with more arguments, pass a closure:
`bt.scores(|a, f| mase(a, f, &train, 12))`. Each fold's `actual`,
`forecast`, and `split` are in `bt.folds` if you want to score them
another way.

For custom Rust splits, both ranges must be nonempty and satisfy
`train.start < train.end <= test.start < test.end <= y.len()`.
`BacktestError::InvalidSplit` identifies the zero-based fold, its ranges
and the series length. Earlier folds may already have run.

A custom forecaster must return exactly `test.end - train.end` values
for each output, including the mean, variance and both interval bounds
when requested. `BacktestError::ForecastLength` identifies the fold,
output, expected length and actual length.

With a gap, the model still forecasts from the end of its training
data. The forecasts that land in the gap are dropped, so each kept
forecast is the right number of steps ahead.

For ARIMAX, pass predictors aligned to the full series. The fitting closure
receives each fold’s training rows. Forecasting uses future columns from the
training cutoff through the test end, including any gap.

```rust,no_run
use gannet::{arima_with_predictors, backtest_with_predictors, ArimaOpts};
# use gannet::splitters::ExpandingWindowSplit;
# let (y, x) = (vec![0.0; 120], vec![0.0; 120]);
let cv = ExpandingWindowSplit::new(48, 12).with_gap(2);
let bt = backtest_with_predictors(&y, &[&x], cv.split_iter(y.len()), Some(0.05),
    |train, columns| arima_with_predictors(train, columns, ArimaOpts::new(1, 0, 0)))?;
# Ok::<(), gannet::BacktestError<gannet::ArimaError>>(())
```

`scores_by_horizon` groups by test-window position. Use `scores_by_lead`
to pool by distance from training when folds have gaps.

## What `split` returns

`split(n)` takes the series length and returns a `Vec<Split>`,
earliest fold first. A `Split` holds two index ranges, `train` and
`test`, and `fold.slices(&y)` turns them into slices. The ranges work
on anything indexed like the series, so you can slice predictor
columns with the same fold:

{{#tabs global="api" }}
{{#tab name="Rust" }}

```rust,no_run
# use gannet::splitters::ExpandingWindowSplit;
# let (y, x): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
for fold in ExpandingWindowSplit::new(48, 12).split(y.len()) {
    let (y_train, y_test) = fold.slices(&y);
    let (x_train, x_test) = fold.slices(&x);
}
```

{{#endtab }}
{{#tab name="Python" }}

```python
for train, test in gt.expanding_window_split(y, 48, 12):
    y_train, y_test = y[train], y[test]   # train and test are slices
    x_train, x_test = x[train], x[test]
```

{{#endtab }}
{{#endtabs }}

Only folds with a full horizon of test points come back, so a few
observations at the end can go unused. A series too short for one fold
gives an empty list. `split` panics if the training size, horizon, or
step is zero.
