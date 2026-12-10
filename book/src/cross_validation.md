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

```rust,no_run
use gannet::splitters::SlidingWindowSplit;

let cv = SlidingWindowSplit::new(48, 12);
```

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

```rust,no_run
# use gannet::splitters::ExpandingWindowSplit;
let cv = ExpandingWindowSplit::new(48, 12)
    .with_step(1)    // move one point per fold: many overlapping folds
    .with_gap(2);    // skip 2 points between train and test
```

`step` is how far the split point moves between folds. It defaults to
the horizon, so the test windows sit end to end. A smaller step gives
more folds, and their test windows overlap, so the fold scores are
correlated.

`gap` skips points between the end of training and the start of
testing. Set it when the newest observations aren't in hand at
forecast time, such as data that arrives two periods late.

## What `split` returns

`split(n)` takes the series length and returns a `Vec<Split>`,
earliest fold first. A `Split` holds two index ranges, `train` and
`test`, and `fold.slices(&y)` turns them into slices. The ranges work
on anything indexed like the series, so you can slice exogenous
regressors with the same fold:

```rust,no_run
# use gannet::splitters::ExpandingWindowSplit;
# let (y, x): (Vec<f64>, Vec<f64>) = (vec![], vec![]);
for fold in ExpandingWindowSplit::new(48, 12).split(y.len()) {
    let (y_train, y_test) = fold.slices(&y);
    let (x_train, x_test) = fold.slices(&x);
}
```

Only folds with a full horizon of test points come back, so a few
observations at the end can go unused. A series too short for one fold
gives an empty list. `split` panics if the training size, horizon, or
step is zero.
