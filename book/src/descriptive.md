# Descriptive statistics

`gannet::stats` has the usual summary numbers, for a whole series or
over a rolling window. They're always built, with no Cargo features
needed.

## Moments

```rust,no_run
use gannet::stats::{kurtosis, mean, skewness, std_dev, variance};

let m = mean(&y);
let v = variance(&y, 1);   // sample variance, divides by n - 1
let s = std_dev(&y, 1);
let g1 = skewness(&y);
let g2 = kurtosis(&y);     // excess: 0 for a normal distribution
```

`variance` and `std_dev` take `ddof`, the number subtracted from `n`
in the divisor. Pass `1` for the sample variance (R's `var`, pandas'
default) and `0` for the population variance (NumPy's default).

`skewness` and `kurtosis` are the plain moment estimators with no
small-sample correction, the defaults of `scipy.stats.skew` and
`scipy.stats.kurtosis`. `kurtosis` is the excess kind. Add `3` for
Pearson's.

## Quantiles

```rust,no_run
use gannet::stats::{median, quantile, quantiles};

let med = median(&y);
let p90 = quantile(&y, 0.9);
let quartiles = quantiles(&y, &[0.25, 0.5, 0.75]);   // one sort
```

Quantiles interpolate linearly between order statistics, which is
NumPy's default and R's `type = 7`. Each `quantile` call sorts a copy
of the series, so reach for `quantiles` when you want several.

## Rolling windows

```rust,no_run
use gannet::stats::{rolling_max, rolling_mean, rolling_min, rolling_std};

let ma = rolling_mean(&y, 12);
let vol = rolling_std(&y, 12, 1);
let (lo, hi) = (rolling_min(&y, 12), rolling_max(&y, 12));
```

The rolling functions include `rolling_sum`, `rolling_mean`, `rolling_var`,
`rolling_std`, `rolling_min`, `rolling_max`, `rolling_median`, and `rolling_quantile`. Each uses a trailing
window, so entry `i` covers `y[i + 1 - window ..= i]`. The output is as
long as the input, and the first `window - 1` entries are `NaN`. That
lines up with pandas' `Series.rolling(window)`.

Sums, means, variances, standard deviations, and extrema run in linear time.
Rolling medians and quantiles keep a sorted window. For example,
`rolling_quantile(&y, 12, 0.9)` returns the linearly interpolated 90th
percentile of each 12-point window.

## Undefined results

Nothing here returns a `Result`. When the answer doesn't exist, you
get `NaN`:

- an empty series, for every whole-series function;
- `variance` with `ddof` points or fewer;
- `skewness` and `kurtosis` of a constant series;
- a quantile outside `[0, 1]`;
- a rolling window of zero, or one longer than the series.

A `NaN` in the input gives a `NaN` result for the whole-series
functions. For the rolling ones it spoils only the windows that hold
it.
