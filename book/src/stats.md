# Correlation functions

`gannet::stats` holds the sample correlation functions. They're always
built, with no Cargo features needed.

## ACF and PACF

`acf` returns the sample autocorrelations at lags `0..=nlags`, and
`pacf` the partial autocorrelations. Both return `nlags + 1` values
with a leading `1.0` for lag 0. `acovf` returns the autocovariances
they're built from, with the series variance at lag 0.

```rust,no_run
use gannet::stats::{acf, acovf, pacf};

let g = acovf(&y, 20);
let r = acf(&y, 20);
let p = pacf(&y, 20);

// Lags outside the 95% white-noise band.
let band = 1.96 / (y.len() as f64).sqrt();
let spikes: Vec<usize> = (1..r.len()).filter(|&k| r[k].abs() > band).collect();
```

Read them the Box-Jenkins way. An AR(`p`) series has a PACF that cuts
off after lag `p` and an ACF that decays. An MA(`q`) series is the
mirror image: the ACF cuts off after lag `q`. A spike at lag `m`, `2m`,
... points at a seasonal period of `m`.

`acovf` and `acf` use the biased estimator (divide by `n` at every
lag), the default in R and statsmodels.
`pacf` runs the Durbin-Levinson recursion on it, which matches R's
`pacf` and statsmodels' `pacf(method="ldbiased")`. statsmodels'
default method, `"ywadjusted"`, gives slightly different numbers. A
constant series has no autocorrelation, so `acf` and `pacf` return `NaN`.

## Confidence intervals

`acf_confint(y, nlags, alpha)` returns a `(lower, upper)` pair per lag,
centred on the `acf` value. Pass `0.05` for 95% intervals.

```rust,no_run
use gannet::stats::acf_confint;

let ci = acf_confint(&y, 20, 0.05);
let significant: Vec<usize> = (1..ci.len())
    .filter(|&k| ci[k].0 > 0.0 || ci[k].1 < 0.0)
    .collect();
```

The widths come from Bartlett's formula, so they grow with the lag:
the interval at lag `k` assumes the lags below it are real. This is
what statsmodels' `acf(alpha=0.05)` returns. Lag 0 is always `(1, 1)`.

## Cross-correlation

`ccf(x, y, nlags)` correlates `x` at time `t + k` with `y` at time `t`
for `k` in `0..=nlags`. Lag 0 is the ordinary Pearson correlation.

```rust,no_run
use gannet::stats::ccf;

let c = ccf(&sales, &ad_spend, 12);
let lead = (0..c.len()).max_by(|&a, &b| c[a].total_cmp(&c[b])).unwrap();
println!("ad spend leads sales by {lead} steps");
```

A peak at lag `k` means `y` leads `x` by `k` steps. For the negative
lags, swap the arguments: `ccf(&y, &x, nlags)`. The two series must be
the same length, or `ccf` panics.

`ccf` divides by `n` at every lag, like `acf`. That matches R's `ccf`
and statsmodels' `ccf(x, y, adjusted=False)`. statsmodels' default,
`adjusted=True`, divides by `n − k`.

Raw cross-correlations between two trending or autocorrelated series
are often large for no real reason. Difference or prewhiten both first.
