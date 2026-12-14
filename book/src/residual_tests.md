# Residual tests: normality and variance

A fitted model's prediction intervals assume the errors are normal
with constant variance. `gannet::diagnostics` has tests for both,
alongside [Ljung-Box](./diagnostics.md) for leftover autocorrelation.
They're always built, with no Cargo features needed.

```rust,no_run
use gannet::diagnostics::{arch_lm, shapiro_wilk};
use gannet::{arima, ArimaOpts};

let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
let resid = &fit.residuals;

let sw = shapiro_wilk(resid);
let arch = arch_lm(resid, None);
println!("Shapiro-Wilk W = {:.4}, p = {:.4}", sw.statistic, sw.p_value);
println!("ARCH-LM = {:.2}, p = {:.4}", arch.statistic, arch.p_value);
```

In every test here the null hypothesis is the well-behaved case, so a
small p-value is the bad news.

## Normality

| Function | Looks at | Best for |
| --- | --- | --- |
| `jarque_bera(x)` | skewness and kurtosis | large samples |
| `shapiro_wilk(x)` | how well the sorted data track normal scores | small and medium samples, up to 5000 |
| `lilliefors(x)` | the largest gap between the empirical and fitted normal CDF | a KS-style test on residuals |
| `kolmogorov_smirnov(x, mean, std_dev)` | the same gap, against a normal you specify | parameters known in advance |

Each returns a `NormalityTest` with `statistic`, `p_value`, and
`reject_normality` (the 5% decision).

`shapiro_wilk` is the one to reach for first. Its statistic `W` runs
from 0 to 1, and it's *small* values that reject. It matches R's
`shapiro.test` and `scipy.stats.shapiro`.

`jarque_bera` matches `scipy.stats.jarque_bera`. Its chi-squared
p-value is only reliable with a few hundred points or more.

**KS on residuals.** The plain Kolmogorov-Smirnov test assumes you
know the mean and standard deviation without looking at the data. If
you estimate them from the residuals and pass them to
`kolmogorov_smirnov`, the p-value comes out far too large and the test
almost never rejects. `lilliefors` is the corrected version: it
estimates both for you and uses the right distribution. Its p-value
formula (Dallal and Wilkinson) is accurate below about 0.1 and rough
above it, which doesn't affect a decision at 5%.

`kolmogorov_smirnov` matches `scipy.stats.kstest(x, "norm",
args=(mean, std_dev))`. Its p-value is exact up to 1000 observations
and uses the large-sample limit beyond.

With thousands of points, every one of these rejects for departures
too small to matter. Read the statistic, and plot the residuals.

## Constant variance

```rust,no_run
use gannet::diagnostics::{arch_lm, breusch_pagan, white, BreuschPaganForm};

// Does volatility cluster in time?
let arch = arch_lm(&resid, Some(5));

// Does the variance grow over the sample, or move with a regressor?
let time: Vec<f64> = (0..resid.len()).map(|t| t as f64).collect();
let bp = breusch_pagan(&resid, &[&time, &x], BreuschPaganForm::Koenker);
let wh = white(&resid, &[&time, &x]);
```

| Function | Regresses squared residuals on | Catches |
| --- | --- | --- |
| `arch_lm(resid, lags)` | their own lags | volatility clustering |
| `breusch_pagan(resid, predictors, form)` | the variables in `predictors` | variance that rises or falls with them |
| `white(resid, predictors)` | those variables, their squares, and cross-products | variance that depends on them in any smooth way |

Each returns a `HeteroskedasticityTest` with `statistic`, `p_value`,
`df`, and `reject_homoskedasticity`.

`arch_lm` needs only the residuals, so it's the natural check after an
ARIMA or Holt-Winters fit. `lags` of `None` uses `min(10, n / 5)`. A
rejection says fixed-width prediction intervals will be too narrow in
noisy spells and too wide in calm ones.

`breusch_pagan` and `white` take `predictors` as a list of columns, each as
long as the residuals. Leave out the constant; it's added for you.
Useful columns are the regressors of an ARIMAX model, the fitted
values, or a time index. Columns that are constant or exact
combinations of others are dropped and don't count toward `df`.

`BreuschPaganForm::Koenker` is the studentized statistic that R's
`bptest` and statsmodels use by default, and it holds up when the
errors aren't normal. `BreuschPaganForm::Original` is Breusch and
Pagan's own, valid only for normal errors.

`white` needs no guess about the shape of the dependence, but with `k`
variables it estimates `k(k + 3) / 2` terms. Keep `k` small.

All three match statsmodels: `het_arch`, `het_breuschpagan`, and
`het_white`.

## Undefined results

When a test can't run (too few points, a constant series, a non-finite
value), the numbers are `NaN` and the decision is false.
`breusch_pagan` and `white` panic if a column of `predictors` isn't the same
length as the residuals.
