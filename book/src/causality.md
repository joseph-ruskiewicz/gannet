# Granger causality and cointegration

These tests in `gannet::diagnostics` look at how series relate to each
other. They're always built, with no Cargo features needed.

Which one to use depends on whether the series are stationary:

| The series are | Question | Test |
| --- | --- | --- |
| stationary | does one help predict the other? | `granger_causality` |
| non-stationary (unit roots) | do they move together in the long run? | `engle_granger`, `johansen` |

Run a [unit-root test](./diagnostics.md) on each series first.

## Granger causality

```rust,no_run
use gannet::diagnostics::granger_causality;

// Does ad spend help predict sales, beyond sales' own history?
let r = granger_causality(&sales, &ad_spend, 4);
println!("F = {:.3}, p = {:.4}", r.f_statistic, r.f_p_value);
if r.causes {
    println!("ad spend Granger-causes sales");
}
```

`granger_causality(y, x, lags)` fits two regressions for `y`. One uses
`lags` past values of `y`. The other adds `lags` past values of `x`.
If the second fits enough better, `x` Granger-causes `y`. The null
hypothesis is that it doesn't.

The result carries three statistics for the same hypothesis, with
their p-values: an F test (`f_statistic`), a Wald chi-squared
(`chi2_statistic`), and a likelihood ratio (`lr_statistic`). `causes`
is the F test's 5% decision. They rarely disagree except in small
samples, where the F test is the one to trust.

Three things to keep in mind:

- The test is directional. Swap the arguments to test the other way.
  Both directions can hold at once.
- Both series must be stationary. On trending or unit-root series the
  test rejects far too often. Difference them first.
- It's about prediction, not cause. A third series that drives both
  will produce Granger causality between them.

The answer can change with `lags`. Try a few, or use the lag order an
information criterion picks.

Matches statsmodels' `grangercausalitytests`.

## Engle-Granger cointegration

Two series are cointegrated when each wanders like a random walk but
some combination of them doesn't: they share a common trend and never
drift far apart. Prices of the same good in two markets are the
classic example.

```rust,no_run
use gannet::diagnostics::{engle_granger, EngleGrangerOpts};

let r = engle_granger(&price_a, &[&price_b], EngleGrangerOpts::default());
println!("t = {:.3}, p = {:.4}", r.statistic, r.p_value);
if r.cointegrated {
    println!("the two prices are tied together in the long run");
}
```

`engle_granger(y, x, opts)` regresses `y` on the columns of `x`, then
runs an ADF test on the residuals. Stationary residuals mean the
series are cointegrated. The null hypothesis is **no cointegration**,
so a small p-value is evidence for it.

The p-value and critical values aren't the ordinary ADF ones. The
residuals come from a fitted regression, which makes them look more
stationary than they are, so MacKinnon's tables for cointegration
tests are used. They cover up to six series: `y` and five columns of
`x`.

`EngleGrangerOpts::default()` uses a constant. Change it with
`with_trend` (a `UnitRootRegression`), `with_max_lag`, and
`with_lag_selection`, as in `adf`.

The test finds at most one relationship, and the result depends on
which series you put on the left. For more than two series, use
Johansen.

Matches statsmodels' `coint`.

## Johansen cointegration

```rust,no_run
use gannet::diagnostics::{johansen, JohansenTrend};

let r = johansen(&[&a, &b, &c], JohansenTrend::Constant, 1).unwrap();
println!("cointegration rank: {}", r.rank);
for i in 0..r.rank {
    println!("vector {i}: {:?}", r.eigenvectors[i]);
}
```

`johansen(series, trend, lags)` treats the series as one system and
tests how many independent stationary combinations exist: the
cointegration rank.

| Rank | Meaning |
| --- | --- |
| 0 | no cointegration |
| 1 to k − 1 | that many long-run relationships |
| k | the series were stationary all along |

`lags` is the number of lagged differences in the model. `1` is a
common start. `trend` is `JohansenTrend::None`, `Constant` (the usual
choice), or `Trend` for series that drift.

The result has, for each of the `k` positions:

- `eigenvalues`, largest first;
- `trace_statistics` and `max_eigen_statistics`, with
  `trace_critical_values` and `max_eigen_critical_values` at the 90%,
  95%, and 99% levels;
- `eigenvectors`, the first `rank` of which are the cointegrating
  vectors: the weights that make a stationary combination;
- `rank`, chosen by the trace test at 95%.

To read the statistics yourself, start at index 0, which tests "no
cointegration". While the statistic exceeds its critical value, reject
and move to the next index. The index where you stop is the rank.

Eigenvectors are defined up to scale and sign. They're scaled as
statsmodels scales them and signed so the first entry isn't negative.
To read one as "a = 2b", divide through by its first entry.

`johansen` returns `None` if it can't run: fewer than 2 or more than
12 series, too few observations, or series that are exact
combinations of each other.

Matches statsmodels' `coint_johansen`.

## Undefined results

`granger_causality` and `engle_granger` return `NaN` when they can't
run (too few points, a constant series, a non-finite value), with the
decision false. All three functions panic if the series passed in
differ in length.
