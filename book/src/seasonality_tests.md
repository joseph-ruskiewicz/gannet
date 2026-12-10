# Seasonality tests

`gannet::diagnostics` has two kinds of seasonality test. Three ask
whether a series is seasonal at all. One asks whether a seasonal
pattern is stable. They're always built, with no Cargo features
needed.

## Is the series seasonal?

```rust,no_run
use gannet::diagnostics::{friedman_test, kruskal_wallis_test, qs_test};

// Monthly data, trend removed by differencing.
let d: Vec<f64> = y.windows(2).map(|w| w[1] - w[0]).collect();

let qs = qs_test(&d, 12);
let fr = friedman_test(&d, 12);
let kw = kruskal_wallis_test(&d, 12);

println!("QS {:.2}, p = {:.4}", qs.statistic, qs.p_value);
if qs.seasonal && fr.seasonal {
    println!("seasonal at the 5% level");
}
```

The null hypothesis of all three is **no seasonality**. A small
`p_value` means a seasonal pattern was found, and `seasonal` is the 5%
decision. Each returns `statistic`, `p_value`, `df`, and `seasonal`.

| Test | What it looks at | Reference distribution |
| --- | --- | --- |
| `qs_test` | positive autocorrelation at lags `m` and `2m` | χ²(2) |
| `friedman_test` | ranks of the seasons within each full cycle | χ²(m − 1) |
| `kruskal_wallis_test` | ranks of the seasons over the whole series | χ²(m − 1) |

They pick up different things, so they can disagree. QS needs the
pattern to carry over from one cycle to the next. The two rank tests
need some seasons to sit consistently above others. A common rule,
used by R's `seastests::isSeasonal`, is to call a series seasonal when
two of them agree.

**Remove the trend first.** None of these tests knows about trends. A
trend inside a cycle looks like a seasonal pattern to the Friedman
test, and a trend across cycles swamps the ranks in Kruskal-Wallis.
Difference the series, as above. This differs from R's `seastests`,
which differences for you by default.

`friedman_test` drops any points left after the last full cycle.
`kruskal_wallis_test` uses them all. `friedman_test` and
`kruskal_wallis_test` match `scipy.stats.friedmanchisquare` and
`scipy.stats.kruskal` with one argument per season, tie corrections
included.

## Is the seasonal pattern stable?

```rust,no_run
use gannet::diagnostics::canova_hansen;

let ch = canova_hansen(&y, 4);
if ch.reject_stable_seasonality {
    println!("the pattern drifts: take a seasonal difference");
}
```

`canova_hansen` is the seasonal counterpart of KPSS. Its null is a
fixed seasonal pattern, the same every cycle. Rejecting it points to a
seasonal unit root, and the usual remedy is a seasonal difference
(`D = 1` in a SARIMA).

The result has `statistic`, `critical_5pct`, and
`reject_stable_seasonality`. There's no p-value, because only the 5%
critical values were tabulated for this form of the test. The
statistic and critical values follow R's `forecast::nsdiffs(test =
"ch")` and pmdarima's `CHTest`.

The test is weak for long periods on short series. With monthly data
it can take several hundred observations to reject a pattern that
does drift, so don't read much into a non-rejection there.
`seasonal_strength` and `nsdiffs` (see [Diagnostics](./diagnostics.md))
are the tools `auto_arima` uses for the same decision.

## Undefined results

When a test can't run, the numbers are `NaN` and the decision is
false. That covers a period below 2, too few observations (`2m + 1`
for QS, two full cycles for Friedman, `m + 1` for Kruskal-Wallis,
`2m + 5` for Canova-Hansen), a `NaN` in the data, and a constant
series.
