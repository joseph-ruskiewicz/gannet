# Seasonality tests

`gannet::diagnostics` has two kinds of seasonality test. Three ask
whether a series is seasonal at all. Two ask whether a seasonal
pattern is stable or drifts. They're always built, with no Cargo
features needed. If you don't know the period yet, start with
[period detection](#finding-the-period).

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

## Is there a seasonal unit root?

```rust,no_run
use gannet::diagnostics::{ocsb, OcsbOpts};

let r = ocsb(&y, 12, OcsbOpts::new());
if r.seasonal_unit_root {
    println!("take a seasonal difference");
}
```

`ocsb` (Osborn, Chui, Smith, and Birchenhall 1988) asks the same
question as Canova-Hansen from the other side. Its null is a seasonal
unit root, so here a statistic **above** the critical value means the
series needs a seasonal difference. `seasonal_unit_root` is that
decision.

The result has `statistic`, `critical_5pct`, `lags_used`, and
`seasonal_unit_root`. Only the 5% level is available. The default
options use up to 3 lagged differences chosen by AIC, which is how
R's `nsdiffs(test = "ocsb")` runs it. `with_max_lag` and
`with_lag_selection` change that.

The method follows the source of R's `forecast::ocsb.test`. The tests
check it against a NumPy and statsmodels reading of that source
(`tests/golden/ocsb_reference.py`), not against R itself.

To turn either test into a differencing order, use `nsdiffs_with`
(see [Diagnostics](./diagnostics.md)).

## Finding the period

```rust,no_run
use gannet::diagnostics::{detect_period, find_periods};

if let Some(m) = detect_period(&y, None) {
    println!("the series repeats every {m} observations");
}

// Every period found, strongest first.
for c in find_periods(&y, Some(400)) {
    println!("period {} (autocorrelation {:.2})", c.period, c.acf);
}
```

`find_periods` removes a straight-line trend, computes the
autocorrelation, and keeps the lags where it peaks above the noise
band. A 12-month cycle also peaks at 24 and 36, so multiples of a
shorter period are dropped unless they stand clear of their
neighbours, which marks a longer cycle of its own. Hourly data with
daily and weekly patterns gives both 24 and 168. `detect_period`
returns the strongest.

The second argument caps the search. `None` searches up to half the
series length, the longest period that still shows two full cycles.

This is a heuristic, not a test, so confirm the period with one of
the tests above. Its limits:

- A trend that isn't close to a straight line leaves slow swings that
  can look like a long period. Difference the series first.
- Two cycles that don't line up, such as weekly and yearly patterns in
  daily data, shift each other's peaks by a lag or two. Search for the
  short one with a cap, remove it, and search again.
- White noise reports a period in about 5% of series.

## Undefined results

When a test can't run, the numbers are `NaN` and the decision is
false. That covers a period below 2, too few observations (`2m + 1`
for QS, two full cycles for Friedman, `m + 1` for Kruskal-Wallis,
`2m + 5` for Canova-Hansen, more than `m + max_lag + 5` for OCSB), a
`NaN` in the data, and a constant series. `find_periods` returns an
empty list and `detect_period` returns `None`.
