# Diagnostics

Tools for checking model residuals and deciding how to difference a
series. Most of these are used internally by [`auto_arima`](./auto_arima.md);
they're also `pub` so you can run them yourself. They all live in
`gannet::diagnostics`. `nsdiffs` and `seasonal_strength` decompose the
series, so they need the `models` feature (on by default).

## Ljung-Box test

Tests the null hypothesis that the first `lags` autocorrelations of a
series are jointly zero. The standard residual diagnostic for ARIMA:
small `p_value` → residuals still carry structure → the model is too
small.

```rust,no_run
use gannet::diagnostics::ljung_box;

let lb = ljung_box(&residuals, 10, 0);
println!("Q = {:.4}, p = {:.4}, df = {}", lb.q, lb.p_value, lb.df);
```

The third argument is the number of fitted ARMA parameters; the χ²
degrees of freedom are `lags − fitted_params`. For a raw white-noise
check pass `0`.

If you already have an `ArimaFit`, the convenience method handles the
bookkeeping for you:

```rust,no_run
# use gannet::{arima, ArimaOpts};
# let fit = arima(&y, ArimaOpts::new(1, 1, 1)).unwrap();
let lb = fit.ljung_box(10);   // df reduced by p + q + P + Q automatically
```

Rule of thumb on `lags`: `min(10, n / 5)` for non-seasonal series,
`2m` for seasonal.

## KPSS test

Tests the null hypothesis of (level- or trend-) stationarity. Small
`p_value` → reject stationarity → the series needs differencing.

```rust,no_run
use gannet::diagnostics::{kpss, KpssRegression};

let result = kpss(&y, KpssRegression::Constant);   // level-stationary
let trend  = kpss(&y, KpssRegression::ConstantTrend);   // trend-stationary
```

The lag truncation is `floor(12·(n/100)^0.25)`. The result includes
`statistic`, `p_value`, and the lag used.

## Unit-root tests: ADF, Phillips-Perron, Zivot-Andrews

These three turn the KPSS question around. Their null hypothesis is
that the series has a unit root, so it is *not* stationary. A
statistic below the critical value, or a small `p_value`, rejects that
and says the series is stationary.

```rust,no_run
use gannet::diagnostics::{
    adf, phillips_perron, zivot_andrews, AdfOpts, PhillipsPerronOpts, ZivotAndrewsOpts,
};

let r = adf(&y, AdfOpts::default());
println!("ADF {:.3}, p = {:.4}, lags = {}", r.statistic, r.p_value, r.lags_used);
if r.reject_unit_root {
    println!("stationary at the 5% level");
}

let pp = phillips_perron(&y, PhillipsPerronOpts::default());
let za = zivot_andrews(&y, ZivotAndrewsOpts::default());
println!("most likely break after index {}", za.break_index);
```

| Test | Deals with serial correlation by | Use it when |
| --- | --- | --- |
| `adf` | adding lagged differences to the regression | you want the standard test |
| `phillips_perron` | correcting the statistic with a long-run variance | the errors may have changing variance |
| `zivot_andrews` | lagged differences, plus one break at an unknown date | a level shift or change of slope may be fooling ADF |

All three results carry `statistic`, `p_value`, `lags_used`, the 1%,
5%, and 10% critical values, and `reject_unit_root` (the 5% decision).

**Deterministic terms.** `AdfOpts` and `PhillipsPerronOpts` take a
`regression`: `UnitRootRegression::None`, `Constant` (the default), or
`ConstantTrend`. Use `ConstantTrend` for a series that trends, so the
alternative is "stationary around a trend line". `ZivotAndrewsOpts`
takes a `BreakRegression` saying what may break: `Constant` (the
level), `Trend` (the slope), or `ConstantTrend` (both).

**Lags.** `adf` and `zivot_andrews` choose the number of lagged
differences by AIC up to Schwert's maximum,
`ceil(12·(n/100)^0.25)`. Set `lag_selection` to `LagSelection::Bic`,
or to `LagSelection::Fixed` with `max_lag: Some(k)` to pin it.

```rust,no_run
use gannet::diagnostics::{adf, AdfOpts, LagSelection, UnitRootRegression};

let r = adf(
    &y,
    AdfOpts::default()
        .with_regression(UnitRootRegression::ConstantTrend)
        .with_max_lag(Some(4))
        .with_lag_selection(LagSelection::Fixed),
);
```

**Reading two tests together.** KPSS and ADF have opposite nulls, so
running both sorts a series into four cases:

| KPSS | ADF | Reading |
| --- | --- | --- |
| doesn't reject | rejects | stationary |
| rejects | doesn't reject | unit root: difference it |
| rejects | rejects | stationary around a trend or a break: detrend, or try `zivot_andrews` |
| doesn't reject | doesn't reject | not enough data to tell |

**Parity.** `adf` and `zivot_andrews` match statsmodels' `adfuller`
and `zivot_andrews`. `phillips_perron` returns the `Z_τ` statistic and
matches `arch.unitroot.PhillipsPerron`. Its p-value comes from the
same MacKinnon table as ADF's, which differs from `arch`'s own fit by
up to about 0.005.

When a test can't run (too short, constant, or non-finite input), the
numbers come back as `NaN` and `reject_unit_root` is false.

## ndiffs / nsdiffs

Automatic differencing-order selection — what [`auto_arima`](./auto_arima.md)
calls internally.

```rust,no_run
use gannet::diagnostics::{ndiffs, nsdiffs};

let d = ndiffs(&y, 2);          // KPSS-iterated, cap at d = 2
let big_d = nsdiffs(&y, 12, 1); // seasonal differencing for period 12
```

`ndiffs` iteratively differences and re-runs KPSS until it stops
rejecting stationarity (or hits `max_d`). `nsdiffs` uses the
strength-of-seasonality heuristic (Hyndman 2008):
seasonally-difference until the strength drops below the threshold.

`nsdiffs_with` runs the same loop with a test of your choice:

```rust,no_run
use gannet::diagnostics::{nsdiffs_with, SeasonalDiffTest};

let big_d = nsdiffs_with(&y, 12, 1, SeasonalDiffTest::Ocsb);
```

`SeasonalDiffTest::Strength` is what `nsdiffs` does. `Ocsb` and
`CanovaHansen` use the [seasonal unit-root tests](./seasonality_tests.md),
as R's `nsdiffs(test = "ocsb")` and `nsdiffs(test = "ch")` do. The
three can disagree, most often on short series with long periods.
`auto_arima` uses the strength rule.

## seasonal_strength

Hyndman & Khandakar's normalised strength measure: `1 − Var(R) / Var(R + S)`
on an STL decomposition with the given period. `0` means no
seasonality, `1` means the residual is much smaller than the
detrended-and-deseasonalised signal.

```rust,no_run
use gannet::diagnostics::seasonal_strength;

let strength = seasonal_strength(&y, 12);
println!("seasonal strength = {strength:.3}");
```

Use it to decide whether to model seasonality at all — below ~0.64
(Hyndman's `nsdiffs` cutoff) is "weak", above is "strong".
