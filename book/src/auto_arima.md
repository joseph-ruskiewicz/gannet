# auto_arima

[`auto_arima`] runs the Hyndman & Khandakar (2008) stepwise model
selection. You hand it a series; it picks `(p, d, q)` (and `(P, D, Q)[m]`
if you've asked for seasonal) by minimising AICc.

```rust,no_run
use gannet_stats::{auto_arima, AutoArimaOpts};

let fit = auto_arima(&y, AutoArimaOpts::new())?;
println!("chose ARIMA({}, {}, {})", fit.opts.p, fit.opts.d, fit.opts.q);
let forecast = fit.forecast(12);
# Ok::<(), gannet_stats::ArimaError>(())
```

For monthly seasonal data:

```rust,no_run
use gannet_stats::{auto_arima, AutoArimaOpts};

let fit = auto_arima(&y, AutoArimaOpts::seasonal(12))?;
// fit.opts now has whatever (p, d, q)(P, D, Q)[12] minimised AICc.
# Ok::<(), gannet_stats::ArimaError>(())
```

## How it works

1. **Seasonal `D`** comes from
   [`nsdiffs`](./diagnostics.md) — the strength-of-seasonality
   heuristic.
2. **Non-seasonal `d`** comes from
   [`ndiffs`](./diagnostics.md) — iterated KPSS.
3. A small *starting slate* of orders is fitted with the chosen
   `(d, D)` and the lowest-AICc model wins.
4. **Stepwise walk** — change one of `p`, `q`, `P`, `Q`, or
   `include_constant` at a time, keep any neighbour that lowers AICc,
   stop when no neighbour improves.

The returned `ArimaFit` is the lowest-AICc model found. Inspect
`fit.opts` to see what was chosen.

## Options

```rust,no_run
use gannet_stats::{auto_arima, AutoArimaOpts, ArimaMethod};

let opts = AutoArimaOpts {
    method:           ArimaMethod::Css,    // estimation method per candidate
    max_p:            5,
    max_q:            5,
    max_seasonal_p:   2,
    max_seasonal_q:   2,
    include_constant: None,                 // None = let the search decide
    max_iter:         50,                   // cap on stepwise iterations
    ..AutoArimaOpts::seasonal(12)
};
let fit = auto_arima(&y, opts)?;
# Ok::<(), gannet_stats::ArimaError>(())
```

The Hyndman default `max_p = max_q = 5` and `max_seasonal_p =
max_seasonal_q = 2` matches the `forecast` R package.

## Estimation method

`auto_arima` runs `arima(...)` on every candidate, so picking an
`ArimaMethod` affects both the per-candidate fit cost and the AICc
value used for selection.

- **`Css`** (default) — fastest. Each candidate fit is ~10–100× cheaper
  than MLE; the search converges to the same orders in practice. End-to-end,
  `auto_arima` is 6–525× faster than `pmdarima.auto_arima` with this method.
- **`Mle`** — exact Gaussian likelihood. Use when you want the AICc
  values to match `statsmodels.SARIMAX` exactly. Much slower
  (each SARIMA candidate fits in seconds rather than milliseconds).
- **`CssMle`** — CSS seed then MLE refinement. R's `arima` default.

For day-to-day use, leave it on `Css`. The model orders chosen are the
same; you save minutes per fit on seasonal series.

## When `auto_arima` won't help

- Series with multiple seasonalities (e.g. daily + weekly + yearly).
  Use [Holt-Winters](./holt_winters.md) for the simple case, or fit
  pieces separately, or wait for the TBATS roadmap item.
- Very short series. `auto_arima` needs at least `2m + d + D·m`
  observations; below that it can't even start.
- Heteroscedastic series. Pre-transform with
  [`box_cox`](./transforms.md) first.

[`auto_arima`]: https://docs.rs/gannet-stats/latest/gannet_stats/tsa/arima/fn.auto_arima.html
