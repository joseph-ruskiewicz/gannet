# Croston: intermittent demand

Some series are mostly zero: spare parts, slow-moving stock, rare
events. Exponential smoothing handles them badly, because each zero
drags the level down and each demand jerks it back up. Croston's method
splits the series in two and smooths each part on its own: the size of
the non-zero demands, and the interval between them. The forecast is a
rate, size over interval, and it's the same for every horizon.

```rust,no_run
use gannet::{croston, CrostonOpts, CrostonVariant};

let y = [0.0, 3.0, 0.0, 0.0, 2.0, 5.0, 0.0, 0.0, 0.0, 4.0, 0.0, 1.0];

let fit = croston(&y, CrostonOpts::new().with_variant(CrostonVariant::Sba))?;
let per_period = fit.forecast(6);       // six copies of fit.rate
# Ok::<(), gannet::CrostonError>(())
```

## Variants

| Variant | Forecast | Use it when |
| --- | --- | --- |
| `Classic` | size / interval | you want Croston (1972) as published |
| `Sba` | `(1 − interval_alpha / 2)` · size / interval | by default. The classic rate is biased upward and this removes most of the bias (Syntetos & Boylan 2005) |
| `Tsb` | size · probability | an item may be going obsolete (Teunter, Syntetos & Babai 2011) |

`Classic` and `Sba` update only when a demand arrives. Through a long
run of zeros their forecast doesn't move. `Tsb` smooths the probability
of a demand and updates it every period, so its forecast decays while
nothing sells.

## Options

- `with_variant(variant)`: default `Classic`.
- `with_alpha(a)`: both smoothing weights. Default 0.1.
- `with_alphas(size, interval)`: the two weights separately. The second
  is the probability weight under `Tsb`.

Weights lie in `(0, 1]`. Intermittent series carry little information,
so small values, 0.05 to 0.3, are usual. The weights aren't estimated.

## The fit

`CrostonFit` holds `rate` (the forecast), `demand_size`, `interval` or
`probability`, and `fitted` and `residuals`. `fitted[t]` is the rate
forecast for period `t` from the data before it, and is `NaN` up to and
including the first demand.

Both smoothers start at their first value: the first demand's size, and
the number of periods up to and including it. This is the convention of
R's `forecast::croston`.

## Limits

The forecast is a demand rate per period. It doesn't say when the next
demand will land or how large it will be. The method has no error model
behind it, so there are no prediction intervals, and `CrostonFit`
doesn't implement `Forecaster`. Score it with a scaled error such as
[`mase`](./metrics.md), since percentage errors divide by zero here.

A series with no demand at all fits, with a rate of zero.

## Errors

`CrostonError` covers `Empty`, `NonFinite`, `Negative` (a value below
zero), and `InvalidAlpha`.
