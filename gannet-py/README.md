# gannet-ts

Fast time-series analysis for Python, backed by the
[gannet](https://github.com/joseph-ruskiewicz/gannet) Rust crate. Works
on NumPy arrays and as Polars expressions.

```sh
pip install gannet-ts            # NumPy functions
pip install "gannet-ts[polars]"  # plus Polars expressions
```

This is an early release with a small set of functions. The Rust crate
has many more (ARIMA, Holt-Winters, catch22, the full set of diagnostic
tests) that will follow.

## On arrays

Any one-dimensional sequence of numbers works: a list, a NumPy array, a
pandas or Polars column.

```python
import gannet_ts as gt

fc = gt.auto_arima_forecast(y, 12, period=12)   # 12 steps, yearly cycle
fc.mean, fc.lower, fc.upper                     # NumPy arrays, 95% interval

base = gt.seasonal_naive_forecast(y, 12, period=12)   # the baseline to beat

parts = gt.stl(y, 12)
parts.trend, parts.seasonal, parts.residual

test = gt.adf(y)
test.statistic, test.p_value, test.reject_unit_root

m = gt.detect_period(y)          # 12, or None when nothing repeats
gt.ocsb(y, 12).seasonal_unit_root   # True: take a seasonal difference
```

Regression, with `x` holding one row per observation and one column
per regressor:

```python
fit = gt.linear_regression(y, x)        # OLS
fit.coefficients, fit.std_errors, fit.p_values, fit.r_squared
fit.predict(x_new)

gt.ridge(y, x, alpha=1.0)               # scikit-learn's Ridge(alpha=1.0)
gt.lasso(y, x, alpha=0.1).coefficients  # some exactly zero
```

Regress a series on its own lags, then forecast. Each prediction
feeds the next step:

```python
model = gt.lag_regression(
    y,
    lags=[1, 2, 7],
    rolling_means=[7, 28],     # mean of the last 7 and 28 values
    trend=True,
    seasonal_dummies=7,        # or fourier=(365.25, 3)
    lasso=0.01,                # or ridge=1.0
)
model.coefficients             # {"lag_1": ..., "rolling_mean_7": ..., "trend": ..., "season_1": ...}
model.regression.r_squared     # the full regression result
fc = model.forecast(14)
fc99 = model.forecast(14, level=99)

# Outside regressors need their future values. Their row count sets the steps.
model = gt.lag_regression(y, lags=[1], exog=promo)
fc = model.forecast(exog_future=next_promo)

# Fit and forecast in one call.
fc = gt.lag_regression_forecast(y, 12, lags=[1, 2, 12])
```

`detect_period` reads the period off peaks in the autocorrelation. It
is a heuristic, so check its answer before relying on it.

## In Polars

The same functions as expressions. They run inside `group_by`, `over`,
and lazy queries, and Polars fits the groups in parallel.

```python
import polars as pl
import gannet_ts.polars as gp

forecasts = (
    df.lazy()
      .group_by("store")
      .agg(
          gp.auto_arima_forecast(
              "sales", by="month", every="1mo", period=12, steps=12
          ).alias("fc")
      )
      .explode("fc")
      .unnest("fc")
      .collect()
)
# store | month | mean | lower | upper, with `month` holding future dates
```

`gp.seasonal_naive_forecast` and `gp.lag_regression_forecast` return
the same shape. The lag regression takes the options of
`gt.lag_regression_forecast`, except outside regressors:

```python
gp.lag_regression_forecast(
    "sales", by="month", every="1mo", steps=12, lags=[1, 2, 12], trend=True
)
```

Decompose each group in place:

```python
df.with_columns(
    gp.stl("sales", by="month", every="1mo", period=12).over("store").alias("stl")
).unnest("stl")
# adds trend | seasonal | residual, aligned to the rows as given
```

Test each group:

```python
df.group_by("store").agg(gp.adf("sales", by="month").alias("adf")).unnest("adf")
# store | statistic | p_value | lags_used | reject_unit_root
```

Find each group's period, then test it:

```python
df.group_by("store").agg(
    gp.detect_period("sales", by="month").alias("period"),
    gp.ocsb("sales", period=12, by="month").alias("ocsb"),
).unnest("ocsb")
# store | period | statistic | critical_5pct | lags_used | seasonal_unit_root
```

`period` is null for a group with no repeating pattern.

Fit a regression per group. The first column is the target, the rest
are regressors:

```python
df.group_by("store").agg(
    gp.linear_regression("sales", "price", "ads").alias("fit")
).unnest("fit")
# store | intercept | coefficients | std_errors | p_values | r_squared | sigma2 | df_residual
```

`coefficients`, `std_errors`, and `p_values` are lists, one entry per
regressor in the order given. `gp.ridge(..., alpha=1.0)` and
`gp.lasso(..., alpha=0.1)` return the same shape.

Fit a lag regression per group and read its coefficients:

```python
(
    df.group_by("store")
      .agg(gp.lag_regression("sales", by="month", every="1mo", lags=[1, 12], trend=True).alias("m"))
      .unnest("m")
      .explode("terms", "coefficients")
)
# store | intercept | terms | coefficients | r_squared | sigma2 | df_residual, one row per term
```

### `by` and `every`

- `by` names a date or datetime column. Rows are put in time order
  before fitting, so the frame doesn't need to be sorted.
- `every` gives the spacing in Polars interval syntax (`"1d"`, `"1mo"`,
  `"15m"`). With it, a duplicate or missing timestamp raises an error
  that names the gap. Fill gaps first, for example with
  `DataFrame.upsample`.
- Forecasts need both, and label each forecast row with its future
  timestamp. Without `by`, forecast rows carry a `step` counter.

Nulls in the value column are an error. Fill or drop them first.

## Building from source

Needs a Rust toolchain and [maturin](https://www.maturin.rs).

```sh
cd gannet-py
python -m venv .venv && source .venv/bin/activate
pip install maturin polars pytest
maturin develop --release
pytest tests
```

## License

MIT or Apache-2.0, at your option.
