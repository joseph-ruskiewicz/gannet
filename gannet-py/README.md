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
