# gannet-ts

Fast time-series analysis for Python, backed by the
[gannet](https://github.com/joseph-ruskiewicz/gannet) Rust crate. Works
on NumPy arrays and as Polars expressions.

```sh
pip install gannet-ts            # NumPy functions
pip install "gannet-ts[polars]"  # plus Polars expressions
```

Forecasting models, backtesting, transforms, decompositions,
statistical tests, metrics, and catch22 features. Every function takes
a plain array, and almost all of them are also Polars expressions.

## On arrays

Any one-dimensional sequence of numbers works: a list, a NumPy array, a
pandas or Polars column. A contiguous float64 array is read in place.
The work runs with the GIL released, so threads run in parallel.

```python
import gannet_ts as gt

fc = gt.auto_arima_forecast(y, 12, period=12)   # 12 steps, yearly cycle
fc.mean, fc.lower, fc.upper                     # NumPy arrays, 95% interval

parts = gt.stl(y, 12)
parts.trend, parts.seasonal, parts.residual

test = gt.adf(y)
test.statistic, test.p_value, test.reject_unit_root
```

### Forecasts

| Function | Model |
|----------|-------|
| `auto_arima_forecast` | ARIMA with the orders chosen for you |
| `arima_forecast` | ARIMA or seasonal ARIMA with the orders you give |
| `holt_winters_forecast` | Exponential smoothing: simple, Holt, damped, seasonal |
| `theta_forecast` | Theta, and the dynamic variant with `dynamic=True` |
| `stl_forecast` | STL, then any other model on the seasonally adjusted series |
| `lag_regression_forecast` | Regression on lags, rolling means, trend, and season |
| `naive_forecast`, `seasonal_naive_forecast`, `drift_forecast`, `historic_average_forecast` | Baselines |
| `croston_forecast` | Intermittent demand: `variant="classic"`, `"sba"`, or `"tsb"` |

```python
gt.arima_forecast(y, 12, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12), method="css-mle")
gt.holt_winters_forecast(y, 12, period=12, damped=True)    # parameters fitted
gt.holt_winters_forecast(y, 12, alpha=0.3, beta=0.1)       # or fixed
gt.theta_forecast(y, 12, period=12, level=80)              # 80% interval
gt.stl_forecast(y, 12, period=12, model="arima", order=(1, 1, 0))
gt.croston_forecast(demand, 4, variant="sba")              # an array: Croston has no interval
```

All but `croston_forecast` return a `Forecast` with `mean`, `lower`,
and `upper`. `level` is the interval's coverage in percent.

`forecast` runs any of them by name, which helps when the model is a
setting. `Model` holds a name and its settings together:

```python
gt.forecast(y, 12, "theta", period=12)
model = gt.Model("stl", period=12, model="drift")
gt.forecast(y, 12, model)
```

The names are `arima`, `auto_arima`, `holt_winters`, `theta`, `stl`,
`lag_regression`, `naive`, `seasonal_naive`, `drift`,
`historic_average`, and `croston`.

### What a model estimated

`fit` takes the same arguments and keeps the fitted model, so you can
see what it estimated, check its residuals, and forecast more than
once without refitting:

```python
f = gt.fit(y, "auto_arima", period=12)
f.params["order"], f.params["seasonal_order"]   # [1, 0, 3], [1, 1, 2]
f.params["ar"], f.params["ar_se"]               # coefficients, standard errors
f.params["aicc"]
f.fitted, f.residuals                           # one value per observation
gt.ljung_box(f.residuals, 24, fitted_params=7).p_value
f.forecast(12), f.forecast(24, level=80)
```

`params` is a dict whose keys depend on the model. ARIMA gives its
orders, coefficients with standard errors, `sigma2`,
`log_likelihood`, `aic`, `aicc`, and `bic`. Holt-Winters gives its
weights and final states, Theta its `alpha`, `intercept`, and
`slope`, Croston its demand size, interval, and rate. An STL model
reports its inner model.

### Backtesting

`backtest` refits a model on each cross-validation fold and keeps the
forecasts:

```python
bt = gt.backtest(y, "theta", horizon=12, initial_train=60, period=12, level=90)

bt.forecast, bt.actual           # arrays, one row per fold, one column per step
bt.scores("smape")               # one score per fold
bt.mean_score("mase", period=12)
bt.scores_by_horizon("mae")      # how accuracy falls off with the step
bt.scores(lambda actual, forecast: abs(actual - forecast).max())
bt.coverage()                    # share of points inside the 90% interval
bt.winkler_score()

for fold in bt.folds:
    fold.train, fold.test        # slices into y
    fold.actual, fold.forecast, fold.lower, fold.upper
```

Folds grow from `initial_train` by default. `window="sliding"` keeps
the training length fixed. `step` sets how far each fold moves and
`gap` leaves room between train and test. The splits are also
available on their own:

```python
for train, test in gt.expanding_window_split(len(y), 60, 12, step=6):
    y[train], y[test]

gt.sliding_window_split(len(y), 60, 12, gap=1)
```

### Transforms

| Kind | Functions |
|------|-----------|
| Scaling | `center`, `standardize`, `min_max_scale`, `robust_scale`, `quantile_transform` |
| Power | `box_cox`, `inv_box_cox`, `yeo_johnson`, `inv_yeo_johnson` |
| Differencing | `difference`, `seasonal_difference` |
| Gap filling | `forward_fill`, `backward_fill`, `linear_interpolate` |
| Smoothing | `sma`, `ewma`, `loess` |
| Trend and season | `detrend`, `deseasonalize` |

```python
z = gt.standardize(y)
smooth = gt.ewma(y, span=10)                 # or alpha=, or half_life=
filled = gt.linear_interpolate(with_nans)    # NaN marks a gap
dy = gt.difference(y)                        # one value shorter

z, lmbda = gt.box_cox(y)                     # lambda by maximum likelihood
z, lmbda = gt.box_cox(y, "guerrero", period=12)
y_back = gt.inv_box_cox(z, lmbda)
```

`standardize` divides by the sample standard deviation (`ddof=1`).
`sma` is centred and leaves NaN at the ends it can't average.

To fit on one series and apply to another, use the classes. Each has
`fit`, `transform`, `fit_transform`, and `inverse_transform`, and
read-only properties for what it learned:

| Class | Properties | `inverse_forecast` |
|-------|------------|:---:|
| `StandardScaler` | `mean`, `std_dev` | |
| `MinMaxScaler` | `min`, `max` | |
| `RobustScaler` | `center`, `scale` | |
| `QuantileTransformer` | `quantiles` | |
| `BoxCox`, `YeoJohnson` | `lmbda` | |
| `Differencer` | `d` | yes |
| `SeasonalDifferencer` | `period`, `d` | yes |
| `Detrender` | `degree`, `trend(start, length)` | yes |
| `Deseasonalizer` | `period`, `mode`, `seasonal_indices` | yes |

```python
scaler = gt.StandardScaler().fit(train)
scaler.mean, scaler.std_dev
scaler.inverse_transform(scaler.transform(test))

# Forecast the differences, then put the levels back.
diff = gt.Differencer().fit(train)
fc = gt.naive_forecast(diff.transform(train), 12)
levels = diff.inverse_forecast(fc.mean)
```

`inverse_forecast` takes values that continue the fitted series, where
`inverse_transform` takes values that line up with it.

### Decompositions

```python
gt.stl(y, 12)                                        # trend, seasonal, residual
gt.seasonal_decompose(y, 12, mode="multiplicative")  # classical, NaN at the trend's ends
parts = gt.mstl(hourly, [24, 168])                   # several periods
parts.trend, parts.residual
parts.periods                                        # (24, 168)
parts.seasonal                                       # one row per period
```

### Tests and statistics

Each test returns a small frozen dataclass with the statistic, the
p-value, and a boolean for the decision at the 5% level.

| Question | Functions |
|----------|-----------|
| Is it stationary? | `adf`, `kpss`, `phillips_perron`, `zivot_andrews`, `ndiffs` |
| Is it seasonal? | `detect_period`, `find_periods`, `seasonal_strength`, `qs_test`, `friedman_test`, `kruskal_wallis_test`, `ocsb`, `canova_hansen`, `nsdiffs` |
| Are the residuals clean? | `ljung_box`, `arch_lm`, `breusch_pagan`, `white`, `jarque_bera`, `shapiro_wilk`, `lilliefors`, `kolmogorov_smirnov` |
| Are two series related? | `granger_causality`, `engle_granger`, `johansen`, `ccf` |
| Correlation | `acf`, `acf_confint`, `acovf`, `pacf`, `ccf` |
| Which frequencies carry the power? | `periodogram`, `welch` |

```python
gt.kpss(y).reject_stationarity
gt.ndiffs(y), gt.nsdiffs(y, 12)            # how many differences to take
gt.ljung_box(residuals, 10, fitted_params=2).p_value
gt.granger_causality(y, x, lags=2).causes  # does x help predict y?
gt.engle_granger(y, x).cointegrated
gt.johansen(np.column_stack([y, x, z])).rank   # how many long-run relationships
gt.breusch_pagan(residuals, regressors).reject_homoskedasticity
gt.acf(y, 24)                              # lags 0 to 24
freqs, power = gt.welch(y, nperseg=256)    # as scipy.signal.welch

m = gt.detect_period(y)                    # 12, or None when nothing repeats
gt.ocsb(y, 12).seasonal_unit_root          # True: take a seasonal difference
```

`detect_period` and `find_periods` read the period off peaks in the
autocorrelation. They are heuristics, so check the answer before
relying on it.

### Metrics

| Kind | Functions |
|------|-----------|
| Point | `mae`, `mse`, `rmse`, `mape`, `smape`, `r2_score` |
| Scaled by the training series | `mase`, `rmsse` |
| Quantile | `pinball_loss` |
| Interval | `coverage`, `winkler_score` |

```python
gt.smape(actual, fc.mean)                 # percent
gt.mase(actual, fc.mean, train, period=12)
gt.pinball_loss(actual, q90, 0.9)
gt.coverage(actual, fc.lower, fc.upper)   # a share between 0 and 1
gt.winkler_score(actual, fc.lower, fc.upper, level=95)
```

### Features

```python
gt.catch22(y)                      # {"DN_HistogramMode_5": ..., ...}
gt.catch24(y, short_names=True)    # plus mean and standard deviation
gt.catch22_batch(matrix)           # one row per series in, 22 columns out
gt.catch22(y, features=["dfa", "trev"])                # only these two
gt.catch22_batch(matrix, features=["dfa", "trev"])     # 2 columns out
```

Naming `features` skips the work the others need. Long and short
names both work.

Regressor columns for `linear_regression`, built from the time index:

```python
n = len(y)
X = np.column_stack([gt.linear_trend(n), gt.fourier_terms(n, 12, 2)])
X_next = np.column_stack([gt.linear_trend(6, start=n), gt.fourier_terms(6, 12, 2, start=n)])
gt.seasonal_dummies(n, 12)         # 11 columns of 0 and 1
gt.lag_matrix(y, [1, 12])          # .lags, .target, .start
```

### Regression

`x` holds one row per observation and one column per regressor:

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
model = gt.lag_regression(y, lags=[1], predictors=promo)
fc = model.forecast(future_predictors=next_promo)

# Fit and forecast in one call.
fc = gt.lag_regression_forecast(y, 12, lags=[1, 2, 12])
```

Use `predictors` and `future_predictors` in new code. The old lag regression
keywords `exog` and `exog_future` still work with a deprecation warning.
The new coefficient names start at `predictor_0`. Fitting with `exog`
keeps the old `exog_0` names. The Breusch-Pagan and White tests also
accept `predictors` in place of `exog`.

`detect_period` reads the period off peaks in the autocorrelation. It
is a heuristic, so check its answer before relying on it.

### Clustering

Group series by shape, with no labels. A collection of series is a
2-D array with one series per row, or a list of 1-D arrays that may
differ in length.

```python
fit = gt.kshape(X, 3)                      # shape-based, ignores shift and scale
fit = gt.kmeans(X, 3, metric="dtw", window=10, n_init=4)   # DTW with DBA averaging
fit = gt.kmedoids(series, 3, metric="dtw") # centres are actual series

fit.labels                  # cluster of each series
fit.centroids               # fit.medoids for k-medoids
fit.inertia, fit.converged
fit.predict(new_series)     # nearest centre for unseen series
fit.distances(new_series)   # one row per series, one column per cluster
```

`kmeans` takes `metric="euclidean"` (the default, equal lengths only),
`"dtw"`, or `"soft_dtw"`. `kshape` needs equal lengths. `kmedoids`
works with any metric, including `"sbd"`. The same `seed` gives the
same clusters.

The distances and averages are there on their own too:

```python
gt.dtw(x, y, window=5)
d, path = gt.dtw_path(x, y)
gt.soft_dtw(x, y, gamma=0.1)
gt.sbd(x, y)                               # 0 for the same shape at any shift

D = gt.pairwise_distances(series, "dtw")   # n x n, in parallel
gt.kmedoids_precomputed(D, 3)

gt.dba(series)                             # DTW barycenter
gt.soft_dtw_barycenter(series, gamma=0.1)
gt.shape_extraction(X)                     # k-Shape's centroid
```

Pick `k` with the silhouette, or score against known classes:

```python
gt.silhouette_score(D, fit.labels)         # higher is better
gt.adjusted_rand_index(fit.labels, classes)
```

### Datasets

A few classic series ship inside the package, so examples run with no
file and no network. Each comes with its seasonal period, frequency,
start date, and source.

```python
import gannet_ts.datasets as gd

air = gd.air_passengers()        # 144 monthly values, air.period == 12
gt.stl(air.values, air.period)
gt.auto_arima_forecast(air.values, 12, period=air.period)

gd.co2(); gd.sunspots(); gd.lynx(); gd.nile()
gd.load("nile")                  # by name
[d.name for d in gd.list_datasets()]

d = gd.cbf(30, seed=0)           # Cylinder-Bell-Funnel: d.x is (90, 128), d.y the classes
gt.kmeans(d.x, 3)
```

## In Polars

The same functions as expressions, under the same names. They run
inside `group_by`, `over`, and lazy queries, and Polars works on the
groups in parallel.

```python
import polars as pl
import gannet_ts.polars as gp
```

What an expression returns depends on its kind:

| Kind | Returns | Use it in |
|------|---------|-----------|
| Forecast | One struct per step ahead | `group_by().agg()`, then `explode` and `unnest` |
| Transform, decomposition | One value or struct per row, on the row it came from | `with_columns`, `.over()` |
| Test, statistic, metric | One number, list, or struct per series | `group_by().agg()`, `select` |

### Forecasts

```python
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

For ARIMA with predictors, supply a Polars DataFrame with one row per
future step in chronological order. Gannet matches the columns by name.
Grouped forecasts share a schedule unless you pass `group_by`.

```python
future = pl.DataFrame({"holiday": [0, 0, 1], "promo": [0, 1, 1]})
forecast = history.select(
    gp.arima_forecast(
        "sales", order=(1, 1, 1), steps=future.height,
        predictors=["holiday", "promo"], future_predictors=future,
    ).alias("fc")
).unnest("fc")
```

To give each store its own schedule, use the same key in the aggregation
and in `arima_forecast`. Supply one row per step per store. Gannet keeps
the order of each store's future rows even when stores are interleaved.
The `by` and `every` options apply to history only.

```python
future = pl.DataFrame({
    "store": ["east", "west", "east", "west"],
    "promo": [1, 0, 0, 1],
})
forecasts = (
    history.lazy()
    .group_by("store")
    .agg(
        gp.arima_forecast(
            "sales", order=(1, 1, 1), steps=2,
            predictors=["promo"], future_predictors=future, group_by="store",
        ).alias("fc")
    )
    .explode("fc")
    .unnest("fc")
    .collect()
)
```

Every forecast in the table above has an expression with the same
options, and `gp.forecast` takes a model by name:

```python
gp.theta_forecast("sales", by="month", every="1mo", steps=12, period=12, level=80)
gp.stl_forecast("sales", by="month", every="1mo", steps=12, period=12, model="drift")
gp.forecast("sales", "holt_winters", by="month", every="1mo", steps=12, period=12)
gp.croston_forecast("units", by="day", every="1d", steps=7, variant="sba")   # no lower | upper
gp.lag_regression_forecast(
    "sales", by="month", every="1mo", steps=12, lags=[1, 2, 12], trend=True
)
```

The lag regression takes the options of `gt.lag_regression_forecast`,
except outside regressors.

### Transforms

Every transform in the table above has an expression. Each returns one
value per row, so it fits `.over()`:

```python
df.with_columns(
    gp.standardize("sales").over("store").alias("z"),
    gp.ewma("sales", span=6, by="month").over("store").alias("smooth"),
    gp.difference("sales", by="month").over("store").alias("change"),
    gp.linear_interpolate("sales", by="month").over("store").alias("filled"),
)
```

Rows a transform has no value for come back null: the first row of
`difference`, the first `period` rows of `seasonal_difference`, the
ends of `sma`. On arrays, `difference` returns a shorter array instead.

`gp.box_cox` and `gp.yeo_johnson` return the transformed column.
`gp.box_cox_lambda` and `gp.yeo_johnson_lambda` return the lambda they
would pick, one number per series.

### Decompositions

```python
df.with_columns(
    gp.stl("sales", by="month", every="1mo", period=12).over("store").alias("stl")
).unnest("stl")
# adds trend | seasonal | residual, aligned to the rows as given

df.with_columns(gp.mstl("load", periods=[24, 168], by="hour").alias("parts")).unnest("parts")
# adds trend | seasonal_24 | seasonal_168 | residual
```

`gp.seasonal_decompose` returns the same three fields as `gp.stl`, with
nulls where the trend's moving average runs out.

### Tests and statistics

```python
df.group_by("store").agg(gp.adf("sales", by="month").alias("adf")).unnest("adf")
# store | statistic | p_value | lags_used | reject_unit_root

df.group_by("store").agg(
    gp.detect_period("sales", by="month").alias("period"),
    gp.ndiffs("sales", by="month").alias("d"),
    gp.seasonal_strength("sales", period=12, by="month").alias("strength"),
    gp.acf("sales", 12, by="month").alias("acf"),             # a list
    gp.ljung_box("sales", lags=10, by="month").alias("lb"),   # a struct
    gp.granger_causality("sales", "ads", lags=2, by="month").alias("granger"),
)
```

Every test and statistic in the table above has an expression. A test
returns a struct with the fields of its NumPy result. Critical values
become fields of their own (`critical_1pct`, `critical_5pct`,
`critical_10pct`). `gp.find_periods` returns two lists, `periods` and
`acf`. `period` from `gp.detect_period` is null for a group with no
repeating pattern.

`gp.welch`, `gp.periodogram`, and `gp.acf_confint` return a struct of
two lists. `gp.johansen` takes the columns to test and returns `rank`
plus lists with one entry per eigenvalue.

`gp.fit` returns what a model estimated as one struct, with the keys of
`gt.fit(...).params`. `gp.fitted` returns the one-step-ahead fitted
values, one per row:

```python
df.group_by("store").agg(
    gp.fit("sales", "auto_arima", period=12, by="month").alias("fit")
).unnest("fit")
# store | order | seasonal_order | period | ar | ma | ... | aicc | bic | n_obs

df.with_columns(
    residual=pl.col("sales") - gp.fitted("sales", "theta", period=12, by="month").over("store")
)
```

`gp.linear_trend`, `gp.seasonal_dummies`, and `gp.fourier_terms` build
regressor columns from the row index. They take no `by`, so sort by
time first:

```python
df.sort("month").with_columns(gp.linear_trend(), *gp.fourier_terms(12, 2))
# adds trend | sin_1 | cos_1 | sin_2 | cos_2
```

`gp.catch22` and `gp.catch24` return a struct with one field per
feature. `features=[...]` keeps only the ones named:

```python
df.group_by("store").agg(gp.catch22("sales", by="month", short_names=True).alias("f")).unnest("f")
# store | mode_5 | mode_10 | ... one row per store, 22 feature columns
```

### Metrics

Metrics take two or three columns and return one number:

```python
scored.group_by("store").agg(
    gp.mae("actual", "forecast").alias("mae"),
    gp.smape("actual", "forecast").alias("smape"),
    gp.coverage("actual", "lower", "upper").alias("coverage"),
    gp.winkler_score("actual", "lower", "upper", level=95).alias("winkler"),
)
```

`gp.mase` and `gp.rmsse` take the training series as a third column,
which can be longer than the other two:

```python
is_test = pl.col("month") >= date(2024, 1, 1)
df.group_by("store").agg(
    gp.mase(
        pl.col("sales").filter(is_test),
        pl.col("forecast").filter(is_test),
        pl.col("sales").filter(~is_test),
        period=12,
    )
)
```

### Regression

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

Cluster a column that holds one series per row, as a `List` or `Array`
of numbers. Each row gets a `UInt32` label:

```python
df.with_columns(cluster=gp.kshape("series", k=3))
df.with_columns(cluster=gp.kmeans("series", k=3, metric="dtw").over("store"))
```

`gp.kmedoids` works the same way. Compare two such columns row by row:

```python
df.with_columns(d=gp.dtw("a", "b", window=5))   # also gp.soft_dtw, gp.sbd
```

A null inside a series is an error. In the pair distances a null row
gives null.

### `by` and `every`

- `by` names a date or datetime column. Rows are put in time order
  before the work, so the frame doesn't need to be sorted. Transforms
  hand each result back on the row it came from.
- `every` gives the spacing in Polars interval syntax (`"1d"`, `"1mo"`,
  `"15m"`). With it, a duplicate or missing timestamp raises an error
  that names the gap. Fill gaps first, for example with
  `DataFrame.upsample`.
- Forecasts with `by` need `every` too, and label each forecast row
  with its future timestamp. Without `by`, forecast rows carry a `step`
  counter.
- Functions that don't depend on row order (the scalers, the normality
  tests, the metrics) take neither.

### Nulls

A null in a value column is an error. Fill or drop them first. The
exceptions are `gp.forward_fill`, `gp.backward_fill`, and
`gp.linear_interpolate`, which treat nulls and NaN alike as gaps. A row
a fill can't reach stays as it was.

### Fitting on the training rows

The scalers and power transforms take `train`, a boolean column. They
learn from the rows where it's true and transform every row, so the
test rows don't leak into the scaling. `gp.detrend` and
`gp.deseasonalize` take it too, and there it has to pick the earliest
rows.

```python
is_train = pl.col("month") < date(2024, 1, 1)
df.with_columns(
    z=gp.standardize("sales", train=is_train).over("store"),
    flat=gp.detrend("sales", train=is_train, by="month").over("store"),
)
```

`gp.inverse_transform` goes back. It learns the parameters from the
`reference` column again and inverts them, and the values it maps
don't have to line up with that column. That brings a forecast made on
a scaled series back to the original units:

```python
scaled = gp.forecast(gp.standardize("sales"), "theta", steps=12, period=12)
df.group_by("store").agg(
    mean=gp.inverse_transform(scaled.struct.field("mean"), "standardize", reference="sales")
)
```

It covers `standardize`, `min_max_scale`, `robust_scale`,
`quantile_transform`, `box_cox`, and `yeo_johnson`.

### Backtesting

`gp.backtest` takes the settings of `gt.backtest` and returns one row
per test observation: `fold`, `step` (1-based position in the test window),
`lead` (steps from the training cutoff, including the gap), `actual`, `forecast`, the
timestamp with `by`, and `lower` and `upper` with `level`. Score it
with the metric expressions.

```python
bt = (
    df.group_by("store")
    .agg(bt=gp.backtest("sales", "theta", horizon=12, initial_train=60, period=12))
    .explode("bt")
    .unnest("bt")
)
bt.group_by("store").agg(smape=gp.smape("actual", "forecast"))   # one score per store
bt.group_by("lead").agg(mae=gp.mae("actual", "forecast"))        # accuracy by horizon
```

### Only on arrays

The fitted transform classes, the split functions, `lag_matrix`, and
`catch22_batch` have no expression. `train=` and `gp.inverse_transform`
stand in for the classes. `mase` and `rmsse` need each fold's training
data, so for those use `gt.backtest(...).scores("mase")`.

## Building from source

Building from source requires Rust 1.95 or newer and
[maturin](https://www.maturin.rs). Prebuilt wheels don't require Rust.

```sh
cd gannet-py
python -m venv .venv && source .venv/bin/activate
pip install maturin polars pytest
# the tests compare against these
pip install -r tests/requirements.txt
maturin develop --release
pytest tests
```

## License

MIT or Apache-2.0, at your option.
