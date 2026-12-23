# gannet-ts

Fast time-series analysis for Python, backed by the
[gannet](https://github.com/joseph-ruskiewicz/gannet) Rust crate. Works
on NumPy arrays and as Polars expressions.

```sh
pip install gannet-ts            # NumPy functions
pip install "gannet-ts[polars]"  # plus Polars expressions
```

**Upgrading to 0.1.3** changes catch22 and catch24 to match catch22 v1.0.
Recompute saved feature vectors and check column names and ordering before
using models trained with earlier releases. See the [migration notes](https://gannet-ts.dev/catch22.html#parity).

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

### Irregular observations

```python
from gannet_ts import datasets, loess, loess_at

d = datasets.co2_observed()
fit = loess(d.values, 0.06, timestamps=d.timestamps)
march_1964 = loess_at(d.values, 62, 0.06, timestamps=d.timestamps)
```

The same fields are available on `old_faithful()`, `online_retail()`,
`bike_sharing_hourly()` and `irregular_sampling(120, seed=7)`. The generator
also returns the noise-free signal as `d.truth`. Use strictly increasing
numeric times. In Polars pass `timestamps="t"` after sorting within groups.

### Forecasts

| Function | Model |
|----------|-------|
| `auto_ets_forecast` | Exponential smoothing with automatic structure selection |
| `direct_forecast` | Separate lag regression for each lead |
| `multi_output_forecast` | Linear forecast of a vector of leads from shared training rows |
| `auto_arima_forecast` | ARIMA with the orders chosen for you |
| `arima_forecast` | ARIMA or seasonal ARIMA, optionally with external predictors |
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

ARIMA and lag regression accept predictor matrices, dictionaries of
columns, or DataFrames with distinct string column names. A named fit
matches future columns by name, even if their order changes. NumPy arrays
are positional, so keep their columns in training order. All values must
be finite, including the first rows used to build lags.

For ARIMAX, pass one row of predictors per observation and one per
future step. Keep the columns in the same order. A one-dimensional
array works for a single predictor. Gannet estimates the regression
coefficients and ARIMA errors together.

```python
import numpy as np
import gannet_ts as gt
from gannet_ts.datasets import air_passengers

y = air_passengers().values
years = np.arange(len(y) + 12) / 12
p = 1  # autoregressive lags
d = 0  # differences
q = 1  # moving-average lags
fc = gt.arima_forecast(
    y, 12, order=(p, d, q),
    predictors=years[:-12], future_predictors=years[-12:],
)
```

To reuse the fit, call `gt.fit(y, "arima", order=(p, d, q), predictors=years[:-12])`.
The returned object exposes `params["beta"]` and `params["beta_se"]`.
Call its `forecast(12, future_predictors=years[-12:])` method for each schedule.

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

### AutoETS and multi-step regression

```python
import gannet_ts as gt
from gannet_ts import datasets

y = datasets.air_passengers().values
ets = gt.fit(y, "auto_ets", period=12)
ets.params["aicc"], ets.params["period"], ets.params["phi"]
fc = ets.forecast(12, level=90)

direct = gt.direct_forecast(y, 12, lags=[1, 12], ridge=0.1)
joint = gt.multi_output_forecast(y, 12, lags=[1, 12], ridge=0.1)
bt = gt.backtest(y, "direct", initial_train=72, horizon=12, lags=[1, 12])
```

AutoETS ranks candidates by AICc. It tries no trend, a linear trend
and a damped linear trend. A period of two or more adds seasonal
candidates when at least two cycles are available. Positive series
allow relative errors and multiplicative seasonality. The initial
states come from the first observations or cycles and stay fixed while
Gannet optimizes smoothing parameters. Additive errors use Gaussian
intervals. Relative errors use seeded simulations.

Both regression strategies predict each lead from the same observed
lags at forecast time. Direct regression trains each lead on every
available origin. Multi-output regression uses a shared training
matrix and keeps only origins with all future targets available.
Both use least squares or ridge. Intervals use the residual variance
for each lead. For a reusable fit specify the longest lead, including
any backtest gap, as in `gt.Model("multi_output", lags=[1, 12], horizon=12)`.
The fit stores coefficients in lead order, then lag order.

### Anomalies and mean shifts

```python
flags = gt.detect_anomalies(y, method="hampel", window=7, threshold=3)
scores = gt.anomaly_scores(y, method="stl", period=12)
flow = datasets.nile().values
years = 1871 + gt.change_points(flow, method="pelt", penalty=200_000, min_size=8)
```

These detectors work offline. `hampel` and `zscore` use centered odd
windows that shrink at the edges. `mad` uses the full series and
`stl` uses the residuals of a robust seasonal decomposition. Scores
are absolute standardized deviations. A departure from a flat
baseline with zero scale scores infinity.

`change_points` returns the zero-based first row of each new segment.
PELT minimizes total within-segment squared error plus the penalty
per change. `method="binary"` makes greedy splits using the same
penalty, in squared units of the observations. Increase the penalty
for fewer changes. In Polars the positions refer to time order
within each group when you supply `by`.

### Feature classifiers

```python
import gannet_ts as gt
from gannet_ts import datasets

train = datasets.cbf(30, seed=9)
test = datasets.cbf(6, seed=31)
forest = gt.catch22_classifier(train.x, train.y, trees=100, seed=42)
rocket = gt.minirocket_classifier(train.x, train.y, features=10000, alpha=1.0, seed=42)
for model in (forest, rocket):
    labels = model.predict(test.x)
    scores = model.predict_proba(test.x)  # columns follow model.classes
```

Catch22 accepts unequal-length rows. Each tree trains on a bootstrap sample
and considers four random features per split, trying more if all four are
constant. Undefined statistics become zero. Scores average the class
frequencies in the selected leaves.

MiniROCKET requires the same length at training and prediction, with at
least nine observations. It learns kernel biases and feature scaling from
the training rows. The feature count rounds down to a multiple of 84.
A positive `alpha` controls the one-vs-rest ridge penalty. Scores use
softmax and aren't calibrated probabilities.

Both classifiers support `gt.save_model` and `gt.load_model`.

### DTW nearest neighbors

```python
train = datasets.cbf(10, seed=9)
test = datasets.cbf(6, seed=31)
classifier = gt.dtw_knn(train.x, train.y, k=3, weights="distance")
labels = classifier.predict(test.x)
votes = classifier.predict_proba(test.x)

import polars as pl
import gannet_ts.polars as gp

df = pl.DataFrame({"series": test.x.tolist()})
predictions = df.select(gp.dtw_knn("series", classifier).alias("class"))
```

Training and query series can have different lengths. Set `window`
to constrain DTW alignment. The default is uniform voting. Distance
weighting gives all weight to exact matches when present. Vote columns
follow `classifier.classes` in sorted order, which also breaks ties.
The Polars expression embeds the training samples in the query plan.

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

### Model comparison and search

Compare models on identical time-ordered folds. Gannet ranks the mean
fold scores by the first metric, keeps input order for ties and refits
the winner on the full history. Lower scores win except for
`r2_score`. A failed fit or non-finite score stops the search.

```python
import numpy as np
import gannet_ts as gt

t = np.arange(120)
y = 50 + 0.1 * t + 4 * np.sin(2 * np.pi * t / 12)
models = ["drift", gt.Model("seasonal_naive", period=12), "theta"]
cv = dict(horizon=6, initial_train=48, metrics=["mae", "rmse", "mase"], period=12)
result = gt.compare_models(y, models, **cv)
result.leaderboard                 # one dict per candidate, best first
result.best_model
result.forecast(6)                 # uses the refitted winner

grid = {"lags": [[1], [1, 12]], "ridge": [0.1, 1.0, 10.0]}
tuned = gt.grid_search(y, "lag_regression", grid, **cv)
tuned.best_params
sample = gt.grid_search(y, "lag_regression", grid, n_iter=3, seed=42, **cv)
```

`period` in the search options scales MASE and RMSSE using each fold's
training data. Set each model's period separately. Use `step`, `gap`
and `window` as in `backtest`. Grids evaluate every combination unless
`n_iter` selects a sample without replacement. Use a separate test set
or an outer backtest to measure performance after selection.

### Pipelines, ensembles and conformal intervals

A pipeline fits each transform on its training rows, then reverses the
steps for forecasts. Use the same specification in an outer backtest
to repeat the entire fitting process at each cutoff.

```python
pipeline = gt.Pipeline([gt.BoxCox(0.0), gt.StandardScaler(), "drift"])
blend = gt.Ensemble([pipeline, models[1]], weights=[1, 3])
calibrated = gt.Conformal(blend, initial_train=48, horizon=6, step=2)
fc = calibrated.fit(y).forecast(6, level=90)
bt = gt.backtest(y, calibrated, initial_train=84, horizon=6, level=90)
bt.coverage()

search = gt.ModelSearch(models, **cv)
outer = gt.backtest(y, search, initial_train=84, horizon=6)
```

Ensembles average forecasts by default. Pass nonnegative weights,
`method="median"`, or `method="inverse_error"` with `initial_train` and
`horizon` to learn weights from validation MAE. Models with zero error
share all the weight. Ensembles and pipelines with differencing return
point forecasts. Use `Conformal` around them for intervals.

Conformal calibration sorts absolute backtest errors separately by
forecast lead. For n folds the radius uses rank
`ceil((n + 1) * level / 100)`, counting from one. A 95% interval needs
at least 19 folds. The requested steps must fit within the calibration
horizon, including any gap in an outer backtest. Dependent errors or
changes over time can affect coverage.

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

For backtesting, supply one predictor row per observation. Use only inputs
known at each training cutoff, such as a published promotion schedule.

```python
bt = gt.backtest(y, "lag_regression", lags=[1, 2], predictors=promo,
                 initial_train=24, horizon=4, gap=2, level=90)
```

Each fold forecasts six steps recursively and scores the last four.
In Polars, `gp.backtest("sales", "lag_regression", lags=[1, 2],
predictors=["promo"], by="date", initial_train=24, horizon=4, gap=2)`
sorts sales and promotions together before splitting.

Use `predictors` and `future_predictors` in new code. The old lag regression
keywords `exog` and `exog_future` still work with a deprecation warning.
Named lag predictors keep their names unless they collide with model terms.
Positional or conflicting names start at `predictor_0`. Fitting with `exog`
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
import gannet_ts as gt
import gannet_ts.datasets as gd

air = gd.air_passengers()        # 144 monthly values, air.period == 12
gt.stl(air)
gt.auto_arima_forecast(air, 12)

gd.ausbeer(); gd.co2(); gd.sunspots(); gd.lynx(); gd.nile()
gd.a10(); gd.elecequip(); gd.gasoline()
gd.uschange().predictor_names     # Income, Production, Savings, Unemployment
gd.elecdemand().predictor_names   # WorkDay, Temperature
gd.tourism().values.shape         # (304, 80), thousands of overnight trips
gd.load("nile")                  # by name
[d.name for d in gd.list_datasets()]

d = gd.cbf(30, seed=0)           # Cylinder-Bell-Funnel: d.x is (90, 128), d.y the classes
gt.kmeans(d.x, 3)
```

Pass a regular dataset directly to functions that accept a series.
`air.to_numpy()` returns the target array. Pass `copy=True` to edit an
independent copy. The optional `polars`, `pandas` and `arrow` extras
enable `air.to_polars()`, `air.to_pandas()` and `air.to_arrow()`.
Each table contains `date`, `y` and any named predictors. Half-hourly
observations keep their time of day.

Regular series carry their calendar and predictors through contiguous
slices. Pass an explicit period to override the dataset cycle, or use
`period=0` for a nonseasonal fit when the model allows it.

```python
from gannet_ts import datasets as gd
import gannet_ts as gt

train, test = gd.air_passengers().train_test_split(12)
result = gt.fit(train, "seasonal_naive").forecast(len(test))
print(result.dates, gt.rmse(test, result.mean))
```

Create your own series with `gd.Dataset.from_numpy` or
`gd.Dataset.from_frame`. Use `predictors="auto"` for all available
predictors or supply a list of names. Provide future predictors explicitly.
With the `plot` extra, `train.plot(kind="seasonal")` overlays cycles.
See the [dataset examples](https://gannet-ts.dev/datasets.html#calendar-forecasts).

### Demand, activity and synthetic datasets

```python
import gannet_ts as gt
import gannet_ts.datasets as gd

bikes = gd.bike_sharing()
bikes.values.shape                           # (731,)
bikes.predictors.shape                       # (731, 11)
calendar = bikes.predictors[:, :6]           # season through workingday

train = gd.human_activity("train")
test = gd.human_activity("test")
classifier = gt.dtw_knn(train.x, train.y, k=3, window=10)
predicted = classifier.predict(test.x)

events = gd.anomalies(n=240, period=24, seed=7)
expected = events.labels != 0
flags = gt.detect_anomalies(events.values)

shifts = gd.change_points(n=240, n_changes=3, seed=7)
estimated = gt.change_points(shifts.values, penalty=10)
assert estimated.tolist() == shifts.points.tolist()

orders = gd.intermittent_demand(n=365, probability=0.15, seed=7)
forecast = gt.croston_forecast(orders.values, 14)

sales = gd.hierarchical_sales(n=365, regions=3, stores_per_region=4, seed=7)
assert (sales.values[0] == sales.values[sales.parents == 0].sum(axis=0)).all()
```

`list_datasets()` lists 12 regular series. The tourism panel has a separate loader. `load("bike_sharing")`
includes the original predictor names and normalized weather readings.
The calendar columns are available ahead of time. For future weather,
use values that were available at the forecast cutoff.

The activity loader provides one 128-sample window of X-axis body
acceleration per person and activity. The train and test sets have
126 and 54 rows respectively, with no shared participants. To read all
10,299 windows from this channel, extract both the [UCI download](https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip)
and the nested ZIP. Pass the directory containing `train/` and `test/`
as `root` to each call, for example
`gd.human_activity("train", root="UCI HAR Dataset")`.

The four synthetic loaders accept a seed. Anomaly codes index
`events.class_names`, and `events.clean` retains the observations before
injection. Change points mark the first observation of each new mean,
starting at index zero. Intermittent orders contain 1–10 units on active
days. Sales rows run from total to regions to stores, with one column per
day. The parent of the root is `-1`.

The UCI datasets are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
H. Fanaee-T (2013), [Bike Sharing](https://doi.org/10.24432/C5W894), supplied
the daily counts and predictors. Gannet omits IDs, dates and the two
components of total demand. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto
and X. Parra (2013), [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K),
supplied the activity windows. Gannet selects a single channel and
renumbers labels from zero. See `gd.UCI_ATTRIBUTION` for sampling details.

### Pattern discovery, reconciliation and forecasting

```python
import numpy as np
from gannet_ts import advanced as ga, datasets as gd

profile = ga.matrix_profile(gd.gasoline().values, window=32)
i = profile.distances.argmin()
pair = (i, profile.indices[i])

train, test = gd.cbf(20, seed=8), gd.cbf(10, seed=19)
rocket = ga.MiniRocket(train.x, features=10000, seed=42)
x_train, x_test = rocket.transform(train.x), rocket.transform(test.x)

d = gd.uschange()
y = np.column_stack([d.values, d.predictors])
future = ga.var(y, lags=2).forecast(8)

panel = gd.tourism()
state = np.array(panel.state)
summing = np.vstack([np.ones(len(state)), np.unique(state)[:, None] == state,
                     np.eye(len(state))])
# Seasonal naive forecasts at the bottom level. Rows are nodes.
all_levels = ga.reconcile(panel.values[:, -4:], summing, method="bottom_up")
```

MiniROCKET returns 9,996 features at the default budget. Use
`gt.minirocket_classifier` to fit the transform and ridge classifier together. Matrix profile
computes an exact self-join with quadratic time and linear storage.
The smallest distances identify similar windows. Large distances suggest
unusual windows.

For independently forecast nodes, pass an all-node matrix to
`ga.reconcile(base, summing)` for least squares. Supply a positive definite
forecast error covariance via `covariance=` for MinT. Estimate it on training
data only. For cointegrated levels, `ga.vecm(levels, lags=2, rank=1)` fits
one error-correction relation with an unrestricted intercept. Choose rank
before fitting. Both vector models expect one observation per row.

```python
stream = ga.OnlineBaseline("seasonal_naive", period=4)
for observation in gd.ausbeer().values:
    stream.update(observation)
next_year = stream.forecast(4, level=90)
```

The same interface supports `naive`, `drift` and `historic_average` without a
period. These baselines retain at most one season. `ga.OnlineSES(alpha=0.2)`
returns point forecasts after its first update.

Optional dependencies are loaded on demand.

- Install `gannet-ts[garch]` for `ga.garch(centered_returns)`. The Gaussian
  GARCH(1,1) fit forecasts conditional variance. Use `.update(innovation)`
  to advance the variance with fixed coefficients.
- Install `gannet-ts[tbats]` for `ga.tbats_forecast(y, 24, periods=[24, 168])`.
  The adapter fits the Python tbats backend on one CPU.
- Install `gannet-ts[chronos]` and load a Chronos-Bolt pipeline separately.
  `ga.chronos_forecast(y, 12, pipeline=model, level=80)` uses its trained
  quantiles. The point forecast in `.mean` is Bolt's median.


### Regression forecasting and saved models

Install the optional scikit-learn dependency with `pip install './gannet-py[sklearn]'` from the repository root.

```python
from sklearn.linear_model import Ridge
import gannet_ts as gt
from gannet_ts import datasets as gd

beer = gd.ausbeer().values
model = gt.make_reduction(Ridge(), lags=8, strategy="direct", horizon=4)
fit = gt.fit(beer, gt.Bootstrap(model, initial_train=80, horizon=4, seed=7))
print(fit.forecast(4, level=90))
fit.save("beer.gnt")
restored = gt.load_model("beer.gnt", trusted=True)

panel = gd.tourism().values
shared = gt.fit_global(panel[:, :-4], model)
print(shared.forecast(4).mean.shape)  # (304, 4)

days = gd.elecdemand().values.reshape(-1, 48)
neighbors = gt.dtw_knn_regression(days[:120, :36], days[:120, 36:].mean(axis=1), k=3)
print(neighbors.predict(days[120:125, :36]))
```

Recursive reductions feed predictions back as lags. Direct and multi-output
reductions require a training horizon that covers the requested steps.
Use reductions in pipelines, backtests and model comparisons. Bootstrap
intervals resample whole forecast error paths. Check coverage on held-out data.

`fit_global` pools a reduction across series of equal or unequal length.
Pass `static_features` with one row per series to include fixed attributes.
Outputs follow the input order.

`gt.save_model(fit, path)` saves fitted forecasters and DTW neighbor models.
Snapshots can contain training data and require a matching Gannet version
and compatible dependencies. Only load trusted files. Pickle can execute code.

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

For ARIMA or lag regression with predictors, supply a Polars DataFrame with one row per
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
and in the forecast expression. Supply one row per step per store. Gannet keeps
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

The generic and model-specific expressions take the same predictor arguments.
For example, use the store schedules above with lag regression inside
`history.lazy().group_by("store").agg(...)`.

```python
gp.forecast(
    "sales", "lag_regression", lags=[1, 2], steps=2,
    predictors=["promo"], future_predictors=future, group_by="store",
).alias("fc")
```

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

### Comparing models within groups

Use the same specifications as on arrays. A leaderboard has one row
per model with its zero-based candidate index, description and scores.
Pass `by` and `every` for timestamped groups.

```python
import polars as pl
import gannet_ts.polars as gp

df = pl.DataFrame({"store": np.repeat([1, 2], len(y)), "sales": np.r_[y, y * 2]})
ranking = (
    df.group_by("store")
    .agg(board=gp.compare_models("sales", models, **cv))
    .explode("board")
    .unnest("board")
)
tuner = gt.GridSearch("lag_regression", grid, **cv)
forecasts = df.group_by("store").agg(fc=gp.forecast("sales", tuner, steps=6))
```

`gp.grid_search("sales", "lag_regression", grid, **cv)` returns the
ranked settings. Each group selects and fits its own winner. A search
that includes any point-only candidate has a point-only Polars forecast
schema so all groups have the same fields.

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
