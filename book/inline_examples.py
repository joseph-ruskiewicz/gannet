"""Topcoat reference panels keyed by chapter and section anchor."""


def build_inline(pages, demo):
    def chart(page, label):
        return next(item["code"] for item in pages[page] if item["label"] == label)

    def polars(core, rust, python):
        core[1] = (
            """use gannet::*;
use gannet::polars_compat::{GannetExpr, Transform};
use polars::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
"""
            + "\n".join("    " + line for line in rust.splitlines())
            + """
    println!("{result:?}");
    Ok(())
}"""
        )
        core[3] = (
            """import polars as pl
import gannet_ts.polars as gp

"""
            + python
            + "\nprint(result)"
        )
        return core

    return {
        "transforms": {
            "free-functions": demo(
                "[center(&y), standardize(&y), min_max_scale(&y)]",
                "[gt.center(y), gt.standardize(y), gt.min_max_scale(y)]",
            ),
            "fit--transform--inverse_transform": demo(
                "[z.clone(), fit.inverse_transform(&z)]",
                "[z, fit.inverse_transform(z)]",
                setup=(
                    "let fit = StandardScaler::fit(&y[..132]);\nlet z = fit.transform(&y[132..]);\n",
                    "fit = gt.StandardScaler().fit(y[:132])\nz = fit.transform(y[132:])\n",
                ),
            ),
            "robust-scaling": demo(
                "[z.clone(), fit.inverse_transform(&z)]",
                "[z, fit.inverse_transform(z)]",
                setup=(
                    "let fit = RobustScaler::fit(&y[..132]);\nlet z = fit.transform(&y[132..]);\n",
                    "fit = gt.RobustScaler().fit(y[:132])\nz = fit.transform(y[132:])\n",
                ),
            ),
            "quantile-transform": demo(
                "[z.clone(), fit.inverse_transform(&z)]",
                "[z, fit.inverse_transform(z)]",
                setup=(
                    "let fit = QuantileTransformer::fit(&y[..132], OutputDistribution::Normal);\nlet z = fit.transform(&y[132..]);\n",
                    'fit = gt.QuantileTransformer(output="normal").fit(y[:132])\nz = fit.transform(y[132:])\n',
                ),
            ),
            "box-cox": demo(
                "inv_box_cox(&out.transformed, out.lambda)?",
                "gt.inv_box_cox(z, lam)",
                setup=(
                    "let out = box_cox(&y, 0.5)?;\n",
                    "z, lam = gt.box_cox(y, 0.5)\n",
                ),
            ),
            "differencing": demo(
                "difference(&seasonal, 1)",
                "gt.difference(seasonal)",
                setup=(
                    "let seasonal = seasonal_difference(&y, 12, 1)?;\n",
                    "seasonal = gt.seasonal_difference(y, 12)\n",
                ),
            ),
            "filling-gaps": demo(
                "[forward_fill(&y), backward_fill(&y), linear_interpolate(&y)]",
                "[gt.forward_fill(y), gt.backward_fill(y), gt.linear_interpolate(y)]",
                setup=(
                    "let mut y = y;\ny[4..7].fill(f64::NAN);\n",
                    "y = y.copy()\ny[4:7] = np.nan\n",
                ),
            ),
            "detrending-and-seasonal-adjustment": demo(
                "detrend(&adjusted, 1)?",
                "gt.detrend(adjusted, 1)",
                setup=(
                    "let adjusted = deseasonalize(&y, 12, DecomposeMode::Additive)?;\n",
                    "adjusted = gt.deseasonalize(y, 12)\n",
                ),
            ),
        },
        "smoothing": {
            "loess": chart("smoothing", "LOESS · 30% span"),
            "single-point-queries": demo(
                "loess_at(&y, 17.5, 0.3, 1)?",
                "gt.loess_at(y, 17.5, 0.3)",
            ),
            "simple-moving-average": chart("smoothing", "Moving average"),
            "exponentially-weighted-moving-average": demo(
                "[ewma(&y, 0.5), ewma(&y, alpha_from_span(12.0)), ewma(&y, alpha_from_half_life(30.0))]",
                "[gt.ewma(y, alpha=0.5), gt.ewma(y, span=12), gt.ewma(y, half_life=30)]",
                module="transforms::smoothing",
            ),
        },
        "stl": {
            "minimal-example": chart("stl", "Trend"),
            "options": demo(
                "stl(&y, StlOpts::new(12).with_seasonal_window(SeasonalWindow::Periodic).with_outer_iters(2).with_missing(Missing::Interpolate))?.trend",
                "gt.stl(y, 12, seasonal_window='periodic', outer_iters=2, missing='interpolate').trend",
                setup=(
                    "let mut y = y;\ny[4..7].fill(f64::NAN);\n",
                    "y = y.copy()\ny[4:7] = np.nan\n",
                ),
            ),
            "mstl-more-than-one-seasonal-period": chart("stl", "MSTL trend"),
        },
        "seasonal_decompose": {
            "classical-seasonal_decompose": chart("seasonal_decompose", "Trend"),
            "options": demo(
                "seasonal_decompose(&y, SeasonalDecomposeOpts::new(12)\n    .with_mode(DecomposeMode::Multiplicative)\n    .with_missing(Missing::Interpolate))?.seasonal",
                'gt.seasonal_decompose(y, 12, missing="interpolate", mode="multiplicative").seasonal',
                setup=(
                    "let mut y = y;\ny[4..7].fill(f64::NAN);\n",
                    "y = y.copy()\ny[4:7] = np.nan\n",
                ),
            ),
        },
        "arima": {
            "arima--sarima--arimax": chart("arima", "ARIMA(1, 1, 1)"),
            "choosing-the-order": chart("arima", "Seasonal ARIMA"),
            "estimation-methods": demo(
                "arima(&y, ArimaOpts::new(1, 1, 1).with_method(ArimaMethod::CssMle))?.forecast(12)",
                'gt.arima_forecast(y, 12, order=(1, 1, 1), method="css-mle").mean',
            ),
            "forecasting": demo(
                "[f.mean, f.lower, f.upper]",
                "[f.mean, f.lower, f.upper]",
                setup=(
                    "let f = arima(&y, ArimaOpts::new(0, 1, 0))?.forecast_with_intervals(24, 0.05);\n",
                    "f = gt.arima_forecast(y, 24, order=(0, 1, 0), level=95)\n",
                ),
            ),
            "arimax-predictors": chart("arima", "ARIMAX"),
        },
        "auto_arima": {
            "auto_arima": chart("auto_arima", "Nonseasonal search"),
            "auto_arima-2": chart("auto_arima", "Seasonal search"),
            "options": demo(
                "auto_arima(&y, opts)?.forecast(6)",
                "gt.auto_arima_forecast(y, 6, period=12, method='css', max_p=3).mean",
                setup=(
                    "let opts = AutoArimaOpts::seasonal(12).with_method(ArimaMethod::Css).with_max_p(3);\n",
                    "",
                ),
            ),
        },
        "holt_winters": {
            "holt-winters": demo(
                "holt_winters(&y, opts)?.forecast(24)",
                "gt.holt_winters_forecast(y, 24, period=12, alpha=0.4, beta=0.1, gamma=0.3).mean",
                setup=(
                    "let opts = HoltWintersOpts::new(0.4).with_beta(0.1).with_gamma(0.3)\n    .with_seasonal_periods(12).with_mode(DecomposeMode::Additive);\n",
                    "",
                ),
            ),
            "estimating-the-parameters": chart("holt_winters", "Seasonal"),
            "damped-trend": chart("holt_winters", "Damped trend"),
            "prediction-intervals": demo(
                "[f.mean, f.lower, f.upper]",
                "[f.mean, f.lower, f.upper]",
                setup=(
                    "let f = auto_holt_winters(&y, AutoHoltWintersOpts::seasonal(12))?.forecast_with_intervals(12, 0.05);\n",
                    "f = gt.holt_winters_forecast(y, 12, period=12, level=95)\n",
                ),
            ),
        },
        "theta": {
            "theta-and-dynamic-theta": demo(
                "[theta(&y, ThetaOpts::new())?.forecast(12), dynamic_theta(&y, ThetaOpts::new())?.forecast(12)]",
                "[gt.theta_forecast(y, 12).mean, gt.theta_forecast(y, 12, dynamic=True).mean]",
            ),
        },
        "croston": {
            "croston-intermittent-demand": chart("croston", "SBA"),
        },
        "baselines": {
            "forecasting": demo(
                "seasonal_naive(&y, 3)?.forecast(4)",
                "gt.seasonal_naive_forecast(y, 4, period=3).mean",
                rdata="vec![10., 20., 30., 11., 21., 31.]",
                pdata="np.array([10., 20., 30., 11., 21., 31.])",
            ),
            "prediction-intervals": demo(
                "[f.mean, f.lower, f.upper]",
                "[f.mean, f.lower, f.upper]",
                setup=(
                    "let f = drift(&y)?.forecast_with_intervals(12, 0.05);\n",
                    "f = gt.drift_forecast(y, 12, level=95)\n",
                ),
            ),
            "scoring-a-model-against-a-baseline": demo(
                "[base, model]",
                '[scores("naive"), scores("theta")]',
                setup=(
                    "let cv = gannet::splitters::ExpandingWindowSplit::new(120, 12);\nlet base = backtest(&y, cv.split_iter(y.len()), naive)?.scores(gannet::metrics::mae);\nlet model = backtest(&y, cv.split_iter(y.len()), |train| theta(train, ThetaOpts::new()))?.scores(gannet::metrics::mae);\n",
                    'def scores(model):\n    return gt.backtest(y, model, horizon=12, initial_train=120).scores("mae")\n',
                ),
            ),
        },
        "stl_forecast": {
            "stl-forecasting": demo(
                "stl_forecast(&y, StlOpts::new(12), |z| arima(z, ArimaOpts::new(1, 1, 0)))?.forecast(12)",
                'gt.stl_forecast(y, 12, period=12, model="arima", order=(1, 1, 0)).mean',
            ),
        },
        "regression": {
            "ordinary-least-squares": chart("regression", "Linear regression"),
            "ridge": chart("regression", "Ridge"),
            "lasso": chart("regression", "Lasso"),
            "forecasting-from-lags": chart("regression", "Lag regression"),
            "more-features": demo(
                "lag_regression(&y, opts)?.forecast(12)?",
                "gt.lag_regression(y, lags=[1, 2, 7], rolling_means=[7, 28],\n    trend=True, seasonal_dummies=7).forecast(12).mean",
                setup=(
                    "let opts = LagRegressionOpts::new(&[1, 2, 7])\n    .with_rolling_means(&[7, 28]).with_trend(true).with_seasonal_dummies(7);\n",
                    "",
                ),
            ),
            "with-outside-predictors": chart("regression", "Lags with a predictor"),
            "building-lag-columns-yourself": demo(
                "linear_regression(&m.target, &cols, RegressionOpts::new())?.fitted",
                "gt.linear_regression(m.target, m.lags).fitted",
                setup=(
                    "let m = lag_matrix(&y, &[1, 7])?;\nlet cols: Vec<_> = m.columns.iter().map(Vec::as_slice).collect();\n",
                    "m = gt.lag_matrix(y, [1, 7])\n",
                ),
            ),
        },
        "clustering": {
            "time-series-clustering": demo(
                "kmeans(&years, KMeansOpts::new(2).with_metric(gannet::stats::Metric::dtw()))?.labels",
                'gt.kmeans(years, 2, metric="dtw").labels',
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\n\n",
                    "years = y.reshape(-1, 12)\n\n",
                ),
                module="models::clustering",
            ),
            "k-means": demo(
                "kmeans(&years, opts)?.labels",
                'gt.kmeans(years, 3, metric="dtw", window=6, n_init=5, seed=42).labels',
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\nlet opts = KMeansOpts::new(3).with_metric(gannet::stats::Metric::Dtw { window: Some(6) })\n    .with_n_init(5).with_seed(42);\n",
                    "years = y.reshape(-1, 12)\n\n",
                ),
                module="models::clustering",
            ),
            "k-shape": chart("clustering", "kshape"),
            "k-medoids": demo(
                "kmedoids(&years, KMedoidsOpts::new(3).with_metric(gannet::stats::Metric::Sbd))?.labels",
                'gt.kmedoids(years, 3, metric="sbd").labels',
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\n\n",
                    "years = y.reshape(-1, 12)\n\n",
                ),
                module="models::clustering",
            ),
            "from-a-distance-matrix": chart("clustering", "Precomputed k-medoids"),
            "averaging-on-its-own": chart("clustering", "Dba"),
            "averaging-on-its-own-2": demo(
                "dba_with_init(&years[..2], years[0], Some(&[3.0, 1.0]), BarycenterOpts::new())?",
                "gt.dba(years[:2], init=years[0], weights=[3., 1.])",
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\n\n",
                    "years = y.reshape(-1, 12)\n\n",
                ),
                module="models::clustering",
            ),
            "choosing-k": chart("clustering", "Silhouette score"),
            "scoring-against-known-classes": chart("clustering", "Adjusted rand index"),
            "labelling-new-series": demo(
                "fit.predict(&years[11..])?",
                "fit.predict(years[11:])",
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\nlet fit = kmeans(&years[..11], KMeansOpts::new(3).with_metric(gannet::stats::Metric::dtw()))?;\n",
                    'years = y.reshape(-1, 12)\nfit = gt.kmeans(years[:-1], 3, metric="dtw")\n',
                ),
                module="models::clustering",
            ),
            "unequal-lengths": demo(
                "kmeans(&ragged, KMeansOpts::new(3).with_metric(gannet::stats::Metric::dtw()))?.labels",
                'gt.kmeans(ragged, 3, metric="dtw").labels',
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\nlet ragged: Vec<_> = years.iter().enumerate().map(|(i,row)| &row[..12-i%3]).collect();\n",
                    "years = y.reshape(-1, 12)\nragged = [row[:12-i%3] for i,row in enumerate(years)]\n",
                ),
                module="models::clustering",
            ),
        },
        "catch22": {
            "compute-the-whole-vector": chart("catch22", "catch22"),
            "many-series-at-once": chart("catch22", "Batch by year"),
            "a-subset-of-features": demo(
                "[c.feature(Feature::Trev), c.feature(Feature::AcfTimescale), c.feature(Feature::AcfFirstMin)]",
                'list(gt.catch22(y, features=["trev", "acf_timescale", "acf_first_min"]).values())',
                setup=("let mut c = Catch22::new(&y);\n", ""),
                module="transforms::features::catch22",
            ),
            "a-subset-of-features-2": demo(
                "features_batch(&years, &[Feature::Trev, Feature::HighFluctuation])",
                'gt.catch22_batch(years, features=["trev", "high_fluctuation"])',
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\n",
                    "years = y.reshape(-1, 12)\n",
                ),
                module="transforms::features::catch22",
            ),
            "a-subset-of-features-3": demo(
                "Catch22::new(&y).feature(Feature::Dfa)",
                'gt.catch_feature(y, "dfa")',
                module="transforms::features::catch22",
            ),
            "reusing-a-workspace": demo(
                "years.iter().map(|row| Catch22::with_workspace(row, &mut ws).catch22()).collect::<Vec<_>>()",
                "[ws.compute(row) for row in years]",
                setup=(
                    "let years: Vec<_> = y.chunks(12).collect();\nlet mut ws = Workspace::new();\n",
                    "ws = gt.CatchWorkspace()\nyears = y.reshape(-1, 12)\n",
                ),
                module="transforms::features::catch22",
            ),
            "reusing-a-workspace-2": demo(
                "Catch22::with_workspace(&y, &mut ws).par_catch24()",
                "gt.CatchWorkspace().compute(y, extended=True, parallel=True)",
                setup=("let mut ws = Workspace::new();\n", ""),
                module="transforms::features::catch22",
            ),
            "individual-kernels": demo(
                "[dn_histogram_mode(&z, 5), sp_summaries_welch_rect_centroid(&z)]",
                "[gt.dn_histogram_mode(z, 5), gt.welch_centroid(z)]",
                setup=(
                    "let m = gannet::stats::mean(&y);\nlet sd = gannet::stats::std_dev(&y, 1);\nlet z: Vec<_> = y.iter().map(|v| (v - m) / sd).collect();\n",
                    "z = (y - gt.mean(y)) / gt.std_dev(y)\n",
                ),
                module="transforms::features::catch22::features",
            ),
            "name-lookup-tables": demo(
                "catch22(&y)[i]",
                'gt.catch_feature(y, "trev")',
                setup=(
                    'let i = CATCH22_SHORT_NAMES.iter().position(|&name| name == "trev").unwrap();\n',
                    "",
                ),
                module="transforms::features::catch22",
            ),
        },
        "descriptive": {
            "moments": demo(
                "[mean(&y), variance(&y, 1), std_dev(&y, 1), skewness(&y)]",
                "[gt.mean(y), gt.variance(y), gt.std_dev(y), gt.skewness(y)]",
                module="stats",
            ),
            "quantiles": demo(
                "quantiles(&y, &[0.25, 0.5, 0.75, 0.9])",
                "gt.quantiles(y, [0.25, 0.5, 0.75, 0.9])",
                module="stats",
            ),
            "rolling-windows": demo(
                "[rolling_mean(&y, 12), rolling_std(&y, 12, 1), rolling_min(&y, 12), rolling_max(&y, 12)]",
                "[gt.rolling_mean(y, 12), gt.rolling_std(y, 12), gt.rolling_min(y, 12), gt.rolling_max(y, 12)]",
                module="stats",
            ),
        },
        "stats": {
            "acf-and-pacf": demo(
                "[acovf(&y, 20), acf(&y, 20), pacf(&y, 20)]",
                "[gt.acovf(y, 20), gt.acf(y, 20), gt.pacf(y, 20)]",
                module="stats",
            ),
            "confidence-intervals": chart("stats", "ACF_CONFINT"),
            "cross-correlation": chart("stats", "Cross-correlation"),
        },
        "spectral": {
            "periodogram": demo(
                "periodogram(&y, 1.0).power",
                "gt.periodogram(y).power",
                rdata="(0..168).map(|h| 18.0 + 4.0 * (std::f64::consts::TAU * h as f64 / 24.0).sin()).collect::<Vec<_>>()",
                pdata="18 + 4 * np.sin(2 * np.pi * np.arange(168) / 24)",
                module="stats",
            ),
            "welchs-method": demo(
                "welch(&y, WelchOpts::new(120).with_fs(12.0).with_noverlap(Some(60))).power",
                "gt.welch(y, fs=12, nperseg=120, noverlap=60).power",
                module="stats",
            ),
            "fft-helpers": demo(
                "irfft(&spec, y.len())",
                "gt.irfft(spec, n=len(y))",
                setup=("let spec = rfft(&y);\n", "spec = gt.rfft(y)\n"),
                module="stats",
            ),
        },
        "distances": {
            "distances-between-series": demo(
                "[euclidean(a,b)?, dtw(a,b)?, sbd(a,b)?]",
                "[gt.euclidean(a,b), gt.dtw(a,b), gt.sbd(a,b)]",
                setup=(
                    "let (a, b) = (&y[..12], &y[12..24]);\n",
                    "a, b = y[:12], y[12:24]\n",
                ),
                module="stats",
            ),
            "dynamic-time-warping": demo(
                "[dtw(a,b)?, dtw_with_window(a,b, Some(1))?]",
                "[gt.dtw(a,b), gt.dtw(a,b, window=1)]",
                setup=(
                    "let (a, b) = (&y[..12], &y[12..24]);\n",
                    "a, b = y[:12], y[12:24]\n",
                ),
                module="stats",
            ),
            "the-alignment": chart("distances", "Alignment path"),
            "soft-dtw": demo(
                "[dtw(a,b)?.powi(2), soft_dtw(a,b,1.0)?, soft_dtw_divergence(a,b,1.0)?]",
                "[gt.dtw(a,b)**2, gt.soft_dtw(a,b, gamma=1.), gt.soft_dtw_divergence(a,b, gamma=1.)]",
                setup=(
                    "let (a, b) = (&y[..12], &y[12..24]);\n",
                    "a, b = y[:12], y[12:24]\n",
                ),
                module="stats",
            ),
            "shape-based-distance": chart("distances", "Best shift"),
            "shape-based-distance-2": demo(
                "sbd(&standardize(a), &standardize(b))?",
                "gt.sbd(gt.standardize(a), gt.standardize(b))",
                setup=(
                    "let (a, b) = (&y[..12], &y[12..24]);\n",
                    "a, b = y[:12], y[12:24]\n",
                ),
                module="stats",
            ),
            "lower-bound-lb_keogh": demo(
                "best",
                "best",
                setup=(
                    "let query = &y[..12];\nlet mut best = f64::INFINITY;\nfor row in y[12..].chunks(12) {\n    if lb_keogh(query, row, 2)? < best {\n        best = best.min(dtw_with_window(query, row, Some(2))?);\n    }\n}\n",
                    'query = y[:12]\nbest = float("inf")\nfor row in y[12:].reshape(-1, 12):\n    if gt.lb_keogh(query, row, 2) < best:\n        best = min(best, gt.dtw(query, row, window=2))\n',
                ),
                module="stats",
            ),
            "many-series-at-once": chart("distances", "Pairwise distances"),
        },
        "metrics": {
            "forecast-accuracy-metrics": demo(
                "[mae(test, &pred), rmse(test, &pred), mase(test, &pred, train, 12)]",
                "[gt.mae(test, f.mean), gt.rmse(test, f.mean), gt.mase(test, f.mean, train, period=12)]",
                setup=(
                    "let (train, test) = y.split_at(132);\nlet fit = arima(train, ArimaOpts::new(1, 1, 1))?;\nlet pred = fit.forecast(12);\n",
                    "train, test = y[:132], y[132:]\nf = gt.arima_forecast(train, 12, order=(1, 1, 1))\n",
                ),
                module="metrics",
            ),
            "choosing-one": demo(
                "[coverage(test, &f.lower, &f.upper), winkler_score(test, &f.lower, &f.upper, 0.05)]",
                "[gt.coverage(test, f.lower, f.upper), gt.winkler_score(test, f.lower, f.upper)]",
                setup=(
                    "let (train, test) = y.split_at(132);\nlet fit = arima(train, ArimaOpts::new(1, 1, 1))?;\nlet f = fit.forecast_with_intervals(12, 0.05);\n",
                    "train, test = y[:132], y[132:]\nf = gt.arima_forecast(train, 12, order=(1, 1, 1))\n",
                ),
                module="metrics",
            ),
        },
        "cross_validation": {
            "expanding-window": demo(
                "scores",
                "scores",
                setup=(
                    "let mut scores = Vec::new();\nfor fold in ExpandingWindowSplit::new(48, 12).split(y.len()) {\n    let (train, test) = fold.slices(&y);\n    let pred = arima(train, ArimaOpts::new(1, 1, 1))?.forecast(test.len());\n    scores.push(gannet::metrics::mae(test, &pred));\n}\n",
                    "scores = []\nfor train, test in gt.expanding_window_split(len(y), 48, 12):\n    fc = gt.arima_forecast(y[train], 12, order=(1, 1, 1))\n    scores.append(gt.mae(y[test], fc.mean))\n",
                ),
                module="splitters",
            ),
            "sliding-window": chart("cross_validation", "Sliding window split"),
            "one-call-shorthand": chart("cross_validation", "Expanding window split"),
            "step-and-gap": demo(
                "ExpandingWindowSplit::new(48, 12).with_step(1).with_gap(2).split(y.len())",
                "gt.expanding_window_split(len(y), 48, 12, step=1, gap=2)",
                label="Expanding window split",
                module="splitters",
            ),
            "backtesting-a-model": chart("cross_validation", "Backtest MAE"),
            "backtesting-a-model-2": demo(
                "scores",
                "scores",
                setup=(
                    "let x: Vec<_> = (0..y.len()).map(|t| t as f64).collect();\nlet mut scores = Vec::new();\nfor fold in ExpandingWindowSplit::new(48, 12).with_gap(2).split(y.len()) {\n    let fit = lag_regression_with_predictors(&y[fold.train.clone()], &[&x[fold.train.clone()]], LagRegressionOpts::ar(2))?;\n    let pred = fit.forecast_with_predictors(&[&x[fold.train.end..fold.test.end]])?;\n    scores.push(gannet::metrics::mae(&y[fold.test], &pred[2..]));\n}\n",
                    "x = np.arange(len(y))[:, None]\nscores = []\nfor train, test in gt.expanding_window_split(len(y), 48, 12, gap=2):\n    fc = gt.lag_regression_forecast(y[train], lags=[1, 2],\n        predictors=x[train], future_predictors=x[train.stop:test.stop])\n    scores.append(gt.mae(y[test], fc.mean[2:]))\n",
                ),
                module="splitters",
            ),
            "what-split-returns": demo(
                "folds.iter().map(|fold| {\n    let (train, test) = fold.slices(&y);\n    (train.len(), test.len(), test[0])\n}).collect::<Vec<_>>()",
                "[(len(y[a]), len(y[b]), y[b][0]) for a,b in folds]",
                setup=(
                    "let folds = expanding_window_split(y.len(), 48, 12);\n",
                    "folds = gt.expanding_window_split(len(y), 48, 12)\n",
                ),
                module="splitters",
            ),
        },
        "diagnostics": {
            "ljung-box-test": demo(
                "[lb.q, lb.p_value, lb.df as f64]",
                "[lb.statistic, lb.p_value, lb.df]",
                setup=(
                    "let fit = arima(&y, ArimaOpts::new(1, 1, 1))?;\nlet lb = ljung_box(&fit.residuals, 10, 0);\n",
                    'resid = gt.fit(y, "arima", order=(1, 1, 1)).residuals\nlb = gt.ljung_box(resid, 10, fitted_params=0)\n',
                ),
                module="diagnostics",
            ),
            "ljung-box-test-2": demo(
                "[lb.q, lb.p_value, lb.df as f64]",
                "[lb.statistic, lb.p_value, lb.df]",
                setup=(
                    "let fit = arima(&y, ArimaOpts::new(1, 1, 1))?;\nlet lb = fit.ljung_box(10);\n",
                    'lb = gt.fit(y, "arima", order=(1, 1, 1)).ljung_box(10)\n',
                ),
                module="diagnostics",
            ),
            "kpss-test": demo(
                "[kpss(&y, KpssRegression::Constant).statistic, kpss(&y, KpssRegression::ConstantTrend).statistic]",
                '[gt.kpss(y).statistic, gt.kpss(y, regression="ct").statistic]',
                module="diagnostics",
            ),
            "unit-root-tests-adf-phillips-perron-zivot-andrews": demo(
                "[adf(&y, AdfOpts::default()).statistic,\n    phillips_perron(&y, PhillipsPerronOpts::default()).statistic,\n    zivot_andrews(&y, ZivotAndrewsOpts::default()).statistic]",
                "[gt.adf(y).statistic, gt.phillips_perron(y).statistic, gt.zivot_andrews(y).statistic]",
                module="diagnostics",
            ),
            "unit-root-tests-adf-phillips-perron-zivot-andrews-2": demo(
                "adf(&y, AdfOpts::default().with_regression(UnitRootRegression::ConstantTrend).with_max_lag(Some(4)).with_lag_selection(LagSelection::Bic)).statistic",
                'gt.adf(y, regression="ct", max_lag=4, lag_selection="bic").statistic',
                module="diagnostics",
            ),
            "ndiffs--nsdiffs": demo(
                "[ndiffs(&y, 2), nsdiffs(&y, 12, 1)]",
                "[gt.ndiffs(y, max_d=2), gt.nsdiffs(y, 12, max_d=1)]",
                module="diagnostics",
            ),
            "ndiffs--nsdiffs-2": demo(
                "nsdiffs_with(&y, 12, 1, SeasonalDiffTest::Ocsb)",
                'gt.nsdiffs(y, 12, test="ocsb")',
                module="diagnostics",
            ),
            "seasonal_strength": chart("seasonality_tests", "Seasonal strength"),
        },
        "seasonality_tests": {
            "is-the-series-seasonal": demo(
                "[qs_test(&d, 12).statistic, friedman_test(&d, 12).statistic, kruskal_wallis_test(&d, 12).statistic]",
                "[gt.qs_test(d, 12).statistic, gt.friedman_test(d, 12).statistic, gt.kruskal_wallis_test(d, 12).statistic]",
                setup=("let d = difference(&y, 1);\n", "d = gt.difference(y)\n"),
                module="diagnostics",
            ),
            "is-the-seasonal-pattern-stable": demo(
                "canova_hansen(&y, 4).statistic",
                "gt.canova_hansen(y, 4).statistic",
                module="diagnostics",
            ),
            "is-there-a-seasonal-unit-root": chart("seasonality_tests", "Ocsb"),
            "finding-the-period": chart("seasonality_tests", "Detect period"),
        },
        "residual_tests": {
            "residual-tests-normality-and-variance": demo(
                "[shapiro_wilk(&fit.residuals).statistic, arch_lm(&fit.residuals, Some(5)).statistic]",
                "[gt.shapiro_wilk(resid).statistic, gt.arch_lm(resid, lags=5).statistic]",
                setup=(
                    "let fit = arima(&y, ArimaOpts::new(1, 1, 1))?;\n",
                    'resid = gt.fit(y, "arima", order=(1, 1, 1)).residuals\n',
                ),
                module="diagnostics",
            ),
            "constant-variance": chart("residual_tests", "Arch lm"),
        },
        "causality": {
            "granger-causality": chart("causality", "Granger F statistic"),
            "engle-granger-cointegration": chart("causality", "Engle–Granger"),
            "johansen-cointegration": chart("causality", "Johansen rank"),
        },
        "datasets": {
            "loading-a-series": chart("datasets", "Air passengers"),
            "loading-a-series-2": demo(
                "stl(&y, StlOpts::new(12))?.trend",
                "gt.stl(y, 12).trend",
                rdata="gannet::datasets::co2().values",
                pdata="gd.co2().values",
            ),
            "labeled-series-cylinder-bell-funnel": demo(
                "y",
                "y",
                rdata="gannet::datasets::cbf(30, 0).y.into_iter().map(|v| v as f64).collect::<Vec<_>>()",
                pdata="gd.cbf(30, seed=0).y",
            ),
            "in-python": chart("datasets", "Cylinder, bell and funnel"),
        },
        "arrow": {
            "single-series": chart("arrow", "LOESS"),
            "batched-multi-column": demo(
                "out.columns().iter().map(|a| {\n    a.as_any().downcast_ref::<Float64Array>().unwrap().values().to_vec()\n}).collect::<Vec<_>>()",
                "ga.loess_batch(batch, 0.8).columns",
                setup=(
                    'use arrow::array::{ArrayRef, Float64Array};\nuse arrow::record_batch::RecordBatch;\nuse std::sync::Arc;\nlet columns = y.chunks(5).enumerate().map(|(i, row)| {\n    let array: ArrayRef = Arc::new(Float64Array::from(row.to_vec()));\n    (format!("sensor_{i}"), array)\n});\nlet batch = RecordBatch::try_from_iter(columns)?;\nlet out = gannet::arrow_compat::loess_batch(&batch, 0.8, 1)?;\n',
                    'import gannet_ts.arrow as ga\nimport pyarrow as pa\nbatch = pa.record_batch({f"sensor_{i}": row for i,row in enumerate(y.reshape(-1, 5))})\n',
                ),
                rdata="vec![10.,11.,15.,13.,14.,20.,21.,22.,23.,24.]",
                pdata="np.array([10.,11.,15.,13.,14.,20.,21.,22.,23.,24.])",
            ),
            "batched-multi-column-2": demo(
                "out.columns().iter().map(|a| {\n    a.as_any().downcast_ref::<Float64Array>().unwrap().values().to_vec()\n}).collect::<Vec<_>>()",
                "ga.stl_batch(batch, 12).trend.columns",
                setup=(
                    'use arrow::array::{ArrayRef, Float64Array};\nuse arrow::record_batch::RecordBatch;\nuse std::sync::Arc;\nlet columns = y.chunks(72).enumerate().map(|(i, row)| {\n    let array: ArrayRef = Arc::new(Float64Array::from(row.to_vec()));\n    (format!("sensor_{i}"), array)\n});\nlet batch = RecordBatch::try_from_iter(columns)?;\nlet out = gannet::arrow_compat::stl_batch(&batch, StlOpts::new(12))?.trend;\n',
                    'import gannet_ts.arrow as ga\nimport pyarrow as pa\nbatch = pa.record_batch({f"sensor_{i}": row for i,row in enumerate(y.reshape(-1, 72))})\n',
                ),
            ),
            "clustering": demo(
                "gannet::arrow_compat::kshape_batch(&batch, KShapeOpts::new(3).with_seed(7))?.labels",
                "ga.kshape_batch(batch, 3, seed=7)",
                setup=(
                    'use arrow::array::{ArrayRef, Float64Array};\nuse arrow::record_batch::RecordBatch;\nuse std::sync::Arc;\nlet columns = y.chunks(12).enumerate().map(|(i, row)| {\n    let array: ArrayRef = Arc::new(Float64Array::from(row.to_vec()));\n    (format!("sensor_{i}"), array)\n});\nlet batch = RecordBatch::try_from_iter(columns)?;\n',
                    'import gannet_ts.arrow as ga\nimport pyarrow as pa\nbatch = pa.record_batch({f"sensor_{i}": row for i,row in enumerate(y.reshape(-1, 12))})\n',
                ),
            ),
            "transforms": chart("arrow", "Standardize"),
        },
        "installation": {
            "verifying-the-install": demo(
                "stl(&y, StlOpts::new(12))?.trend",
                "gt.stl(y, 12).trend",
                rdata="(0..144).map(|i| (i as f64 * 0.5).sin()).collect::<Vec<_>>()",
                pdata="np.sin(np.arange(144) * 0.5)",
            ),
        },
        "polars": {
            "fill-a-gap-before-smoothing": demo(
                "ewma(&linear_interpolate(&y), 0.5)",
                "gt.ewma(gt.linear_interpolate(y), 0.5)",
                rdata="vec![18., f64::NAN, 22., 21.]",
                pdata="np.array([18., np.nan, 22., 21.])",
                expr="linear_interpolate().ewma(0.5)",
                plugin='gp.ewma(gp.linear_interpolate("y"), 0.5)',
            ),
            "time-ordering-and-frequency": polars(
                demo(
                    "changes",
                    "changes",
                    rdata="vec![19., 30., 10., 21., 13., 35.]",
                    pdata="np.array([19., 30., 10., 21., 13., 35.])",
                    setup=(
                        "let mut changes = vec![f64::NAN; y.len()];\nfor rows in [[2,4,0], [3,1,5]] { // A and B in day order\n    for pair in rows.windows(2) { changes[pair[1]] = y[pair[1]] - y[pair[0]]; }\n}\n",
                        "changes = np.full(len(y), np.nan)\nfor rows in [[2,4,0], [3,1,5]]:  # A and B in day order\n    changes[rows[1:]] = gt.difference(y[rows])\n",
                    ),
                ),
                """let day = Series::new("day".into(), [2, 1, 0, 0, 1, 2]).cast(&DataType::Date)?;
let history = df!("store" => ["A","B","A","B","A","B"], "day" => day,
    "sales" => [19,30,10,21,13,35])?;
let change = col("sales").by(col("day")).every("1d").difference(1).over([col("store")])?;
let out = history.lazy().select([change.alias("change")]).collect()?;
let result: Vec<_> = out.column("change")?.f64()?.iter().map(|x| x.unwrap_or(f64::NAN)).collect();""",
                """history = pl.DataFrame({"store": ["A","B"]*3, "day": [2,1,0,0,1,2],
    "sales": [19,30,10,21,13,35]}).with_columns(pl.col("day").cast(pl.Date))
change = gp.difference("sales", by="day", every="1d").over("store")
result = history.select(change).to_series().to_list()""",
            ),
            "lazy-transforms-and-smoothing": polars(
                demo(
                    "[ewma(&v, 0.5), MinMaxScaler::fit(&v[..3]).transform(&v)]",
                    "[gt.ewma(v, 0.5), gt.MinMaxScaler().fit(v[:3]).transform(v)]",
                    rdata="vec![2., f64::NAN, 4., 8.]",
                    pdata="np.array([2., np.nan, 4., 8.])",
                    setup=("let v = forward_fill(&y);\n", "v = gt.forward_fill(y)\n"),
                ),
                """let sales = df!("store" => ["A"; 4], "sales" => [Some(2), None, Some(4), Some(8)],
    "train" => [true, true, true, false])?;
let filled = col("sales").forward_fill();
let out = sales.lazy().select([
    filled.clone().ewma(0.5).over([col("store")])?.alias("smooth"),
    filled.transform_on(Transform::MinMaxScale, col("train")).over([col("store")])?.alias("scaled"),
]).collect()?;
let result: Vec<_> = out.columns().iter().map(|c| c.f64().unwrap().into_no_null_iter().collect::<Vec<_>>()).collect();""",
                """sales = pl.DataFrame({"store": ["A"]*4, "sales": [2,None,4,8], "train": [True]*3+[False]})
filled = gp.forward_fill("sales")
out = sales.lazy().select(
    gp.ewma(filled, 0.5).over("store").alias("smooth"),
    gp.min_max_scale(filled, train="train").over("store").alias("scaled"),
).collect()
result = out.to_numpy().T.tolist()""",
            ),
            "fit-on-training-rows": polars(
                list(chart("transforms", "Fit StandardScaler")),
                """let df = df!("sales" => gannet::datasets::air_passengers().values,
    "train" => (0..144).map(|i| i < 132).collect::<Vec<_>>())?;
let scaled = col("sales").transform_on(Transform::Standardize, col("train"));
let out = df.lazy().select([scaled.alias("scaled")]).collect()?;
let result: Vec<_> = out.column("scaled")?.f64()?.into_no_null_iter().collect();""",
                """import gannet_ts.datasets as gd
df = pl.DataFrame({"sales": gd.air_passengers().values, "train": [True]*132 + [False]*12})
result = df.select(gp.standardize("sales", train="train")).to_series().to_list()""",
            ),
            "lazy-decomposition": chart("stl", "MSTL trend"),
            "lazy-decomposition-2": chart("polars", "Trend"),
            "lazy-arima-forecasts": demo(
                "arima(&y, ArimaOpts::new(1, 1, 0))?.forecast(3)",
                "gt.arima_forecast(y, 3, order=(1, 1, 0)).mean",
                rdata="(0..84).map(|d| 50.0 + 0.2 * d as f64 + (d%7) as f64).collect::<Vec<_>>()",
                pdata="50 + 0.2 * np.arange(84) + np.arange(84)%7",
                expr="arima(ArimaOpts::new(1, 1, 0)).forecast(3)",
                plugin='gp.arima_forecast("y", steps=3, order=(1, 1, 0))',
                axis="forecast",
            ),
            "lazy-arima-forecasts-2": demo(
                "arima(&y, ArimaOpts::new(1, 1, 0))?.forecast(3)",
                "gt.arima_forecast(y, 3, order=(1, 1, 0)).mean",
                expr="arima(ArimaOpts::new(1, 1, 0)).forecast(3)",
                plugin='gp.arima_forecast("y", steps=3, order=(1, 1, 0))',
                axis="forecast",
            ),
            "adding-predictors": polars(
                demo(
                    "arima_with_predictors(&y, &[&holiday, &promo], ArimaOpts::new(1, 1, 1))?.forecast_with_predictors(&[&next_holiday, &next_promo])",
                    "gt.arima_forecast(y, 12, order=(1, 1, 1),\n    predictors=x[:144], future_predictors=x[144:]).mean",
                    setup=(
                        "let holiday: Vec<_> = (0..144).map(|t| (t%12 == 11) as u8 as f64).collect();\nlet promo: Vec<_> = (0..144).map(|t| (t%4 == 1) as u8 as f64).collect();\nlet next_holiday: Vec<_> = holiday[..12].to_vec();\nlet next_promo: Vec<_> = promo[..12].to_vec();\n",
                        "t = np.arange(156)\nx = np.column_stack((t%12 == 11, t%4 == 1)).astype(float)\n",
                    ),
                ),
                """let flag = |m, k| (0..144).map(|i| (i%m == k) as u8 as f64).collect::<Vec<_>>();
let history = df!("sales" => gannet::datasets::air_passengers().values,
    "holiday" => flag(12,11), "promo" => flag(4,1))?;
let future = history.select(["holiday","promo"])?.head(Some(12));
let fc = col("sales").arima(ArimaOpts::new(1,1,1))
    .with_predictors([col("holiday"), col("promo")], &future).forecast(12);
let out = history.lazy().select([fc.alias("fc")]).collect()?;
let mean = out.column("fc")?.struct_()?.field_by_name("mean")?;
let result: Vec<_> = mean.f64()?.into_no_null_iter().collect();""",
                """import gannet_ts.datasets as gd
import numpy as np
t = np.arange(144)
history = pl.DataFrame({"sales": gd.air_passengers().values,
    "holiday": (t%12 == 11).astype(float), "promo": (t%4 == 1).astype(float)})
future = history.select("holiday", "promo").head(12)
fc = gp.arima_forecast("sales", steps=12, order=(1,1,1),
    predictors=["holiday","promo"], future_predictors=future)
result = history.select(fc.struct.field("mean")).to_series().to_list()""",
            ),
            "a-different-schedule-for-each-store": polars(
                demo(
                    "forecasts",
                    "forecasts",
                    setup=(
                        "let mut forecasts = Vec::new();\nfor (store, sales) in y.chunks(72).enumerate() {\n    let holiday: Vec<_> = (0..84).map(|t| (t%12 == 11) as u8 as f64).collect();\n    let promo: Vec<_> = (0..84).map(|t| (t%5 == store) as u8 as f64).collect();\n    let fit = arima_with_predictors(sales, &[&holiday[..72], &promo[..72]], ArimaOpts::new(1,1,1))?;\n    forecasts.push(fit.forecast_with_predictors(&[&holiday[72..], &promo[72..]]));\n}\n",
                        "# Each store has a different promotion schedule.\nforecasts = []\nt = np.arange(84)\nfor store, sales in enumerate(y.reshape(2, 72)):\n    x = np.column_stack((t%12 == 11, t%5 == store)).astype(float)\n    fc = gt.arima_forecast(sales, 12, order=(1, 1, 1),\n        predictors=x[:72], future_predictors=x[72:])\n    forecasts.append(fc.mean)\n",
                    ),
                ),
                """let schedule = |start: usize, n: usize| {
    df!("store" => (0..2*n).map(|i| (i/n) as i32).collect::<Vec<_>>(),
        "holiday" => (0..2*n).map(|i| ((start+i%n)%12 == 11) as u8 as f64).collect::<Vec<_>>(),
        "promo" => (0..2*n).map(|i| ((start+i%n)%5 == i/n) as u8 as f64).collect::<Vec<_>>())
};
let mut history = schedule(0, 72)?;
history.with_column(Series::new("sales".into(), gannet::datasets::air_passengers().values).into())?;
let future = schedule(72, 12)?;
let fc = col("sales").arima(ArimaOpts::new(1,1,1))
    .with_predictors([col("holiday"), col("promo")], &future)
    .group_by("store").forecast(12);
let out = history.lazy().group_by_stable([col("store")]).agg([fc.alias("fc")]).collect()?;
let mut result = Vec::new();
for i in 0..out.height() {
    let series = out.column("fc")?.list()?.get_as_series(i).unwrap();
    let mean = series.struct_()?.field_by_name("mean")?;
    result.push(mean.f64()?.into_no_null_iter().collect::<Vec<_>>());
}""",
                """import gannet_ts.datasets as gd
import numpy as np

def schedule(start, n):
    store = np.repeat([0, 1], n)
    t = start + np.tile(np.arange(n), 2)
    return pl.DataFrame({"store": store, "holiday": (t%12 == 11).astype(float),
        "promo": (t%5 == store).astype(float)})

history = schedule(0, 72).with_columns(sales=pl.Series(gd.air_passengers().values))
fc = gp.arima_forecast("sales", steps=12, order=(1,1,1),
    predictors=["holiday","promo"], future_predictors=schedule(72, 12), group_by="store")
out = history.group_by("store", maintain_order=True).agg(fc.struct.field("mean").alias("fc"))
result = out["fc"].to_list()""",
            ),
            "keep-training-and-test-rows-separate": chart("metrics", "MASE"),
            "single-series": chart("polars", "LOESS · 30% span"),
            "batched-multi-column": polars(
                demo(
                    "y.chunks(72).map(|row| stl(row, StlOpts::new(12)).unwrap().trend).collect::<Vec<_>>()",
                    "[gt.stl(row, 12).trend for row in y.reshape(2, 72)]",
                ),
                """let y = gannet::datasets::air_passengers().values;
let df = df!("first" => &y[..72], "second" => &y[72..])?;
let trends = polars_compat::stl_batch(&df, StlOpts::new(12))?.trend;
let result: Vec<_> = trends.columns().iter().map(|c| c.f64().unwrap().into_no_null_iter().collect::<Vec<_>>()).collect();""",
                """import gannet_ts.datasets as gd
y = gd.air_passengers().values
df = pl.DataFrame({"first": y[:72], "second": y[72:]})
result = df.select(gp.stl(col, period=12).struct.field("trend").alias(col)
    for col in df.columns).to_numpy().T.tolist()""",
            ),
            "missing-values": demo(
                "stl(&y, StlOpts::new(12).with_missing(Missing::Interpolate))?.trend",
                "gt.stl(y, 12, missing='interpolate').trend",
                setup=(
                    "let mut y = y;\ny[3] = f64::NAN;\n",
                    "y = y.copy()\ny[3] = np.nan\n",
                ),
            ),
            "clustering": chart("clustering", "kmeans"),
            "transforms": demo(
                "[standardize(&y), ewma(&y, 0.3), deseasonalize(&y, 12, DecomposeMode::Additive)?]",
                "[gt.standardize(y), gt.ewma(y, 0.3), gt.deseasonalize(y, 12)]",
            ),
            "whats-not-in-the-adapter": chart("arima", "ARIMA(1, 1, 1)"),
        },
    }
