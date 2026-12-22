"""Named imports for the Rust programs displayed in the guide."""

import re
from collections import defaultdict

# Public paths for the functions, options and traits used by the recipes.
MODULES = {
    "gannet": """
        AnomalyMethod ArimaMethod ArimaOpts AutoArimaOpts AutoHoltWintersOpts BoxCox
        ChangeMethod CrostonOpts CrostonVariant DecomposeMode Deseasonalizer Detrender
        Catch22Classifier MiniRocketClassifier Differencer DtwKnn Forecaster HoltWintersOpts KMeansOpts KMedoidsInit KMedoidsOpts
        KShapeOpts LagRegressionOpts Lambda MinMaxScaler Missing MstlOpts OutputDistribution
        QuantileTransformer RegressionOpts RobustScaler SeasonalDecomposeOpts
        SeasonalDifferencer SeasonalWindow StandardScaler StlOpts Strategy ThetaOpts YeoJohnson
        anomaly_scores arima arima_with_predictors arrow_compat auto_arima auto_ets
        auto_holt_winters backtest backward_fill box_cox center change_points compare_models
        croston deseasonalize detect_anomalies detrend difference drift dynamic_theta ewma
        forward_fill historic_average holt_winters inv_box_cox inv_yeo_johnson kmeans kmedoids
        kshape lag_matrix lag_regression lag_regression_with_predictors lasso linear_interpolate
        linear_regression loess loess_at loess_timed min_max_scale mstl multi_step naive
        polars_compat quantile_transform ridge robust_scale seasonal_decompose
        seasonal_difference seasonal_naive sma standardize stl stl_forecast theta yeo_johnson""",
    "gannet::transforms::features": """
        fourier_terms linear_trend seasonal_dummies""",
    "gannet::models::clustering": """
        BarycenterOpts adjusted_rand_index dba dba_with_init euclidean_barycenter
        kmedoids_precomputed shape_extraction silhouette_samples silhouette_score
        soft_dtw_barycenter""",
    "gannet::transforms::features::catch22": """
        CATCH22_SHORT_NAMES Catch22 Feature Workspace catch22 catch22_batch catch24 features_batch""",
    "gannet::stats": """
        Detrend Metric WelchOpts Window acf acf_confint acovf ccf cross_distances dtw dtw_path
        dtw_with_window euclidean irfft kurtosis lb_keogh mean median pacf pairwise_distances
        periodogram quantile quantiles rfft rfftfreq rolling_max rolling_mean rolling_median
        rolling_min rolling_quantile rolling_std rolling_sum rolling_var sbd sbd_with_shift
        skewness soft_dtw soft_dtw_divergence std_dev variance welch""",
    "gannet::metrics": """
        coverage mae mape mase mse pinball_loss r2_score rmse rmsse smape winkler_score""",
    "gannet::splitters": """
        ExpandingWindowSplit expanding_window_split sliding_window_split""",
    "gannet::diagnostics": """
        AdfOpts BreakRegression BreuschPaganForm EngleGrangerOpts JohansenTrend KpssRegression
        LagSelection OcsbOpts PhillipsPerronOpts SeasonalDiffTest UnitRootRegression
        ZivotAndrewsOpts adf arch_lm breusch_pagan canova_hansen detect_period engle_granger
        find_periods friedman_test granger_causality jarque_bera johansen kolmogorov_smirnov
        kpss kruskal_wallis_test lilliefors ljung_box ndiffs nsdiffs nsdiffs_with ocsb
        phillips_perron qs_test seasonal_strength shapiro_wilk white zivot_andrews""",
    "gannet::transforms::smoothing": """
        alpha_from_half_life alpha_from_span""",
    "gannet::transforms::features::catch22::features": """
        dn_histogram_mode sp_summaries_welch_rect_centroid""",
}
PATHS = {name: path for path, names in MODULES.items() for name in names.split()}


def import_lines(code):
    """Match bare calls, constructors and function arguments in recipe expressions."""
    body = re.sub(r'^use .*|//.*|"[^"\n]*"', "", code, flags=re.M)
    names = set(re.findall(r"(?<![\w.:$])([a-zA-Z_]\w*)\s*(?=\(|::|\{|[,);]|$)", body))
    if "CATCH22_SHORT_NAMES" in body:
        names.add("CATCH22_SHORT_NAMES")
    if names & {"multi_step", "auto_ets"}:
        names.add("Forecaster")
    existing = set()
    for path in re.findall(r"^use (.*);", code, re.M):
        existing.update(re.findall(r"\w+", path.split("::")[-1]))
    imports = defaultdict(list)
    for name in sorted(names - existing, key=str.lower):
        if name in PATHS:
            imports[PATHS[name]].append(name)
    lines = []
    for path, items in sorted(imports.items()):
        symbols = items[0] if len(items) == 1 else "{" + ", ".join(items) + "}"
        lines.append(f"use {path}::{symbols};\n")
    return "".join(lines)


def explicit_imports(source, literals=""):
    """Resolve imports after the native or Polars program has been assembled."""
    if "ga::" not in source:
        source = source.replace("use gannet::polars_compat::analysis as ga;\n", "")
    if "polars_compat::" not in re.sub(r"use .*;", "", source):
        source = source.replace("use gannet::polars_compat;\n", "")
    if "use gannet::polars_compat::{GannetExpr, Transform};" in source:
        if "Transform::" not in source:
            source = source.replace(
                "use gannet::polars_compat::{GannetExpr, Transform};\n",
                "use gannet::polars_compat::GannetExpr;\n" if "col(" in source else "",
            )
    if "use polars::prelude::" in source:
        source = re.sub(r"^ *use polars::prelude::.*;\n", "", source, flags=re.M)
        symbols = []
        if "df!(" in source:
            symbols.append("df")
        if "col(" in source:
            symbols.append("col")
        if ".lazy()" in source:
            symbols.append("IntoLazy")
        if "Series::" in source:
            symbols.extend(["NamedFrom", "Series"])
        if "DataType::" in source:
            symbols.append("DataType")
        if symbols:
            names = symbols[0] if len(symbols) == 1 else "{" + ", ".join(symbols) + "}"
            source = f"use polars::prelude::{names};\n" + source
    return (import_lines(source + "\n" + literals) + source).lstrip("\n")
