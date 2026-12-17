"""Native Polars variants for recipes with multiple steps or nonstandard outputs."""

import re
from textwrap import indent
import numpy as np


def complete(code, page, tag, pending):
    if None not in code:
        return
    rust, rs, output, module, rdata, python, py, pdata = pending[id(code)]
    results = []
    exec(code[2], {"print": results.append})
    rank = np.ndim(results[0])
    if code[1] is None:
        code[1] = rust_program(rust, rs, output, module, rdata, rank, tag)
    if code[3] is None:
        code[3] = python_program(page, tag, python, py, pdata, rank)


def rust_program(call, setup, output, module, data, rank, tag):
    imports = "use gannet::*;\n"
    if module:
        imports += f"use gannet::{module}::*;\n"
    imports += "use gannet::polars_compat::analysis as ga;\nuse polars::prelude::{df, NamedFrom, Series, col, IntoLazy};"
    prefix = ""
    function = call.split("(")[0]
    direct = {
        "mean",
        "median",
        "variance",
        "std_dev",
        "quantile",
        "skewness",
        "kurtosis",
        "acf",
        "pacf",
        "acovf",
        "loess_at",
        "catch22",
        "catch24",
        "periodogram",
        "welch",
        "adf",
        "kpss",
        "phillips_perron",
        "zivot_andrews",
        "ljung_box",
        "ndiffs",
        "nsdiffs",
        "qs_test",
        "friedman_test",
        "kruskal_wallis_test",
        "canova_hansen",
        "ocsb",
        "seasonal_strength",
        "auto_arima",
        "naive",
        "drift",
        "historic_average",
        "seasonal_naive",
        "auto_ets",
        "auto_holt_winters",
        "holt_winters",
        "croston",
        "theta",
        "dynamic_theta",
    }
    train = {
        "StandardScaler": "Standardize",
        "MinMaxScaler": "MinMaxScale",
        "RobustScaler": "RobustScale",
        "QuantileTransformer": "Quantile(OutputDistribution::Uniform)",
        "BoxCox": "BoxCox(Lambda::Fixed(0.0))",
        "YeoJohnson": "YeoJohnson(Lambda::Fixed(0.0))",
        "Detrender": "Detrend(1)",
        "Deseasonalizer": "Deseasonalize(12, DecomposeMode::Additive)",
    }
    if tag.startswith("Fit ") and tag[4:] in train:
        imports += "\nuse gannet::polars_compat::{Transform, GannetExpr};"
        prefix = (
            'let df = df!("y" => '
            + data
            + ', "train" => (0..144).map(|i| i < 132).collect::<Vec<_>>())?;\n'
        )
        op = f'col("y").transform_on(Transform::{train[tag[4:]]}, col("train"))'
    elif function in ("forward_fill", "backward_fill", "linear_interpolate"):
        imports += "\nuse gannet::polars_compat::GannetExpr;"
        prefix = (
            f'let mut y = {data};\ny[4..7].fill(f64::NAN);\nlet df = df!("y" => y)?;\n'
        )
        op = f'col("y").{function}()'
    elif (
        (function in direct or function.startswith("rolling_"))
        and not setup
        and call.startswith(function + "(&y")
    ):
        expr = re.sub(r"\)\?\.forecast\((\d+)\)$", r", \1)", call)
        op = "ga::" + expr.replace("&y", 'col("y")').removesuffix(
            ".power"
        ).removesuffix(".statistic").rstrip("?")
    elif (
        function
        in ("dtw", "sbd", "euclidean", "soft_dtw", "soft_dtw_divergence", "lb_keogh")
        and not setup
    ):
        prefix = (
            f'let y = {data};\nlet df = df!("a" => &y[..12], "b" => &y[12..24])?;\n'
        )
        op = "ga::" + call.replace("&y[..12], &y[12..24]", 'col("a"), col("b")').rstrip(
            "?"
        )
    elif function in (
        "shapiro_wilk",
        "jarque_bera",
        "lilliefors",
        "arch_lm",
        "kolmogorov_smirnov",
    ):
        op = "ga::" + call.replace(
            "&resid",
            'ga::regression_residuals(col("y"), vec![ga::linear_trend(col("y"), 0)], RegressionOpts::new())',
        )
    elif tag == "a-subset-of-features-3":
        op = 'ga::features(col("y"), vec![Feature::Dfa])'
    elif tag == "a-subset-of-features":
        op = 'ga::features(col("y"), vec![Feature::Trev, Feature::AcfTimescale, Feature::AcfFirstMin])'
    elif tag == "Time index":
        op = 'ga::linear_trend(col("y"), 0)'
    elif tag == "Linear regression":
        op = 'ga::regression_fitted(col("y"), vec![ga::linear_trend(col("y"), 0)], RegressionOpts::new())'
    elif tag == "Lag matrix":
        op = 'ga::lag_matrix(col("y"), vec![1, 12]).list().get(polars::prelude::lit(2i64), false)'
    elif function == "auto_arima" and setup:
        op = (
            'ga::auto_arima(col("y"), '
            + setup.strip().split(" = ")[1].rstrip(";")
            + ", 6)"
        )
    elif (
        function in ("kmeans", "kshape", "kmedoids")
        and call.startswith(function + "(&years, ")
        and "opts" not in call
    ):
        options = call.split("&years, ")[1].split(")?.labels")[0]
        return (
            imports
            + f"""
fn main() -> Result<(), Box<dyn std::error::Error>> {{
    let y = {data};
    let rows: Vec<_> = y.chunks(12).map(|row| Series::new("year".into(), row)).collect();
    let series = Series::new("years".into(), rows);
    let fit = polars_compat::{function}_series(&series, {options})?;
    println!("{{:?}}", fit.labels);
    Ok(())
}}"""
        )
    elif call.startswith("irfft("):
        op = 'ga::irfft(ga::rfft(col("y")), 144)'
    elif call.startswith("rfftfreq("):
        op = 'ga::rfftfreq(col("y"), 1.0)'
    elif call.startswith("quantiles("):
        op = 'ga::quantiles(col("y"), vec![0.25, 0.5, 0.75, 0.9])'
    elif tag == "ljung-box-test-2":
        op = 'ga::arima_ljung_box(col("y"), ArimaOpts::new(1, 1, 1), 10)'
    else:
        setup = setup.replace("let mut y = y;", "let mut y = y.to_vec();").replace(
            "Float64Array::from(y)", "Float64Array::from(y.to_vec())"
        )
        body = setup + f"let result = {call};\n"
        if output != "result":
            body += f"let result = {output};\n"
        if rank == 0:
            value = "result as f64"
        elif rank == 1:
            value = "result.iter().map(|&v| v as f64).collect()"
            if (
                any(
                    call.startswith(name + "(")
                    for name in (
                        "stl_forecast",
                        "lag_regression",
                        "lag_regression_with_predictors",
                        "ridge",
                        "lasso",
                        "multi_step",
                        "anomaly_scores",
                        "cross_distances",
                        "linear_regression",
                        "euclidean_barycenter",
                        "shape_extraction",
                        "dba",
                        "soft_dtw_barycenter",
                        "arima_with_predictors",
                        "arima",
                        "stl",
                        "seasonal_decompose",
                        "inv_box_cox",
                        "difference",
                        "detrend",
                    )
                )
                and output == "result"
            ):
                value = "result"
            if tag == "Best shift":
                value = "vec![result.0, result.1 as f64]"
        else:
            value = "result.iter().map(|row| row.to_vec()).collect()"
            if tag in (
                "Real FFT",
                "Candidate periods",
                "ACF_CONFINT",
                "Expanding window split",
                "Sliding window split",
                "what-split-returns",
                "step-and-gap",
            ):
                size = (
                    3
                    if tag == "what-split-returns"
                    else 4
                    if tag.endswith("window split") or tag == "step-and-gap"
                    else 2
                )
                fields = ", ".join(f"row.{i} as f64" for i in range(size))
                value = f"result.iter().map(|row| vec![{fields}]).collect()"
        op = (
            "ga::"
            + ["reduce", "map", "matrix"][rank]
            + '(col("y"), move |y| {\n'
            + indent(body + "Ok(" + value + ")", "    ")
            + "\n})"
        )
    fetch = [
        ".f64()?.get(0).unwrap()",
        ".f64()?.into_no_null_iter().collect::<Vec<_>>()",
        ".list()?.series_iter().flatten()\n    .map(|row| row.f64().unwrap().into_no_null_iter().collect::<Vec<_>>())\n    .collect::<Vec<_>>()",
    ][rank]
    prefix = prefix or f'let df = df!("y" => {data})?;\n'
    body = (
        prefix
        + f"""let op = {op};
let out = df.lazy().select([op.alias("result")]).collect()?;
let result = out.column("result")?{fetch};
println!("{{result:?}}");
Ok(())"""
    )
    return (
        imports
        + "\n\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n"
        + indent(body, "    ")
        + "\n}"
    )


def python_program(page, tag, call, setup, data, rank):
    frame = f"y = {data}\n"
    if "np.nan" in setup:
        frame += setup
    frame += 'df = pl.DataFrame({"y": y})\n'

    def show(expr=None, *, before="", after="", source=None, output=None):
        body = (frame if source is None else source) + before
        if expr:
            if isinstance(expr, list):
                cols = ",\n    ".join(
                    f'({e}).alias("v{i}")' for i, e in enumerate(expr)
                )
                body += f"out = df.select(\n    {cols},\n)"
                output = output or (
                    "[s.to_list() for s in out]" if rank == 2 else "list(out.row(0))"
                )
            else:
                body += f"out = df.select({expr})"
        body += after
        output = output or ("out.item()" if rank == 0 else "out.to_series().to_list()")
        body += f"\nprint({output})"
        imports = "import polars as pl\n"
        for alias, lib in [
            ("np", "numpy"),
            ("gt", "gannet_ts"),
            ("gd", "gannet_ts.datasets"),
            ("gp", "gannet_ts.polars"),
        ]:
            if alias + "." in body:
                imports += f"import {lib} as {alias}\n"
        return imports + "\n" + body

    def translate(s):
        return (
            s.replace("gt.", "gp.")
            .replace("(y,", '("y",')
            .replace("(y)", '("y")')
            .replace(".statistic", '.struct.field("statistic")')
        )

    def many(s):
        return [translate(c) for c in s[1:-1].split(", gt.")[:1]] + [
            translate("gt." + c) for c in s[1:-1].split(", gt.")[1:]
        ]

    def fc(s):
        return re.sub(r'\("y", (\d+)', r'("y", steps=\1', translate(s)).replace(
            ".mean", '.struct.field("mean")'
        )

    if page == "transforms":
        if tag.startswith("Fit "):
            name = {
                "StandardScaler": "standardize",
                "MinMaxScaler": "min_max_scale",
                "RobustScaler": "robust_scale",
                "QuantileTransformer": "quantile_transform",
                "BoxCox": "box_cox",
                "YeoJohnson": "yeo_johnson",
                "Differencer": "difference",
                "SeasonalDifferencer": "seasonal_difference",
                "Detrender": "detrend",
                "Deseasonalizer": "deseasonalize",
            }[tag[4:]]
            if name == "difference":
                return show('gp.difference("y").slice(1)')
            if name == "seasonal_difference":
                return show('gp.seasonal_difference("y", 12).slice(12)')
            args = {
                "box_cox": ", 0.0",
                "yeo_johnson": ", 0.0",
                "detrend": ", 1",
                "deseasonalize": ", 12",
            }.get(name, "")
            return show(f'gp.{name}("y"{args}, train=pl.int_range(pl.len()) < 132)')
        if call.startswith("[z,"):
            op = (
                "robust_scale"
                if "Robust" in setup
                else "quantile_transform"
                if "Quantile" in setup
                else "standardize"
            )
            opt = ', output="normal"' if "Quantile" in setup else ""
            return show(
                [
                    'pl.col("z")',
                    f'gp.inverse_transform("z", "{op}", reference="y", train=train{opt})',
                ],
                before=f'train = pl.int_range(pl.len()) < 132\ndf = df.with_columns(z=gp.{op}("y", train=train{opt}))\n',
                after=".tail(12)",
            )
        if tag == "box-cox":
            return show('gp.inv_box_cox(gp.box_cox("y", 0.5), 0.5)')
        if tag == "differencing":
            return show(
                'gp.difference(gp.seasonal_difference("y", 12).slice(12)).slice(1)'
            )
        if tag.startswith("detrending"):
            return show('gp.detrend(gp.deseasonalize("y", 12), 1)')
    if page in ("stl", "seasonal_decompose", "installation", "datasets", "polars"):
        if call == "y":
            return show('pl.col("y")')
        if call.startswith("gt.stl") or call.startswith("gt.seasonal"):
            return show(
                translate(call)
                .replace('"y", 12', '"y", period=12')
                .replace(".trend", '.struct.field("trend")')
                .replace(".seasonal_decompose", "@decomp")
                .replace(".seasonal", '.struct.field("seasonal")')
                .replace("@decomp", ".seasonal_decompose")
            )
    if tag == "ARIMAX" or tag == "Lags with a predictor":
        op = (
            'arima_forecast("y", steps=12, order=(1, 0, 1)'
            if tag == "ARIMAX"
            else 'lag_regression_forecast("y", steps=12, lags=[1, 12]'
        )
        scale = " / 12.0" if tag == "ARIMAX" else ""
        return show(
            f'gp.{op},\n    predictors=["t"], future_predictors=future).struct.field("mean")',
            before=f't = np.arange(156, dtype=float){scale}\ndf = df.with_columns(t=pl.Series(t[:144]))\nfuture = pl.DataFrame({{"t": t[144:]}})\n',
        )
    if call == "[f.mean, f.lower, f.upper]":
        return show(
            fc(setup.strip()[4:]) + '.alias("forecast")',
            after='.unnest("forecast").select("mean", "lower", "upper")',
            output="[s.to_list() for s in out]",
        )
    if call.startswith("[gt.theta"):
        return show([fc(e) for e in many(call)])
    if page == "regression":
        if tag in ["Linear regression", "Ridge", "Lasso"]:
            args = {
                "Ridge": ', method="ridge", penalty=1.0',
                "Lasso": ', method="lasso", penalty=0.1',
            }.get(tag, "")
            return show(f'gp.regression_fitted("y", gp.linear_trend(){args})')
        if tag == "Lag matrix":
            return show('gp.lag_matrix("y", [1, 12]).list.get(2)')
        if tag == "Time index":
            return show("gp.linear_trend()")
        if tag == "Seasonal indicators":
            return show("gp.seasonal_dummies(12)[0]")
        if tag == "Fourier terms":
            return show("gp.fourier_terms(12, 2)[0]")
        if tag.startswith("building-lag"):
            return show(
                'gp.regression_fitted("y", "lag1", "lag7")',
                before='lags = gp.lag_matrix("y", [1, 7]).list\ndf = df.select(y=lags.get(0), lag1=lags.get(1), lag7=lags.get(2))\n',
            )
        if call.startswith("gt.lag_regression("):
            return show(
                translate(call)
                .replace(
                    'lag_regression("y",', 'lag_regression_forecast("y", steps=12,'
                )
                .replace(".forecast(12).mean", '.struct.field("mean")')
            )
    if "_forecast(y," in call:
        return show(fc(call))
    if page == "arrow" and tag != "clustering":
        if "batch" in call:
            size = 5 if "loess" in call else 72
            op = (
                "gp.loess(pl.all(), 0.8)"
                if size == 5
                else 'gp.stl(pl.all(), period=12).struct.field("trend").name.keep()'
            )
            return show(
                op,
                source=f'rows = {data}.reshape(-1, {size})\ndf = pl.DataFrame({{f"sensor_{{i}}": row for i, row in enumerate(rows)}})\n',
                output="[s.to_list() for s in out]",
            )
        return show(
            {
                "LOESS": 'gp.loess("y", 0.3)',
                "STL trend": 'gp.stl("y", period=12).struct.field("trend")',
                "Standardize": 'gp.standardize("y")',
            }[tag]
        )
    if page == "clustering" or "distances(years" in call or tag == "clustering":
        panel = f"years = {data}.reshape(-1, 12)\n"
        if tag == "DTW nearest neighbor":
            return show(
                'gp.dtw_knn("year", model)',
                source=panel
                + 'model = gt.dtw_knn(years[:8], [0,0,0,0,1,1,1,1], k=1)\ndf = pl.DataFrame({"year": years[8:].tolist()})\n',
            )
        if "ragged" in call:
            panel += "years = [row[:12-i%3].tolist() for i, row in enumerate(years)]\n"
        panel += (
            'df = pl.DataFrame({"year": years})\n'
            if "ragged" in call
            else 'df = pl.DataFrame({"year": years.tolist()})\n'
        )
        expr = (
            call.replace("gt.", "gp.")
            .replace("years[:1]", 'pl.col("year").head(1)')
            .replace("years[:2]", 'pl.col("year").head(2)')
            .replace("years[0]", "init_row")
            .replace("years", '"year"')
            .replace("ragged", '"year"')
            .replace(".labels", "")
        )
        if "init_row" in expr:
            panel += "init_row = years[0].tolist()\n"
        if tag == "clustering":
            expr = 'gp.kshape("year", 3, seed=7)'
        if tag == "labelling-new-series":
            expr = 'gp.kmeans_predict(pl.col("year").head(11), pl.col("year").tail(1), 3, metric="dtw")'
        if "dist = " in setup:
            panel += 'df = df.with_columns(dist=gp.pairwise_distances("year"))\n'
            if "labels =" in setup:
                panel += (
                    'df = df.with_columns(labels=gp.kmedoids_precomputed("dist", 2))\n'
                )
            expr = expr.replace("(dist,", '("dist",').replace("labels", '"labels"')
        return show(expr, source=panel)
    if page == "catch22":
        if rank == 2:
            opts = (
                ', features=["trev", "high_fluctuation"]' if "features=" in call else ""
            )
            return show(
                f'gp.catch22_batch("year"{opts})',
                source=f'df = pl.DataFrame({{"year": {data}.reshape(-1, 12).tolist()}})\n',
            )
        if tag == "individual-kernels":
            return show(
                ['gp.dn_histogram_mode("z", 5)', 'gp.welch_centroid("z")'],
                before='df = df.with_columns(z=(pl.col("y") - gp.mean("y")) / gp.std_dev("y"))\n',
            )
        if rank == 1:
            expr = (
                'gp.catch24("y")'
                if "extended" in call
                else 'gp.catch22("y", features=["trev", "acf_timescale", "acf_first_min"])'
            )
            return show(expr, output="list(out.item().values())")
    if page == "stats":
        if tag == "Cross-correlation":
            return show(
                'gp.ccf(pl.col("y").slice(12), pl.col("y").head(len(y) - 12), 12)',
                output="out.item().to_list()",
            )
        return show(many(call), output="list(out.row(0))")
    if page == "spectral":
        if "irfft" in call:
            return show('gp.irfft(gp.rfft("y"), n=len(y))')
        if "rfftfreq" in call:
            return show('gp.rfftfreq("y")')
        if "rfft" in call:
            return show(
                'gp.rfft("y")', output="out.to_series().reshape((-1, 2)).to_list()"
            )
        return show(
            translate(call).replace(".power", '.struct.field("power")'),
            output="out.item().to_list()",
        )
    if page == "distances":
        source = f"y = {data}\n"
        if tag in ("Alignment path", "Best shift"):
            name = "dtw_path" if tag == "Alignment path" else "sbd_with_shift"
            return show(
                f'gp.{name}("a", "b")',
                source=source + 'df = pl.DataFrame({"a": y[:12], "b": y[12:24]})\n',
            )
        if tag == "lower-bound-lb_keogh":
            return show(
                source=source
                + """rows = y.reshape(-1, 12).tolist()
df = pl.DataFrame({"query": [rows[0]] * (len(rows)-1), "candidate": rows[1:]})
df = df.with_columns(bound=gp.lb_keogh("query", "candidate", 2)).sort("bound")
limit = df.head(1).select(gp.dtw("query", "candidate", window=2)).item()
df = df.filter(pl.col("bound") <= limit)
""",
                expr='gp.dtw("query", "candidate", window=2).min()',
            )
        if tag == "shape-based-distance-2":
            return show(
                'gp.sbd(gp.standardize("a").implode(), gp.standardize("b").implode())',
                source=source + 'df = pl.DataFrame({"a": y[:12], "b": y[12:24]})\n',
            )
        source += (
            'df = pl.DataFrame({"a": [y[:12].tolist()], "b": [y[12:24].tolist()]})\n'
        )
        op = call.replace("y[:12], y[12:24]", "a,b").replace("a,b", '"a", "b"')
        return show(many(op) if rank else translate(op), source=source)
    if page == "metrics":
        before = """train = pl.col("y").head(132)
test = pl.col("y").tail(12)
fc = gp.arima_forecast(train, steps=12, order=(1, 1, 1))
"""
        if tag == "choosing-one":
            return show(
                ["gp.coverage(test, lo, hi)", "gp.winkler_score(test, lo, hi)"],
                before=before
                + 'lo, hi = fc.struct.field("lower"), fc.struct.field("upper")\n',
            )
        return show(
            [
                "gp.mae(test, pred)",
                "gp.rmse(test, pred)",
                "gp.mase(test, pred, train, period=12)",
            ],
            before=before + 'pred = fc.struct.field("mean")\n',
        )
    if tag in ("Fit and forecast", "Forecast in one call"):
        model = "naive" if tag.startswith("Fit") else "drift"
        return show(f'gp.forecast("y", "{model}", steps=12).struct.field("mean")')
    if page in ("cross_validation", "baselines"):
        if "window_split" in call:
            return show(translate(call.replace("len(y)", "y")))
        if tag == "what-split-returns":
            return show(
                'gp.expanding_window_split("y", 48, 12).alias("split")',
                after="""
s = pl.col("split").list
out = out.select((s.get(1)-s.get(0)).alias("train"),
                 (s.get(3)-s.get(2)).alias("test"),
                 pl.lit(df["y"]).gather(s.get(2).cast(pl.UInt32)).alias("first"))""",
                output="out.rows()",
            )
        if tag == "backtesting-a-model-2":
            return show(
                'gp.lag_backtest_mae("y", gp.linear_trend(), lags=[1, 2], initial_train=48, horizon=12, gap=2)'
            )
        if "search.forecast" in call:
            model = (
                'ModelSearch(["naive", "drift"]'
                if "compare_models" in setup
                else 'GridSearch("seasonal_naive", {"period": [6, 12]}'
            )
            return show(
                'gp.forecast("y", search, steps=12).struct.field("mean")',
                before=f'search = gt.{model}, horizon=12, initial_train=48, metrics=["mae"])\n',
            )
        train = 120 if rank == 2 else 48
        before = f"""def scores(model, **options):
    bt = gp.backtest("y", model, horizon=12, initial_train={train}, **options)
    folds = df.select(bt.alias("bt")).unnest("bt").group_by("fold", maintain_order=True)
    return folds.agg(gp.mae("actual", "forecast").alias("mae"))["mae"].to_list()
"""
        score = (
            '[scores("naive"), scores("theta")]'
            if rank == 2
            else 'scores("arima", order=(1, 1, 1))'
            if tag == "expanding-window"
            else 'scores("naive")'
        )
        return show(before=before, output=score)
    if page == "diagnostics":
        if tag == "ljung-box-test":
            return show(
                'gp.ljung_box(gp.residuals("y", "arima", order=(1, 1, 1)), lags=10)',
                output="list(out.item().values())",
            )
        if tag == "ljung-box-test-2":
            return show('gp.arima_ljung_box("y", 10, order=(1, 1, 1))')
        call = call.replace("nsdiffs(y, 12", "nsdiffs(y, period=12")
    if page == "seasonality_tests":
        call = call.replace(
            "(d, 12)", '(gp.difference("y").slice(1), period=12)'
        ).replace("(y, 4)", "(y, period=4)")
    if page == "residual_tests":
        if rank:
            return show(
                many(call.replace("(resid", '("resid"')),
                before='df = df.with_columns(resid=gp.residuals("y", "arima", order=(1, 1, 1)))\n',
            )
        expr = (
            translate(call).replace("(resid", '("resid"').replace("t[:, None]", '"t"')
        )
        return show(
            expr + '.struct.field("statistic")',
            before='df = df.with_columns(t=gp.linear_trend())\ndf = df.with_columns(resid=gp.regression_residuals("y", "t"))\n',
        )
    if page == "causality":
        expr = {
            "Granger F statistic": 'gp.granger_causality("y", "x", lags=4).struct.field("f_statistic")',
            "Engle–Granger": 'gp.engle_granger("y", "x").struct.field("statistic")',
            "Johansen rank": 'gp.johansen("y", "x").struct.field("rank")',
        }[tag]
        return show(expr, before='df = df.with_columns(x=pl.col("y").log())\n')
    if call.startswith("[gt."):
        return show(many(call))
    if call.startswith("gt."):
        return show(translate(call))
    raise ValueError((page, tag, call))
