"""Build interactive examples from Gannet's Python bindings. See book/README.md."""

import cluster_examples
import smoothing_controls
from inline_examples import build_inline
from polars_examples import complete
import json
import re
import sys
from pathlib import Path
import numpy as np
import gannet_ts.datasets as gd
import gannet_ts as gt

ROOT = Path(__file__).resolve().parent
pages = {}
series = {}
rust_checks = []
errors = []


def values(xs):
    return [float(f"{v:.9g}") if np.isfinite(v) else None for v in xs]


pending = {}


def programs(
    rust,
    python,
    *,
    setup=("", ""),
    module="",
    expr=None,
    plugin=None,
    rdata="gannet::datasets::air_passengers().values",
    pdata="gd.air_passengers().values",
    page="",
    label="",
    field=None,
    axis="",
):
    """Emit standalone programs that print the same full numeric output."""
    rs, py = setup
    component = None
    if page in ("stl", "seasonal_decompose"):
        component = label.split()[-1].lower()
    elif axis == "forecast":
        component = "mean"
    skip = {"First difference": 1, "Seasonal difference": 12}.get(label)
    rust_out = py_out = "result"
    if field:
        rust_out += "." + ("q" if label == "Ljung box" else field)
        py_out += "." + field
    elif label == "Seasonal difference":
        rust += "?"
    elif label in ("Box–Cox", "Yeo–Johnson"):
        py_out = "result[0]"
    elif label in ("catch22", "catch24"):
        py_out = "list(result.values())"
    elif label.endswith("window split"):
        rust_out = "result.iter().map(|s| (s.train.start, s.train.end, s.test.start, s.test.end)).collect::<Vec<_>>()"
        py_out = "[(a.start, a.stop, b.start, b.stop) for a,b in result]"
    elif label == "Candidate periods":
        rust_out = "result.iter().map(|p| (p.period, p.acf)).collect::<Vec<_>>()"
        py_out = "[(p.period, p.acf) for p in result]"
    elif label == "Detect period":
        rust_out = "result.unwrap()"
    elif label == "Real FFT":
        rust_out = "result.iter().map(|z| (z.re, z.im)).collect::<Vec<_>>()"
        py_out = "np.column_stack((result.real, result.imag))"
    elif label == "Alignment path":
        rust_out = "std::iter::once(result.0).chain(result.1.iter().flat_map(|&(a,b)| [a as f64, b as f64])).collect::<Vec<_>>()"
        py_out = "np.r_[result[0], result[1].ravel()]"
    elif page == "arrow":
        rust_out = "result"
        if label == "STL trend":
            rust_out += ".column(0).as_any().downcast_ref::<arrow::array::Float64Array>().unwrap()"
        rust_out += ".values().as_ref()"
    codes = []
    for polars in (False, True):
        imports = "use gannet::*;\n"
        if module:
            imports += f"use gannet::{module}::*;\n"
        if polars:
            imports += "use polars::prelude::{df, NamedFrom, Series};\n"
            if expr:
                imports += "use polars::prelude::{col, IntoLazy};\nuse gannet::polars_compat::GannetExpr;\n"
            body = f'let df = df!("y" => {rdata})?;\n'
            if expr:
                body += f'let result = df.lazy()\n    .select([col("y").{expr}.alias("result")])\n    .collect()?;'
            else:
                codes.append(None)
                continue
        else:
            body = f"let y = {rdata};\n"
        if not (polars and expr):
            body += rs + f"let result = {rust};"
        output = rust_out
        if polars and expr:
            output = 'result.column("result")?'
            if component:
                output += f'.struct_()?.field_by_name("{component}")?'
            output += ".f64()?"
            if page == "metrics":
                output += ".get(0).unwrap()"
            else:
                output += ".iter().map(|x| x.unwrap_or(f64::NAN))"
                if skip:
                    output += f".skip({skip})"
                output += ".collect::<Vec<_>>()"
        if output != "result":
            body += f"\nlet output = {output};"
        name = "result" if output == "result" else "output"
        snippet = (
            imports
            + "\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n"
            + "\n".join("    " + line for line in body.splitlines())
            + '\n    println!("{'
            + name
            + ':?}");\n    Ok(())\n}'
        )
        codes.append(snippet)
    for polars in (False, True):
        code = "import gannet_ts as gt\nimport gannet_ts.datasets as gd\n"
        if polars:
            code += "import polars as pl\n"
            if plugin:
                code += "import gannet_ts.polars as gp\n"
            body = f'df = pl.DataFrame({{"y": {pdata}}})\n'
            if plugin:
                body += f'result = df.select({plugin}.alias("result"))'
            else:
                codes.append(None)
                continue
        else:
            body = f"y = {pdata}\n"
        if not (polars and plugin):
            body += py + f"result = {python}"
        output = py_out
        if polars and plugin:
            output = 'result["result"]'
            if component:
                output += f'.struct.field("{component}")'
            if skip:
                output += f".slice({skip})"
            if field:
                output += f'.struct.field("{field}").item()'
            elif label in ("Change points", "Anomaly flags", "Anomaly scores"):
                output += ".to_list()"
            elif page in (
                "metrics",
                "diagnostics",
                "seasonality_tests",
                "stats",
                "catch22",
            ):
                output += ".to_list()[0]"
                if page == "catch22":
                    output = f"list({output}.values())"
                elif label in ("ACF_CONFINT", "Candidate periods"):
                    body += f"\nfields = {output}"
                    keys = (
                        ("lower", "upper")
                        if label == "ACF_CONFINT"
                        else ("periods", "acf")
                    )
                    output = (
                        f'np.column_stack((fields["{keys[0]}"], fields["{keys[1]}"]))'
                    )
            else:
                output += ".to_numpy()"
        body += f"\nprint(np.asarray({output}).tolist())"
        if "np." in body:
            code += "import numpy as np\n"
        if "gt." not in body:
            code = code.replace("import gannet_ts as gt\n", "")
        if "gd." not in body:
            code = code.replace("import gannet_ts.datasets as gd\n", "")
        if "import polars as pl" in code:
            body = body.replace("import polars as pl\n", "")
        code += f"\n{body}"
        codes.append(code)
    pending[id(codes)] = (rust, rs, rust_out, module, rdata, python, py, pdata)
    return codes


alternatives = {}
extra_series = {}


# STL uses the catalog period. MSTL adds a second calendar cycle.
STL_PERIODS = {
    "yearly": (5, 10, "years"),
    "monthly": (6, 12, "months"),
    "quarterly": (2, 4, "quarters"),
    "daily": (7, 365, "days"),
    "weekly": (26, 52, "weeks"),
    "half_hourly": (48, 336, "half-hour intervals"),
}
CATALOG = {d.name: d for d in gd.list_datasets() if d.frequency in STL_PERIODS}


def stl_recipe(label, dataset):
    if dataset == "tourism":
        frequency, period = "quarterly", 4
    else:
        data = CATALOG["co2" if dataset == "co2_12" else dataset]
        frequency, period = data.frequency, data.period
    short, long, unit = STL_PERIODS[frequency]
    approximate = ""
    if frequency == "yearly":
        if dataset == "sunspots":
            short, long = 11, 22
        period = short if dataset == "sunspots" else long
        approximate = (
            " These are exploratory periods. Annual data have no fixed seasonal period."
        )
    elif frequency == "weekly":
        period = 52
        approximate = " A year is approximately 52 weeks."
    if label == "MSTL trend":
        periods = f"[{short}, {long}]"
        return dict(
            rust=f"mstl(&y, MstlOpts::new(&{periods}))?.trend",
            python=f"gt.mstl(y, {periods}).trend",
            expr=f"mstl(MstlOpts::new(&{periods}))",
            plugin=f'gp.mstl("y", periods={periods})',
            note=f"MSTL fits cycles of {short} and {long} {unit}." + approximate,
        )
    part = label.lower()
    return dict(
        rust=f"stl(&y, StlOpts::new({period}))?.{part}",
        python=f"gt.stl(y, {period}).{part}",
        expr=f"stl(StlOpts::new({period}))",
        plugin=f'gp.stl("y", period={period})',
        note=f"STL fits a cycle of {period} {unit}." + approximate,
    )


# Keep the costly interactive examples small while retaining two weekly cycles.
REGULAR = ["elecdemand_14" if k == "elecdemand" else k for k in CATALOG] + [
    "co2_12",
    "tourism",
]
PERIODS = {k: d.period for k, d in CATALOG.items()}
PERIODS.update(
    co2_12=12, tourism=4, elecdemand_14=48, gasoline=52, lynx=10, nile=10, sunspots=11
)


def choices(page, label, dataset):
    if page == "stl":
        return [name for name in CATALOG if name != dataset] + ["co2_12", "tourism"]
    if page == "datasets":
        return ()
    if dataset == "demand":
        return ("orders",)
    names = [name for name in REGULAR if name != dataset]
    if label == "Batch by year":
        # Use complete calendar years, dropping any partial first or last year.
        return (
            "co2",
            "co2_12",
            "elecequip",
            "a10",
            "ausbeer",
            "uschange",
            "tourism",
            "bike_sharing",
        )
    if page == "causality" or label in ("Box–Cox", "Inverse box_cox", "Fit BoxCox"):
        names = [
            name
            for name in names
            if name not in CATALOG or min(CATALOG[name].values) > 0
        ]
    # The optimizer fails to converge for these specific model/series pairs.
    if label in ("ARIMAX", "Seasonal ARIMA"):
        names.remove("tourism")
    if label == "ARIMAX":
        names.remove("lynx")
    return names


def adapt_programs(codes, page, label, dataset, y, note):
    """Bind the same window sizes to all four language versions of a recipe."""
    n, period = len(y), PERIODS[dataset]
    sizes = {}
    seasonal = (
        page in ("seasonal_decompose", "stl_forecast", "metrics")
        or (
            page == "seasonality_tests"
            and label not in ("Candidate periods", "Detect period")
        )
        or label
        in (
            "Seasonal",
            "Seasonal naive",
            "Seasonal search",
            "Seasonal ARIMA",
            "Automatic ETS",
            "STL trend",
            "Seasonal difference",
            "Deseasonalize",
            "Fit SeasonalDifferencer",
            "Fit Deseasonalizer",
            "Nsdiffs",
            "Seasonal indicators",
            "Fourier terms",
        )
    )
    if seasonal:
        sizes[12] = period
    if page == "metrics":
        sizes.update({120: n - 2 * period, 132: n - period})
        note = f"Compare the final {period} observations with the preceding {period}."
        if label in ("COVERAGE", "WINKLER_SCORE"):
            width = float(f"{np.std(y[:-period]) * 0.5:.4g}")
            codes = [re.sub(r"\b50(?:\.0)?\b", str(width), c) for c in codes]
            note += f" Bounds are ±{width} in the series units."
    if page == "transforms" and label.startswith("Fit "):
        sizes.update({132: n - 12, 144: n})
        note = "Fit without the last 12 observations, then transform the full series."
    if label in ("ARIMAX", "Lags with a predictor", "Inverse FFT"):
        sizes.update({144: n, 156: n + 12})
    if label == "ARIMAX":
        note = "The predictor increases by one every 12 observations."
    if page == "regression":
        codes = [re.sub(r"\b12(?=\])", str(period), c) for c in codes]
    if label == "Search seasonal periods":
        pair = [max(2, period // 2), period]
        codes = [c.replace("[6, 12]", str(pair)) for c in codes]
        if period >= 48:
            codes = [
                c.replace("new(48,", "new(96,").replace(
                    "initial_train=48", "initial_train=96"
                )
                for c in codes
            ]
    if page == "cross_validation" and label.endswith("window split"):
        note = (
            "Training observations per fold. Each test window covers 12 observations."
        )
    if page == "seasonal_decompose":
        note = f"The {label.lower()} component with a period of {period} observations."
    if page == "causality":
        note = "The second series is the logarithm of the first. This cannot establish causality."
    if label == "Candidate periods":
        note = "Length of the strongest candidate cycle in observations."
    if page == "distances":
        note = {
            "Alignment path": "Index in the second 12-observation block at each alignment step.",
            "Best shift": "Shift in observations between the first two 12-observation blocks.",
            "Pairwise distances": "Compare the first block with each complete block of 12 observations.",
            "Cross distances": "Compare the first block with each complete block of 12 observations.",
        }.get(label, "Distance between the first two blocks of 12 observations.")
    if label in ("Pairwise distances", "Cross distances", "Batch by year"):
        start, size = 0, 12
        if label == "Batch by year":
            size = 365 if dataset == "bike_sharing" else period
            start = 6 if dataset == "a10" else 0
            note = "First catch22 feature for each complete year."
            if dataset == "bike_sharing":
                note = "Compare the first 365 days of each year."
        end = start + (n - start) // size * size
        codes = [
            c.replace(
                "y.chunks(12)", f"y[{start}..{end}].chunks_exact({size})"
            ).replace(".reshape(-1, 12)", f"[{start}:{end}].reshape(-1, {size})")
            for c in codes
        ]
    if label == "Change points":
        penalty = float(f"{np.var(y) * 2:.5g}")
        codes = [c.replace("50000.0", str(penalty)) for c in codes]
    if label == "Seasonal difference":
        note = f"Subtract the observation {period} steps earlier."
    if seasonal and dataset in ("nile", "sunspots", "lynx"):
        note += f" The {period}-year cycle is exploratory."
    if seasonal and dataset == "gasoline":
        note += " A year is approximately 52 weeks."
    if sizes:
        pattern = r"\b(" + "|".join(map(str, sizes)) + r")\b"
        codes = [re.sub(pattern, lambda m: str(sizes[int(m[0])]), c) for c in codes]
    return codes, note.replace("trailing 12 months", "trailing 12 observations").strip()


def add(
    page,
    label,
    rust,
    python,
    *,
    dataset="air_passengers",
    expr=None,
    plugin=None,
    setup=("", ""),
    plot=None,
    note="",
    axis="",
    field=None,
    module="",
    source=None,
    alternate=False,
    rank=None,
):
    """A recipe pairs equivalent calls. Execute Python for the chart and verify both Polars paths."""
    if dataset == "elecdemand_14":
        source = gd.elecdemand().values[:672]
    elif dataset == "tourism":
        source = gd.tourism().values.sum(axis=0)
    elif dataset == "co2_12":
        source = gd.co2().values[:144]
    elif dataset == "orders":
        source = gd.intermittent_demand(90, seed=7).values
    y = (
        getattr(gd, dataset)().values
        if source is None
        else np.array(source, dtype=float)
    )
    target = extra_series if alternate else series
    target[dataset] = values(y)
    rdata = (
        f"gannet::datasets::{dataset}().values"
        if source is None
        else f"vec!{list(y.tolist())}"
    )
    pdata = f"gd.{dataset}().values" if source is None else f"np.array({y.tolist()})"
    if dataset == "elecdemand_14":
        rdata = "gannet::datasets::elecdemand().values[..672].to_vec()"
        pdata = "gd.elecdemand().values[:672]"
    elif dataset == "tourism":
        rdata = """{
        let trips = gannet::datasets::tourism();
        (0..trips[0].values.len())
            .map(|i| trips.iter().map(|row| row.values[i]).sum::<f64>())
            .collect::<Vec<_>>()
    }"""
        pdata = "gd.tourism().values.sum(axis=0)"
    elif dataset == "co2_12":
        rdata = "gannet::datasets::co2().values[..144].to_vec()"
        pdata = "gd.co2().values[:144]"
    elif dataset == "orders":
        rdata = "gannet::datasets::intermittent_demand(90, 0.15, 7)?"
        pdata = "gd.intermittent_demand(90, seed=7).values"
    elif dataset == "cbf":
        rdata = "gannet::datasets::cbf(1, 7).x.remove(0)"
        pdata = "gd.cbf(1, seed=7).x[0]"
    result = None
    feature_names = []
    codes = programs(
        rust,
        python,
        setup=setup,
        module=module,
        expr=expr,
        plugin=plugin,
        rdata=rdata,
        pdata=pdata,
        page=page,
        label=label,
        field=field,
        axis=axis,
    )
    if alternate and dataset in REGULAR and page != "stl":
        complete(codes, page, label, pending, rank=rank)
        codes, note = adapt_programs(codes, page, label, dataset, y, note)
    for polars, code in enumerate(codes[2:]):
        if code is None:
            continue
        printed = []
        env = {"print": printed.append}
        try:
            exec(code, env)
            if polars and alternate and dataset in REGULAR:
                np.testing.assert_allclose(
                    np.asarray(printed[0], dtype=float), expected, rtol=1e-8, atol=1e-9
                )
            if polars and page == "metrics":
                np.testing.assert_allclose(env["result"].item(), result)
            if not polars:
                expected = np.asarray(printed[0], dtype=float)
                rank = expected.ndim
                result = env["result"]
                if label == "Detect period" and result is None:
                    return None
                if label in ("Change points", "Candidate periods") and not len(result):
                    return None
                if axis == "feature":
                    feature_names = list(result)
                if field:
                    result = getattr(result, field)
                if plot:
                    result = plot(result)
        except Exception as e:
            errors.append((page, label, dataset, polars, str(e)))
            if not polars:
                result = []
    item = dict(label=label, data=dataset, code=codes)
    if dataset == "sample":
        series[dataset][4:7] = [None] * 3
    if label == "Batch by year" and dataset == "a10":
        item["firstYear"] = 1992
    if axis == "feature":
        item["names"] = feature_names
    if page == "metrics":
        period = PERIODS[dataset]
        item["out"] = values(y[-2 * period : -period])
        item["axis"] = "holdout"
    if page == "distances" and np.isscalar(result):
        item["out"] = values(y[12:24])
        item["axis"] = "compare"
    if note:
        item["note"] = note
    if axis:
        item["axis"] = axis
    if page == "distances" and axis == "year" and alternate:
        item["axis"] = "block"
    if np.isscalar(result):
        item["score"] = float(result)
        assert np.isfinite(result), (page, label, dataset)
    else:
        item["out"] = values(result)
        if not errors:
            assert any(v is not None for v in item["out"]), (page, label)
    if alternate:
        return item
    pages.setdefault(page, []).append(item)
    options = alternatives[id(item)] = []
    for name in choices(page, label, dataset):
        recipe = (
            stl_recipe(label, name)
            if page == "stl"
            else dict(
                rust=rust,
                python=python,
                expr=expr,
                plugin=plugin,
                note=note,
            )
        )
        variant = add(
            page,
            label,
            **recipe,
            dataset=name,
            setup=setup,
            plot=plot,
            axis=axis,
            field=field,
            module=module,
            alternate=True,
            rank=rank,
        )
        if variant is None:
            continue
        if dataset == "sample":
            variant["gap"] = [4, 7]
        complete(variant["code"], page, label, pending)
        options.append(variant)
    return item


def transform(page, label, f, r="", p="", suffix="", **opts):
    if "setup" in opts:
        return add(page, label, f"{f}(&y)", f"gt.{f}(y)", **opts)
    args = ", " + r if r else ""
    params = ", " + p if p else ""
    add(
        page,
        label,
        f"{f}(&y{args}){suffix}",
        f"gt.{f}(y{params})",
        expr=f"{f}({r})",
        plugin=f'gp.{f}("y"{params})',
        **opts,
    )


for title, f, r, p in [
    ("First difference", "difference", "1", "1"),
    ("Seasonal difference", "seasonal_difference", "12, 1", "12"),
    ("Standardize", "standardize", "", ""),
    ("Center", "center", "", ""),
    ("Min–max scale", "min_max_scale", "", ""),
    ("Robust scale", "robust_scale", "", ""),
    ("Quantile transform", "quantile_transform", "OutputDistribution::Uniform", ""),
]:
    transform("transforms", title, f, r, p)
for title, f in [("Box–Cox", "box_cox"), ("Yeo–Johnson", "yeo_johnson")]:
    transform(
        "transforms", title, f, "0.0", "0.0", "?.transformed", plot=lambda x: x[0]
    )
transform("transforms", "Detrend", "detrend", "1", "1", "?")
transform(
    "transforms",
    "Deseasonalize",
    "deseasonalize",
    "12, DecomposeMode::Additive",
    "12",
    "?",
)
for f in ("forward_fill", "backward_fill", "linear_interpolate"):
    transform(
        "transforms",
        f.replace("_", " ").capitalize(),
        f,
        source=[12, 15, 14, 17, 18, 20, 21, 19, 22, 23, 21, 24],
        dataset="sample",
        setup=(
            "let mut y = y;\ny[4..7].fill(f64::NAN);\n",
            "y = y.copy()\ny[4:7] = np.nan\n",
        ),
        note="Observations 5 through 7 are hidden before filling the gap.",
    )
transform("smoothing", "LOESS", "loess", "0.3, 1", "0.3", "?")
transform("smoothing", "Moving average", "sma", "12", "12")
transform("smoothing", "Exponential smoothing", "ewma", "0.3", "0.3")
for part in ("trend", "seasonal", "residual"):
    add("stl", part.capitalize(), **stl_recipe(part.capitalize(), "air_passengers"))
    add(
        "seasonal_decompose",
        part.capitalize(),
        f"seasonal_decompose(&y, SeasonalDecomposeOpts::new(12))?.{part}",
        f"gt.seasonal_decompose(y, 12).{part}",
        expr="seasonal_decompose(SeasonalDecomposeOpts::new(12))",
        plugin='gp.seasonal_decompose("y", period=12)',
        note=f"The {part} component of a 12-month decomposition.",
    )
add("stl", "MSTL trend", **stl_recipe("MSTL trend", "air_passengers"))


def forecast(page, title, rs, py, **kw):
    kw.setdefault(
        "plugin", py.replace("gt.", "gp.").replace("(y, 12", '("y", steps=12')
    )
    if page == "arima":
        kw["expr"] = rs.replace("arima(&y, ", "arima(") + ".forecast(12)"
    add(page, title, rs + "?.forecast(12)", py + ".mean", axis="forecast", **kw)


for order in [(1, 1, 1), (1, 1, 0), (0, 1, 1)]:
    forecast(
        "arima",
        f"ARIMA{order}",
        f"arima(&y, ArimaOpts::new{order})",
        f"gt.arima_forecast(y, 12, order={order})",
        plugin=f'gp.arima_forecast("y", steps=12, order={order})',
    )
forecast(
    "arima",
    "Seasonal ARIMA",
    "arima(&y, ArimaOpts::seasonal(0, 1, 1, 0, 1, 1, 12))",
    "gt.arima_forecast(y, 12, order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))",
)
trend = (
    "let t: Vec<f64> = (0..y.len()).map(|i| i as f64).collect();\n",
    "t = np.arange(len(y), dtype=float)\n",
)
add(
    "arima",
    "ARIMAX",
    "arima_with_predictors(&y, &[&t], ArimaOpts::new(1, 0, 1))?\n    .forecast_with_predictors(&[&future])",
    "gt.arima_forecast(y, 12, order=(1, 0, 1),\n    predictors=t[:144], future_predictors=t[144:]).mean",
    setup=(
        "let t: Vec<_> = (0..144).map(|i| i as f64 / 12.0).collect();\nlet future: Vec<_> = (144..156).map(|i| i as f64 / 12.0).collect();\n",
        "t = np.arange(156) / 12.0\n",
    ),
    axis="forecast",
    note="ARIMAX uses elapsed time in years as a predictor and models the errors with one autoregressive lag and one moving-average lag.",
)
for opt, period in [("new()", 0), ("seasonal(12)", 12)]:
    forecast(
        "auto_arima",
        "Seasonal search" if period else "Nonseasonal search",
        f"auto_arima(&y, AutoArimaOpts::{opt})",
        f"gt.auto_arima_forecast(y, 12, period={period})",
    )
for opt, title, args in [
    ("seasonal(12)", "Seasonal", "period=12"),
    ("holt()", "Holt trend", "trend=True"),
    ("ses()", "Simple smoothing", "trend=False"),
    ("holt().with_damped(true)", "Damped trend", "damped=True"),
]:
    forecast(
        "holt_winters",
        title,
        f"auto_holt_winters(&y, AutoHoltWintersOpts::{opt})",
        f"gt.holt_winters_forecast(y, 12, {args})",
    )
for dynamic in (False, True):
    forecast(
        "theta",
        "Dynamic Theta" if dynamic else "Theta",
        ("dynamic_" if dynamic else "") + "theta(&y, ThetaOpts::new())",
        f"gt.theta_forecast(y, 12, dynamic={dynamic})",
    )
for variant in ["Classic", "Sba", "Tsb"]:
    add(
        "croston",
        variant.upper() if variant != "Classic" else variant,
        f"croston(&y, CrostonOpts::new().with_variant(CrostonVariant::{variant}))?.forecast(12)",
        f'gt.croston_forecast(y, 12, variant="{variant.lower()}")',
        axis="forecast",
        plugin=f'gp.croston_forecast("y", steps=12, variant="{variant.lower()}")',
        dataset="demand",
        source=[0, 3, 0, 0, 2, 5, 0, 0, 0, 4, 0, 1],
    )
for f in ("naive", "seasonal_naive", "drift", "historic_average"):
    seasonal = f == "seasonal_naive"
    forecast(
        "baselines",
        f.replace("_", " ").capitalize(),
        f + "(&y" + (", 12" if seasonal else "") + ")",
        f"gt.{f}_forecast(y, 12" + (", period=12" if seasonal else "") + ")",
    )
for f in ("naive", "drift", "theta"):
    forecast(
        "stl_forecast",
        "STL + " + f,
        "stl_forecast(&y, StlOpts::new(12), "
        + (" |z| theta(z, ThetaOpts::new())" if f == "theta" else f)
        + ")",
        f'gt.stl_forecast(y, 12, period=12, model="{f}")',
    )
for f, a in [("linear_regression", ""), ("ridge", ", 1.0"), ("lasso", ", 0.1")]:
    add(
        "regression",
        f.replace("_", " ").capitalize(),
        f"{f}(&y, &[&t]{a}, RegressionOpts::new())?.fitted",
        f"gt.{f}(y, t[:, None]{a}).fitted",
        setup=trend,
    )
add(
    "regression",
    "Lag regression",
    "lag_regression(&y, LagRegressionOpts::new(&[1, 2, 12]))?.forecast(12)?",
    "gt.lag_regression_forecast(y, 12, lags=[1, 2, 12]).mean",
    axis="forecast",
)
pages["clustering"] = cluster_examples.recipes(13, series, values)
other_clusters = cluster_examples.recipes(7, extra_series, values)
for item, other in zip(pages["clustering"], other_clusters):
    alternatives[id(item)] = [other]

for f in ("catch22", "catch24"):
    add(
        "catch22",
        f,
        f"{f}(&y)",
        f"gt.{f}(y)",
        module="transforms::features::catch22",
        plot=lambda d: list(d.values()),
        plugin=f'gp.{f}("y")',
        axis="feature",
    )
for f, rs, py in [
    ("mean", "", "mean"),
    ("median", "", "median"),
    ("variance", ", 1", "var"),
    ("std_dev", ", 1", "std"),
    ("quantile", ", 0.9", "quantile"),
    ("skewness", "", ""),
    ("kurtosis", "", ""),
]:
    python = f"gt.{f}(y{rs})"
    add(
        "descriptive",
        f.replace("_", " ").capitalize(),
        f"{f}(&y{rs})",
        python,
        module="stats",
    )
for f, rs, py in [
    ("mean", "", ""),
    ("sum", "", ""),
    ("max", "", ""),
    ("min", "", ""),
    ("median", "", ""),
    ("var", ", 1", ", ddof=1"),
    ("std", ", 1", ", ddof=1"),
    ("quantile", ", 0.9", ", 0.9"),
]:
    add(
        "descriptive",
        "Rolling " + f,
        f"rolling_{f}(&y, 12{rs})",
        f"gt.rolling_{f}(y, 12{rs})",
        module="stats",
        note="Each value summarizes the trailing 12 months. The first 11 positions lack a full window.",
    )
for f in ("acf", "pacf", "acovf", "acf_confint"):
    add(
        "stats",
        f.upper(),
        f"{f}(&y, 24" + (", 0.05" if f == "acf_confint" else "") + ")",
        f"gt.{f}(y, 24)",
        module="stats",
        plugin=f'gp.{f}("y", 24)',
        axis="lag",
        plot=(lambda x: x[:, 1]) if f == "acf_confint" else None,
        note="Upper bound of the 95% interval." if f == "acf_confint" else "",
    )
add(
    "stats",
    "Cross-correlation",
    "ccf(&y[12..], &y[..y.len() - 12], 12)",
    "gt.ccf(y[12:], y[:-12], 12)",
    module="stats",
    axis="lag",
)
for f, r, p in [
    ("periodogram", "1.0", ""),
    ("welch", "WelchOpts::new(64)", ", nperseg=64"),
]:
    add(
        "spectral",
        f.capitalize(),
        f"{f}(&y, {r}).power",
        f"gt.{f}(y{p}).power",
        module="stats",
        axis="frequency",
    )
add(
    "spectral",
    "Real FFT",
    "rfft(&y)",
    "gt.rfft(y)",
    plot=np.abs,
    axis="frequency",
    module="stats",
    note="Magnitude of each frequency bin.",
)
for f, arg in [
    ("dtw", ""),
    ("euclidean", ""),
    ("sbd", ""),
    ("soft_dtw", ", 1.0"),
    ("soft_dtw_divergence", ", 1.0"),
    ("lb_keogh", ", 2"),
]:
    add(
        "distances",
        f.replace("_", " "),
        f"{f}(&y[..12], &y[12..24]{arg})?",
        f"gt.{f}(y[:12], y[12:24]{arg.replace('1.0', 'gamma=1.0')})",
        module="stats",
        note="Distance between the first two calendar years, 1949 and 1950.",
    )
for f in (
    "mae",
    "rmse",
    "mse",
    "mape",
    "smape",
    "r2_score",
    "pinball_loss",
    "mase",
    "rmsse",
    "coverage",
    "winkler_score",
):
    r = p = ""
    if f in ("mase", "rmsse"):
        r = ", &y[..132], 12"
        p = ", y[:132], period=12"
    if f == "pinball_loss":
        r = p = ", 0.5"
    if f in ("coverage", "winkler_score"):
        r = ", &upper" + (", 0.05" if f == "winkler_score" else "")
        setup = (
            "let lower: Vec<_> = y[120..132].iter().map(|v| v - 50.0).collect();\nlet upper: Vec<_> = y[120..132].iter().map(|v| v + 50.0).collect();\n",
            "",
        )
        rs = "&lower"
        py = "y[120:132] - 50, y[120:132] + 50"
    else:
        setup = ("", "")
        rs = "&y[120..132]"
        py = "y[120:132]"
    # Slice the actual and predicted series inside the query, keeping the
    # longer training sample separate for scaled scores.
    pred = 'col("y").slice(120, 12)'
    pred_py = 'pl.col("y").slice(120, 12)'
    rr = pred
    pp = pred_py
    if f in ("mase", "rmsse"):
        rr += ', col("y").slice(0, 132), 12'
        pp += ', pl.col("y").slice(0, 132), period=12'
    elif f == "pinball_loss":
        rr += ", 0.5"
        pp += ", 0.5"
    elif f in ("coverage", "winkler_score"):
        rr = (
            f"{pred} - polars::prelude::lit(50.0), {pred} + polars::prelude::lit(50.0)"
            + (", 95.0" if f == "winkler_score" else "")
        )
        pp = f"{pred_py} - 50, {pred_py} + 50"
    metric_expr = f"slice(132, 12).{f}({rr})"
    metric_plugin = f'gp.{f}(pl.col("y").slice(132, 12), {pp})'
    add(
        "metrics",
        f.upper(),
        f"{f}(&y[132..], {rs}{r})",
        f"gt.{f}(y[132:], {py}{p})",
        expr=metric_expr,
        plugin=metric_plugin,
        module="metrics",
        setup=setup,
        note="Score the 1960 holdout using the corresponding months of 1959."
        + (" Bounds are ±50 thousand." if setup[0] else ""),
    )
for f in ("expanding_window_split", "sliding_window_split"):
    add(
        "cross_validation",
        f.replace("_", " ").capitalize(),
        f"{f}(y.len(), 48, 12)",
        f"gt.{f}(len(y), 48, 12)",
        plot=lambda splits: [a.stop - a.start for a, b in splits],
        axis="fold",
        module="splitters",
        note="Training observations per fold. Each test window covers one year.",
    )
add(
    "cross_validation",
    "Backtest MAE",
    "backtest(&y, cv.split_iter(y.len()), naive)?.scores(gannet::metrics::mae)",
    'gt.backtest(y, "naive", horizon=12, initial_train=48).scores("mae")',
    axis="fold",
    setup=("let cv = gannet::splitters::ExpandingWindowSplit::new(48, 12);\n", ""),
)


def test(page, f, r="", p="", field="statistic", **kw):
    add(
        page,
        f.replace("_", " ").capitalize(),
        f"{f}(&y{r})",
        f"gt.{f}(y{p})",
        module="diagnostics",
        field=field,
        plugin=f'gp.{f}("y"'
        + (
            ", lags=12"
            if f == "ljung_box"
            else ", period=12, max_d=2"
            if f == "nsdiffs"
            else ", period=12"
            if p
            else ""
        )
        + ")",
        note="Test statistic on the input series." if field else "",
        **kw,
    )


for f, r, p in [
    ("ljung_box", ", 12, 0", ", 12"),
    ("kpss", ", KpssRegression::Constant", ""),
    ("adf", ", AdfOpts::default()", ""),
    ("phillips_perron", ", PhillipsPerronOpts::default()", ""),
    ("zivot_andrews", ", ZivotAndrewsOpts::default()", ""),
]:
    test("diagnostics", f, r, p)
test("diagnostics", "ndiffs", ", 2", "", None)
test("diagnostics", "nsdiffs", ", 12, 2", ", 12, max_d=2", None)
for f in (
    "qs_test",
    "friedman_test",
    "kruskal_wallis_test",
    "canova_hansen",
    "ocsb",
    "seasonal_strength",
):
    test(
        "seasonality_tests",
        f,
        ", 12" + (", OcsbOpts::new()" if f == "ocsb" else ""),
        ", 12",
        None if f == "seasonal_strength" else "statistic",
    )
test("seasonality_tests", "detect_period", ", None", "", None)
for f, r, p in [
    ("shapiro_wilk", "", ""),
    ("jarque_bera", "", ""),
    ("lilliefors", "", ""),
    ("kolmogorov_smirnov", ", 0.0, 1.0", ""),
    ("arch_lm", ", Some(5)", ", lags=5"),
    ("white", ", &[&t]", ", t[:, None]"),
    ("breusch_pagan", ", &[&t], BreuschPaganForm::Koenker", ", t[:, None]"),
]:
    add(
        "residual_tests",
        f.replace("_", " ").capitalize(),
        f"{f}(&resid{r})",
        f"gt.{f}(resid{p})",
        module="diagnostics",
        field="statistic",
        setup=(
            trend[0]
            + "let resid = linear_regression(&y, &[&t], RegressionOpts::new())?.residuals;\n",
            trend[1] + "resid = gt.linear_regression(y, t[:, None]).residuals\n",
        ),
        note="Test statistic for the residuals from a linear time trend.",
    )
for title, r, p, field in [
    (
        "Granger F statistic",
        "granger_causality(&y, &x, 4)",
        "gt.granger_causality(y, x, 4)",
        "f_statistic",
    ),
    (
        "Engle–Granger",
        "engle_granger(&y, &[&x], EngleGrangerOpts::default())",
        "gt.engle_granger(y, x[:, None])",
        "statistic",
    ),
    (
        "Johansen rank",
        "johansen(&[&y, &x], JohansenTrend::Constant, 1).unwrap()",
        "gt.johansen(np.column_stack([y, x]))",
        "rank",
    ),
]:
    add(
        "causality",
        title,
        r,
        p,
        module="diagnostics",
        field=field,
        setup=(
            "let x: Vec<_> = y.iter().map(|v| v.ln()).collect();\n",
            "x = np.log(y)\n",
        ),
        note="Illustration using passengers and their logarithms. This cannot establish a causal relationship.",
    )
for dataset in [*CATALOG, "co2_12", "tourism"]:
    add(
        "datasets",
        dataset.replace("_", " ").capitalize(),
        "standardize(&y)",
        "gt.standardize(y)",
        dataset=dataset,
        expr="standardize()",
        plugin='gp.standardize("y")',
        note="Standardized values in sample standard deviations from the mean.",
    )
# Fitted transforms learn parameters on the first eleven years only.
for cls, args, params, fit, apply in [
    ("StandardScaler", "", "", "", ""),
    ("MinMaxScaler", "", "", "", ""),
    ("RobustScaler", "", "", "", ""),
    ("QuantileTransformer", ", OutputDistribution::Uniform", "", "", ""),
    ("BoxCox", ", 0.0", "0.0", "?", "?"),
    ("YeoJohnson", ", 0.0", "0.0", "?", ""),
    ("Differencer", ", 1", "1", "?", ""),
    ("SeasonalDifferencer", ", 12, 1", "12", "?", ""),
    ("Detrender", ", 1", "1", "?", ""),
    ("Deseasonalizer", ", 12, DecomposeMode::Additive", "12", "?", ""),
]:
    add(
        "transforms",
        "Fit " + cls,
        f"fit.transform(&y){apply}",
        "fit.transform(y)",
        setup=(
            f"let fit = {cls}::fit(&y[..132]{args}){fit};\n",
            f"fit = gt.{cls}({params}).fit(y[:132])\n",
        ),
        note="Fit on the first eleven years, then apply the fitted transform to the full series.",
    )
for f in ("box_cox", "yeo_johnson"):
    add(
        "transforms",
        "Inverse " + f,
        f"inv_{f}(&z, 0.0)?",
        f"gt.inv_{f}(z, 0.0)",
        setup=(f"let z = {f}(&y, 0.0)?.transformed;\n", f"z, _ = gt.{f}(y, 0.0)\n"),
        expr=f"{f}(0.0).inv_{f}(0.0)",
        plugin=f'gp.inv_{f}(gp.{f}("y", 0.0), 0.0)',
        note="Transform with λ = 0 and invert the result to recover the original values.",
    )
add(
    "seasonality_tests",
    "Candidate periods",
    "find_periods(&y, None)",
    "gt.find_periods(y)",
    plot=lambda z: z[0].period,
    module="diagnostics",
    plugin='gp.find_periods("y")',
    note="Length of the strongest candidate cycle, in months.",
)
add(
    "baselines",
    "Fit and forecast",
    "naive(&y)?.forecast(12)",
    'gt.fit(y, "naive").forecast(12).mean',
    axis="forecast",
)
add(
    "baselines",
    "Forecast in one call",
    "drift(&y)?.forecast(12)",
    'gt.forecast(y, 12, "drift").mean',
    axis="forecast",
)
add(
    "regression",
    "Fit lag regression",
    "lag_regression(&y, LagRegressionOpts::new(&[12]))?.forecast(12)?",
    "gt.lag_regression(y, lags=[12]).forecast(12).mean",
    axis="forecast",
)
for title, r, p in [
    (
        "Lag matrix",
        "lag_matrix(&y, &[1, 12])?.columns[1].clone()",
        "gt.lag_matrix(y, [1, 12]).lags[:, 1]",
    ),
    ("Time index", "linear_trend(y.len(), 0)", "gt.linear_trend(len(y))"),
    (
        "Seasonal indicators",
        "seasonal_dummies(y.len(), 12, 0)[0].clone()",
        "gt.seasonal_dummies(len(y), 12)[:, 0]",
    ),
    (
        "Fourier terms",
        "fourier_terms(y.len(), 12.0, 2, 0)[0].clone()",
        "gt.fourier_terms(len(y), 12, 2)[:, 0]",
    ),
]:
    add("regression", title, r, p, module="transforms::features")
years = ("let years: Vec<_> = y.chunks(12).collect();\n", "years = y.reshape(-1, 12)\n")
add(
    "catch22",
    "Batch by year",
    "catch22_batch(&years)",
    "gt.catch22_batch(years)",
    module="transforms::features::catch22",
    setup=years,
    axis="year",
    plot=lambda x: x[:, 0],
    note="The first catch22 feature for each year, using five histogram bins.",
)
for title, r, p in [
    (
        "Pairwise distances",
        "pairwise_distances(&years, Metric::dtw())?",
        'gt.pairwise_distances(years, metric="dtw")',
    ),
    (
        "Cross distances",
        "cross_distances(&years[..1], &years, Metric::dtw())?",
        'gt.cross_distances(years[:1], years, metric="dtw")',
    ),
]:
    add(
        "distances",
        title,
        r,
        p,
        module="stats",
        setup=years,
        axis="year",
        plot=lambda d: d[0],
        note="The first row compares 1949 to every year using DTW.",
    )
add(
    "distances",
    "Alignment path",
    "dtw_path(&y[..12], &y[12..24], None)?",
    "gt.dtw_path(y[:12], y[12:24])",
    module="stats",
    plot=lambda x: x[1][:, 1],
    axis="step",
    note="The path shows the zero-based index in 1950 at each alignment step.",
)
add(
    "distances",
    "Best shift",
    "sbd_with_shift(&y[..12], &y[12..24])?",
    "gt.sbd_with_shift(y[:12], y[12:24])",
    module="stats",
    plot=lambda x: x[1],
    note="Shift in months that best aligns the first two years.",
)

for title, rs, py in [
    ("LOESS", "loess(&array, 0.3, 1)", "ga.loess(array, 0.3)"),
    (
        "STL trend",
        "stl(&array, StlOpts::new(12))",
        "ga.stl(array, 12).column('trend')",
    ),
    ("Standardize", "standardize(&array)", "ga.standardize(array)"),
]:
    add(
        "arrow",
        title,
        "gannet::arrow_compat::" + rs + "?",
        py,
        setup=(
            "let array = arrow::array::Float64Array::from(y);\n",
            "import gannet_ts.arrow as ga\nimport pyarrow as pa\narray = pa.array(y)\n",
        ),
        plot=np.asarray,
        note="Apply the native Arrow adapter to one series.",
    )

add(
    "datasets",
    "Cylinder, bell and funnel",
    "standardize(&y)",
    "gt.standardize(y)",
    dataset="cbf",
    source=gd.cbf(1, seed=7).x[0],
    expr="standardize()",
    plugin='gp.standardize("y")',
    note="Standardize the first cylinder series generated with seed 7.",
)
add(
    "smoothing",
    "LOESS at one point",
    "loess_at(&y, 24.0, 0.3, 1)?",
    "gt.loess_at(y, 24.0, 0.3)",
    note="Smoothed value at index 24.",
)
add(
    "spectral",
    "Inverse FFT",
    "irfft(&rfft(&y), y.len())",
    "gt.irfft(gt.rfft(y), n=len(y))",
    module="stats",
    note="Reconstruct the input from its frequency spectrum.",
)
add(
    "spectral",
    "Frequency bins",
    "rfftfreq(y.len(), 1.0)",
    "gt.rfftfreq(len(y))",
    axis="bin",
    module="stats",
    note="Frequency in cycles per observation for each real FFT bin.",
)
forecast(
    "holt_winters",
    "Fixed smoothing weights",
    "holt_winters(&y, HoltWintersOpts::new(0.4).with_beta(0.1))",
    "gt.holt_winters_forecast(y, 12, alpha=0.4, beta=0.1)",
)
add(
    "regression",
    "Lags with a predictor",
    "lag_regression_with_predictors(&y, &[&t], LagRegressionOpts::new(&[1, 12]))?.forecast_with_predictors(&[&future])?",
    "gt.lag_regression_forecast(y, lags=[1, 12], predictors=t[:, None],\n    future_predictors=future[:, None]).mean",
    setup=(
        trend[0] + "let future: Vec<f64> = (144..156).map(|i| i as f64).collect();\n",
        trend[1] + "future = np.arange(144, 156)\n",
    ),
    axis="forecast",
)
for label, candidates, fit, search in [
    (
        "Compare baselines",
        "[false, true]",
        "if *trend { drift(train) } else { naive(train) }",
        'gt.compare_models(y, ["naive", "drift"]',
    ),
    (
        "Search seasonal periods",
        "[6, 12]",
        "seasonal_naive(train, *trend)",
        'gt.grid_search(y, "seasonal_naive", {"period": [6, 12]}',
    ),
]:
    add(
        "cross_validation",
        label,
        "search.best.forecast(12)",
        "search.forecast(12).mean",
        setup=(
            "let folds = gannet::splitters::ExpandingWindowSplit::new(48, 12).split(y.len());\n"
            f"let search = compare_models(&y, &folds, &{candidates},\n"
            f"    |trend, train| {fit}.map_err(|e| e.to_string()),\n"
            "    |_, f| Ok(vec![gannet::metrics::mae(&f.actual, &f.forecast)]), false)?;\n",
            f'search = {search},\n    horizon=12, initial_train=48, metrics=["mae"])\n',
        ),
        module="models::workflow",
        axis="forecast",
        note="Select by mean absolute error across expanding windows, then refit on all observations.",
    )

forecast(
    "holt_winters",
    "Automatic ETS",
    "auto_ets(&y, 12)",
    "gt.auto_ets_forecast(y, 12, period=12)",
)
for method, strategy in [("direct", "Direct"), ("multi_output", "MultiOutput")]:
    forecast(
        "regression",
        method.replace("_", " ").capitalize() + " forecast",
        f"multi_step(&y, &[1, 12], 12, Strategy::{strategy}, 0.0)",
        f"gt.{method}_forecast(y, 12, lags=[1, 12])",
    )
add(
    "diagnostics",
    "Anomaly scores",
    "anomaly_scores(&y, AnomalyMethod::Mad)?",
    'gt.anomaly_scores(y, method="mad")',
    plugin='gp.anomaly_scores("y", method="mad")',
)
add(
    "diagnostics",
    "Anomaly flags",
    "detect_anomalies(&y, AnomalyMethod::Mad, 2.0)?.into_iter().map(u8::from).collect::<Vec<_>>()",
    'gt.detect_anomalies(y, method="mad", threshold=2.0).astype(int)',
    plugin='gp.detect_anomalies("y", method="mad", threshold=2.0).cast(pl.Int64)',
)
add(
    "diagnostics",
    "Change points",
    "change_points(&y, ChangeMethod::Pelt, 50000.0, 2)?",
    "gt.change_points(y, penalty=50000.0)",
    plugin='gp.change_points("y", penalty=50000.0)',
    note="Each value is the index of a change in the mean.",
)
for page, keys in {
    "introduction": [("stl", 0), ("baselines", 1), ("smoothing", 0), ("transforms", 0)],
    "installation": [("transforms", 2), ("smoothing", 0)],
    "polars": [
        ("transforms", 0),
        ("smoothing", 0),
        ("stl", 0),
        ("arima", 0),
        ("metrics", 0),
    ],
    "parity": [("seasonal_decompose", 1), ("stl", 0), ("smoothing", 0)],
    "benchmarks": [("smoothing", 0), ("stats", 0), ("catch22", 0)],
}.items():
    pages[page] = [pages[name][n] for name, n in keys]

if errors:
    for error in errors:
        print(error)
inline = build_inline(pages, programs)


def timed_example(name, n, span, note):
    simulated = name == "irregular_sampling"
    args = "120, 7" if simulated else ""
    data = getattr(gd, name)(120, 7) if simulated else getattr(gd, name)()
    loader = f"{name}({args})"
    rust = f"""    let d = gannet::datasets::{loader}{'?' if simulated else ''};
    let t = &d.timestamps[..{n}];
    let y = &d.values[..{n}];"""
    python = f"""import gannet_ts.datasets as gd

d = gd.{loader}
t = d.timestamps[:{n}]
y = d.values[:{n}]"""
    code = [
        f"""fn main() -> Result<(), Box<dyn std::error::Error>> {{
{rust}
    let fit = gannet::loess_timed(y, t, {span}, 1)?;
    println!("{{fit:?}}");
    Ok(())
}}""",
        f"""use gannet::polars_compat::analysis::loess_timed;
use polars::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {{
{rust}
    let df = df!("t" => t, "y" => y)?;
    let out = df.lazy()
        .select([loess_timed(col("y"), col("t"), {span}, 1).alias("fit")])
        .collect()?;
    let fit: Vec<_> = out.column("fit")?.f64()?.into_no_null_iter().collect();
    println!("{{fit:?}}");
    Ok(())
}}""",
        f"""import gannet_ts as gt
{python}
fit = gt.loess(y, {span}, timestamps=t)
print(fit.tolist())""",
        f"""import polars as pl
import gannet_ts.polars as gp
{python}
df = pl.DataFrame({{"t": t, "y": y}})
fit = df.select(gp.loess("y", {span}, timestamps="t"))
print(fit.to_series().to_list())""",
    ]
    y, t = data.values[:n], data.timestamps[:n]
    series[name] = values(y)
    return dict(
        label="LOESS · elapsed time",
        data=name,
        code=code,
        times=values(t),
        out=values(gt.loess(y, span, timestamps=t)),
        note=f"{note} Local linear fit using {span:.0%} of observations.",
    )


timed = [
    timed_example(
        "old_faithful",
        272,
        0.12,
        "Time starts at the first eruption. Each wait sets the next horizontal gap.",
    ),
    timed_example(
        "co2_observed",
        120,
        0.06,
        "The first 120 readings skip months 61 to 63. The line connects observations across the gap.",
    ),
    timed_example(
        "bike_sharing_hourly",
        168,
        0.06,
        "First 168 recorded hours. Missing hours have no input row.",
    ),
    timed_example(
        "online_retail",
        120,
        0.15,
        "First 120 active minutes. Purchases sharing a minute are summed.",
    ),
    timed_example(
        "irregular_sampling",
        120,
        0.09,
        "Seed 7. Compare against the noise-free sine wave in d.truth.",
    ),
]
pages["smoothing"].append(timed[0])
alternatives[id(timed[0])] = timed[1:]
for item in timed:
    extra_series[item["data"]] = series[item["data"]]
    preview = item | {"label": "Timed LOESS · " + item["data"].replace("_", " ")}
    pages["datasets"].append(preview)
    alternatives[id(preview)] = []


for chapter, items in pages.items():
    for item in items:
        complete(item["code"], chapter, item["label"], pending)
for chapter, entries in inline.items():
    for tag, code in entries.items():
        complete(code, chapter, tag, pending)


def explain_order(source, rust):
    """Name the three nonseasonal settings in each standalone ARIMA program."""
    pattern = (
        r"ArimaOpts::(new|seasonal)\((\d+), *(\d+), *(\d+)"
        if rust
        else r"\border=\((\d+), *(\d+), *(\d+)\)"
    )
    match = re.search(pattern, source)
    if not match:
        return source
    values = match.groups()[-3:]
    names = ("p", "d", "q")
    labels = ("autoregressive lags", "differences", "moving-average lags")
    if rust:
        definitions = "".join(
            f"    let {name} = {value}; // {label}\n"
            for name, value, label in zip(names, values, labels)
        )
        source = source.replace(match[0], f"ArimaOpts::{match[1]}(p, d, q")
        return source.replace("Error>> {\n", "Error>> {\n" + definitions)
    definitions = "".join(
        f"{name} = {value}  # {label}\n"
        for name, value, label in zip(names, values, labels)
    )
    source = source.replace(match[0], "order=(p, d, q)")
    imports = re.match(r"(?:import [^\n]+\n+)+", source)
    assert imports
    return (
        source[: imports.end()].rstrip()
        + "\n\n"
        + definitions
        + "\n"
        + source[imports.end() :]
    )


groups = [item["code"] for recipes in pages.values() for item in recipes] + [
    code for entries in inline.values() for code in entries.values()
]
for options in alternatives.values():
    groups.extend(item["code"] for item in options)
for group in groups:
    for i, source in enumerate(group):
        group[i] = explain_order(source, i < 2)


if "--check-rust" in sys.argv:
    for group in groups:
        for snippet in group[:2]:
            rust_checks.append(
                snippet.replace("fn main()", f"#[test]\nfn case_{len(rust_checks)}()")
            )
    import subprocess
    import tempfile

    with tempfile.NamedTemporaryFile(
        mode="w", dir=ROOT.parent / "tests", prefix="guide_", suffix=".rs"
    ) as check:
        check.write(
            "#![allow(unused_imports)]\n"
            + "\n".join(
                f"mod example_{i} {{\n{s}\n}}" for i, s in enumerate(rust_checks)
            )
        )
        check.flush()
        subprocess.run(
            [
                "cargo",
                "test",
                "--all-features",
                "--test",
                Path(check.name).stem,
                "--message-format=short",
            ],
            cwd=ROOT.parent,
            check=True,
        )
if errors:
    sys.exit(1)
assert set(pages) | {"changelog"} == set(
    json.loads((ROOT / "chapters.json").read_text())
)
# A newly exported function needs an example before the catalog can be refreshed.
calls = {fn for fn in gt.__all__ if fn[0].islower() and callable(getattr(gt, fn))}
shown = {
    fn
    for recipes in pages.values()
    for recipe in recipes
    for fn in re.findall(r"gt\.(\w+)\(", recipe["code"][2])
}
shown.update(
    fn
    for entries in inline.values()
    for code in entries.values()
    for fn in re.findall(r"gt\.(\w+)\(", code[2])
)
assert not calls - shown, sorted(calls - shown)
variants = {}
for chapter, recipes in pages.items():
    by_dataset = variants[chapter] = {}
    for recipe in recipes:
        for variant in alternatives[id(recipe)]:
            by_dataset.setdefault(variant["data"], []).append(variant)
(ROOT / "variants.json").write_text(
    json.dumps(
        dict(
            pages=variants,
            series=extra_series,
            smoothing=smoothing_controls.generate(
                pages["smoothing"], alternatives, values
            ),
        ),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    + "\n"
)
data = json.dumps(
    dict(pages=pages, series=series, inline=inline),
    ensure_ascii=False,
    allow_nan=False,
    separators=(",", ":"),
)
(ROOT / "theme/examples.js").write_text(
    "// Generated by book/examples.py\nconst guideExamples = " + data + ";\n"
)
print(
    len(pages),
    "chapters,",
    sum(map(len, pages.values())),
    "charts,",
    sum(map(len, inline.values())),
    "inline",
)
