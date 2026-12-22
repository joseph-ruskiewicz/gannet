"""Generate the transform explorer. Only refresh() needs the Python bindings."""

import json
from pathlib import Path
import re
from textwrap import indent
from dataset_examples import RUST, PYTHON, polars_program
from rust_imports import explicit_imports

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "transform_outputs.json"
PERIODS = [*range(1, 25), 26, 28, 30, 48, 52, 96, 168, 365]
PERCENTILES = [0, 5, 10, 20, 25, 40, 50, 60, 75, 80, 90, 95, 100]
POWER = {
    "Box–Cox": "box_cox",
    "Fit BoxCox": "box_cox",
    "Inverse box_cox": "box_cox",
    "Yeo–Johnson": "yeo_johnson",
    "Fit YeoJohnson": "yeo_johnson",
    "Inverse yeo_johnson": "yeo_johnson",
}


def controls(label, period):
    def field(key, title, options, default, kind="select", **kwargs):
        return dict(
            key=key, title=title, options=options, default=default, kind=kind, **kwargs
        )

    cycle = field("period", "Period (observations)", PERIODS, period)
    order = field("order", "Difference order", [0, 1, 2, 3], 1, "step")
    distribution = field(
        "output", "Output distribution", ["uniform", "normal"], "uniform", "toggle"
    )
    if label in POWER:
        methods = ["fixed", "mle", "pearsonr", "guerrero"]
        return [
            field("estimator", "Choose λ", methods, "fixed"),
            field(
                "lambda",
                "Lambda (λ)",
                [v / 10 for v in range(-20, 21)],
                0,
                "range",
                when="fixed",
            ),
            *([dict(cycle, when="guerrero")] if POWER[label] == "box_cox" else []),
        ]
    if label in ("First difference", "Fit Differencer"):
        return [order]
    if label in ("Seasonal difference", "Fit SeasonalDifferencer"):
        return [cycle, order]
    if label in ("Detrend", "Fit Detrender"):
        return [field("degree", "Polynomial degree", list(range(6)), 1, "range")]
    if label in ("Deseasonalize", "Fit Deseasonalizer"):
        return [
            cycle,
            field(
                "mode",
                "Seasonal model",
                ["additive", "multiplicative"],
                "additive",
                "toggle",
            ),
        ]
    if label == "Quantile transform":
        return [distribution]
    if label == "Fit QuantileTransformer":
        return [
            distribution,
            field(
                "quantiles",
                "Quantile landmarks",
                [2, 3, 5, 10, 20, 25, 50, 100, 200, 500, 1000],
                1000,
                "range",
            ),
        ]
    if label == "Fit RobustScaler":
        return [
            field("lower", "Lower percentile", PERCENTILES, 25, "range"),
            field("upper", "Upper percentile", PERCENTILES, 75, "range"),
        ]
    return []


def combinations(fields, params=None):
    if not fields:
        yield params
        return
    params = params or {}
    field, *rest = fields
    if "when" in field and field["when"] != params["estimator"]:
        yield from combinations(rest, params)
    else:
        for value in field["options"]:
            yield from combinations(rest, {**params, field["key"]: value})


def explain_invalid(p, y, fitted):
    n = len(y) - (12 if fitted else 0)
    period = p.get("period", 1)
    if p.get("estimator") == "guerrero" and "period" not in p:
        return "Gannet supports Guerrero estimation only for Box–Cox. It compares variation across blocks of positive values. For Yeo–Johnson, choose maximum likelihood, Pearson correlation or a fixed λ."
    if "lower" in p and p["lower"] >= p["upper"]:
        return "The lower percentile must be smaller than the upper percentile. Equal limits give a zero-width range. Try 25 and 75."
    if "order" in p:
        lost = p["order"] * period
        if lost >= len(y) or lost > n:
            return f"Each difference removes {period} observations. Order {p['order']} needs {lost} previous observations, leaving too little data here. Reduce the period or order."
    if "mode" in p or p.get("estimator") == "guerrero":
        if period < 2:
            return "A period of 1 has no distinct seasonal positions. Choose a period of at least 2."
        if 2 * period > n:
            return f"Two full cycles need {period * 2} observations. Only {n} are available for fitting. Choose a period of {n // 2} or less."
    if p.get("mode") == "multiplicative" and min(y[:n]) <= 0:
        return "Multiplicative adjustment divides by seasonal factors and requires strictly positive training values. This series includes zeros or negatives. Use additive adjustment instead."


def programs(label, p, rust_source, py_source, n):
    """Keep all four programs on the same parameters and training boundary."""
    fitted = label.startswith("Fit ")
    inverse = label.startswith("Inverse ")
    cls = label[4:]
    train = n - 12
    period = p.get("period", 1)
    rs = py = ""
    skip = 0
    custom_fit = False
    if label in POWER:
        fn = POWER[label]
        method = p["estimator"]
        arg = {
            "fixed": f"Lambda::Fixed({p.get('lambda', 0.0)})",
            "mle": "Lambda::Mle",
            "pearsonr": "Lambda::Pearsonr",
            "guerrero": f"Lambda::Guerrero {{ period: {period} }}",
        }[method]
        param = str(p["lambda"]) if method == "fixed" else repr(method)
        if method == "guerrero":
            param += f", period={period}"
        variant = f"{cls}({arg})"
        if inverse:
            rs = f"let power = {fn}(&y, {arg})?;\nlet result = inv_{fn}(&power.transformed, power.lambda)?;"
            py = f"z, lam = gt.{fn}(y, {param})\nresult = gt.inv_{fn}(z, lam)"
        elif not fitted:
            rs = f"let result = {fn}(&y, {arg})?.transformed;"
            py = f"result, lam = gt.{fn}(y, {param})"
    elif "order" in p:
        d = p["order"]
        seasonal = "period" in p
        fn = "seasonal_difference" if seasonal else "difference"
        arg = f"{period}, {d}" if seasonal else str(d)
        param = arg
        skip = period * d
        variant = None
    elif "degree" in p:
        fn = "detrend"
        arg = param = str(p["degree"])
        variant = f"Detrend({arg})"
    elif "mode" in p:
        fn = "deseasonalize"
        arg = f"{period}, DecomposeMode::{p['mode'].capitalize()}"
        param = f"{period}, mode={p['mode']!r}"
        variant = f"Deseasonalize({arg})"
    elif "output" in p:
        fn = "quantile_transform"
        arg = f"OutputDistribution::{p['output'].capitalize()}"
        param = f"output={p['output']!r}"
        if fitted:
            custom_fit = "fit_with_quantiles"
            arg += f", {p['quantiles']}"
            param += f", n_quantiles={p['quantiles']}"
    else:
        custom_fit = "fit_with_range"
        arg = f"{p['lower']/100}, {p['upper']/100}"
        param = f"quantile_range=({arg})"

    if fitted:
        check = "" if custom_fit else "?"
        apply = "?" if cls == "BoxCox" else ""
        rs = f"let fit = {cls}::{custom_fit or 'fit'}(&y[..{train}], {arg}){check};\nlet result = fit.transform(&y){apply};"
        py = f"fit = gt.{cls}({param}).fit(y[:{train}])\nresult = fit.transform(y)"
    elif not rs:
        check = "" if fn in ("difference", "quantile_transform") else "?"
        rs = f"let result = {fn}(&y, {arg}){check};"
        py = f"result = gt.{fn}(y, {param})"

    def rust(body, imports=""):
        return explicit_imports(
            imports
            + "\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n"
            + indent(
                f'let y = {rust_source};\n{body}\nprintln!("{{result:?}}");\nOk(())',
                "    ",
            )
            + "\n}"
        )

    def python(body, imports=""):
        return f"import gannet_ts.datasets as gd\n{imports}\ny = {py_source}\n{body}\nprint(result.tolist())"

    imports = "use polars::prelude::{df, col, IntoLazy, NamedFrom, Series};\n"
    py_imports = "import polars as pl\n"
    df = 'let df = df!("y" => y)?;'
    frame = 'df = pl.DataFrame({"y": y})\n'
    if re.fullmatch(RUST, rust_source):
        df = "let df = y.to_polars()?;"
    if re.fullmatch(rf"{PYTHON}(?:\[:\d+\])?", py_source):
        frame = "df = y.to_polars()\n"
    if custom_fit:
        # The native Polars expressions use fixed quartiles and landmark counts.
        # Fit the configurable scaler on the training portion of the column.
        op = (
            'gannet::polars_compat::analysis::map(col("y"), |y| {\n'
            + indent(rs + "\nOk(result)", "    ")
            + "\n})"
        )
        py_imports += "import gannet_ts as gt\n"
        polars = (
            frame
            + 'y = df["y"].to_numpy()\n'
            + py
            + '\nresult = df.with_columns(scaled=pl.Series(result))["scaled"].to_numpy()'
        )
    else:
        imports += "use gannet::polars_compat::GannetExpr;\n"
        py_imports += "import gannet_ts.polars as gp\n"
        op = f'col("y").{fn}({arg})'
        if inverse:
            df = f"let lambda = {fn}(&y, {arg})?.lambda;\n" + df
            op = f'col("y").{fn}(lambda).inv_{fn}(lambda)'
            py_imports += "import gannet_ts as gt\n"
            frame = f'z, lam = gt.{fn}(y, {param})\ndf = pl.DataFrame({{"z": z}})\n'
            expr = f'gp.inv_{fn}("z", lam)'
        else:
            if fitted and variant:
                imports += "use gannet::polars_compat::Transform;\n"
                df = f'let train: Vec<_> = (0..y.len()).map(|i| i < {train}).collect();\nlet df = df!("y" => y, "train" => train)?;'
                op = f'col("y").transform_on(Transform::{variant}, col("train"))'
                if re.fullmatch(RUST, rust_source):
                    df = df.replace('=> y, "train"', '=> y.values, "train"')
                param += f", train=pl.int_range(pl.len()) < {train}"
            expr = f'gp.{fn}("y", {param})'
        if skip:
            expr += f".slice({skip})"
        polars = frame + f"result = df.select({expr}).to_series().to_numpy()"
    trim = f".skip({skip})" if skip else ""
    rs_pl = f"""{df}
let op = {op};
let out = df.lazy().select([op.alias("value")]).collect()?;
let result: Vec<_> = out.column("value")?.f64()?.iter(){trim}
    .map(|v| v.unwrap_or(f64::NAN)).collect();"""
    if "pl." not in polars:
        py_imports = py_imports.replace("import polars as pl\n", "")
    return [
        rust(rs),
        rust(rs_pl, imports),
        python(py, "import gannet_ts as gt\n"),
        polars_program(python(polars, py_imports)),
    ]


def sources(item):
    rs, _, py, _ = item["code"]
    rust = rs.split("    let y = ", 1)[1].split(";\n    let ", 1)[0]
    return rust.replace("\n    ", "\n"), re.search(r"^y = (.+)$", py, re.M)[1]


def catalog(data, variants):
    datasets = {
        **variants["pages"]["transforms"],
        "air_passengers": data["pages"]["transforms"],
    }
    series = variants["series"] | data["series"]
    for name, items in datasets.items():
        if not any(r["label"] == "Seasonal difference" for r in items):
            continue
        y = series[name]
        period = len(y) - len(
            next(r["out"] for r in items if r["label"] == "Seasonal difference")
        )
        for item in items:
            fields = controls(item["label"], period)
            if fields:
                yield name, item, y, fields


def refresh():
    import numpy as np

    data = json.loads(
        (ROOT / "theme/examples.js")
        .read_text()
        .split("const guideExamples = ")[1]
        .rstrip(";\n")
    )
    variants = json.loads((ROOT / "variants.json").read_text())
    outputs = {}
    index = {}

    def store(vector):
        key = tuple(float(f"{v:.9g}") for v in vector)
        if key not in index:
            index[key] = len(vectors)
            vectors.append(key)
        return index[key]

    for name, item, y, fields in catalog(data, variants):
        label = item["label"]
        source = sources(item)
        if name not in outputs:
            index.clear()
            vectors = []
            outputs[name] = {"vectors": vectors, "steps": {}}
        dest = outputs[name]["steps"][label] = []
        for p in combinations(fields):
            error = explain_invalid(p, y, label.startswith("Fit "))
            if error:
                dest.append({"params": p, "error": error})
                continue
            code = programs(label, p, *source, len(y))
            results = []
            env = {"print": results.append}
            try:
                exec(code[2], env)
                exec(code[3], {"print": results.append})
                np.testing.assert_allclose(
                    *results, rtol=1e-7 if "z" in env else 1e-8, atol=1e-9
                )
                assert np.isfinite(results[0]).all()
            except Exception:
                print(name, label, p, code[2], code[3], flush=True)
                raise
            record = {"params": p, "out": store(results[0])}
            if label in POWER:
                record["lambda"] = float(
                    env["fit"].lmbda if "fit" in env else env["lam"]
                )
            if "z" in env:
                record["before"] = store(env["z"])
            dest.append(record)
        print(name, label, len(dest), flush=True)
    OUTPUTS.write_text(
        json.dumps(outputs, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )


def note(label, p, result, n):
    prefix = ""
    if label.startswith("Fit "):
        n -= 12
        prefix = f"Fit on the first {n} observations, then apply to the full series. "
    if label in POWER:
        method = p["estimator"]
        info = {
            "fixed": "A fixed λ applies the same power regardless of the data.",
            "mle": "Maximum likelihood chooses λ to fit a normal distribution.",
            "pearsonr": "Pearson correlation chooses λ to straighten the normal probability plot.",
            "guerrero": "Guerrero chooses λ to stabilize variation across seasonal blocks.",
        }[method]
        if method == "fixed" and p["lambda"] == 0 and POWER[label] == "box_cox":
            info = "At λ = 0, Box–Cox takes the natural logarithm."
        if method == "fixed" and p["lambda"] == 1:
            info = "At λ = 1, " + (
                "Box–Cox subtracts one."
                if POWER[label] == "box_cox"
                else "Yeo–Johnson leaves the values unchanged."
            )
        if "before" in result:
            info += " The inverse uses the same λ to recover the original values, subject to rounding."
        return prefix + f"λ = {result['lambda']:.6g}. " + info
    if "order" in p:
        lost = p["order"] * p.get("period", 1)
        if not lost:
            return prefix + "Order zero leaves the series unchanged."
        lag = p.get("period", 1)
        previous = "the previous value" if lag == 1 else f"the value {lag} steps back"
        missing = "observation has" if lost == 1 else "observations have"
        return (
            prefix
            + f"Each pass subtracts {previous}. The first {'' if lost == 1 else str(lost)+' '}{missing} no result."
        )
    if "degree" in p:
        return (
            prefix
            + "Subtract the fitted polynomial. Degree zero removes the mean and degree one removes a straight line. Higher degrees can follow more bends."
        )
    if "mode" in p:
        return prefix + (
            "Subtract the same seasonal offsets each cycle."
            if p["mode"] == "additive"
            else "Divide by seasonal factors when seasonal swings grow with the level."
        )
    if "output" in p:
        if p.get("quantiles", 0) > n:
            prefix += f"The training set limits the number of landmarks to {n}. "
        return prefix + (
            "Map ranks to probabilities between 0 and 1."
            if p["output"] == "uniform"
            else "Map ranks to normal quantiles, spreading out the tails."
        )
    return (
        prefix
        + "Subtract the median and divide by the distance between the selected percentiles. A wider range usually shrinks the scaled values."
    )


def payloads(data, variants):
    outputs = json.loads(OUTPUTS.read_text())
    for name, item, y, fields in catalog(data, variants):
        label = item["label"]
        vectors = outputs[name]["vectors"]
        results = outputs[name]["steps"][label]
        params = list(combinations(fields))
        assert len(params) == len(results)
        source = sources(item)
        rows, settings = [], []
        for p, result in zip(params, results):
            assert p == result["params"], "Regenerate the transform outputs"
            if "error" in result:
                settings.append(dict(params=p, error=result["error"]))
                continue
            settings.append(dict(params=p, index=len(rows)))
            row = dict(
                data=name,
                label=label,
                code=programs(label, p, *source, len(y)),
                out=vectors[result["out"]],
                note=note(label, p, result, len(y)),
            )
            if "period" in p and name in {"nile", "lynx", "sunspots"}:
                row["note"] += (
                    " This cycle is exploratory. Annual data have no fixed seasonal period."
                )
            if "before" in result:
                row.update(
                    before=vectors[result["before"]], predictor="Recovered series"
                )
            if "order" in p:
                row["predictor"] = (
                    "Difference" if label == "First difference" else label
                ) + f" · order {p['order']}"
            rows.append(row)
        yield name, label, rows, dict(fields=fields, settings=settings)


if __name__ == "__main__":
    refresh()
