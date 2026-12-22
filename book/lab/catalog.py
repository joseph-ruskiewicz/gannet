"""Produce per-chapter metadata for the interactive guide. Standard library only."""

import hashlib
import json
import re
from textwrap import indent
from .recipes import recipes
from dataset_examples import RUST
from rust_imports import explicit_imports, import_lines

CHAPTERS = {key.split("/")[0] for key in recipes}


def sources(data, variants):
    result = {}
    for chapter in ["stl", "baselines", "croston", "causality"]:
        for group in [data["pages"][chapter], *variants["pages"][chapter].values()]:
            r = group[0]
            rust, _, py, _ = r["code"]
            rs = (
                rust.split("    let y = ")[1]
                .split(";\n    let ", 1)[0]
                .replace("\n    ", "\n")
            )
            src = result.setdefault(
                r["data"], dict(rs=rs, py=re.search(r"^y = (.*)", py, re.M)[1])
            )
            regular = re.fullmatch(rf"({RUST})(?:\[\.\.(\d+)\]\.to_vec\(\))?", rs)
            if regular:
                size = regular[2]
                # Exploratory cycles on yearly and gasoline data are explicit choices.
                src["fixedPeriod"] = r["data"] not in ("sunspots","lynx","nile","gasoline")
                src["rsFrame"] = (
                    regular[1]
                    + ".to_polars()?"
                    + (f".slice(0, {size})" if size else "")
                )
                src["pyFrame"] = (
                    src["py"].split("[")[0]
                    + ".to_polars()"
                    + (f".head({size})" if size else "")
                )
            if chapter == "causality":
                src.update(
                    xrs=re.search(r"let x: Vec<f64> = (.*);", rust)[1],
                    xpy=re.search("^x = (.*)", py, re.M)[1],
                )
            if chapter == "stl":
                src["period"] = int(re.search(r"gt.stl\(y, (\d+)", py)[1])
                src["short"], src["long"] = map(
                    int,
                    re.search(
                        r"gt.mstl\(y, \[(\d+), (\d+)\]", group[-1]["code"][2]
                    ).groups(),
                )
    result["elecdemand_14"]["period"] = 48
    return result


def engine_id(inputs):
    """Choice order matters because the worker receives numeric indices."""
    raw = json.dumps([inputs, recipes], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def templates(r, page, label):
    """Use native expressions where they return the plotted values and bounds."""
    rs = r["rs"]
    py = r["py"]
    interval = r.get("forecast")
    signals = r.get("cluster")
    partition = label in ("kmedoids", "kmeans", "kshape")
    decomp = page in ("stl", "seasonal_decompose")
    direct = page in ("descriptive", "spectral") or label in ("ACF", "PACF", "ACOVF")
    setup = "$source" + ("$signals" if signals else "")
    print_rs = (
        'println!("{:?}", (&result.mean, &result.lower, &result.upper));'
        if interval
        else 'println!("{result:?}");'
    )

    def rust(header, operation):
        body = indent(setup + "\n" + operation + "\n" + print_rs + "\nOk(())", "    ")
        # Include the symbols in choice literals, even when the body has a placeholder.
        # Choices that switch functions supply their own imports at selection time.
        literals = []
        for field in r["fields"]:
            if field["typ"] == "choice" and "$" + field["key"] in body:
                options = list(field["literals"].values())
                if len({import_lines(value[0]) for value in options}) == 1:
                    literals.append(options[0][0])
        return explicit_imports(
            header
            + "\nfn main() -> Result<(), Box<dyn std::error::Error>> {\n"
            + body
            + "\n}",
            ", ".join(literals),
        )

    native = rust("", rs)
    header = "use polars::prelude::{df, NamedFrom, Series};\n"
    frame = ""
    if decomp or direct:
        header += "use polars::prelude::{col, IntoLazy};\n"
        if decomp:
            header += "use gannet::polars_compat::GannetExpr;\n"
            args, expr = rs.split("let result = ")
            fn = expr.split("(")[0]
            part = expr.split("?.")[1][:-1]
            op = args + f'let op = col("y").{fn}(opts);'
            access = f'.struct_()?.field_by_name("{part}")?'
        else:
            header += "use gannet::polars_compat::analysis as ga;\n"
            op = (
                rs.replace("let result = ", "let op = ga::")
                .replace("(&y,", '(col("y"),')
                .replace("(y.len(),", '(col("y"),')
                .replace(".power;", ";")
            )
            access = ""
        operation = (
            frame
            + op
            + """
let out = df.lazy().select([op.alias("result")]).collect()?;
let result: Vec<_> = out.column("result")?"""
            + access
            + """.f64()?.iter()
    .map(|v| v.unwrap_or(f64::NAN)).collect();"""
        )
    elif signals:
        operation = """let rows: Vec<_> = signals.iter().map(|x| Series::new("signal".into(), x)).collect();
let column = Series::new("signals".into(), rows);
"""
        if partition:
            operation += rs.replace(
                label + "(&signals,", f"gannet::polars_compat::{label}_series(&column,"
            )
        else:
            operation += (
                """let list = column.list()?;
let signals: Vec<Vec<f64>> = (0..list.len()).filter_map(|i| list.get_as_series(i))
    .map(|row| Ok(row.f64()?.into_no_null_iter().collect()))
    .collect::<polars::prelude::PolarsResult<_>>()?;
"""
                + rs
            )
    else:
        operation = (
            frame
            + 'let y: Vec<f64> = df.column("y")?.f64()?.into_no_null_iter().collect();\n'
            + rs
        )
    polars = rust(header, operation)
    imports = "import gannet_ts.datasets as gd\nimport numpy as np\n"
    out = (
        "print(result.mean, result.lower, result.upper)"
        if interval
        else "print(result)"
    )
    standalone = imports + "import gannet_ts as gt\n\n" + setup + "\n" + py + "\n" + out
    frame = ""
    if signals:
        frame = 'df = pl.DataFrame({"signal": signals.tolist()})\n'
        if partition:
            call = (
                py.splitlines()[0]
                .split("fit = ")[1]
                .replace("gt.", "gp.")
                .replace("(signals,", '("signal",')
            )
            op = f"result = df.select({call}).to_series().to_numpy()"
        else:
            op = 'signals = np.asarray(df["signal"].to_list())\n' + py
    elif decomp:
        call = (
            py.split("gt.")[1]
            .rsplit(".", 1)[0]
            .replace("(y, ", '("y", ' + ("periods=" if fn == "mstl" else "period="))
        )
        op = f'result = df.select(gp.{call}.struct.field("{part}")).to_series().to_numpy()'
    elif direct:
        call = (
            py.split("gt.")[1]
            .replace("(y,", '("y",')
            .replace("(len(y),", '("y",')
            .replace(".power", '.struct.field("power")')
        )
        extract = (
            ".to_series().to_numpy()"
            if r.get("rolling") or label == "Frequency bins"
            else ".item()"
            if page == "descriptive"
            else ".to_series().to_list()[0]"
        )
        op = f"result = df.select(gp.{call}){extract}"
    elif (
        (interval or page == "croston")
        and "predictors=" not in py
        and "gt." in py
        and "_forecast(y, $steps" in py
    ):
        pre, call = py.split("result = gt.")
        call = call.replace("(y, $steps", '("y", steps=$steps')
        op = (
            pre
            + "result = df.select(gp."
            + call
            + '.alias("forecast")).unnest("forecast")'
        )
        out = "print(result)"
    else:
        op = 'y = df["y"].to_numpy()\n' + py
    if signals or "pl." in op:
        imports += "import polars as pl\n"
    imports += (
        "import gannet_ts.polars as gp\n" if "gp." in op else "import gannet_ts as gt\n"
    )
    return [
        native,
        polars,
        standalone,
        imports + "\n" + setup + "\n" + frame + op + "\n" + out,
    ]


def display_fields(recipe):
    for_display = []
    for field in recipe["fields"]:
        if field["typ"] == "choice":
            imports = {k: import_lines(v[0]) for k, v in field["literals"].items()}
            if len(set(imports.values())) > 1:
                field = dict(field, rustImports=imports)
        for_display.append(field)
    return for_display


def chapter(page, data, variants):
    specs = {}
    names = {}
    inputs = sources(data, variants)
    groups = [data["pages"][page], *variants["pages"][page].values()]
    for group in groups:
        for item in group:
            label, name = item["label"], item["data"]
            key = page + "/" + label
            if key not in recipes:
                continue
            r = recipes[key]
            if label not in specs:
                specs[label] = dict(
                    key=key,
                    fields=display_fields(r),
                    programs=templates(r, page, label),
                    note=r["note"],
                    defaults={},
                )
            names[name] = inputs.get(name, {})
            defaults = {}
            py = item["code"][2]
            if r.get("forecast"):
                defaults["steps"] = len(item["out"])
            if page == "arima":
                defaults.update(
                    {
                        "order" + a: int(b)
                        for a, b in re.findall(r"^([pdq]) = (\d+)", py, re.M)
                    }
                )
                if "seasonal_order" in py:
                    defaults.update(
                        zip(
                            ("orderP", "orderD", "orderQ"),
                            map(
                                int,
                                re.search(
                                    r"seasonal_order=\((\d+), (\d+), (\d+),", py
                                ).groups(),
                            ),
                        )
                    )
            if page == "clustering":
                defaults["size"] = item["clusters"].get("window", 128)
            if label == "Change points":
                defaults["penalty"] = float(re.search(r"penalty=([\d.e+\-]+)", py)[1])
            if label in ("COVERAGE", "WINKLER_SCORE"):
                defaults["width"] = float(re.search(r" - ([\d.e+\-]+)", py)[1])
            if defaults:
                specs[label]["defaults"][name] = defaults
    return dict(labs=specs, inputs=names)
