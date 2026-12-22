"""Use regular datasets directly unless a recipe needs a mutable buffer or custom table."""

import re

RUST = r"gannet::datasets::(?!tourism)\w+\(\)"
PYTHON = r"gd\.(?!tourism)\w+\(\)"


def polars_program(source):
    """Load regular frames through the same namespace as the expressions."""
    source = re.sub(
        rf"^y = ({PYTHON})(?:\[:(\d+)\])?\ndf = y\.to_polars\(\)",
        lambda m: "df = " + m[1] + ".to_polars()" + (f".head({m[2]})" if m[2] else ""),
        source,
        flags=re.M,
    )
    source = re.sub(r"\bgd\.(\w+\(\))\.to_polars\(\)", r"gp.datasets.\1", source)
    if "gp.datasets." in source:
        if "gd." not in source:
            source = source.replace("import gannet_ts.datasets as gd\n", "")
        if "import gannet_ts.polars as gp\n" not in source:
            source = "import gannet_ts.polars as gp\n" + source
    return source


def dataset_program(source, index):
    if index < 2:
        # Rust frames built from a single regular target retain dates and predictors.
        source = re.sub(
            rf'df!\("y" => ({RUST})\.values\)\?',
            r"\1.to_polars()?",
            source,
        )
        source = re.sub(
            rf'df!\("y" => ({RUST})\.values\[\.\.(\d+)\]\.to_vec\(\)\)\?',
            r"\1.to_polars()?.slice(0, \2)",
            source,
        )
        if "let mut y =" not in source:
            source = re.sub(rf"(let y = &?{RUST})\.values", r"\1", source)
        if re.search(rf"let y = {RUST};", source):
            source = source.replace(
                "let array = arrow::array::Float64Array::from(y);",
                'let batch = y.to_arrow()?;\n    let array = batch.column_by_name("y").unwrap().as_any()'
                ".downcast_ref::<arrow::array::Float64Array>().unwrap();",
            ).replace("(&array,", "(array,")
        return source

    source = re.sub(rf"({PYTHON})\.values", r"\1", source)
    if index == 3:
        source = re.sub(
            rf'^y = ({PYTHON}(?:\[:\d+\])?)\ndf = pl.DataFrame\(\{{"y": y\}}\)',
            r'df = pl.DataFrame({"y": \1})',
            source,
            flags=re.M,
        )
        source = re.sub(
            rf'pl\.DataFrame\(\{{"y": ({PYTHON})(?:\[:(\d+)\])?\}}\)',
            lambda m: m[1] + ".to_polars()" + (f".head({m[2]})" if m[2] else ""),
            source,
        )
        if ".to_polars()" in source and "y = " not in source:
            source = source.replace("len(y)", "df.height")
        if "pl." not in source:
            source = source.replace("import polars as pl\n", "")
        source = polars_program(source)
    # Keep intentional nonseasonal chart settings when a dataset has a cycle.
    if index == 2:
        source = re.sub(
            r"(gt\.(?:theta|holt_winters)_forecast\(y, \d+, )(?!period=)",
            r"\1period=0, ",
            source,
        )
    # Reshaping, inserting gaps and constructing custom columns need an ndarray.
    if re.search(
        r'\by\[[^\]]+\](?:\.(?:reshape|tolist)| [+-] )|pl\.DataFrame\(\{"(?:first|a)":|y = y.copy|\{"t": t, "y": y',
        source,
    ):
        source = re.sub(
            rf"^y = ({PYTHON}(?:\[:\d+\])?)$", r"y = \1.to_numpy()", source, flags=re.M
        )
    source = re.sub(
        rf"({PYTHON}(?:\[[^\]]+\])+)\.reshape", r"\1.to_numpy().reshape", source
    )
    if re.search(r"\by\.(?:reshape|copy|tolist|astype|size|shape|mean|std)\b", source):
        source = re.sub(rf"^y = ({PYTHON})$", r"y = \1.to_numpy()", source, flags=re.M)
    if "(y - gt.mean(y))" in source or 'pl.DataFrame({"t": t, "y": y})' in source:
        source = re.sub(rf"^y = ({PYTHON})$", r"y = \1.to_numpy()", source, flags=re.M)
    if re.search(rf"^y = {PYTHON}$", source, re.M) and "array = pa.array(y)" in source:
        source = source.replace(
            "import pyarrow as pa\narray = pa.array(y)",
            'array = y.to_arrow()["y"].combine_chunks()',
        )
    source = re.sub(rf"({PYTHON})\.reshape", r"\1.to_numpy().reshape", source)
    return re.sub(rf'(?:pl\.Series\(|"sales": )({PYTHON})', r"\g<0>.to_numpy()", source)
