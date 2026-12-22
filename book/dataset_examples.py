"""Direct Polars loaders for regular one-column examples."""

import re


def polars_program(source):
    """Keep explicit construction for custom frames, panels and edited values."""
    target = r"gd\.(\w+\(\))\.values(?:\[:(\d+)\])?"
    frame = r'pl\.DataFrame\(\{"y": ' + target + r'\}\)'
    source = re.sub(
        r"^y = (" + target + r')\ndf = pl\.DataFrame\(\{"y": y\}\)',
        r'df = pl.DataFrame({"y": \1})',
        source, flags=re.M,
    )
    source = re.sub(
        frame, lambda m: "gp.datasets." + m[1] + (f".head({m[2]})" if m[2] else ""),
        source,
    )
    if "gp.datasets." not in source:
        return source
    if not re.search(r"^y = ", source, re.M):
        source = source.replace("len(y)", "df.height")
    if "gd." not in source:
        source = source.replace("import gannet_ts.datasets as gd\n", "")
    if "pl." not in source:
        source = source.replace("import polars as pl\n", "")
    if "import gannet_ts.polars as gp\n" not in source:
        source = "import gannet_ts.polars as gp\n" + source
    return source.replace("import gannet_ts.polars as gp\n", "import gannet_ts.polars as gp  # gp.datasets requires the unreleased loader API\n")
