"""Build classification examples for simulated signals and original UCR splits."""

from pathlib import Path
from textwrap import indent

import numpy as np
import gannet_ts.datasets as gd


# Rows in each TSV are in archive order, training first, then test.
UCR = {"GunPoint": 50, "ECG200": 100, "ArrowHead": 36}


def ucr_recipes(name, series, values):
    table = np.loadtxt(Path(__file__).parent / "ucr" / f"{name}.tsv")
    test = table[UCR[name]:]
    x, y = test[:, 1:], test[:, 0].astype(int)
    series[name] = [values(row) for row in x]
    return build(name, x, y, values, seed=42)


def recipes(seed, values):
    test = gd.cbf(5, seed=seed)
    return build(f"cbf_{seed}", test.x, test.y, values, seed=0, test_seed=seed)


def ucr_inputs(name, rust, python):
    split = UCR[name]
    rs = f"""let file = "{name}.tsv";
let data = std::fs::read_to_string(file)
    .or_else(|_| std::fs::read_to_string(format!("book/ucr/{{file}}")))?;
let mut x = Vec::new();
let mut y = Vec::new();
for line in data.lines() {{
    let mut fields = line.split_whitespace();
    y.push(fields.next().ok_or("missing class")?.parse::<usize>()?);
    x.push(fields.map(str::parse).collect::<Result<Vec<f64>, _>>()?);
}}
let (train_x, test_x) = x.split_at({split});
let train_y = &y[..{split}];
"""
    rs += rust.replace("&train.x", "train_x").replace("train.x", "train_x").replace("&train.y", "train_y")
    path = f"""from pathlib import Path
import gannet_ts as gt

file = Path("{name}.tsv")
if not file.exists():
    file = Path("book/ucr") / file
"""
    fit = python.replace("train.x", "train_x").replace("train.y", "train_y")
    plain = "import numpy as np\n" + path + f"""data = np.loadtxt(file)
train_x, train_y = data[:{split}, 1:], data[:{split}, 0].astype(int)
test_x, test_y = data[{split}:, 1:], data[{split}:, 0].astype(int)
model = {fit}
result = model.predict(test_x).tolist()
print(result)"""
    polars = "import polars as pl\n" + path + f"""data = pl.read_csv(file, separator="\\t", has_header=False)
train_x = data[:{split}, 1:].to_numpy()
train_y = data[:{split}, 0].to_numpy()
test_x = data[{split}:, 1:].to_numpy()
model = {fit}
result = model.predict(test_x).tolist()
print(result)"""
    return rs, "test_x", plain, polars


def build(name, x, y, values, seed, test_seed=None):
    items = []
    for label, rust, python, explanation in [
        (
            "DTW-1NN",
            """let rows: Vec<_> = train.x.iter().map(Vec::as_slice).collect();
let model = DtwKnn::fit(&rows, &train.y, 1, None, false)?;""",
            "gt.dtw_knn(train.x, train.y, k=1)",
            "Each prediction uses the closest training signal after time alignment.",
        ),
        (
            "Catch22",
            "let model = Catch22Classifier::fit(&train.x, &train.y, 100, {seed})?;",
            "gt.catch22_classifier(train.x, train.y, trees=100, seed={seed})",
            "The forest uses 22 statistics per signal and averages 100 trees.",
        ),
        (
            "MiniROCKET",
            "let model = MiniRocketClassifier::fit(&train.x, &train.y, 10_000, 1.0, {seed})?;",
            "gt.minirocket_classifier(train.x, train.y, features=10_000, alpha=1.0, seed={seed})",
            "Ridge scores use patterns learned from the training signals.",
        ),
    ]:
        rust = rust.replace("{seed}", str(seed))
        python = python.replace("{seed}", str(seed))
        if test_seed is None:
            setup, query, plain, polars = ucr_inputs(name, rust, python)
        else:
            setup = f"""let train = gannet::datasets::cbf(4, 42);
let test = gannet::datasets::cbf(5, {test_seed});
{rust}"""
            query = "test.x"
            py = f"""import gannet_ts as gt
import gannet_ts.datasets as gd

train = gd.cbf(4, seed=42)
model = {python}
"""
            plain = py + f"""test = gd.cbf(5, seed={test_seed})
result = model.predict(test.x).tolist()
print(result)"""
            polars = "import gannet_ts.polars as gp\n" + py + f"""test = (
    gp.datasets.cbf(5, seed={test_seed})
    .sort("series", "sample")
    .group_by("series", maintain_order=True)
    .agg("y")
)
"""
            if label == "DTW-1NN":
                polars += 'result = test.select(gp.dtw_knn("y", model)).to_series().to_list()'
            else:
                polars += 'result = model.predict(test["y"].to_list()).tolist()'
            polars += "\nprint(result)"
        rs = f"""fn main() -> Result<(), Box<dyn std::error::Error>> {{
{indent(setup, "    ")}
    let labels = {query}.iter()
        .map(|row| model.predict(row))
        .collect::<Result<Vec<_>, _>>()?;
"""
        end = """    println!("{result:?}");
    Ok(())
}"""
        code = [
            rs + "    let result = labels;\n" + end,
            rs + """    let predictions = polars_compat::labels_series(&labels);
    let result: Vec<_> = predictions.u32()?.into_no_null_iter().collect();
""" + end,
            plain,
            polars,
        ]
        outputs = []
        for snippet in code[2:]:
            exec(snippet, {"print": outputs.append})
        assert outputs[0] == outputs[1]
        labels = outputs[0]
        correct = sum(a == b for a, b in zip(labels, y, strict=True))
        groups = dict(
            labels=labels,
            truth=y.tolist(),
            kind="Group mean",
            predicted=True,
            centers=[values(x[np.asarray(labels) == i].mean(axis=0)) for i in np.unique(y)],
        )
        items.append(dict(label=label, code=code, data=name, clusters=groups,
                          note=f"{correct} of {len(y)} correct. {explanation}"))
    return items
