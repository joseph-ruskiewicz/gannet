"""Build the clustering chapter from labeled signals and real series windows."""

from textwrap import indent

import gannet_ts as gt
import gannet_ts.datasets as gd

# Each row is an independent signal. Keep row order in every language.
ROWS = """let rows: Vec<_> = d.x.iter().map(|x| Series::new("signal".into(), x)).collect();
let signals = Series::new("signals".into(), rows);
"""
FRAME = 'df = pl.DataFrame({"signal": d.x.tolist(), "truth": d.y})\n'


def programs(source, rust, python, rust_pl, python_pl):
    if isinstance(source, int):
        rs_input = f"let d = gannet::datasets::cbf(5, {source});"
        py_input = f"d = gd.cbf(5, seed={source})"
    else:
        rs_input, py_input = source
        rust, rust_pl = (body.replace("d.x", "windows") for body in (rust, rust_pl))
        python, python_pl = (
            body.replace("d.x", "windows").replace(', "truth": d.y', "")
            for body in (python, python_pl)
        )

    def rs(body, polars):
        imports = "use gannet::*;\nuse gannet::models::clustering::*;\n"
        if polars:
            imports += "use gannet::polars_compat;\nuse polars::prelude::{NamedFrom, Series};\n"
        return (
            imports
            + f"""
fn main() -> Result<(), Box<dyn std::error::Error>> {{
    {rs_input}
{indent(body, "    ")}
    println!("{{result:?}}");
    Ok(())
}}"""
        )

    def py(body, polars):
        imports = "import gannet_ts.datasets as gd\n"
        if "gt." in body:
            imports += "import gannet_ts as gt\n"
        if polars:
            imports += "import polars as pl\nimport gannet_ts.polars as gp\n"
        return f"{imports}\n{py_input}\n{body}\nprint(result)"

    return [rs(rust, False), rs(rust_pl, True), py(python, False), py(python_pl, True)]


def partition(seed, method, opts, rust_args="", py_args="", ragged=False):
    rows = ROWS
    frame = FRAME
    setup = ""
    data = "d.x"
    if ragged:
        setup = "let x: Vec<_> = d.x.iter().enumerate().map(|(i, r)| &r[..128 - i % 3]).collect();\n"
        data = "x"
        rows = setup + ROWS.replace("d.x.iter()", "x.into_iter()")
        frame = 'x = [r[:128-i%3].tolist() for i, r in enumerate(d.x)]\ndf = pl.DataFrame({"signal": x})\n'
    config = f"{opts}::new(3){rust_args}"
    return programs(
        seed,
        setup + f"let fit = {method}(&{data}, {config})?;\nlet result = fit.labels;",
        (frame.split("df =")[0] if ragged else "")
        + f"fit = gt.{method}({data}, 3{py_args})\nresult = fit.labels.tolist()",
        rows
        + f"let fit = polars_compat::{method}_series(&signals, {config})?;\nlet result = fit.labels;",
        frame
        + f'result = df.select(gp.{method}("signal", 3{py_args})).to_series().to_list()',
    )


def comparison(seed, metric):
    rust = "let dist = gannet::stats::pairwise_distances(&d.x, gannet::stats::Metric::Euclidean)?;\n"
    pl = (
        ROWS
        + """let matrix = polars_compat::pairwise_distances_series(&signals, gannet::stats::Metric::Euclidean)?;
let dist: Vec<Vec<f64>> = matrix.columns().iter()
    .map(|c| c.f64().unwrap().into_no_null_iter().collect()).collect();
"""
    )
    fit = "let labels = kmedoids_precomputed(&dist, KMedoidsOpts::new(3))?.labels;\n"
    py = """dist = gt.pairwise_distances(d.x, metric="euclidean")
labels = gt.kmedoids_precomputed(dist, 3).labels
"""
    frame = (
        FRAME
        + """df = df.with_columns(dist=gp.pairwise_distances("signal"))
df = df.with_columns(labels=gp.kmedoids_precomputed("dist", 3))
"""
    )
    if metric:
        rand = metric == "adjusted_rand_index"
        fit += f"let result = {metric}({'&d.y' if rand else '&dist'}, &labels)?;"
        py += f"result = gt.{metric}({'d.y' if rand else 'dist'}, labels)"
        frame += f"""out = df.select(gp.{metric}("{'truth' if rand else 'dist'}", "labels"))"""
        if metric == "silhouette_samples":
            py += ".tolist()"
            frame += "\nresult = out.to_series().to_list()"
        else:
            frame += "\nresult = out.item()"
    else:
        fit += "let result = labels;"
        py += "result = labels.tolist()"
        frame += 'result = df["labels"].to_list()'
    return programs(seed, rust + fit, py, pl + fit, frame)


def averages(seed, name, args):
    body = f"""let mut result = Vec::new();
for group in 0..3 {{
    let members: Vec<_> = d.x.iter().zip(&fit.labels)
        .filter(|(_, label)| **label == group).map(|(row, _)| row).collect();
    result.push({name}(&members{args})?);
}}"""
    return programs(
        seed,
        "let fit = kmedoids(&d.x, KMedoidsOpts::new(3))?;\n" + body,
        "labels = gt.kmedoids(d.x, 3).labels\n"
        + f"result = [gt.{name}(d.x[labels == i]).tolist() for i in range(3)]",
        ROWS
        + "let fit = polars_compat::kmedoids_series(&signals, KMedoidsOpts::new(3))?;\n"
        + body,
        FRAME
        + """df = df.with_columns(group=gp.kmedoids("signal", 3))
result = []
for i in range(3):
    members = df.filter(pl.col("group") == i)
"""
        + f'    result.append(members.select(gp.{name}("signal")).to_series().to_list())',
    )


def windows(name, y, width, rust, python, values):
    """Use complete, non-overlapping windows, with no invented class labels."""
    end = len(y) // width * width
    x = y[:end].reshape(-1, width)
    source = (
        f"let y = {rust};\n    let windows: Vec<Vec<f64>> = y.chunks_exact({width}).map(|r| r.to_vec()).collect();",
        f"y = {python}\nwindows = y[:{end}].reshape(-1, {width})",
    )
    items = grouped(source, name, x, None, values)
    for item in items:
        item["clusters"]["window"] = width
        item["note"] = (
            f"{len(x)} consecutive windows of {width} observations. " + item["note"]
        )
        if end < len(y):
            item["note"] += " The incomplete final window is omitted."
    return items


def recipes(seed, series, values):
    d = gd.cbf(5, seed=seed)
    key = f"cbf_{seed}"
    series[key] = [values(row) for row in d.x]
    return grouped(seed, key, d.x, d.y, values)


def grouped(seed, key, x, truth, values):
    items = []

    def add(label, code, labels, centers, kind, note, indices=None, **fields):
        group = dict(
            labels=labels.tolist(),
            truth=truth.tolist() if truth is not None else None,
            kind=kind,
            centers=[values(row) for row in centers],
        )
        if indices is not None:
            group["indices"] = list(map(int, indices))
        items.append(
            dict(label=label, code=code, data=key, clusters=group, note=note, **fields)
        )

    med = gt.kmedoids(x, 3)
    for method, opts, kind, note in [
        (
            "kmedoids",
            "KMedoidsOpts",
            "Medoid",
            "DTW compares signals even when their peaks occur at different times. Each bold line is an actual member.",
        ),
        (
            "kmeans",
            "KMeansOpts",
            "Mean",
            "The bold line averages the members at each sample. Peaks at different times can flatten the mean.",
        ),
        (
            "kshape",
            "KShapeOpts",
            "Shape centroid",
            "Members are standardized and shown at their original positions. The centroid accounts for shifts in time.",
        ),
    ]:
        fit = getattr(gt, method)(x, 3, seed=7)
        centers = fit.medoids if method == "kmedoids" else fit.centroids
        add(
            method,
            partition(seed, method, opts, ".with_seed(7)", ", seed=7"),
            fit.labels,
            centers,
            kind,
            note,
            getattr(fit, "medoid_indices", None),
            standardized=method == "kshape",
        )

    for name, args in [
        ("euclidean_barycenter", ""),
        ("shape_extraction", ", None"),
        ("dba", ", BarycenterOpts::new()"),
        ("soft_dtw_barycenter", ", 1.0, BarycenterOpts::new()"),
    ]:
        label = name.replace("_", " ").capitalize()
        centers = [getattr(gt, name)(x[med.labels == i]) for i in range(3)]
        add(
            label,
            averages(seed, name, args),
            med.labels,
            centers,
            {"Dba": "DBA", "Soft dtw barycenter": "Soft-DTW barycenter"}.get(
                label, label
            ),
            "The groups come from DTW k-medoids. Change the averaging method to compare representatives for the same members.",
            standardized=name == "shape_extraction",
        )

    dist = gt.pairwise_distances(x, metric="euclidean")
    fit = gt.kmedoids_precomputed(dist, 3)
    for metric, note in [
        (
            "",
            "Each medoid minimizes total Euclidean distance to its group. Compare with the DTW fit above.",
        ),
        (
            "silhouette_samples",
            "Pick a member to see its silhouette. Negative values mean it is closer on average to another group.",
        ),
        (
            "silhouette_score",
            "The silhouette score averages how well each signal fits its group. Higher scores indicate better separation.",
        ),
        (
            "adjusted_rand_index",
            "The adjusted Rand index compares the fitted groups with the known shapes. A score of 1 means exact agreement.",
        ),
    ]:
        if truth is None and metric == "adjusted_rand_index":
            return items
        fields = {}
        if metric == "silhouette_samples":
            fields["silhouettes"] = values(gt.silhouette_samples(dist, fit.labels))
        elif metric:
            fields["score"] = float(
                getattr(gt, metric)(
                    truth if metric == "adjusted_rand_index" else dist, fit.labels
                )
            )
        add(
            metric.replace("_", " ").capitalize() or "Precomputed k-medoids",
            comparison(seed, metric),
            fit.labels,
            x[fit.medoids],
            "Medoid",
            note,
            fit.medoids,
            **fields,
        )

    d = gd.cbf(5, seed=seed)
    train = gd.cbf(4, seed=42)
    labels = gt.dtw_knn(train.x, train.y, k=1).predict(d.x)
    rust = """let train = gannet::datasets::cbf(4, 42);
let rows: Vec<_> = train.x.iter().map(Vec::as_slice).collect();
let model = DtwKnn::fit(&rows, &train.y, 1, None, false)?;
let labels = d.x.iter().map(|row| model.predict(row)).collect::<Result<Vec<_>, _>>()?;
"""
    py = "train = gd.cbf(4, seed=42)\nmodel = gt.dtw_knn(train.x, train.y, k=1)\n"
    code = programs(
        seed,
        rust + "let result = labels;",
        py + "result = model.predict(d.x).tolist()",
        rust
        + "let result: Vec<_> = polars_compat::labels_series(&labels).u32()?.into_no_null_iter().collect();",
        py
        + FRAME
        + 'result = df.select(gp.dtw_knn("signal", model)).to_series().to_list()',
    )
    add(
        "DTW nearest neighbor",
        code,
        labels,
        [d.x[labels == i].mean(axis=0) for i in range(3)],
        "Group mean",
        "A classifier trained on 12 other signals predicts the shape. The bold mean summarizes the predictions. The classifier itself uses the nearest training signal.",
    )
    return items


def inline(chart):
    weighted = "let result = dba_with_init(&d.x[..2], &d.x[0], Some(&[3.0, 1.0]), BarycenterOpts::new())?;"
    return {
        "time-series-clustering": chart("clustering", "kmedoids"),
        "k-means": partition(
            13,
            "kmeans",
            "KMeansOpts",
            ".with_metric(gannet::stats::Metric::Dtw { window: Some(6) }).with_n_init(5).with_seed(42)",
            ', metric="dtw", window=6, n_init=5, seed=42',
        ),
        "k-shape": chart("clustering", "kshape"),
        "k-medoids": partition(
            13,
            "kmedoids",
            "KMedoidsOpts",
            ".with_metric(gannet::stats::Metric::Sbd)",
            ', metric="sbd"',
        ),
        "from-a-distance-matrix": chart("clustering", "Precomputed k-medoids"),
        "averaging-on-its-own": chart("clustering", "Dba"),
        "averaging-on-its-own-2": programs(
            13,
            weighted,
            "result = gt.dba(d.x[:2], init=d.x[0], weights=[3., 1.]).tolist()",
            """use gannet::polars_compat::analysis as ga;
use polars::prelude::{df, col, IntoLazy};
let df = df!("first" => &d.x[0], "second" => &d.x[1])?;
let avg = ga::map_with(col("first"), [col("second")], |rows| {
    Ok(dba_with_init(rows, rows[0], Some(&[3., 1.]), BarycenterOpts::new())?)
});
let out = df.lazy().select([avg.alias("avg")]).collect()?;
let result: Vec<_> = out.column("avg")?.f64()?.into_no_null_iter().collect();""",
            FRAME
            + 'result = df.head(2).select(gp.dba("signal", init=d.x[0].tolist(), weights=[3., 1.])).to_series().to_list()',
        ),
        "choosing-k": chart("clustering", "Silhouette score"),
        "scoring-against-known-classes": chart("clustering", "Adjusted rand index"),
        "labelling-new-series": programs(
            13,
            "let fit = kmeans(&d.x[..14], KMeansOpts::new(3))?;\nlet result = fit.predict(&d.x[14..])?;",
            "fit = gt.kmeans(d.x[:14], 3)\nresult = fit.predict(d.x[14:]).tolist()",
            ROWS
            + "let fit = polars_compat::kmeans_series(&signals.head(Some(14)), KMeansOpts::new(3))?;\nlet result = fit.predict(&d.x[14..])?;",
            FRAME
            + 'out = df.select(gp.kmeans_predict(pl.col("signal").head(14), pl.col("signal").tail(1), 3))\nresult = out.to_series().to_list()',
        ),
        "unequal-lengths": partition(
            13,
            "kmeans",
            "KMeansOpts",
            ".with_metric(gannet::stats::Metric::dtw())",
            ', metric="dtw"',
            ragged=True,
        ),
    }


def arrow(chart):
    code = chart("clustering", "kshape").copy()
    code[0] = """use arrow::array::{ArrayRef, Float64Array};
use arrow::record_batch::RecordBatch;
use std::sync::Arc;
use gannet::{arrow_compat, KShapeOpts};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let d = gannet::datasets::cbf(5, 13);
    let columns = d.x.into_iter().enumerate().map(|(i, row)| {
        let array: ArrayRef = Arc::new(Float64Array::from(row));
        (format!("signal_{i}"), array)
    });
    let batch = RecordBatch::try_from_iter(columns)?;
    let fit = arrow_compat::kshape_batch(&batch, KShapeOpts::new(3).with_seed(7))?;
    println!("{:?}", fit.labels);
    Ok(())
}"""
    code[2] = """import gannet_ts.arrow as ga
import gannet_ts.datasets as gd
import pyarrow as pa

d = gd.cbf(5, seed=13)
batch = pa.record_batch({f"signal_{i}": row for i, row in enumerate(d.x)})
print(ga.kshape_batch(batch, 3, seed=7).tolist())"""
    return code
