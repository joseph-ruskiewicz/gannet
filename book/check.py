"""Check the generated guide without requiring Rust or Python bindings."""

import json
from math import isclose
import re
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

from build import STYLES, script_paths, chart_data
from smoothing_controls import adjust
import transform_controls
from lab import catalog as lab

book = Path(__file__).resolve().parent
output = book / "book"
source = (output / "theme/examples.js").read_text()
data = json.loads(source.split("const guideExamples = ", 1)[1].rstrip(";\n"))
variants_source = (book / "variants.json").read_text()
alternatives = json.loads(variants_source)


def check_imports(text):
    assert not re.search(r"use gannet::(?:\w+::)*\*;", text), "Name each Gannet import"


check_imports(source)
check_imports(variants_source)
chapters = json.loads((book / "chapters.json").read_text())
assert set(chapters) == {p.stem for p in (book / "src").glob("*.html")}
assert "changelog" in chapters
assert set(chapters) - {"changelog"} == set(data["pages"])
assert (output / "index.html").read_bytes() == (
    output / "introduction.html"
).read_bytes()
pages = {
    key: (output / f"{key}.html").read_text() for key in [*chapters, "index", "print"]
}
index = json.loads(
    (output / "theme/search.js")
    .read_text()
    .split("const guideIndex = ", 1)[1]
    .rstrip(";\n")
)
targets = [row[0] for row in index]
assert targets == [
    f"{key}.html#{anchor}"
    for key in chapters
    for anchor in re.findall(r'<h[1-4] id="([^"]+)"', pages[key])
]
for key, html in pages.items():
    ids = re.findall(r' id="([^"]+)"', html)
    assert len(ids) == len(set(ids)), (key, "duplicate id")
    for link in re.findall(r'href="([^"]+)"', html):
        url = urlsplit(link)
        if url.scheme:
            continue
        path = url.path or f"{key}.html"
        assert (output / path).is_file(), (key, link)
        if url.fragment:
            assert f'id="{unquote(url.fragment)}"' in pages[Path(path).stem], (
                key,
                link,
            )


def check_features(html, payload):
    section = html.split('id="feature-guide"', 1)[1].split("</section>", 1)[0]
    assert section.count("<h2 ") == 9
    keys = re.findall(r'data-feature="([a-z0-9_]+)"', section)
    assert len(keys) == len(set(keys)) == 22
    assert set(keys) == payload["features"].keys()
    for name, row in payload["features"].items():
        n = len(row["data"])
        assert f'id="{name}"' in section
        assert f'aria-valuemax="{n}"' in row["markup"]
        assert len(row.get("ticks", row["data"])) == n
        assert 0 <= row.get("mark", 0) < n
        assert row["markup"].count('data-chart="plot"') == 1
        assert row["markup"].count('data-chart="line"') == (
            0 if row["bar"] else 1 + ("guide" in row)
        )


def check_graphs(html, items, series):
    templates = dict(
        re.findall(r'<template id="graph-(\d+)">(.*?)</template>', html, re.S)
    )
    references = re.findall(r'data-graphs="([0-9 ]+)"', html)
    assert len(references) == len(items)
    for refs, item in zip(references, items):
        markup = "".join(templates[key] for key in refs.split())
        paired = item.get("axis") in ("compare", "holdout")
        counts = [len(item["out"]) if paired else len(series[item["data"]])]
        if "clusters" in item:
            groups = item["clusters"]
            rows = series[item["data"]]
            width = groups["window"] if "window" in groups else len(rows[0])
            if "window" in groups:
                assert groups["truth"] is None
                rows = [rows[i:i+width] for i in range(0, len(rows)-width+1, width)]
            else:
                assert len(groups["truth"]) == len(rows)
            assert len(groups["labels"]) == len(rows)
            assert set(groups["labels"]) == set(range(len(groups["centers"])))
            assert all(len(row) == width for row in rows + groups["centers"])
            for j, i in enumerate(groups.get("indices", [])):
                assert groups["labels"][i] == j and groups["centers"][j] == rows[i]
            counts = [width] * len(groups["centers"])
            plots = re.findall(r"<svg .*?</svg>", markup)
            assert [p.count('data-chart="line"') for p in plots] == [
                groups["labels"].count(i) + 1 for i in range(len(counts))
            ]
        if "out" in item:
            counts.append(len(item["out"]))
        assert [int(n) for n in re.findall(r'aria-valuemax="(\d+)"', markup)] == counts
        assert markup.count("<svg ") == len(counts)
        assert "NaN" not in markup and "Infinity" not in markup
        if "times" in item:
            t = item["times"]
            assert len(t) == counts[0] == counts[1]
            assert all(a < b for a, b in zip(t, t[1:]))
        if "clusters" in item:
            assert (
                len(set(re.findall(r'<div data-chart="value-axis".*?</div>', markup)))
                == 1
            )
            continue
        if paired or "times" in item:
            axes = re.findall(r'<div data-chart="value-axis".*?</div>', markup)
            assert len(axes) == 2 and axes[0] == axes[1]
        if item.get("axis") in ("year", "block", "feature", "fold"):
            assert markup.count('data-chart="bar"') == sum(bool(v) for v in item["out"])
        else:
            assert markup.count('data-chart="line"') == len(counts)


def programs(fragment):
    return [
        unescape(re.sub(r"</?span[^>]*>", "", code))
        for code in re.findall(r"<pre><code[^>]*>(.*?)</code>", fragment, re.S)
    ]


with (output / "theme/lab-engine.js").open() as engine:
    assert engine.readline().strip().endswith(lab.engine_id(lab.sources(data, alternatives))), (
        "Recipe inputs changed. Run python3 book/lab/compile.py and rebuild."
    )

for chapter in chapters:
    html = pages[chapter]
    scripts = re.findall(r'<script defer src="([^"]+)"></script>', html)
    assert scripts == script_paths(chapter)
    for path in [f"theme/{name}.css" for name in STYLES] + scripts:
        assert html.count(path) == 1 and (output / path).is_file(), (chapter, path)
    catalog = json.loads(
        (output / f"data/{chapter}.js").read_text().split(" = ", 1)[1].rstrip(";\n")
    )
    assert "theme/examples.js" not in html
    assert f'href="{chapter}.html" aria-current="page"' in html
    assert "data-include" not in html
    if chapter == "changelog":
        assert 'id="unreleased"' in html
        continue
    items = data["pages"][chapter]
    assert items and len({item["label"] for item in items}) == len(items), chapter
    assert html.count('<select data-slot="select"') == 2 + (chapter == "catch22")
    assert html.count("<option ") == len(items)
    check_graphs(html, items, data["series"])
    entries = data["inline"].get(chapter, {})
    assert re.findall(r'data-recipe="([^"]+)"', html) == ["chart", *entries], chapter
    assert html.count('role="tabpanel"') == 4 * (1 + len(entries))

    choices = {r["label"]: [] for r in items}
    for name, other in alternatives["pages"][chapter].items():
        path = f"data/{chapter}-{name}.js"
        assert path not in html
        payload = json.loads(
            (output / path).read_text().split(" = ", 1)[1].rstrip(";\n")
        )
        assert payload["recipes"] == [chart_data(r) for r in other]
        if chapter == "catch22":
            check_features(html, payload)
        assert payload["values"] == alternatives["series"][name]
        check_graphs(payload["markup"], other, alternatives["series"])
        assert programs(payload["markup"]) == [
            code for r in other for code in r["code"]
        ]
        for r in other:
            choices[r["label"]].append(name)
            for snippet in r["code"][2:]:
                compile(snippet, chapter, "exec")
    if chapter != "datasets":
        regular = {"air_passengers", *alternatives["pages"]["metrics"]}
        for item in items:
            allowed = {item["data"], *choices[item["label"]]}
            reasons = item.get("unavailable", {})
            assert not allowed.intersection(reasons)
            assert all(reasons.values())
            assert regular <= (
                allowed
                | set(reasons)
                | ({"elecdemand_14"} if "elecdemand" in allowed else set())
            ), (chapter, item["label"])
    if chapter == "seasonality_tests":
        for name in ("nile", "uschange", "tourism"):
            rows = {r["label"]: r for r in alternatives["pages"][chapter][name]}
            for label in ("Detect period", "Candidate periods"):
                row = rows[label]
                assert (
                    row["empty"]
                    and row["note"]
                    and "score" not in row
                    and "out" not in row
                )
    if chapter == "causality":
        for row in items + alternatives["pages"][chapter]["elecdemand_14"]:
            assert all("predictors" in code for code in row["code"])
            assert row["predictor"] and len(row["out"]) == len(
                alternatives["series"][row["data"]]
            )
    if chapter == "arima":
        for name, label in (
            ("lynx", "ARIMAX"),
            ("tourism", "ARIMAX"),
            ("tourism", "Seasonal ARIMA"),
        ):
            row = next(
                r for r in alternatives["pages"][chapter][name] if r["label"] == label
            )
            assert "converge" in row["note"] and all(v is not None for v in row["out"])
    if chapter == "smoothing":
        assert len(choices["LOESS · elapsed time"]) == 18
        timed = next(
            r
            for r in alternatives["pages"][chapter]["air_passengers"]
            if r.get("calendar")
        )
        assert timed["times"][:3] == [0, 31, 59]
    if chapter == "datasets":
        assert len({r["data"] for r in items}) == len(items)
        assert {"a10", "elecdemand", "tourism", "gasoline", "uschange"} <= {
            r["data"] for r in items
        }
    if chapter in ("baselines", "metrics", "seasonal_decompose", "transforms"):
        periods = {
            "co2": 12,
            "co2_12": 12,
            "a10": 12,
            "elecequip": 12,
            "ausbeer": 4,
            "uschange": 4,
            "tourism": 4,
            "bike_sharing": 7,
            "gasoline": 52,
            "elecdemand_14": 48,
            "lynx": 10,
            "nile": 10,
            "sunspots": 11,
        }
        for name, period in periods.items():
            rows = {r["label"]: r for r in alternatives["pages"][chapter][name]}
            y = alternatives["series"][name]
            if chapter == "baselines":
                assert rows["Seasonal naive"]["out"] == y[-period:]
            elif chapter == "metrics":
                assert rows.keys() == choices.keys()
                assert all(r["out"] == y[-2 * period : -period] for r in rows.values())
            elif chapter == "seasonal_decompose":
                assert all(
                    f"gt.seasonal_decompose(y, {period})" in r["code"][2]
                    for r in rows.values()
                )
            else:
                assert len(rows["Seasonal difference"]["out"]) == len(y) - period
                for label in ("Box–Cox", "Fit BoxCox", "Inverse box_cox"):
                    assert (label in rows) == (min(y) > 0)
    if chapter == "stl":
        series = data["series"] | alternatives["series"]
        for name, rows in {
            "air_passengers": items,
            **alternatives["pages"]["stl"],
        }.items():
            assert [r["label"] for r in rows] == ["Trend", "Seasonal", "Residual", "MSTL trend"]
            assert all(len(r["out"]) == len(series[name]) for r in rows)
            for i, value in enumerate(series[name]):
                # Each component is rounded independently to nine significant digits.
                parts = [r["out"][i] for r in rows[:3]]
                tolerance = 1e-8 * (abs(value) + sum(map(abs, parts)))
                assert abs(sum(parts) - value) <= tolerance, (name, i)
        for name, period, cycles in [
            ("co2", 12, [6, 12]),
            ("uschange", 4, [2, 4]),
            ("bike_sharing", 7, [7, 365]),
            ("gasoline", 52, [26, 52]),
            ("elecdemand", 48, [48, 336]),
        ]:
            *components, mstl = alternatives["pages"]["stl"][name]
            assert all(f"gt.stl(y, {period})" in r["code"][2] for r in components)
            assert all(str(cycles) in code for code in mstl["code"])
        for name in ("nile", "lynx", "sunspots"):
            assert all("exploratory" in r["note"] for r in alternatives["pages"]["stl"][name])
    if chapter in lab.CHAPTERS:
        assert 'id="transform-controls"' in html
        expected = lab.chapter(chapter, data, alternatives)
        assert all(catalog[key] == value for key, value in expected.items()), chapter
        for label, spec in expected["labs"].items():
            assert len(spec["programs"]) == 4
            fields = {field["key"] for field in spec["fields"]}
            for program in spec["programs"]:
                check_imports(program)
                assert set(re.findall(r"\$(\w+)", program)) <= fields | {"source", "signals"}
            assert all(name in expected["inputs"] for name in choices[label])
    if chapter == "transforms":
        assert 'id="transform-controls"' in html
        indices = {r["label"]: i for i, r in enumerate(items)}
        covered = set()
        for name, label, rows, extra in transform_controls.payloads(data, alternatives):
            for row in rows:
                check_imports("\n".join(row["code"][:2]))
            i = indices[label]
            covered.add((i, name))
            path = output / f"data/transforms-steps-{name}-{i}.js"
            payload = json.loads(path.read_text().split(" = ", 1)[1].rstrip(";\n"))
            assert all(payload[k] == v for k, v in extra.items())
            assert payload["recipes"] == [chart_data(r) for r in rows]
            assert programs(payload["markup"]) == [c for r in rows for c in r["code"]]
            check_graphs(payload["markup"], rows, {name: payload["values"]})
            defaults = {f["key"]: f["default"] for f in extra["fields"]}
            initial = [s for s in extra["settings"] if s["params"].items() <= defaults.items()]
            assert len(initial) == 1 and "index" in initial[0], (name, label)
            source = items[i] if name == items[i]["data"] else next(
                r for r in alternatives["pages"][chapter][name] if r["label"] == label
            )
            default_out = rows[initial[0]["index"]]["out"]
            assert len(default_out) == len(source["out"])
            assert all(
                isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
                for a, b in zip(default_out, source["out"])
            ), (name, label)
            for setting in extra["settings"]:
                p = setting["params"]
                reason = transform_controls.explain_invalid(
                    p, payload["values"], label.startswith("Fit ")
                )
                assert setting.get("error") == reason
                if not reason:
                    row = rows[setting["index"]]
                    lost = p.get("order", 0) * p.get("period", 1)
                    assert len(row["out"]) == len(payload["values"]) - lost
        assert len(catalog["adjustable"]) == 17
        assert covered == {
            (i, name) for i in catalog["adjustable"]
            for name in [items[i]["data"], *choices[items[i]["label"]]]
        }
    if chapter == "smoothing":
        assert 'id="strength"' in html
        for i, default in enumerate(items):
            for name in [default["data"], *choices[default["label"]]]:
                source = (
                    default
                    if name == default["data"]
                    else next(
                        r
                        for r in alternatives["pages"][chapter][name]
                        if r["label"] == default["label"]
                    )
                )
                path = output / f"data/smoothing-steps-{name}-{i}.js"
                payload = json.loads(path.read_text().split(" = ", 1)[1].rstrip(";\n"))
                control = alternatives["smoothing"][name][default["label"]]
                steps = control["steps"]
                assert steps == sorted(set(steps)) and control["default"] in steps
                assert all(
                    payload[k] == control[k] for k in ("steps", "param", "default")
                )
                outputs = control["outputs"]
                result = "out" if "out" in source else "score"
                assert outputs[steps.index(control["default"])] == source[result]
                assert len(outputs) == len(steps)
                adjusted = [
                    adjust(source, v) | {result: y} for v, y in zip(steps, outputs)
                ]
                assert payload["recipes"] == [chart_data(r) for r in adjusted]
                assert programs(payload["markup"]) == [
                    code for r in adjusted for code in r["code"]
                ]
                check_graphs(payload["markup"], adjusted, {name: payload["values"]})
    if chapter == "catch22":
        check_features(html, catalog)
    assert catalog["recipes"] == [
        chart_data(r) | {"choices": choices[r["label"]]} for r in items
    ]
    assert catalog["series"] == {r["data"]: data["series"][r["data"]] for r in items}
    if chapter != "datasets":
        assert all(choices.values()), chapter
    panels = re.findall(r'<article role="tabpanel"[^>]*>(.*?)</article>', html, re.S)
    rendered = [programs(panel)[0] for panel in panels]
    assert rendered == [
        program for group in [items[0]["code"], *entries.values()] for program in group
    ], chapter
    variants = re.findall(r'<template id="programs-(\d+)">(.*?)</template>', html, re.S)
    assert len(variants) == len(items) - 1
    for i, fragment in variants:
        assert programs(fragment) == items[int(i)]["code"], (chapter, i)
    assert html.count('data-slot="code-block"') == html.count('data-slot="copy-button"')
    assert 'class="tk-keyword"' in html
    for item in items:
        assert data["series"][item["data"]]
        assert item.get("out") or "score" in item or "clusters" in item, (
            chapter,
            item["label"],
        )
        if item.get("axis") == "feature":
            assert len(item["out"]) == len(item["names"])
    for code in [item["code"] for item in items] + list(entries.values()):
        rust, rust_polars, python, python_polars = code
        assert all("fn main()" in variant for variant in (rust, rust_polars))
        assert "polars::" not in rust
        # labels_series returns a Series directly, with no extra Polars imports.
        assert any(token in rust_polars for token in ("polars::", ".to_polars()", "polars_compat::labels_series("))
        assert "import polars" not in python and "gannet_ts.polars" not in python
        assert any(token in python_polars for token in ("import polars", "gp.datasets.", ".to_polars()"))
        # The CBF label loader has no computation. Every other Polars
        # program must use the native adapter, including multi-step recipes.
        assert "polars_compat" in rust_polars
        if "gd.cbf(30, seed=0).y" not in python_polars:
            assert "gp." in python_polars, chapter
        assert "let y: Vec<f64> = df.column(" not in rust_polars
        assert not re.search(
            r"df\[.y.\]\.to_numpy|map_batches\(|map_elements\(", python_polars
        )
        for snippet in (python, python_polars):
            for fallback in (
                "np.fft.",
                "np.polyfit",
                "sliding_window_view",
                "np.quantile",
                "np.mean(",
                "np.std(",
                "resid[2:]",
                "row.to_numpy()",
            ):
                assert fallback not in snippet, (chapter, fallback)
            compile(snippet, chapter, "exec")
print(f"Checked {len(chapters)} chapters and all four variants of each example.")
