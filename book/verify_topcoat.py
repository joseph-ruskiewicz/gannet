"""Execute the guide against an installed Python wheel and a packaged Rust crate."""

import argparse
import ast
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import tomllib
from html import unescape

import numpy as np
import polars as pl

from check import alternatives, book, data, output, programs

LANGUAGES = ("Rust", "Rust + Polars", "Python", "Python + Polars")


def examples(work):
    for chapter, charts in data["pages"].items():
        for row in charts:
            yield chapter, row["data"], row["label"], row["code"]
        for dataset, rows in alternatives["pages"][chapter].items():
            for row in rows:
                yield chapter, dataset, row["label"], row["code"]
        for anchor, code in data["inline"].get(chapter, {}).items():
            yield chapter, "inline", anchor, code

    # check.py verifies each rendered control program against its generator.
    for path in sorted((output / "data").glob("*-steps-*.js")):
        payload = json.loads(path.read_text().split(" = ", 1)[1].rstrip(";\n"))
        snippets = programs(payload["markup"])
        assert len(snippets) == 4 * len(payload["recipes"])
        for i, row in enumerate(payload["recipes"]):
            yield (
                path.stem,
                row["data"],
                f'{row["label"]} [{i}]',
                snippets[4 * i : 4 * i + 4],
            )

    # Use the actual browser substitutions, including dataset-specific defaults.
    destination = work / "labs.json"
    subprocess.run(["node", book / "lab/check.cjs", destination], check=True)
    for key, dataset, code in json.loads(destination.read_text()):
        chapter, label = key.split("/", 1)
        yield chapter, dataset, "interactive " + label, code


def standalone():
    for page in sorted((book / "src").glob("*.html")):
        # The builder replaces data-example blocks with the four tabs above.
        text = re.sub(
            r'<div data-example="[^"]+">.*?</div>', "", page.read_text(), flags=re.S
        )
        for i, (lang, attrs, body) in enumerate(
            re.findall(
                r'<pre><code class="language-(rust|python)"([^>]*)>(.*?)</code>',
                text,
                re.S,
            )
        ):
            include = re.search(r'data-include="([^"]+)"', attrs)
            source = (
                (book.parent / "examples" / include[1]).read_text()
                if include
                else unescape(body)
            )
            if page.stem == "classification" and "test.y" in source:
                # The guide instructs readers to append this to a simulated example.
                source = data["pages"]["classification"][0]["code"][2] + "\n" + source
            if lang == "rust" and "fn main(" not in source:
                source = (
                    "fn main() -> Result<(), Box<dyn std::error::Error>> {\n"
                    + source
                    + "\nOk(())\n}"
                )
            yield f"{page.stem} block {i+1}", lang, source


def rust_outputs(work, crate, sources):
    # Build in batches to bound rustc memory. Each module has its own imports.
    deps = tomllib.loads((crate / "Cargo.toml").read_text())["dependencies"]
    (work / "Cargo.toml").write_text(f"""
[package]
name = "guidecheck"
version = "0.1.0"
edition = "2024"
[dependencies]
gannet = {{ path = {json.dumps(str(crate))}, features = ["arrow","polars-lazy","datasets"] }}
polars = {{ version = "{deps['polars']['version']}", default-features = false, features = ["lazy","dtype-struct"] }}
arrow = {{ version = "{deps['arrow']['version']}", default-features = false }}
[profile.dev]
debug = 0
incremental = false
[profile.dev.package.gannet]
opt-level = 3
""")
    (work / "src").mkdir(exist_ok=True)
    items = list(sources.items())
    for start in range(0, len(items), 500):
        batch = items[start : start + 500]
        modules, calls = [], []
        for i, (source, name) in enumerate(batch):
            modules.append(f"""// {name}
mod example_{i} {{
{source}
pub fn run() {{ main().unwrap(); }}
}}""")
            calls.append(f'println!("@@{i}"); example_{i}::run(); println!("@@end");')
        (work / "src/main.rs").write_text(
            "\n".join(modules + ["fn main() {", *calls, "}"])
        )
        run = subprocess.run(
            ["cargo", "run", "--quiet"], cwd=work, stdout=subprocess.PIPE, text=True
        )
        results = re.findall(r"^@@(\d+)\n(.*?)^@@end$", run.stdout, re.M | re.S)
        if run.returncode or len(results) != len(batch):
            raise RuntimeError(
                f"Rust batch beginning at {start}, check {batch[min(len(results),len(batch)-1)][1]}"
            )
        for (i, text), (source, _) in zip(results, batch, strict=True):
            assert source == batch[int(i)][0]
            yield source, text.strip()
        print(f"Ran {start+len(batch)}/{len(items)} Rust programs", flush=True)


def rust_value(text):
    # Translate Rust Debug output for options, diagnostic structs and tuples.
    text = re.sub(r"Some\((\d+)\)", r"\1", text)
    text = re.sub(
        r"LjungBox \{ q: ([^,]+), df: (\d+), p_value: ([^ ]+) \}", r"[\1, \2, \3]", text
    )
    text = re.sub(
        r"PeriodCandidate \{ period: (\d+), acf: ([^ ]+) \}", r"[\1, \2]", text
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return ast.literal_eval(re.sub(r"\bNaN\b", "None", text))


def python_value(value):
    if isinstance(value, pl.DataFrame):
        # Forecast expressions also return the one-based horizon column.
        if "mean" in value.columns:
            if "lower" not in value.columns and "upper" not in value.columns:
                return value["mean"].to_numpy()
            return [value[c].to_numpy() for c in ("mean", "lower", "upper")]
        assert value.width == 1, value.columns
        return value.to_series().to_numpy()
    if hasattr(value, "statistic") and hasattr(value, "df"):
        return [value.statistic, value.df, value.p_value]
    if hasattr(value, "acf") and hasattr(value, "period"):
        return [value.period, value.acf]
    if isinstance(value, (list, tuple)):
        return [python_value(v) for v in value]
    return value


def python_output(source):
    # Capture values before NumPy and Polars truncate their printed representations.
    outputs = []

    def capture(*values):
        outputs.append(python_value(values[0] if len(values) == 1 else values))

    exec(source, {"__name__": "__main__", "print": capture})
    (result,) = outputs
    return result


def compare(expected, actual, tolerance):
    if expected is None or actual is None:
        assert expected is actual
        return
    try:
        left, right = (np.asarray(v, dtype=float) for v in (expected, actual))
    except ValueError:  # DTW returns a distance and a variable-length alignment path.
        for a, b in zip(expected, actual, strict=True):
            compare(a, b, tolerance)
        return
    if left.ndim == 0 and right.shape == (1,):
        right = right[0]  # A Polars aggregate has one row.
    np.testing.assert_allclose(left, right, rtol=tolerance, atol=1e-9, equal_nan=True)
    assert left.shape == right.shape, (left.shape, right.shape)


def verify(work, crate, report):
    cases = list(examples(work))
    empty = {
        (chapter, dataset, row["label"])
        for chapter, datasets in alternatives["pages"].items()
        for dataset, rows in datasets.items()
        for row in rows
        if row.get("empty")
    }
    blocks = list(standalone())
    sources = {}
    for chapter, dataset, label, code in cases:
        for language, source in zip(LANGUAGES[:2], code[:2], strict=True):
            sources.setdefault(source, f"{chapter} {dataset} {label} {language}")
    for name, lang, source in blocks:
        if lang == "rust":
            sources[source] = name
    if (book / "ucr").exists():
        shutil.copytree(book / "ucr", work / "book/ucr")
    with contextlib.chdir(work):
        for name, lang, source in blocks:
            if lang == "python":
                exec(compile(source, name, "exec"), {"__name__": "__main__"})
        rust = dict(rust_outputs(work, crate, sources))
        rows = []
        for chapter, dataset, label, code in cases:
            tolerance = (
                1e-7
                if chapter.startswith("transforms-steps-")
                and label.startswith("Inverse ")
                else 1e-8
            )
            for i, (language, source) in enumerate(zip(LANGUAGES, code, strict=True)):
                try:
                    value = rust_value(rust[source]) if i < 2 else python_output(source)
                    if (chapter, dataset, label) in empty:
                        assert value == (None if label == "Detect period" else [])
                    elif i == 0:
                        expected = value
                        if not label.startswith("interactive "):
                            assert np.isfinite(np.asarray(expected, dtype=float)).any()
                    else:
                        compare(expected, value, tolerance)
                except Exception as error:
                    raise RuntimeError(
                        f"{chapter} / {dataset} / {label} / {language}\n{source}"
                    ) from error
            rows.append([chapter, dataset, label, *["Runs"] * 4, "Match"])
    print(
        f"{len(rows)} four-tab cases matched and {len(blocks)} standalone snippets ran."
    )
    if report:
        with report.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Chapter", "Dataset", "Example", *LANGUAGES, "Result"])
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path)
    parser.add_argument(
        "--crate", type=Path, default=book.parent, help="Extracted Cargo package"
    )
    args = parser.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    with tempfile.TemporaryDirectory() as temp:
        verify(Path(temp).resolve(), args.crate.resolve(), args.report)
