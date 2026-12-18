"""Execute the exact programs in a built Topcoat guide and compare stdout."""

import ast
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from check import data, book, alternatives

languages = ("Rust", "Rust + Polars", "Python", "Python + Polars")
cases = []
empty_results = set()
for chapter, charts in data["pages"].items():
    for name, recipes in alternatives["pages"][chapter].items():
        empty_results.update((chapter, name, r["label"]) for r in recipes if r.get("empty"))
        cases.extend((chapter, name, item["label"], item["code"]) for item in recipes)
    cases.extend((chapter, "chart", item["label"], item["code"]) for item in charts)
    cases.extend(
        (chapter, "inline", tag, code)
        for tag, code in data["inline"].get(chapter, {}).items()
    )


def build_rust():
    # Each main is unchanged, with no imports or fixtures shared between modules.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=book.parent / "tests", prefix="topcoat_", suffix=".rs"
    ) as f:
        f.write("#![allow(unused_imports)]\n")
        for i, (chapter, _, tag, code) in enumerate(cases):
            for j, source in enumerate(code[:2]):
                key = f"{i}_{j}"
                f.write(f"""// {chapter} {tag}
mod example_{key} {{
{source}
#[test]
fn run() {{
    println!("@@{key}");
    main().unwrap();
    println!("@@end");
}}
}}
""")
        f.flush()
        name = Path(f.name).stem
        output = subprocess.check_output(
            [
                "cargo",
                "test",
                "--all-features",
                "--test",
                name,
                "--no-run",
                "--message-format=json-render-diagnostics",
            ],
            cwd=book.parent,
            text=True,
        )
    for line in output.splitlines():
        artifact = json.loads(line)
        if artifact.get("executable") and artifact["target"]["name"] == name:
            return artifact["executable"]
    raise RuntimeError("Cargo did not return the test executable")


def execute(binary, i, j, source):
    # Run each snippet in a new process, even when two pages share a recipe.
    if j < 2:
        key = f"{i}_{j}"
        output = subprocess.check_output(
            [binary, "--exact", f"example_{key}::run", "--nocapture"], text=True
        )
        return output.split(f"@@{key}\n", 1)[1].split("\n@@end", 1)[0]
    return subprocess.check_output([sys.executable, "-I", "-c", source], text=True)


def parse(text):
    values = ast.literal_eval(re.sub(r"\b(?:NaN|nan)\b", "None", text.strip()))
    result = np.asarray(values, dtype=float)
    assert np.isfinite(result).any(), text
    return result


def verify():
    binary = build_rust()
    with ThreadPoolExecutor(max_workers=4) as workers:
        jobs = {
            (i, j): workers.submit(execute, binary, i, j, source)
            for i, (*_, code) in enumerate(cases)
            for j, source in enumerate(code)
        }
    rows = []
    for i, (chapter, kind, tag, code) in enumerate(cases):
        outputs = []
        for j in range(4):
            try:
                text = jobs[i, j].result()
                if (chapter, kind, tag) in empty_results:
                    expected = "None" if tag == "Detect period" else "[]"
                    assert text.strip() == expected, text
                    result = np.array([])
                else:
                    result = parse(text)
                for other in outputs:
                    assert result.shape == other.shape, (result.shape, other.shape)
                    np.testing.assert_allclose(
                        result, other, rtol=1e-8, atol=1e-9, equal_nan=True
                    )
                outputs.append(result)
            except Exception as exc:
                print(chapter, tag, languages[j], str(exc)[:280])
        if len(outputs) == 4:
            rows.append([chapter, kind, tag, *["Runs"] * 4, "Match", outputs[0].size])
    print(len(rows), "of", len(cases), "matched")
    if len(rows) != len(cases):
        sys.exit(1)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(
                [
                    "Chapter",
                    "Type",
                    "Example",
                    *languages,
                    "Result",
                    "Values per variant",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    verify()
