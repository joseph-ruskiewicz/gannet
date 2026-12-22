"""Regenerate RESULTS.md from the per-run measurements."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

root = Path(__file__).parent
parser = argparse.ArgumentParser()
parser.add_argument("--expanded", action="store_true")
expanded = parser.parse_args().expanded
source = "expanded.json" if expanded else "results.json"
data = json.loads((root / source).read_text())
runs = data["runs"]
names = {r["dataset"]: r for r in runs}
methods = list(dict.fromkeys(r["method"] for r in runs))
if expanded:
    assert list(names) == (root / "expanded.txt").read_text().split()
else:
    assert len(names) == 6
assert set(methods) == {"DTW-1NN", "Catch22", "MiniROCKET"}
assert len(runs) == len(names) * 18
for r in runs:
    assert all(r[k] == names[r["dataset"]][k] for k in ("train", "test", "length", "classes"))
    assert 0 <= r["correct"] <= r["test"] and min(r["fit_ms"], r["predict_ms"]) > 0


def summarize(method, dataset, library, measurements=runs):
    rows = [r for r in measurements if (r["method"], r["dataset"], r["library"])
            == (method, dataset, library)]
    assert sorted(r["seed"] for r in rows) == [42, 43, 44]
    return (mean(100 * r["correct"] / r["test"] for r in rows),
            median(r["fit_ms"] for r in rows), median(r["predict_ms"] for r in rows),
            median(r["fit_ms"] + r["predict_ms"] for r in rows))


def table(lines, title, rows):
    lines.extend([f"## {title}", "",
                  "| Model or dataset | Accuracy (%) | Fit (ms) | Predict (ms) | Total (ms) | aeon time / Gannet time |",
                  "|---|---:|---:|---:|---:|---:|"])
    for name, g, a in rows:
        cells = [f"{x:.2f} / {y:.2f}" for x, y in zip(g, a)]
        lines.append("| " + " | ".join([name, *cells, f"{a[3]/g[3]:.2f}×"]) + " |")
    lines.append("")


lines = ["# UCR classification results", "",
         "Each pair shows **Gannet / aeon**. A ratio above 1 means Gannet took less time.",
         "Accuracy averages three seeds. Times are medians across those runs, including",
         "a separate median for fit plus prediction on the entire test split.", "",
         ("The summary weights all datasets equally for accuracy and sums their" if expanded else
          "The summary weights all six datasets equally for accuracy and sums their"),
         f"median times. See [method and reproduction steps](README.md) and [raw runs]({source}).", ""]
details = {}
summary = []
for method in methods:
    rows = [(n, summarize(method, n, "gannet"), summarize(method, n, "aeon")) for n in names]
    details[method] = rows
    totals = [tuple((mean if i == 0 else sum)(r[j][i] for r in rows) for i in range(4))
              for j in (1, 2)]
    summary.append((method, *totals))
table(lines, f"{len(names)}-dataset summary" if expanded else "Six-dataset summary", summary)
if expanded:
    lines += ["## Across datasets", "",
              "Accuracy wins, ties and losses compare Gannet with aeon by total correct",
              "predictions over the three seeds on each dataset. Median speedup gives",
              "each dataset one vote. Faster counts use unrounded fit plus prediction times.", "",
              "| Classifier | Accuracy wins / ties / losses | Gannet faster | Median speedup |",
              "|---|---:|---:|---:|"]
    for method, rows in details.items():
        gaps = [sum(r["correct"] * (1 if r["library"] == "gannet" else -1)
                    for r in runs if r["method"] == method and r["dataset"] == name)
                for name in names]
        ratios = [a[3]/g[3] for _, g, a in rows]
        lines.append(f"| {method} | {sum(d > 0 for d in gaps)} / {gaps.count(0)} / "
                     f"{sum(d < 0 for d in gaps)} | {sum(r > 1 for r in ratios)} of {len(names)} "
                     f"| {median(ratios):.2f}× |")
    lines += ["", "This selected subset favors problems that fit an unrestricted DTW",
              "comparison. It doesn't establish rankings across the full archive.", ""]
else:
    baseline = json.loads((root / "baseline.json").read_text())["runs"]
    lines += ["## MiniROCKET before and after optimization", "",
              "Gannet median fit plus prediction time in milliseconds. Accuracy changes",
              "are in percentage points. The [baseline](baseline.json) is a separate",
              "run on the same machine, so small differences can reflect timing noise.", "",
              "| Dataset | Before | After | Speedup | Accuracy change |",
              "|---|---:|---:|---:|---:|"]
    before_total = after_total = change = 0.
    for name, current, _ in details["MiniROCKET"]:
        old = summarize("MiniROCKET", name, "gannet", baseline)
        before_total += old[3]
        after_total += current[3]
        change += current[0] - old[0]
        lines.append(f"| {name} | {old[3]:.2f} | {current[3]:.2f} | "
                     f"{old[3]/current[3]:.2f}× | {current[0]-old[0]:+.2f} |")
    lines += [f"| All six | {before_total:.2f} | {after_total:.2f} | "
              f"{before_total/after_total:.2f}× | {change/len(names):+.2f} |", ""]
for method, rows in details.items():
    table(lines, method, rows)
lines += ["## Original splits", "", "| Dataset | Train | Test | Length | Classes |",
          "|---|---:|---:|---:|---:|"]
for name, r in names.items():
    lines.append(f"| {name} | {r['train']} | {r['test']} | {r['length']} | {r['classes']} |")
lines += ["", f"{data['platform']}, Python {data['python']}, " +
          ", ".join(f"{k} {v}" for k, v in data["versions"].items()) + "."]
(root / ("EXPANDED.md" if expanded else "RESULTS.md")).write_text("\n".join(lines) + "\n")
