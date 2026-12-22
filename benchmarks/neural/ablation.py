"""Summarize per-seed scores emitted by the ablate_nbeats example."""
import csv
from statistics import mean, geometric_mean
import sys


def summarize(path):
    rows = {}
    with open(path, newline="") as file:
        for row in csv.DictReader(file):
            key = (row["series"], int(row["mask"]), int(row["seed"]))
            if key in rows:
                raise ValueError(f"duplicate row {key}")
            rows[key] = float(row["rmse"]), float(row["mae"])
    names = list(dict.fromkeys(key[0] for key in rows))
    masks = sorted({key[1] for key in rows})
    if not names or 0 not in masks:
        raise ValueError("missing original benchmark")
    scores = {}
    for mask in masks:
        scores[mask] = [
            [mean(rows[name, mask, seed][metric] for seed in range(42, 47))
             for name in names]
            for metric in range(2)
        ]

    def ratio(mask, metric):
        return geometric_mean(
            a / b for a, b in zip(scores[mask][metric], scores[0][metric])
        )

    print("| Mask |", " | ".join(names), "| RMSE change | MAE change |")
    print("|---:" * (len(names) + 3) + "|")
    for mask in masks:
        errors = " | ".join(f"{x:.4f}" for x in scores[mask][0])
        changes = " | ".join(f"{ratio(mask, i) - 1:+.1%}" for i in (0, 1))
        print(f"| {mask} | {errors} | {changes} |")
    if masks == list(range(16)):
        print("\nMean effect on relative RMSE across the eight paired configurations\n")
        for bit, label in [(1, "Last value"), (2, "Reverse"), (4, "Linear first"), (8, "Random bias")]:
            delta = geometric_mean(
                ratio(mask + bit, 0) / ratio(mask, 0) for mask in masks if not mask & bit
            )
            print(f"- {label} {delta - 1:+.1%}")
        print("\nLowest geometric mean RMSE ratio at mask", min(masks, key=lambda m: ratio(m, 0)))


if __name__ == "__main__":
    summarize(sys.argv[1])
