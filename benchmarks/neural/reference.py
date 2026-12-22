"""Benchmark Nixtla's published modules on the windows used by bench_neural."""
import json
import logging
import math
import statistics as stats
import sys
import time
from collections import defaultdict

import neuralforecast
import torch
from neuralforecast.losses.pytorch import MSE
from neuralforecast.models import DLinear, NBEATS


def predict(case, name):
    c, h = case["context"], len(case["actual"])
    params = dict(input_size=c, h=h, loss=MSE(), random_seed=case["seed"])
    if name == "DLinear":
        model = DLinear(**params, moving_avg_window=case["kernel"])
    else:
        width = case["width"]
        model = NBEATS(
            **params, stack_types=["identity"], n_blocks=[case["blocks"]],
            mlp_units=[[width, width]] * 3, shared_weights=False,
        )

    y = torch.tensor(case["train"], dtype=torch.float64)
    mean, scale = y.mean(), y.std(correction=0)
    if scale == 0:
        scale = 1.0
    z = ((y - mean) / scale).float()
    windows = z.unfold(0, c + h, 1)

    def batch(x):
        x = x.contiguous().unsqueeze(-1)
        return {"insample_y": x, "insample_mask": torch.ones_like(x)}

    inputs = batch(windows[:, :c])
    target = windows[:, c:].contiguous()
    optimizer = torch.optim.Adam(model.parameters(), lr=case["lr"], eps=1e-8)
    model.train()
    for _ in range(case["epochs"]):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(inputs).squeeze(-1), target)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        output = model(batch(z[None, -c:]))[0, :, 0]
        return (output.double() * scale + mean).tolist()


def main():
    logging.getLogger("lightning_fabric").setLevel(logging.WARNING)
    torch.set_num_threads(1)
    cases = [json.loads(line) for line in sys.stdin]
    seeds = sorted({case["seed"] for case in cases})
    if not seeds:
        raise ValueError("expected bench_neural JSON lines")
    scores = defaultdict(lambda: defaultdict(list))
    times = defaultdict(list)
    warmed = set()
    origins = set()
    for case in cases:
        series, seed = case["series"], case["seed"]
        origin = (series, seed, len(case["train"]))
        if origin in origins:
            raise ValueError(f"duplicate origin {origin}")
        origins.add(origin)
        actual = case["actual"]
        for row in case["results"]:
            name = row["name"]
            neural = name in ("DLinear", "N-BEATS")
            if not neural and seed != seeds[0]:
                continue
            label = "Burn " + name if neural else name
            runs = [(label, row["values"], row["ms"])]
            if neural:
                if (series, name) not in warmed:
                    predict(case, name)
                    warmed.add((series, name))
                samples = []
                for _ in range(3):
                    start = time.perf_counter()
                    values = predict(case, name)
                    samples.append(1000 * (time.perf_counter() - start))
                runs.append(("Nixtla " + name, values, stats.median(samples)))
            for label, values, ms in runs:
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"invalid forecast for {origin}, {label}")
                scores[series, label][seed].extend(
                    a - b for a, b in zip(actual, values, strict=True)
                )
                times[label].append(ms)

    print(f"NeuralForecast {neuralforecast.__version__}, PyTorch {torch.__version__}. "
          f"Seeds {', '.join(map(str, seeds))}.\n")
    print("| Series | Model | Mean RMSE | Seed SD | Mean MAE |")
    print("|---|---|---:|---:|---:|")
    for (series, label), by_seed in scores.items():
        neural = label.startswith(("Nixtla ", "Burn "))
        if len(by_seed) != (len(seeds) if neural else 1) or any(
            len(errors) != 36 for errors in by_seed.values()
        ):
            raise ValueError(f"incomplete benchmark for {series}, {label}")
        rmses = [math.sqrt(stats.mean(x*x for x in errors)) for errors in by_seed.values()]
        maes = [stats.mean(map(abs, errors)) for errors in by_seed.values()]
        sd = f"{stats.stdev(rmses):.4f}" if len(rmses) > 1 else "—"
        print(f"| {series} | {label} | {stats.mean(rmses):.4f} | {sd} | {stats.mean(maes):.4f} |")
    print("\n| Model | Median fit + forecast (ms) | Middle 50% (ms) |\n|---|---:|---:|")
    for label, samples in times.items():
        lo, median, hi = stats.quantiles(samples, method="inclusive")
        print(f"| {label} | {median:.4f} | {lo:.4f}–{hi:.4f} |")


if __name__ == "__main__":
    main()
