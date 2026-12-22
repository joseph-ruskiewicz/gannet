"""Read bench_neural JSON lines from stdin and report matched CPU forecasts."""
import json
import math
import statistics
import sys
import time
from collections import defaultdict

import torch
from torch import nn
from torch.nn import functional as F


def forecast(case, name):
    c, h = case["context"], len(case["actual"])
    state = case["seed"]

    def linear(inputs, outputs):
        nonlocal state
        layer = nn.Linear(inputs, outputs)
        weights = []
        for _ in range(inputs * outputs):
            state = (1664525 * state + 1013904223) % 2**32
            weights.append((state / 2**31 - 1) / math.sqrt(inputs))
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(weights).reshape(inputs, outputs).T)
            layer.bias.zero_()
        return layer

    class DLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.trend = linear(c, h)
            self.remainder = linear(c, h)

        def prepare(self, x):
            k = case["kernel"]
            padded = F.pad(x[:, None], (k // 2, k // 2), mode="replicate")
            trend = F.avg_pool1d(padded, k, stride=1)[:, 0]
            return x - trend, trend

        def forward(self, inputs):
            remainder, trend = inputs
            return self.trend(trend) + self.remainder(remainder)

    class NBeats(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList()
            w = case["width"]
            for i in range(case["blocks"]):
                layers = nn.Sequential()
                for j in range(4):
                    layers.append(linear(c if j == 0 else w, w))
                    layers.append(nn.ReLU())
                block = nn.ModuleDict({"layers": layers, "forecast": linear(w, h)})
                if i + 1 < case["blocks"]:
                    block["backcast"] = linear(w, c)
                self.blocks.append(block)

        def prepare(self, x):
            return x

        def forward(self, x):
            total = 0
            for block in self.blocks:
                hidden = block["layers"](x)
                total = total + block["forecast"](hidden)
                if "backcast" in block:
                    x = x - block["backcast"](hidden)
            return total

    y = torch.tensor(case["train"], dtype=torch.float64)
    mean, scale = y.mean(), y.std(correction=0)
    if scale == 0:
        scale = 1.0
    z = ((y - mean) / scale).float()
    windows = z.unfold(0, c + h, 1)
    model = {"DLinear": DLinear, "N-BEATS": NBeats}[name]()
    x = model.prepare(windows[:, :c].contiguous())
    target = windows[:, c:].contiguous()
    optimizer = torch.optim.Adam(model.parameters(), lr=case["lr"], eps=1e-8)
    for _ in range(case["epochs"]):
        optimizer.zero_grad()
        F.mse_loss(model(x), target).backward()
        optimizer.step()
    with torch.no_grad():
        out = model(model.prepare(z[None, -c:]))
        return (out[0].double() * scale + mean).tolist()


def main():
    torch.set_num_threads(1)
    scores = defaultdict(list)
    times = defaultdict(list)
    differences = defaultdict(list)
    first_step = defaultdict(list)
    cases = [json.loads(line) for line in sys.stdin]
    if not cases:
        raise ValueError("expected JSON lines from bench_neural")
    for case in cases:
        series = case["series"]
        actual = case["actual"]
        for row in case["results"]:
            name = row["name"]
            predictions = [(name, row["values"], row["ms"])]
            if name in ("DLinear", "N-BEATS"):
                predictions[0] = ("Burn " + name, row["values"], row["ms"])
                if not scores[series, "PyTorch " + name]:
                    forecast(case, name)
                one = forecast(dict(case, epochs=1), name)
                for a, b in zip(one, case["first_step"][name], strict=True):
                    first_step[name].append(abs(a - b))
                    if not math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-5):
                        raise ValueError(f"{series} {name} first step mismatch {a} vs {b}")
                samples = []
                for _ in range(3):
                    start = time.perf_counter()
                    values = forecast(case, name)
                    samples.append((time.perf_counter() - start) * 1000)
                ms = statistics.median(samples)
                predictions.append(("PyTorch " + name, values, ms))
                differences[name].extend(
                    abs(a - b) for a, b in zip(values, row["values"], strict=True)
                )
            for label, values, ms in predictions:
                if not all(map(math.isfinite, values)):
                    raise ValueError(f"non-finite forecast for {label}")
                scores[series, label].extend(
                    a - b for a, b in zip(actual, values, strict=True)
                )
                times[label].append(ms)

    print(f"PyTorch {torch.__version__}, {len(cases)} forecast origins.\n")
    print("| Series | Model | RMSE | MAE |")
    print("|---|---|---:|---:|")
    for (series, label), errors in scores.items():
        rmse = math.sqrt(statistics.mean(e * e for e in errors))
        mae = statistics.mean(map(abs, errors))
        print(f"| {series} | {label} | {rmse:.5f} | {mae:.5f} |")
    print("\n| Model | Median fit + forecast (ms) |")
    print("|---|---:|")
    for label, samples in times.items():
        print(f"| {label} | {statistics.median(samples):.4f} |")
    for name, errors in differences.items():
        print(f"\n{name} maximum absolute Burn–PyTorch forecast difference "
              f"was {max(first_step[name]):.6g} at step 1 and {max(errors):.6g} at step 100.")


if __name__ == "__main__":
    main()
