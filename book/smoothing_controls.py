"""Precompute the static guide's sliders with the same programs readers run."""

import re


def parameter(item):
    label = item["label"]
    if label == "Moving average":
        return "window", 12
    if label == "Exponential smoothing":
        return "alpha", 0.3
    if "times" in item:
        return "span", float(re.search(r"gt.loess\(y, ([.\d]+)", item["code"][2])[1])
    return "span", 0.3


def adjust(item, value):
    _, default = parameter(item)
    pattern = rf"(?<![\d.]){re.escape(str(default))}(?![\d.])"
    code = []
    for source in item["code"]:
        changed, n = re.subn(pattern, str(value), source)
        assert n == 1, (item["label"], source)
        code.append(changed)
    recipe = dict(item, code=code, overlay="out" in item)
    if "times" in item:
        recipe["note"] = item["note"].split(" Local linear")[0]
    elif item["label"] == "LOESS":
        recipe["label"] = f"LOESS · {value:.0%} span"
    return recipe


def generate(items, alternatives, values):
    import numpy as np

    settings = {}
    for base in items:
        for item in [base, *alternatives[id(base)]]:
            param, default = parameter(item)
            if param == "window":
                steps = list(range(1, 37))
            else:
                increment = 1 if "times" in item and not item.get("calendar") else 5
                steps = [i / 100 for i in range(increment, 101, increment)]
            outputs = []
            for value in steps:
                code = adjust(item, value)["code"]
                results = []
                for source in code[2:]:
                    exec(source, {"print": results.append})
                np.testing.assert_allclose(*results, rtol=1e-8, atol=1e-9)
                outputs.append(
                    float(results[0]) if np.isscalar(results[0]) else values(results[0])
                )
            assert outputs[steps.index(default)] == item.get("out", item.get("score"))
            settings.setdefault(item["data"], {})[item["label"]] = {
                "param": param,
                "default": default,
                "steps": list(steps),
                "outputs": outputs,
            }
    return settings
