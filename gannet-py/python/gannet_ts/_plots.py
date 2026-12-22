"""Optional plotting helpers. Matplotlib is imported only on demand."""

import numpy as np


def plot_series(data, *, ax=None, kind="series", period=None):
    """Visualize values, seasonal cycles, or missing observations."""
    from ._calendar import resolve_period
    import matplotlib.pyplot as plt

    y = data.to_numpy()
    if not y.size:
        raise ValueError("Select at least one observation to plot.")
    if kind not in ("series", "seasonal", "missing"):
        raise ValueError("Choose series, seasonal or missing.")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    axis = getattr(data, "dates", None)
    if axis is None:
        axis = getattr(data, "timestamps", None)
    if axis is None:
        axis = np.arange(y.shape[-1])
    if kind == "seasonal":
        if y.ndim != 1:
            raise ValueError("Select a single series before comparing seasonal cycles.")
        period = resolve_period(data, period, cycles=2)
        if period < 2:
            raise ValueError("A seasonal plot requires a period of at least 2.")
        for i in range(0, len(y), period):
            cycle = y[i : i + period]
            ax.plot(np.arange(1, len(cycle) + 1), cycle, color="#188575", alpha=0.45)
        ax.set_xlabel("Observation within cycle")
    elif kind == "missing":
        missing = ~np.isfinite(y)
        if y.ndim == 2:
            ax.imshow(
                missing,
                aspect="auto",
                interpolation="nearest",
                cmap="Greys",
                vmin=0,
                vmax=1,
            )
            ax.set_ylabel("Series")
        else:
            ax.step(axis, missing.astype(int), where="mid", color="#ad482e")
            ax.set_yticks([0, 1], ["Observed", "Missing"])
    else:
        ax.plot(axis, y.T, linewidth=1.4, alpha=0.6 if y.ndim == 2 else 1)
        if hasattr(data, "unit"):
            ax.set_xlabel(data.unit)
    ax.set_title(
        getattr(data, "description", "") or getattr(data, "name", type(data).__name__),
        loc="left",
    )
    ax.grid(axis="y", alpha=0.2)
    return ax
