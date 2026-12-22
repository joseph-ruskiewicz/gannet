"""Seasonal defaults and regular observation calendars shared by datasets and fits."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index
import numpy as np

UNITS = {
    "yearly": ("Y", 1),
    "quarterly": ("M", 3),
    "monthly": ("M", 1),
    "weekly": ("D", 7),
    "daily": ("D", 1),
    "half_hourly": ("m", 30),
}


def resolve_period(y, period, *, optional=False, cycles=0):
    """An explicit value, including zero for nonseasonal models, takes priority."""
    if period is None:
        period = getattr(y, "period", None)
        if period is None:
            if optional:
                return 0
            name = getattr(y, "name", "This series")
            raise ValueError(
                f"{name} has no fixed seasonal period. Supply period= with the number of observations per cycle."
            )
    try:
        period = index(period)
    except TypeError:
        raise ValueError("period must be an integer number of observations") from None
    if cycles and period >= 2 and len(y) < cycles * period:
        raise ValueError(
            f"Series too short for period={period}. Need at least {cycles * period} observations, got {len(y)}. Use more history or a shorter period."
        )
    return period


def model_params(y, model, params):
    if not isinstance(model, str):
        return params
    required = model in ("seasonal_naive", "stl")
    if required or model in ("auto_arima", "auto_ets", "holt_winters", "theta"):
        period = resolve_period(
            y,
            params.get("period"),
            optional=not required,
            cycles={"seasonal_naive": 1, "stl": 2}.get(model, 0),
        )
        return dict(params, period=period)
    return params


@dataclass(frozen=True)
class Calendar:
    start: str
    frequency: str
    length: int

    def dates(self, offset, count):
        unit, step = UNITS[self.frequency]
        start = self.start
        if self.frequency == "quarterly":
            year, quarter = start.split("-Q")
            if quarter not in ("1", "2", "3", "4"):
                raise ValueError("Quarter must be Q1 through Q4")
            start = f"{year}-{3 * int(quarter) - 2:02}"
        dates = np.datetime64(start, unit) + np.arange(offset, offset + count) * step
        return dates.astype("datetime64[ms]" if unit == "m" else "datetime64[D]")

    def start_at(self, offset):
        unit, _ = UNITS[self.frequency]
        date = np.datetime_as_string(self.dates(offset, 1)[0], unit=unit)
        if self.frequency == "quarterly":
            return f"{date[:4]}-Q{(int(date[5:7])-1)//3+1}"
        return str(date)
