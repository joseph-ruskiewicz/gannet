"""Small classic time series and a labeled generator, for examples, docs
and tests.

Each series ships inside the package, so loading one needs no file and
no network::

    import gannet_ts as gt
    import gannet_ts.datasets as gd

    air = gd.air_passengers()
    gt.stl(air.values, air.period)

=========================  =========================================  ======  ======
Loader                     Series                                     Length  Period
=========================  =========================================  ======  ======
:func:`air_passengers`     Monthly airline passengers, 1949–1960      144     12
:func:`co2`                Monthly CO2 at Mauna Loa, 1959–1997        468     12
:func:`sunspots`           Yearly sunspot numbers, 1700–2008          309     –
:func:`lynx`               Yearly Canadian lynx trappings, 1821–1934  114     –
:func:`nile`               Yearly flow of the Nile at Aswan           100     –
=========================  =========================================  ======  ======

:func:`cbf` generates the Cylinder-Bell-Funnel set, three labeled classes
of series, for clustering and distances.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gannet_ts import _internal

__all__ = [
    "Dataset",
    "LabeledDataset",
    "air_passengers",
    "cbf",
    "co2",
    "list_datasets",
    "load",
    "lynx",
    "nile",
    "sunspots",
]


@dataclass(frozen=True)
class Dataset:
    """A bundled series and its details."""

    #: The name :func:`load` finds it by, which is also its loader's name.
    name: str
    #: What the series measures, with its unit.
    description: str
    #: The observations, oldest first.
    values: np.ndarray
    #: The seasonal period in observations, or ``None`` if the series has
    #: no fixed one. Sunspots and lynx cycle, but not on a fixed period.
    period: int | None
    #: How often the series is observed: ``"monthly"`` or ``"yearly"``.
    frequency: str
    #: When the first observation falls: ``YYYY`` for a yearly series and
    #: ``YYYY-MM`` for a monthly one.
    start: str
    #: Where the series was published.
    source: str


@dataclass(frozen=True)
class LabeledDataset:
    """Series with a class label each."""

    #: One series per row, grouped by class.
    x: np.ndarray
    #: The class of each series, an index into ``class_names``.
    y: np.ndarray
    #: The name of each class.
    class_names: tuple[str, ...]


def list_datasets() -> list[Dataset]:
    """Every bundled series, in the order of the table above."""
    return [Dataset(*fields) for fields in _internal.dataset_list()]


def load(name: str) -> Dataset:
    """The bundled series called ``name``."""
    fields = _internal.dataset(name)
    if fields is None:
        names = ", ".join(d.name for d in list_datasets())
        raise ValueError(f"no dataset called {name!r}; the bundled series are {names}")
    return Dataset(*fields)


def air_passengers() -> Dataset:
    """Monthly international airline passengers, in thousands, from
    January 1949 to December 1960. Trend with seasonal swings that grow
    with the level, so it suits multiplicative decomposition and Box-Cox."""
    return load("air_passengers")


def co2() -> Dataset:
    """Monthly atmospheric CO2 at Mauna Loa, in parts per million, from
    January 1959 to December 1997. A smooth trend with a steady yearly
    cycle. February to April 1964 were missing and are interpolated."""
    return load("co2")


def sunspots() -> Dataset:
    """Yearly mean sunspot numbers from 1700 to 2008. Cycles of about
    eleven years whose length and height vary."""
    return load("sunspots")


def lynx() -> Dataset:
    """Yearly Canadian lynx trappings from 1821 to 1934. Sharp cycles of
    about ten years."""
    return load("lynx")


def nile() -> Dataset:
    """Yearly flow of the Nile at Aswan, in 10^8 cubic metres, from 1871
    to 1970. No trend or season, with a drop in level near 1898."""
    return load("nile")


def cbf(n_per_class: int, *, seed: int = 0) -> LabeledDataset:
    """The Cylinder-Bell-Funnel set (Saito, 1994): ``n_per_class`` series
    of each of three shapes, 128 points long, repeatable from ``seed``.

    Each series is noise with one raised stretch. A cylinder holds its
    height across the stretch, a bell ramps up to it, and a funnel starts
    at it and ramps down. The classes are 0, 1 and 2 in that order, and
    the rows come grouped by class.
    """
    x, y, class_names = _internal.cbf(n_per_class, seed)
    return LabeledDataset(x, np.asarray(y, dtype=np.int64), tuple(class_names))
