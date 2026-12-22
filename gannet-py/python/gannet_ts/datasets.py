"""Real and synthetic time series, for examples, docs
and tests.

The default loaders work offline::

    import gannet_ts as gt
    import gannet_ts.datasets as gd

    air = gd.air_passengers()
    gt.stl(air)

=========================  =========================================  ======  ======
Loader                     Series                                     Length  Period
=========================  =========================================  ======  ======
:func:`air_passengers`     Monthly airline passengers, 1949–1960      144     12
:func:`co2`                Monthly CO2 at Mauna Loa, 1959–1997        468     12
:func:`sunspots`           Yearly sunspot numbers, 1700–2008          309     –
:func:`lynx`               Yearly Canadian lynx trappings, 1821–1934  114     –
:func:`nile`               Yearly flow of the Nile at Aswan           100     –
:func:`bike_sharing`       Daily bike rentals, 2011–2012              731     7
:func:`ausbeer`            Quarterly Australian beer production       218     4
:func:`a10`                Australian drug subsidies                  204     12
:func:`elecequip`          Electrical equipment index                 195     12
:func:`uschange`           Consumption and economic indicators        187     4
:func:`elecdemand`         Victorian electricity demand               17520   48
:func:`gasoline`           Weekly US gasoline supply                  1355    –
=========================  =========================================  ======  ======

:func:`tourism` holds 304 quarterly series with 80 observations each.
:func:`cbf` generates the Cylinder-Bell-Funnel set, three labeled classes
of series, for clustering and distances.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from operator import index
from ._calendar import Calendar
from ._tables import Tables, Measurements, Plottable

import numpy as np

from gannet_ts import _internal

# Keep the existing loader module and discover optional adapters beside it.
__path__ = [str(Path(__file__).with_suffix(""))]

UCI_ATTRIBUTION = _internal.UCI_ATTRIBUTION

__all__ = [
    "TimedSeries",
    "old_faithful",
    "online_retail",
    "bike_sharing_hourly",
    "co2_observed",
    "irregular_sampling",
    "UCI_ATTRIBUTION",
    "ActivityDataset",
    "Anomalies",
    "Changes",
    "Demand",
    "Sales",
    "a10",
    "elecequip",
    "uschange",
    "elecdemand",
    "gasoline",
    "Tourism",
    "tourism",
    "ausbeer",
    "bike_sharing",
    "human_activity",
    "anomalies",
    "change_points",
    "intermittent_demand",
    "hierarchical_sales",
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
class Dataset(Measurements):
    """A regular series with its calendar and optional named predictors."""

    #: The name :func:`load` finds it by, which is also its loader's name.
    name: str
    #: What the series measures, with its unit.
    description: str
    #: The observations, oldest first.
    values: np.ndarray
    #: The seasonal period in observations, or ``None`` if the series has
    #: no fixed one. Sunspots and lynx cycle, but not on a fixed period.
    period: int | None
    #: Half-hourly (half_hourly), daily, weekly, monthly, quarterly or yearly.
    frequency: str
    #: When the first observation falls: ``YYYY`` for yearly, ``YYYY-Qn`` for quarterly,
    #: ``YYYY-MM`` for monthly and ``YYYY-MM-DD`` for daily or weekly. Half-hourly data include the time.
    start: str
    #: Where the series was published.
    source: str
    #: Observations by feature, or None for a univariate series.
    predictors: np.ndarray | None = None
    predictor_names: tuple[str, ...] = ()

    def __post_init__(self):
        from ._calendar import UNITS

        if self.frequency not in UNITS:
            raise ValueError(
                f"Unknown frequency {self.frequency!r}. Choose from {', '.join(UNITS)}."
            )
        if self.values.ndim != 1:
            raise ValueError("Dataset requires one target per observation")
        if self.period is not None and (
            not isinstance(self.period, (int, np.integer)) or self.period < 2
        ):
            raise ValueError(
                "A seasonal cycle needs at least two observations. Use period=None if no fixed cycle is known."
            )
        try:
            aligned = self._calendar.start_at(0) == self.start
        except (ValueError, TypeError, IndexError):
            aligned = False
        if (
            not aligned
            or self.start == "NaT"
            or (self.frequency == "half_hourly" and self.start[-2:] not in ("00", "30"))
        ):
            examples = dict(
                yearly="2020",
                quarterly="2020-Q1",
                monthly="2020-01",
                weekly="2020-01-01",
                daily="2020-01-01",
                half_hourly="2020-01-01T00:00",
            )
            raise ValueError(
                f"Invalid {self.frequency} start. Use a period boundary such as {examples[self.frequency]}."
            )
        names = self.predictor_names
        if len(set(names)) != len(names) or any(
            not isinstance(k, str) or not k or k in ("date", "y") for k in names
        ):
            raise ValueError(
                "Predictor names must be unique, nonempty strings distinct from date and y"
            )
        if (names and self.predictors is None) or (
            self.predictors is not None and self.predictors.shape != (len(self), len(names))
        ):
            raise ValueError("Predictor dimensions must match observations and column names")

    def predictor_matrix(self, names):
        """Return named columns in the requested order without the target."""
        names = (names,) if isinstance(names, str) else tuple(names)
        if (
            not names
            or len(set(names)) != len(names)
            or not set(names).issubset(self.predictor_names)
        ):
            raise ValueError(
                f"Choose distinct predictor columns from {', '.join(self.predictor_names) or 'the supplied predictor matrix'}."
            )
        return self.predictors[:, [self.predictor_names.index(k) for k in names]]

    @classmethod
    def from_numpy(
        cls,
        values,
        *,
        start,
        frequency,
        period=None,
        name="custom",
        description="",
        source="",
        predictors=None,
        predictor_names=None,
    ):
        """Create a regular dataset from observations and optional predictor columns."""
        from collections.abc import Mapping
        from ._common import _matrix, _series

        if isinstance(predictors, Mapping):
            if predictor_names is not None:
                raise ValueError("Predictor mappings already supply their column names")
            predictor_names = tuple(predictors)
            predictors = np.column_stack(list(predictors.values())) if predictors else None
        if predictors is not None:
            predictors = _matrix(predictors)
            if predictor_names is None:
                predictor_names = tuple(f"x{i}" for i in range(predictors.shape[1]))
        return cls(
            name,
            description,
            _series(values),
            period,
            frequency,
            str(start),
            source,
            predictors,
            tuple(predictor_names) if predictor_names is not None else (),
        )

    @classmethod
    def from_frame(cls, frame, *, frequency, date="date", target="y", predictors=None, **metadata):
        """Read a pandas, Polars or Arrow table. Check spacing without reordering observations."""
        from ._calendar import UNITS

        if frequency not in UNITS:
            raise ValueError(f"Unknown frequency {frequency!r}. Choose from {', '.join(UNITS)}.")
        names = list(frame.column_names if hasattr(frame, "column_names") else frame.columns)
        if date == target or date not in names or target not in names:
            raise ValueError("Provide distinct date and target columns present in the table")
        if predictors is None:
            predictors = [k for k in names if k not in (date, target)]
        if isinstance(predictors, str):
            predictors = [predictors]
        if len(set(predictors)) != len(predictors) or any(
            k not in names or k in (target, date) for k in predictors
        ):
            raise ValueError("Predictors must be unique columns separate from the date and target")
        dates = np.asarray(frame[date].to_numpy())
        if not len(dates) or dates.dtype.kind in "iuf":
            raise ValueError("Provide a nonempty column of calendar dates")
        dates = dates.astype("datetime64[us]")
        if np.isnat(dates).any():
            raise ValueError("Dates cannot be missing")
        unit = UNITS[frequency][0]
        start = str(np.datetime_as_string(dates[0], unit=unit))
        if frequency == "quarterly":
            start = f"{start[:4]}-Q{(int(start[5:7])-1)//3+1}"
        data = cls.from_numpy(
            frame[target].to_numpy(),
            start=start,
            frequency=frequency,
            predictors={k: frame[k].to_numpy() for k in predictors},
            **metadata,
        )
        if not np.array_equal(data.dates, dates):
            raise ValueError(
                f"Dates must be consecutive {frequency} period starts in ascending order. Check gaps, duplicates and the frequency."
            )
        return data

    from_polars = from_frame
    from_pandas = from_frame
    from_arrow = from_frame

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            return self.values[key]
        start, stop, _ = key.indices(len(self))
        return replace(
            self,
            values=self.values[start:stop],
            start=self._calendar.start_at(start),
            predictors=None if self.predictors is None else self.predictors[start:stop],
        )

    def train_test_split(self, test_size: int) -> tuple[Dataset, Dataset]:
        """Hold out the last test_size observations, including matching predictors."""
        test_size = index(test_size)
        if not 0 < test_size < len(self):
            raise ValueError(
                f"test_size must leave both training and test data. Choose 1 through {len(self)-1}."
            )
        return self[:-test_size], self[-test_size:]

    def _columns(self) -> dict[str, np.ndarray]:
        columns = {"date": self.dates, "y": self.values}
        if self.predictors is not None:
            if self.predictors.shape != (len(self), len(self.predictor_names)):
                raise ValueError("Predictor dimensions must match observations and column names")
            columns.update(zip(self.predictor_names, self.predictors.T))
        return columns

    @property
    def _calendar(self):
        return Calendar(self.start, self.frequency, len(self))

    @property
    def dates(self):
        """Observation dates, with time retained for half-hourly data."""
        return self._calendar.dates(0, len(self))


@dataclass(frozen=True)
class LabeledDataset(Tables, Plottable):
    """Series with a class label each."""

    #: One series per row, grouped by class.
    x: np.ndarray
    #: The class of each series, an index into ``class_names``.
    y: np.ndarray
    #: The name of each class.
    class_names: tuple[str, ...]

    def to_numpy(self, *, copy=False):
        """Return the signal matrix. Labels remain available as y."""
        return self.x.copy() if copy else self.x

    def _columns(self):
        rows, width = self.x.shape
        columns = dict(
            series=np.repeat(np.arange(rows), width),
            sample=np.tile(np.arange(width), rows),
            y=self.x.ravel(),
            label=np.repeat(self.y, width),
            class_name=np.repeat(np.asarray(self.class_names)[self.y], width),
        )
        if isinstance(self, ActivityDataset):
            columns["subject"] = np.repeat(self.subjects, width)
        return columns


def list_datasets() -> list[Dataset]:
    """Every regular series in registry order. Panels use their own loaders."""
    return [Dataset(*fields[:-1], tuple(fields[-1])) for fields in _internal.dataset_list()]


def load(name: str) -> Dataset:
    """The regular series called ``name``."""
    fields = _internal.dataset(name)
    if fields is None:
        names = ", ".join(d.name for d in list_datasets())
        raise ValueError(f"no dataset called {name!r}; the bundled series are {names}")
    return Dataset(*fields[:-1], tuple(fields[-1]))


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


def a10() -> Dataset:
    """Australian anti-diabetic drug subsidies in millions of AUD, starting 1991-07."""
    return load("a10")


def elecequip() -> Dataset:
    """Euro area electrical equipment index, 2005 = 100, starting 1996-01."""
    return load("elecequip")


def uschange() -> Dataset:
    """US consumption growth in percent, starting 1970-Q1."""
    return load("uschange")


def elecdemand() -> Dataset:
    """Victorian electricity demand in GW, starting 2014-01-01T00:00."""
    return load("elecdemand")


def gasoline() -> Dataset:
    """US gasoline supplied in millions of barrels per day, starting 1991-02-02."""
    return load("gasoline")


@dataclass(frozen=True)
class Tourism(Measurements):
    """Quarterly overnight trips in thousands, one row per region and purpose."""

    state: tuple[str, ...]
    region: tuple[str, ...]
    purpose: tuple[str, ...]
    values: np.ndarray
    start: str = "1998-Q1"
    period: int = 4
    frequency: str = "quarterly"
    source: str = "Tourism Research Australia, via tsibble::tourism"

    def _columns(self):
        rows, width = self.values.shape
        dates = Calendar(self.start, self.frequency, width).dates(0, width)
        return dict(
            state=np.repeat(self.state, width),
            region=np.repeat(self.region, width),
            purpose=np.repeat(self.purpose, width),
            date=np.tile(dates, rows),
            y=self.values.ravel(),
        )


def tourism() -> Tourism:
    """304 domestic tourism series, 1998 Q1 through 2017 Q4."""
    state, region, purpose, values = _internal.tourism()
    return Tourism(tuple(state), tuple(region), tuple(purpose), values)


def ausbeer() -> Dataset:
    """Quarterly Australian beer production in megalitres, 1956 Q1 to 2010 Q2."""
    return load("ausbeer")


def bike_sharing() -> Dataset:
    """Daily Capital Bikeshare rentals, with calendar and observed weather columns.

    The two components of the rental count are excluded. See UCI_ATTRIBUTION.
    """
    return load("bike_sharing")


@dataclass(frozen=True)
class ActivityDataset(LabeledDataset):
    """UCI HAR body acceleration, X axis. Windows span 128 samples at 50 Hz."""

    subjects: np.ndarray


def human_activity(split: str = "train", *, root: str | Path | None = None) -> ActivityDataset:
    """Load the train or test partition of UCI HAR, keeping people separate.

    The offline sample has one window per person and activity. Pass the
    extracted UCI HAR Dataset directory to read all windows for that split.
    See UCI_ATTRIBUTION for source and sample selection.
    """
    x, y, classes, subjects = _internal.human_activity(split, root)
    return ActivityDataset(
        x,
        np.asarray(y, dtype=np.int64),
        tuple(classes),
        np.asarray(subjects, dtype=np.int64),
    )


@dataclass(frozen=True)
class Anomalies(Measurements):
    """Observed values, original series, and per-observation anomaly codes."""

    values: np.ndarray
    clean: np.ndarray
    labels: np.ndarray
    period: int
    class_names: tuple[str, ...] = ("normal", "spike", "dip", "flat_cycle")

    def _columns(self):
        return dict(step=np.arange(len(self)), y=self.values, clean=self.clean, label=self.labels)


def anomalies(n: int = 240, *, period: int = 24, seed: int = 0) -> Anomalies:
    """Inject a spike, dip and suppressed seasonal cycle. Nonzero labels mark events."""
    values, clean, labels = _internal.anomalies(n, period, seed)
    return Anomalies(values, clean, np.frombuffer(labels, dtype=np.uint8).copy(), period)


@dataclass(frozen=True)
class Changes(Measurements):
    """Noisy observations, underlying means and first indices of new segments."""

    values: np.ndarray
    levels: np.ndarray
    points: np.ndarray

    def _columns(self):
        steps = np.arange(len(self))
        return dict(
            step=steps, y=self.values, level=self.levels, change=np.isin(steps, self.points)
        )


def change_points(n: int = 240, *, n_changes: int = 3, seed: int = 0) -> Changes:
    """Generate a series with alternating upward and downward shifts."""
    values, levels, points = _internal.synthetic_changes(n, n_changes, seed)
    return Changes(values, levels, np.asarray(points, dtype=np.int64))


@dataclass(frozen=True)
class Demand(Measurements):
    """Unit demand per day and probability of an order."""

    values: np.ndarray
    probability: float

    def _columns(self):
        return dict(day=np.arange(len(self)), y=self.values)


def intermittent_demand(n: int = 365, *, probability: float = 0.15, seed: int = 0) -> Demand:
    """Generate independent daily orders of 1 to 10 units, zero on other days."""
    return Demand(_internal.intermittent_demand(n, probability, seed), probability)


@dataclass(frozen=True)
class Sales(Measurements):
    """Node-by-day sales, node names and parent row indices. The root has parent -1."""

    values: np.ndarray
    names: tuple[str, ...]
    parents: np.ndarray
    period: int = 7

    def _columns(self):
        rows, width = self.values.shape
        return dict(
            node=np.repeat(self.names, width),
            parent=np.repeat(self.parents, width),
            day=np.tile(np.arange(width), rows),
            y=self.values.ravel(),
        )


def hierarchical_sales(
    n: int = 365, *, regions: int = 3, stores_per_region: int = 4, seed: int = 0
) -> Sales:
    """Daily sales with weekly seasonality and exact store, region and overall totals."""
    values, names, parents = _internal.hierarchical_sales(n, regions, stores_per_region, seed)
    return Sales(values, tuple(names), np.asarray(parents, dtype=np.int64))


@dataclass(frozen=True)
class TimedSeries(Measurements):
    """Elapsed times, measurements, time unit and optional noise-free signal."""

    timestamps: np.ndarray
    values: np.ndarray
    unit: str
    truth: np.ndarray | None

    def _columns(self):
        columns = dict(timestamp=self.timestamps, y=self.values)
        if self.truth is not None:
            columns["truth"] = self.truth
        return columns


def old_faithful() -> TimedSeries:
    """Eruption durations in minutes, timed from the first eruption."""
    return TimedSeries(*_internal.timed_dataset("old_faithful", 0, 0))


def online_retail() -> TimedSeries:
    """Positive non-cancelled units per active minute from 2010-12-01 08:26."""
    return TimedSeries(*_internal.timed_dataset("online_retail", 0, 0))


def bike_sharing_hourly() -> TimedSeries:
    """Rentals by recorded calendar hour from 2011-01-01 midnight."""
    return TimedSeries(*_internal.timed_dataset("bike_sharing_hourly", 0, 0))


def co2_observed() -> TimedSeries:
    """Monthly CO₂ from January 1959 with February–April 1964 omitted."""
    return TimedSeries(*_internal.timed_dataset("co2_observed", 0, 0))


def irregular_sampling(n: int, seed: int = 0) -> TimedSeries:
    """Noisy sine wave with period 24, randomized spacings and known truth."""
    return TimedSeries(*_internal.timed_dataset("irregular_sampling", n, seed))
