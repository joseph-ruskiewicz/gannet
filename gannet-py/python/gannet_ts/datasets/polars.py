"""Load a dataset directly as a Polars DataFrame.

    import gannet_ts.polars as gp

    df = gp.datasets.air_passengers()
    result = df.select(gp.sma("y", 12).alias("moving_average"))

Call .lazy() on the returned DataFrame to build a lazy query.
Use gannet_ts.datasets for the original series metadata.
"""

from pathlib import Path

import polars as pl

from gannet_ts import datasets as _datasets


def list_datasets() -> list[pl.DataFrame]:
    """Return one frame per regular series in registry order."""
    return [series.to_polars() for series in _datasets.list_datasets()]


def load(name: str) -> pl.DataFrame:
    """The regular series called ``name``."""
    return _datasets.load(name).to_polars()


def air_passengers() -> pl.DataFrame:
    """Monthly international airline passengers, in thousands, from January 1949 to December 1960."""
    return _datasets.air_passengers().to_polars()


def co2() -> pl.DataFrame:
    """Monthly atmospheric CO2 at Mauna Loa, in parts per million, from January 1959 to December 1997."""
    return _datasets.co2().to_polars()


def sunspots() -> pl.DataFrame:
    """Yearly mean sunspot numbers from 1700 to 2008."""
    return _datasets.sunspots().to_polars()


def lynx() -> pl.DataFrame:
    """Yearly Canadian lynx trappings from 1821 to 1934."""
    return _datasets.lynx().to_polars()


def nile() -> pl.DataFrame:
    """Yearly flow of the Nile at Aswan, in 10^8 cubic metres, from 1871 to 1970."""
    return _datasets.nile().to_polars()


def cbf(n_per_class: int, *, seed: int = 0) -> pl.DataFrame:
    """The Cylinder-Bell-Funnel set (Saito, 1994): ``n_per_class`` series of each of three shapes, 128 points long, repeatable from ``seed``."""
    return _datasets.cbf(n_per_class, seed=seed).to_polars()


def a10() -> pl.DataFrame:
    """Australian anti-diabetic drug subsidies in millions of AUD, starting 1991-07."""
    return _datasets.a10().to_polars()


def elecequip() -> pl.DataFrame:
    """Euro area electrical equipment index, 2005 = 100, starting 1996-01."""
    return _datasets.elecequip().to_polars()


def uschange() -> pl.DataFrame:
    """US consumption growth in percent, starting 1970-Q1."""
    return _datasets.uschange().to_polars()


def elecdemand() -> pl.DataFrame:
    """Victorian electricity demand in GW, starting 2014-01-01T00:00."""
    return _datasets.elecdemand().to_polars()


def gasoline() -> pl.DataFrame:
    """US gasoline supplied in millions of barrels per day, starting 1991-02-02."""
    return _datasets.gasoline().to_polars()


def tourism() -> pl.DataFrame:
    """304 domestic tourism series, 1998 Q1 through 2017 Q4."""
    return _datasets.tourism().to_polars()


def ausbeer() -> pl.DataFrame:
    """Quarterly Australian beer production in megalitres, 1956 Q1 to 2010 Q2."""
    return _datasets.ausbeer().to_polars()


def bike_sharing() -> pl.DataFrame:
    """Daily Capital Bikeshare rentals, with calendar and observed weather columns."""
    return _datasets.bike_sharing().to_polars()


def human_activity(
    split: str = "train", *, root: str | Path | None = None
) -> pl.DataFrame:
    """Load the train or test partition of UCI HAR, keeping people separate."""
    return _datasets.human_activity(split, root=root).to_polars()


def anomalies(n: int = 240, *, period: int = 24, seed: int = 0) -> pl.DataFrame:
    """Inject a spike, dip and suppressed seasonal cycle."""
    return _datasets.anomalies(n, period=period, seed=seed).to_polars()


def change_points(n: int = 240, *, n_changes: int = 3, seed: int = 0) -> pl.DataFrame:
    """Generate a series with alternating upward and downward shifts."""
    return _datasets.change_points(n, n_changes=n_changes, seed=seed).to_polars()


def intermittent_demand(
    n: int = 365, *, probability: float = 0.15, seed: int = 0
) -> pl.DataFrame:
    """Generate independent daily orders of 1 to 10 units, zero on other days."""
    return _datasets.intermittent_demand(
        n, probability=probability, seed=seed
    ).to_polars()


def hierarchical_sales(
    n: int = 365, *, regions: int = 3, stores_per_region: int = 4, seed: int = 0
) -> pl.DataFrame:
    """Daily sales with weekly seasonality and exact store, region and overall totals."""
    return _datasets.hierarchical_sales(
        n, regions=regions, stores_per_region=stores_per_region, seed=seed
    ).to_polars()


def old_faithful() -> pl.DataFrame:
    """Eruption durations in minutes, timed from the first eruption."""
    return _datasets.old_faithful().to_polars()


def online_retail() -> pl.DataFrame:
    """Positive non-cancelled units per active minute from 2010-12-01 08:26."""
    return _datasets.online_retail().to_polars()


def bike_sharing_hourly() -> pl.DataFrame:
    """Rentals by recorded calendar hour from 2011-01-01 midnight."""
    return _datasets.bike_sharing_hourly().to_polars()


def co2_observed() -> pl.DataFrame:
    """Monthly CO₂ from January 1959 with February–April 1964 omitted."""
    return _datasets.co2_observed().to_polars()


def irregular_sampling(n: int, seed: int = 0) -> pl.DataFrame:
    """Noisy sine wave with period 24, randomized spacings and known truth."""
    return _datasets.irregular_sampling(n, seed).to_polars()
