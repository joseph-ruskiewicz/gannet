"""Optional backends for observation and forecast tables."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    import pyarrow as pa


class Plottable:
    def plot(self, *, kind="series", period=None, ax=None):
        """Draw the series, seasonal cycles or missing observations on Matplotlib axes."""
        from ._plots import plot_series

        return plot_series(self, kind=kind, period=period, ax=ax)


class Tables:
    def to_polars(self) -> pl.DataFrame:
        """Return a Polars DataFrame in observation order."""
        import polars as pl

        return pl.DataFrame(self._columns())

    def to_pandas(self) -> pd.DataFrame:
        """Return a pandas DataFrame in observation order."""
        import pandas as pd

        return pd.DataFrame(self._columns())

    def to_arrow(self) -> pa.Table:
        """Return a PyArrow table in observation order."""
        import pyarrow as pa

        return pa.table(self._columns())


class Measurements(Tables, Plottable):
    """Series and panels keep their native dimensions in NumPy."""

    def to_numpy(self, *, copy=False):
        return self.values.copy() if copy else self.values

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        if copy is False and dtype is not None and np.dtype(dtype) != self.values.dtype:
            raise ValueError("Changing dtype requires a copy")
        return (
            np.array(self.values, dtype=dtype, copy=True)
            if copy
            else np.asarray(self.values, dtype=dtype)
        )

    def __len__(self):
        return len(self.values)
