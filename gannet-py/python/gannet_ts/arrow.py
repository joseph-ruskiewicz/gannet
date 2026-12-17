"""Gannet's native Arrow adapter. Requires pyarrow.

Each column of a batch is one time series. Columns retain their names
and order. The bridge copies numeric buffers into the Rust Arrow batch.
"""

from typing import NamedTuple

import numpy as np
import pyarrow as pa
from gannet_ts import _internal


class DecompositionBatch(NamedTuple):
    trend: pa.RecordBatch
    seasonal: pa.RecordBatch
    residual: pa.RecordBatch


def _run(batch, op, *, period=0, span=0.3, degree=1, k=2, seed=0):
    if not isinstance(batch, (pa.RecordBatch, pa.Table)) or not batch.num_columns:
        raise ValueError("expected a nonempty RecordBatch or Table")
    columns = []
    for col in batch.columns:
        if col.null_count or not (
            pa.types.is_integer(col.type) or pa.types.is_floating(col.type)
        ):
            raise ValueError("expected numeric Arrow columns without nulls")
        columns.append(np.asarray(col, dtype=np.float64))
    return _internal.arrow_batch(columns, op, period, span, degree, k, seed)


def loess_batch(batch, span, degree=1):
    """Smooth all columns together using the Rust Arrow batch kernel."""
    return pa.record_batch(
        _run(batch, "loess", span=span, degree=degree), names=batch.schema.names
    )


def stl_batch(batch, period):
    """Decompose each column, returning three record batches."""
    parts = _run(batch, "stl", period=period)
    n = batch.num_columns
    return DecompositionBatch(
        *(
            pa.record_batch(parts[i : i + n], names=batch.schema.names)
            for i in range(0, 3 * n, n)
        )
    )


def kshape_batch(batch, k, *, seed=0):
    """Cluster the batch columns and return one label per column."""
    return pa.array(_run(batch, "kshape", k=k, seed=seed)[0], type=pa.uint32())


def _single(array):
    return pa.record_batch([array], names=["y"])


def loess(array, span, degree=1):
    return loess_batch(_single(array), span, degree).column(0)


def standardize(array):
    return pa.array(_run(_single(array), "standardize")[0])


def stl(array, period):
    parts = stl_batch(_single(array), period)
    return pa.record_batch(
        [part.column(0) for part in parts], names=list(parts._fields)
    )
