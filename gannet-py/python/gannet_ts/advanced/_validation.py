"""Shared validation for numerical models."""

from operator import index
import numpy as np


def positive(value, name="steps"):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    n = index(value)
    if n < 1:
        raise ValueError(f"{name} must be a positive integer")
    return n


def data(x, ndim=1):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all():
        raise ValueError(f"expected nonempty finite {ndim}-D data")
    return a
