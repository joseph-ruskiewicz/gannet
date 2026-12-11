"""Series shared by the test modules."""

import math

import numpy as np
import pytest


@pytest.fixture(scope="session")
def monthly() -> np.ndarray:
    """Twenty years of a trending monthly series with a yearly cycle."""
    rng = np.random.default_rng(42)
    t = np.arange(240)
    return 50 + 0.3 * t + 6 * np.sin(2 * math.pi * t / 12) + rng.normal(size=240)


@pytest.fixture(scope="session")
def hourly() -> np.ndarray:
    """Six weeks of hourly data with daily and weekly cycles."""
    rng = np.random.default_rng(7)
    h = np.arange(24 * 7 * 6)
    return (
        10
        + 0.01 * h
        + 3 * np.sin(2 * math.pi * h / 24)
        + 2 * np.sin(2 * math.pi * h / 168)
        + 0.3 * rng.normal(size=len(h))
    )


@pytest.fixture(scope="session")
def noise() -> np.ndarray:
    return np.random.default_rng(11).normal(size=200)


@pytest.fixture(scope="session")
def ar1(noise: np.ndarray) -> np.ndarray:
    """A stationary AR(1) series."""
    out = np.zeros(len(noise))
    for i in range(1, len(noise)):
        out[i] = 0.6 * out[i - 1] + noise[i]
    return out


@pytest.fixture(scope="session")
def walk(noise: np.ndarray) -> np.ndarray:
    """A random walk."""
    return np.cumsum(noise)


@pytest.fixture(scope="session")
def intermittent() -> np.ndarray:
    """Demand that is zero most of the time."""
    rng = np.random.default_rng(3)
    return np.where(rng.random(200) < 0.3, rng.integers(1, 10, 200), 0).astype(float)
