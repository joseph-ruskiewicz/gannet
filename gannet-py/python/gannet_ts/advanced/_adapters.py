"""Optional forecast adapters. Models and weights are never fetched here."""

import numpy as np

from .._common import Forecast
from ._validation import data, positive


def _check_level(level):
    if not 0 < level < 100:
        raise ValueError("level must be between 0 and 100")
    return level / 100


def tbats_forecast(y, steps, *, periods, level=95.0, use_arma_errors=True, **options):
    """Fit the optional tbats package on one CPU and return Gannet intervals.

    Remaining options are forwarded to tbats.TBATS, e.g. use_box_cox=False.
    """
    x = data(y)
    steps = positive(steps)
    confidence = _check_level(level)
    periods = data(periods)
    if np.any(periods <= 1) or len(np.unique(periods)) != len(periods):
        raise ValueError("seasonal periods must be distinct and greater than one")
    from tbats import TBATS

    fit = TBATS(
        seasonal_periods=periods.tolist(),
        use_arma_errors=use_arma_errors,
        n_jobs=1,
        **options,
    ).fit(x)
    mean, bounds = fit.forecast(steps=steps, confidence_level=confidence)
    return Forecast(mean, bounds["lower_bound"], bounds["upper_bound"])


def chronos_forecast(y, steps, *, pipeline, level=80.0):
    """Use an already loaded Amazon Chronos-Bolt pipeline on one series.

    The pipeline's point estimate (median for Bolt) occupies Forecast.mean.
    This adapter never downloads weights or sends observations to a service.
    """
    x = data(y)
    steps = positive(steps)
    tail = round((1 - _check_level(level)) / 2, 15)
    trained = getattr(pipeline, "quantiles", None)
    if trained is not None and (tail < min(trained) or 1 - tail > max(trained)):
        raise ValueError("interval exceeds the model's trained quantile range")
    import torch

    inputs = torch.tensor(x[None, :], dtype=torch.float32)
    q, point = pipeline.predict_quantiles(
        inputs, prediction_length=steps, quantile_levels=[tail, 0.5, 1 - tail]
    )
    q = np.asarray(q, dtype=float)
    point = np.asarray(point, dtype=float)
    if (
        q.shape != (1, steps, 3)
        or point.shape != (1, steps)
        or not np.isfinite(q).all()
        or not np.isfinite(point).all()
    ):
        raise ValueError("unexpected Chronos forecast shape or values")
    return Forecast(point[0], q[0, :, 0], q[0, :, 2])
