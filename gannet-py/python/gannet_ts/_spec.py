"""Builders for the specs the extension reads.

The NumPy functions and the Polars expressions both describe a model,
a transform, or a test as a plain dict, built here. One builder for
both keeps the two surfaces in step.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Union

Spec = dict[str, Any]


def lag_terms(
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
) -> Spec:
    """The terms of a lag regression."""
    period, k = (0.0, 0) if fourier is None else fourier
    return {
        "lags": [int(v) for v in lags],
        "rolling_means": [int(v) for v in rolling_means],
        "trend": bool(trend),
        "seasonal_dummies": int(seasonal_dummies),
        "fourier_period": float(period),
        "fourier_k": int(k),
        "ridge": float(ridge),
        "lasso": float(lasso),
        "fit_intercept": bool(fit_intercept),
    }


# ---- models ----------------------------------------------------------------


def _optional(value: float | None) -> float | None:
    return None if value is None else float(value)


def _arima(
    *,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int] | None = None,
    include_constant: bool = True,
    method: str = "css",
) -> Spec:
    if len(order) != 3:
        raise ValueError(f"order must be (p, d, q), got {order!r}")
    spec: Spec = {
        "model": "arima",
        "order": [int(v) for v in order],
        "include_constant": bool(include_constant),
        "method": str(method),
    }
    if seasonal_order is not None:
        if len(seasonal_order) != 4:
            raise ValueError(f"seasonal_order must be (P, D, Q, period), got {seasonal_order!r}")
        spec["seasonal_order"] = [int(v) for v in seasonal_order[:3]]
        spec["period"] = int(seasonal_order[3])
    return spec


def _auto_arima(
    *,
    period: int = 0,
    max_p: int | None = None,
    max_d: int | None = None,
    max_q: int | None = None,
    max_seasonal_p: int | None = None,
    max_seasonal_d: int | None = None,
    max_seasonal_q: int | None = None,
    method: str = "css",
    include_constant: bool | None = None,
    max_iter: int | None = None,
) -> Spec:
    options = dict(
        max_p=max_p,
        max_d=max_d,
        max_q=max_q,
        max_seasonal_p=max_seasonal_p,
        max_seasonal_d=max_seasonal_d,
        max_seasonal_q=max_seasonal_q,
        method=method,
        include_constant=include_constant,
        max_iter=max_iter,
    )
    return {"model": "auto_arima", "period": int(period), "search": options}


def stl_settings(
    *,
    seasonal_window: int | str | None = None,
    trend_window: int | None = None,
    inner_iters: int | None = None,
    outer_iters: int | None = None,
    mode: str = "additive",
    seasonal_jump: int | None = None,
    trend_jump: int | None = None,
    low_pass_jump: int | None = None,
    missing: str = "error",
) -> Spec:
    if isinstance(seasonal_window, str) and seasonal_window != "periodic":
        raise ValueError("seasonal_window must be an integer or 'periodic'")
    options = dict(
        seasonal_window=seasonal_window,
        trend_window=trend_window,
        inner_iters=inner_iters,
        outer_iters=outer_iters,
        mode=mode,
        seasonal_jump=seasonal_jump,
        trend_jump=trend_jump,
        low_pass_jump=low_pass_jump,
        missing=missing,
    )
    if seasonal_window == "periodic":
        options.update(seasonal_window=None, periodic=True)
    return options


def _holt_winters(
    *,
    period: int = 0,
    trend: bool = True,
    damped: bool = False,
    seasonal: str = "additive",
    alpha: float | None = None,
    beta: float | None = None,
    gamma: float | None = None,
    phi: float | None = None,
) -> Spec:
    return {
        "model": "holt_winters",
        "period": int(period),
        "trend": bool(trend),
        "damped": bool(damped),
        "seasonal": str(seasonal),
        "alpha": _optional(alpha),
        "beta": _optional(beta),
        "gamma": _optional(gamma),
        "phi": _optional(phi),
    }


def _theta(
    *,
    period: int = 0,
    theta: float = 2.0,
    alpha: float | None = None,
    dynamic: bool = False,
    seasonal: str = "multiplicative",
) -> Spec:
    return {
        "model": "theta",
        "period": int(period),
        "theta": float(theta),
        "alpha": _optional(alpha),
        "dynamic": bool(dynamic),
        "seasonal": str(seasonal),
    }


def _naive() -> Spec:
    return {"model": "naive"}


def _seasonal_naive(*, period: int) -> Spec:
    return {"model": "seasonal_naive", "period": int(period)}


def _drift() -> Spec:
    return {"model": "drift"}


def _historic_average() -> Spec:
    return {"model": "historic_average"}


def _croston(
    *, variant: str = "classic", alpha: float = 0.1, interval_alpha: float | None = None
) -> Spec:
    return {
        "model": "croston",
        "variant": str(variant),
        "alpha": float(alpha),
        "interval_alpha": _optional(interval_alpha),
    }


def _lag_regression(
    *,
    lags: Iterable[int],
    rolling_means: Iterable[int] = (),
    trend: bool = False,
    seasonal_dummies: int = 0,
    fourier: tuple[float, int] | None = None,
    ridge: float = 0.0,
    lasso: float = 0.0,
    fit_intercept: bool = True,
) -> Spec:
    lag = lag_terms(lags, rolling_means, trend, seasonal_dummies, fourier, ridge, lasso, fit_intercept)
    return {"model": "lag_regression", "lag": lag}


def _stl(
    *,
    period: int,
    model: Any = "auto_arima",
    robust: bool = False,
    seasonal: str = "additive",
    **params: Any,
) -> Spec:
    return {
        "model": "stl",
        "period": int(period),
        "robust": bool(robust),
        "seasonal": str(seasonal),
        "inner": model_spec(model, params),
    }


def _auto_ets(*, period: int = 0) -> Spec:
    return {"model": "auto_ets", "period": int(period)}


def _direct(*, lags: Iterable[int], horizon: int, ridge: float = 0.0) -> Spec:
    return {"model": "direct", "horizon": int(horizon), "lag": lag_terms(lags, ridge=ridge)}


def _multi_output(*, lags: Iterable[int], horizon: int, ridge: float = 0.0) -> Spec:
    return {**_direct(lags=lags, horizon=horizon, ridge=ridge), "model": "multi_output"}


_MODELS: dict[str, Callable[..., Spec]] = {
    "auto_ets": _auto_ets,
    "direct": _direct,
    "multi_output": _multi_output,
    "arima": _arima,
    "auto_arima": _auto_arima,
    "holt_winters": _holt_winters,
    "theta": _theta,
    "naive": _naive,
    "seasonal_naive": _seasonal_naive,
    "drift": _drift,
    "historic_average": _historic_average,
    "croston": _croston,
    "lag_regression": _lag_regression,
    "stl": _stl,
}

#: The model names `Model`, `backtest`, and `stl_forecast` accept.
MODEL_NAMES: tuple[str, ...] = tuple(_MODELS)


class Model:
    """A forecasting model and its settings.

    ``Model("arima", order=(1, 1, 1))`` names a model without fitting
    it. Pass one to :func:`gannet_ts.forecast`,
    :func:`gannet_ts.backtest`, or :func:`gannet_ts.stl_forecast`, or to
    their Polars counterparts. The settings are those of the model's
    forecast function: ``Model("theta", period=12)`` takes what
    ``theta_forecast`` takes.

    The names are ``auto_ets``, ``direct``, ``multi_output``, ``arima``, ``auto_arima``, ``holt_winters``,
    ``theta``, ``naive``, ``seasonal_naive``, ``drift``,
    ``historic_average``, ``croston``, ``lag_regression``, and ``stl``
    (which takes ``period`` and an inner ``model``).
    """

    __slots__ = ("name", "spec")

    def __init__(self, name: str, **params: Any) -> None:
        self.spec: Spec = model_spec(name, params)
        self.name: str = name

    def __repr__(self) -> str:
        shown = ", ".join(f"{k}={v!r}" for k, v in self.spec.items() if k != "model")
        return f"Model({self.name!r}{', ' if shown else ''}{shown})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Model) and self.spec == other.spec

    def __hash__(self) -> int:
        return hash(repr(self))


ModelLike = Union[str, Model]


def model_spec(model: ModelLike, params: Mapping[str, Any] | None = None) -> Spec:
    """The spec for a model given by name with settings, or as a
    :class:`Model`."""
    params = dict(params or {})
    if isinstance(model, Model):
        if params:
            raise ValueError(
                f"settings {sorted(params)} were given next to a Model; put them in the Model"
            )
        return model.spec
    builder = _MODELS.get(model) if isinstance(model, str) else None
    if builder is None:
        raise ValueError(f"unknown model {model!r}; choose from {', '.join(MODEL_NAMES)}")
    signature = inspect.signature(builder)
    takes = [
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind is parameter.KEYWORD_ONLY
    ]
    open_ended = any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values())
    unknown = sorted(set(params) - set(takes))
    if unknown and not open_ended:
        raise ValueError(
            f"model {model!r} does not take {', '.join(unknown)}; "
            f"it takes {', '.join(takes) if takes else 'no settings'}"
        )
    missing = [
        name
        for name in takes
        if signature.parameters[name].default is inspect.Parameter.empty and name not in params
    ]
    if missing:
        raise ValueError(f"model {model!r} needs {', '.join(missing)}")
    return builder(**params)


# ---- transforms ------------------------------------------------------------


def transform(op: str, **fields: Any) -> Spec:
    return {"op": op, **fields}


def power(op: str, lmbda: float | str, period: int = 0) -> Spec:
    """A power transform with a fixed lambda (a number) or an estimated
    one (the estimator's name)."""
    if isinstance(lmbda, str):
        return {"op": op, "method": lmbda, "period": int(period)}
    return {"op": op, "lmbda": float(lmbda)}


def ewma(alpha: float | None, span: float | None, half_life: float | None) -> Spec:
    given = [v is not None for v in (alpha, span, half_life)]
    if sum(given) != 1:
        raise ValueError("give exactly one of `alpha`, `span`, and `half_life`")
    return {
        "op": "ewma",
        "alpha": _optional(alpha),
        "ewm_span": _optional(span),
        "half_life": _optional(half_life),
    }


def mstl(
    periods: Iterable[int],
    windows: Iterable[int] | None,
    iterations: int,
    robust: bool,
    mode: str,
) -> Spec:
    periods = [int(p) for p in periods]
    if len(set(periods)) != len(periods):
        raise ValueError(f"periods must be distinct, got {periods}")
    return {
        "periods": periods,
        "windows": None if windows is None else [int(w) for w in windows],
        "iterations": int(iterations),
        "robust": bool(robust),
        "mode": str(mode),
    }


# ---- tests and metrics -----------------------------------------------------


def test(name: str, **fields: Any) -> Spec:
    return {"test": name, **fields}


def metric(name: str, period: int = 1, q: float = 0.5, level: float = 95.0) -> Spec:
    return {"metric": name, "period": int(period), "q": float(q), "level": float(level)}


def anomaly(method: str, window: int, period: int) -> Spec:
    return transform("anomaly_scores", method=method, window=int(window), period=int(period))


def anomaly_threshold(value: float) -> float:
    import math
    if not math.isfinite(value) or value <= 0:
        raise ValueError("threshold must be positive and finite")
    return float(value)


def forecast_spec(model: ModelLike, params: Mapping[str, Any], steps: int) -> Spec:
    """Infer the training horizon only for unconfigured multi-step models."""
    if isinstance(model, str) and model in ("direct", "multi_output"):
        params = {"horizon": steps, **params}
    return model_spec(model, params)
