"""Composable forecasts shared by NumPy and Polars."""

from __future__ import annotations

import random
from collections.abc import Iterable, Mapping, Sequence
from math import isfinite, prod
from typing import Any

from numpy.typing import ArrayLike

from gannet_ts._common import Forecast
from gannet_ts._models import Fit, fit
from gannet_ts._spec import Model, ModelLike, Spec, metric, model_spec
from gannet_ts._transforms import _FittedTransform


def _models(models: Iterable[ModelLike]) -> list[Model]:
    if isinstance(models, str):
        raise ValueError("pass a collection of models")
    result = [m if isinstance(m, Model) else Model(m) for m in models]
    if not result:
        raise ValueError("at least one model is required")
    return result


def _cv(
    horizon: int, initial_train: int, step: int | None, window: str, gap: int = 0
) -> Spec:
    return dict(
        horizon=horizon, initial_train=initial_train, step=step, window=window, gap=gap
    )


class _Workflow(Model):
    def __init__(self, kind: str, **options: Any) -> None:
        self.name = kind
        self.spec = {"model": kind, "workflow": {"kind": kind, **options}}

    def fit(self, y: ArrayLike) -> Fit:
        """Return a fresh fit without modifying this specification."""
        return fit(y, self)


class Pipeline(_Workflow):
    """Fit transforms in sequence, fit the last model, and invert forecasts.

    Supply transform instances followed by a model name or Model. A pipeline
    with differencing needs Conformal for prediction intervals.
    """

    def __init__(self, steps: Sequence[_FittedTransform | ModelLike]) -> None:
        if len(steps) < 2 or not isinstance(steps[-1], (Model, str)):
            raise ValueError("expected transforms followed by a model")
        transforms = []
        for stage in steps[:-1]:
            if not isinstance(stage, _FittedTransform):
                raise ValueError(
                    "each stage before the model must be a transform such as StandardScaler()"
                )
            transforms.append(stage._spec())
        super().__init__("pipeline", transforms=transforms, inner=model_spec(steps[-1]))


class Ensemble(_Workflow):
    """Combine point forecasts by mean, median, or inverse validation MAE."""

    def __init__(
        self,
        models: Iterable[ModelLike],
        *,
        method: str = "mean",
        weights: Iterable[float] | None = None,
        horizon: int | None = None,
        initial_train: int | None = None,
        step: int | None = None,
        window: str = "expanding",
        gap: int = 0,
    ) -> None:
        candidates = _models(models)
        cv = None
        if method == "inverse_error":
            if horizon is None or initial_train is None:
                raise ValueError("inverse_error needs horizon and initial_train")
            cv = _cv(horizon, initial_train, step, window, gap)
        elif method not in ("mean", "median"):
            raise ValueError("method must be mean, median or inverse_error")
        elif (
            any(x is not None for x in (horizon, initial_train, step))
            or gap
            or window != "expanding"
        ):
            raise ValueError("cross-validation settings require inverse_error")
        w = [] if weights is None else [float(v) for v in weights]
        if w and (
            any(not isfinite(v) or v < 0 for v in w) or not 0 < sum(w) < float("inf")
        ):
            raise ValueError(
                "weights must be finite and nonnegative with positive total"
            )
        if weights is not None and (method != "mean" or len(w) != len(candidates)):
            raise ValueError("provide one weight per model with method='mean'")
        super().__init__(
            "ensemble",
            models=[m.spec for m in candidates],
            method=method,
            weights=w,
            cv=cv,
        )


class Conformal(_Workflow):
    """Calibrate symmetric bounds separately for each lead using rolling folds.

    Forecast up to horizon steps. A 95% interval needs at least 19 folds.
    Dependence or distribution shifts can change realized coverage.
    """

    def __init__(
        self,
        model: ModelLike,
        *,
        horizon: int,
        initial_train: int,
        step: int | None = None,
        window: str = "expanding",
    ) -> None:
        super().__init__(
            "conformal",
            inner=model_spec(model),
            cv=_cv(horizon, initial_train, step, window),
        )


class ModelSearch(_Workflow):
    """Compare candidates on the same folds and refit the winner on all data.

    Rank by the first metric, minimizing losses and maximizing r2_score.
    Use as a model in group forecasts or in an outer backtest.
    """

    def __init__(
        self,
        models: Iterable[ModelLike],
        *,
        horizon: int,
        initial_train: int,
        metrics: Sequence[str] = ("mae",),
        period: int = 1,
        step: int | None = None,
        window: str = "expanding",
        gap: int = 0,
    ) -> None:
        self.models = _models(models)
        self.metrics = (metrics,) if isinstance(metrics, str) else tuple(metrics)
        allowed = {
            "mae",
            "mse",
            "rmse",
            "mape",
            "smape",
            "r2_score",
            "pinball_loss",
            "mase",
            "rmsse",
        }
        for key in self.metrics:
            if key not in allowed:
                raise ValueError(
                    f"unknown point metric {key!r}, choose from {sorted(allowed)}"
                )
        if not self.metrics or len(set(self.metrics)) != len(self.metrics):
            raise ValueError("provide one or more distinct metrics")
        super().__init__(
            "search",
            models=[m.spec for m in self.models],
            metrics=[metric(k, period) for k in self.metrics],
            cv=_cv(horizon, initial_train, step, window, gap),
        )


class ComparisonResult:
    """Ranked mean validation scores and the full-history fit of the winner."""

    def __init__(
        self, search: ModelSearch, fitted: Fit, params: list[Spec] | None = None
    ) -> None:
        self.fit = fitted
        best = fitted.params["best_index"]
        self.best_model = search.models[best]
        self.best_params = None if params is None else params[best]
        scores = fitted.params["scores"]
        self.leaderboard: list[Spec] = []
        for i in fitted.params["ranking"]:
            row: Spec = {"model": search.models[i]}
            if params is not None:
                row["params"] = params[i]
            for j, name in enumerate(search.metrics):
                row[name] = float(scores[i * len(search.metrics) + j])
            self.leaderboard.append(row)

    def forecast(self, steps: int, *, level: float = 95.0) -> Forecast:
        """Forecast from the refitted winner without repeating the search."""
        return self.fit.forecast(steps, level=level)


def compare_models(
    y: ArrayLike, models: Iterable[ModelLike], **options: Any
) -> ComparisonResult:
    """Rank models by rolling validation. Pass horizon, initial_train and ModelSearch options."""
    from ._calendar import model_params
    if not isinstance(models, str):
        models = [Model(m, **model_params(y, m, {})) if isinstance(m,str) else m for m in models]
    search = ModelSearch(models, **options)
    return ComparisonResult(search, search.fit(y))


def _grid(
    param_grid: Mapping[str, Iterable[Any]], n_iter: int | None, seed: int | None
) -> list[Spec]:
    if not param_grid or any(isinstance(v, str) for v in param_grid.values()):
        raise ValueError("provide a nonempty grid of parameter lists")
    axes = {k: list(v) for k, v in param_grid.items()}
    count = prod(map(len, axes.values()))
    if not count or (n_iter is not None and not 1 <= n_iter <= count):
        raise ValueError(
            "each axis must be nonempty and n_iter between 1 and the grid size"
        )
    indices = range(count)
    # Decode only the chosen combinations for randomized search.
    trials = indices if n_iter is None else random.Random(seed).sample(indices, n_iter)
    params = []
    for index in trials:
        config = {}
        for key, values in reversed(axes.items()):
            index, digit = divmod(index, len(values))
            config[key] = values[digit]
        params.append(config)
    return params


class GridSearch(ModelSearch):
    """Search a Cartesian grid or sample n_iter settings without replacement."""

    def __init__(
        self,
        model: str,
        param_grid: Mapping[str, Iterable[Any]],
        *,
        n_iter: int | None = None,
        seed: int | None = None,
        **options: Any,
    ) -> None:
        self.configs = _grid(param_grid, n_iter, seed)
        if model in ("direct", "multi_output") and "horizon" in options:
            for config in self.configs:
                config.setdefault("horizon", options["horizon"] + options.get("gap", 0))
        super().__init__([Model(model, **p) for p in self.configs], **options)


def grid_search(
    y: ArrayLike, model: str, param_grid: Mapping[str, Iterable[Any]], **options: Any
) -> ComparisonResult:
    """Fit a GridSearch and return the leaderboard, best_params and refitted forecasts."""
    search = GridSearch(model, param_grid, **options)
    return ComparisonResult(search, search.fit(y), search.configs)
