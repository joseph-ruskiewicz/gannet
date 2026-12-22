"""Python estimator composition. Native-only models stay on the Rust path."""

from __future__ import annotations

import json
import math
import numpy as np
from ._common import dated as _dated_forecast
from . import _internal
from ._common import Forecast
from ._models import Fit, _fit_spec, _backtest_spec
from ._spec import Model, model_spec
from ._reduction import ReductionFit, check_request, positive


class Bootstrap(Model):
    """Resample signed rolling-origin error paths with replacement.

    Each draw samples one entire horizon, preserving dependence across leads.
    Point forecasts come from a final full-history fit. The uncentered signed
    errors allow asymmetric bounds. Use enough origins for the requested tails.
    """

    def __init__(
        self,
        model,
        *,
        initial_train,
        horizon,
        step=None,
        window="expanding",
        n_samples=1000,
        seed=0,
    ):
        self.name = "bootstrap"
        self.spec = dict(
            model=self.name,
            inner=model_spec(model),
            n_samples=positive(n_samples, "n_samples"),
            seed=seed,
            cv=dict(
                initial_train=positive(initial_train, "initial_train"),
                horizon=positive(horizon, "horizon"),
                step=step,
                window=window,
                gap=0,
            ),
        )
        if self.spec["n_samples"] < 2:
            raise ValueError("need at least two bootstrap samples")
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("seed must be a 32-bit unsigned integer")

    def fit(self, y):
        from ._models import fit

        return fit(y, self)


class _Wrapped(Fit):
    def __init__(self, name, inner):
        self.model = name
        self.inner = inner
        self.fitted = inner.fitted
        self.residuals = inner.residuals
        self.params = {}

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        return self.inner.forecast(
            steps, level=level, future_predictors=future_predictors
        )


class _Calibrated(_Wrapped):
    def __init__(self, y, spec):
        bt = _backtest_spec(y, spec["inner"], **spec["cv"])
        errors = bt.actual - bt.forecast
        if len(errors) < 2 or not np.isfinite(errors).all():
            raise ValueError("calibration needs at least two finite error paths")
        super().__init__(spec.get("kind", "bootstrap"), _fit_spec(y, spec["inner"]))
        self.params = {"calibration_folds": len(errors)}
        self.errors = errors

    def _point(self, steps):
        if steps > self.errors.shape[1]:
            raise ValueError("steps exceed calibration horizon")
        return self.inner.forecast(steps).mean

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        steps = check_request(steps, level, future_predictors)
        mean = self._point(steps)
        rank = math.ceil((len(self.errors) + 1) * level / 100)
        if rank > len(self.errors):
            raise ValueError("insufficient calibration folds")
        radius = np.sort(abs(self.errors[:, :steps]), axis=0)[rank - 1]
        return Forecast(mean, mean - radius, mean + radius)


class BootstrapFit(_Calibrated):
    """Empirical forecast paths. Repeating a call with the same seed reuses draws."""

    def __init__(self, y, spec):
        super().__init__(y, spec)
        self.params.update(seed=spec["seed"], n_samples=spec["n_samples"])

    def _draws(self, point):
        # Match sklearn.utils.resample for the same integer seed.
        rng = np.random.RandomState(self.params["seed"])
        ids = rng.randint(len(self.errors), size=self.params["n_samples"])
        return point + self.errors[ids, : len(point)]

    def sample(self, steps):
        """Return an array with one simulated trajectory per row."""
        return self._draws(self._point(positive(steps, "steps")))

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        steps = check_request(steps, level, future_predictors)
        point = self._point(steps)
        tail = (100 - level) / 200
        lo, hi = np.quantile(self._draws(point), [tail, 1 - tail], axis=0)
        return Forecast(point, lo, hi)


class _PipelineFit(_Wrapped):
    def __init__(self, y, w):
        values = y
        stages = []
        for op in w["transforms"]:
            t = _internal.fit_transformer(values, json.dumps(op))
            z = t.transform(values)
            offset = len(values) - len(z)
            # In-sample differences use the observed history at each time.
            correction = values[offset:] - z if offset else None
            stages.append((t, correction, offset))
            values = z
        super().__init__("pipeline", _fit_spec(values, w["inner"]))
        self.transforms = [t for t, _, _ in stages]
        self.differenced = any(c is not None for _, c, _ in stages)
        for t, correction, offset in reversed(stages):
            if correction is not None:
                self.fitted = np.r_[np.full(offset, np.nan), self.fitted + correction]
            else:
                self.fitted = t.inverse_transform(self.fitted)
        self.residuals = y - self.fitted

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        f = super().forecast(steps, level=level, future_predictors=future_predictors)

        def inverse(x):
            for t in reversed(self.transforms):
                x = t.inverse_forecast(x)
            return x

        mean = inverse(f.mean)
        if self.differenced or np.isnan(f.lower).all():
            return Forecast(
                mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan)
            )
        return Forecast(mean, inverse(f.lower), inverse(f.upper))


class _EnsembleFit(Fit):
    def __init__(self, y, w):
        self.model = "ensemble"
        self.method = w["method"]
        models = w["models"]
        if self.method == "inverse_error":
            loss = np.array(
                [_backtest_spec(y, m, **w["cv"]).mean_score() for m in models]
            )
            weights = (
                (loss == 0).astype(float) if (loss == 0).any() else loss.min() / loss
            )
        else:
            weights = np.array(w["weights"] or np.ones(len(models)))
        self.weights = weights / weights.sum()
        self.params = {
            "weights": [] if self.method == "median" else self.weights.tolist()
        }
        self.members = [_fit_spec(y, m) for m in models]
        self.fitted = self._combine([m.fitted for m in self.members])
        self.residuals = y - self.fitted

    def _combine(self, values):
        if self.method == "median":
            return np.median(values, axis=0)
        return np.average(values, axis=0, weights=self.weights)

    @_dated_forecast
    def forecast(self, steps, *, level=95.0, future_predictors=None):
        steps = check_request(steps, level, future_predictors)
        mean = self._combine([m.forecast(steps).mean for m in self.members])
        return Forecast(mean, np.full_like(mean, np.nan), np.full_like(mean, np.nan))


def _search(y, w):
    scores = []
    for m in w["models"]:
        bt = _backtest_spec(y, m, **w["cv"])
        scores.append(
            [
                bt.mean_score(metric["metric"], period=metric["period"])
                for metric in w["metrics"]
            ]
        )
    if not np.isfinite(scores).all():
        raise ValueError("non-finite cross-validation scores")
    ranking = sorted(
        range(len(scores)),
        key=lambda i: scores[i][0],
        reverse=w["metrics"][0]["metric"] == "r2_score",
    )
    result = _Wrapped("search", _fit_spec(y, w["models"][ranking[0]]))
    result.params = dict(
        ranking=ranking, best_index=ranking[0], scores=np.ravel(scores).tolist()
    )
    return result


def fit_python(y, spec):
    if spec["model"] == "reduction":
        return ReductionFit([y], spec, pooled=False)
    if spec["model"] == "bootstrap":
        return BootstrapFit(y, spec)
    if "workflow" not in spec:
        raise ValueError("this model cannot wrap a Python estimator")
    w = spec["workflow"]
    return {
        "pipeline": _PipelineFit,
        "conformal": _Calibrated,
        "ensemble": _EnsembleFit,
        "search": _search,
    }[w["kind"]](y, w)
