"""Versioned, trusted-only model snapshots without retraining."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile
from . import _internal

_HEADER = b"gannet-model-v1\0" + _internal.__version__.encode("ascii") + b"\0"
_NATIVE = {
    cls.__name__: cls
    for cls in (
        _internal.FittedModel,
        _internal.Transformer,
        _internal.FeatureClassifier,
        _internal.DtwClassifier,
        _internal.DtwRegressor,
    )
}


def _restore(name, state):
    return _NATIVE[name]._restore(state)


class _Writer(pickle.Pickler):
    def reducer_override(self, obj):
        from ._models import Fit

        cls = type(obj)
        if cls is Fit:
            # Native fits can regenerate their Python array views from Rust state.
            return Fit, (obj.model, obj._inner), {k: v for k, v in vars(obj).items() if k in ("_calendar", "_predictor_names")}
        if cls is _NATIVE.get(cls.__name__):
            return _restore, (cls.__name__, obj._snapshot())
        return NotImplemented


def save_model(model, path):
    """Atomically save a fitted forecaster, classifier or DTW regressor to a local file.

    Snapshots contain pickle data and may include original training observations.
    Only load files from sources you trust in a matching Python environment.
    """
    from . import Fit, DtwKnn, DtwKnnRegressor, _FeatureClassifier

    if not isinstance(model, (Fit, DtwKnn, DtwKnnRegressor, _FeatureClassifier)):
        raise TypeError("save_model expects a fitted forecaster, classifier or DTW regressor")
    buffer = io.BytesIO()
    _Writer(buffer, protocol=5).dump(model)
    payload = buffer.getbuffer()
    target = Path(path)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            tmp.write(_HEADER)
            tmp.write(hashlib.sha256(payload).digest())
            tmp.write(payload)
            tmp.close()
            os.replace(name, target)
        finally:
            name.unlink(missing_ok=True)


def load_model(path, *, trusted=False):
    """Restore a fitted model. Pickle can execute code. Never trust unknown files.

    The checksum detects accidental corruption only. Specify trusted=True only
    for files from trusted sources. The Gannet version must match exactly.
    """
    if trusted is not True:
        raise ValueError(
            "loading pickle can execute code. Pass trusted=True only for trusted files"
        )
    data = Path(path).read_bytes()
    if not data.startswith(_HEADER):
        raise ValueError("invalid snapshot or incompatible Gannet version")
    i = len(_HEADER)
    payload = memoryview(data)[i + 32 :]
    if hashlib.sha256(payload).digest() != data[i : i + 32]:
        raise ValueError("corrupt model snapshot")
    return pickle.loads(payload)
