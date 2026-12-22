import numpy as np
import pytest

import gannet_ts as gt


@pytest.mark.parametrize(
    "fit, options",
    [(gt.catch22_classifier, {"trees": 40}), (gt.minirocket_classifier, {"features": 336})],
)
def test_feature_classifier(fit, options, tmp_path):
    t = np.arange(64)
    x = np.array([np.sin(t * f + phase) for phase in np.arange(10) / 10 for f in (0.2, 1.2)])
    y = ["slow", "fast"] * 10
    query = np.sin(t * np.array([[1.2], [0.2]]) + 0.35)
    model = fit(x, y, seed=7, **options)
    np.testing.assert_array_equal(model.classes, ["fast", "slow"])
    np.testing.assert_array_equal(model.predict(query), ["fast", "slow"])
    p = model.predict_proba(query)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    np.testing.assert_array_equal(p, fit(x, y, seed=7, **options).predict_proba(query))
    path = tmp_path / "model"
    gt.save_model(model, path)
    loaded = gt.load_model(path, trusted=True)
    np.testing.assert_array_equal(loaded.predict_proba(query), p)
    with pytest.raises(ValueError):
        fit(x, y[:-1], **options)
    with pytest.raises(ValueError):
        model.predict([[np.nan] * 64])


def test_feature_classifier_lengths():
    x = [np.arange(30), np.arange(45)]
    assert gt.catch22_classifier(x, [2, 2]).predict([[1.] * 15]).item() == 2
    with pytest.raises(ValueError, match="equal-length"):
        gt.minirocket_classifier(x, [1, 2])


@pytest.mark.parametrize("n", [20, 90])
def test_minirocket_matches_numpy_ridge(n):
    from gannet_ts.advanced import MiniRocket

    rng = np.random.default_rng(42)
    x = rng.normal(size=(n, 32))
    query = rng.normal(size=(4, 32))
    y = np.arange(n) % 3
    transform = MiniRocket(x, features=84, seed=3)
    train = transform.transform(x)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale < 1e-12] = 1
    z = (train - mean) / scale
    target = 2 * np.eye(3)[y] - 1
    bias = target.mean(axis=0)
    weights = np.linalg.solve(z.T @ z + 2 * np.eye(84), z.T @ (target - bias))
    scores = ((transform.transform(query) - mean) / scale) @ weights + bias
    expected = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    model = gt.minirocket_classifier(x, y, features=84, seed=3, alpha=2)
    np.testing.assert_allclose(model.predict_proba(query), expected, rtol=1e-10)
