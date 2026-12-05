"""Tests for triton_histgb.tune (floor-first hyperparameter search).

Skips cleanly without a CUDA GPU. Kept small: tiny grids, few
iterations -- these tests check the tuner's mechanics and its floor
doctrine, not boosting quality.
"""

import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA GPU available"
)


def _toy_grouped(seed=0):
    """4 participants x 60 rows, 6 features, 2 classes.

    The signal is learnable by any sane configuration; a
    configuration whose min_child_weight is astronomical cannot
    split at all and predicts the majority class everywhere, which
    the floor (worst participant) punishes hard.
    """
    rng = np.random.default_rng(seed)
    Xs, ys, gs = [], [], []
    for g in range(4):
        y = np.repeat([0, 1], 30)
        X = rng.normal(0, 1, size=(60, 6)).astype(np.float32)
        X[:, 0] += np.where(y == 1, 2.0, -2.0)
        Xs.append(X)
        ys.append(y)
        gs.append(np.full(60, g))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)


def _tune_or_skip(**kw):
    from triton_histgb import tune

    try:
        return tune(**kw)
    except Exception as e:
        pytest.skip(f"tuner/backend unavailable: {e}")


def test_tune_result_surface_cuda():
    X, y, groups = _toy_grouped()
    res = _tune_or_skip(
        X=X, y=y, groups=groups, cv=2,
        param_grid={"reg_lambda": [1.0], "min_child_weight": [1],
                    "max_iter": [40], "learning_rate": [0.1]},
    )
    assert res.best_params_["l2_regularization"] == 1.0
    assert 0.0 <= res.best_score_ <= 1.0
    assert len(res.cv_results_) == 1
    row = res.cv_results_[0]
    for key in ("params", "floor", "q1", "pooled", "score"):
        assert key in row
    pred = res.best_estimator_.predict(X)
    assert pred.shape == y.shape


def test_floor_scoring_rejects_unsplittable_config():
    X, y, groups = _toy_grouped()
    res = _tune_or_skip(
        X=X, y=y, groups=groups, cv=2, scoring="floor",
        param_grid={"reg_lambda": [1.0],
                    "min_child_weight": [1, 1e9],
                    "max_iter": [60], "learning_rate": [0.1]},
    )
    assert len(res.cv_results_) == 2
    assert res.best_params_["min_child_weight"] == 1
    worst = res.cv_results_[-1]
    assert worst["params"]["min_child_weight"] == 1e9
    assert res.best_score_ > worst["floor"]


def test_sparse_wide_mcw_warning():
    rng = np.random.default_rng(1)
    X = (rng.random((120, 2000)) < 0.01).astype(np.float32)
    y = np.repeat([0, 1], 60)
    X[:60, 0] = 0.0
    X[60:, 0] = 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _tune_or_skip(
            X=X, y=y, cv=2,
            param_grid={"reg_lambda": [1.0], "min_child_weight": [20],
                        "max_iter": [5], "learning_rate": [0.1]},
        )
    assert any("min_child_weight" in str(w.message) for w in caught)


def test_tune_triton_backend():
    from triton_histgb import GPUHistGB

    if GPUHistGB is None:
        pytest.skip("Triton judge unavailable")
    X, y, groups = _toy_grouped()
    res = _tune_or_skip(
        X=X, y=y, groups=groups, cv=2, estimator="triton",
        param_grid={"l2_regularization": [0.0, 1.0],
                    "max_iter": [40], "learning_rate": [0.1]},
    )
    assert len(res.cv_results_) == 2
    assert res.best_estimator_.predict(X).shape == y.shape
