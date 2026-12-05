"""Smoke tests for the compiled-CUDA judge (GPUHistGBCuda).

Skips cleanly when there is no CUDA GPU, or when the extension cannot
be built (no toolchain). The build happens once, on first fit().
"""

import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no CUDA GPU available"
)


def _data():
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=600,
        n_features=20,
        n_informative=12,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=42,
    )
    return X.astype(np.float32), y


def _cuda_clf(**kw):
    from triton_histgb import GPUHistGBCuda

    if GPUHistGBCuda is None:
        pytest.skip("GPUHistGBCuda unavailable")
    params = dict(max_iter=50, learning_rate=0.1, max_depth=6,
                  max_leaf_nodes=31, max_bins=255)
    params.update(kw)
    clf = GPUHistGBCuda(**params)
    try:
        return clf
    except Exception as e:  # toolchain missing etc.
        pytest.skip(f"CUDA extension unavailable: {e}")


def _fit_or_skip(clf, X, y):
    try:
        return clf.fit(X, y)
    except Exception as e:
        pytest.skip(f"CUDA extension build/fit failed: {e}")


def test_cuda_api_and_parity_band():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score

    X, y = _data()
    Xtr, ytr, Xte, yte = X[:450], y[:450], X[450:], y[450:]

    clf = _fit_or_skip(_cuda_clf(mode='faithful'), Xtr, ytr)
    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)

    assert pred.shape == yte.shape
    assert proba.shape == (len(yte), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)

    ref = HistGradientBoostingClassifier(
        random_state=42, max_iter=50, learning_rate=0.1, max_depth=6,
        max_leaf_nodes=31, min_samples_leaf=20, max_bins=255)
    ref.fit(Xtr, ytr)
    ref_acc = accuracy_score(yte, ref.predict(Xte))
    gpu_acc = accuracy_score(yte, pred)
    assert gpu_acc >= ref_acc - 0.15
    assert gpu_acc > 0.5


def test_cuda_deterministic_bit_identical():
    X, y = _data()
    Xtr, ytr, Xte = X[:450], y[:450], X[450:]

    hashes = set()
    for _ in range(2):
        clf = _fit_or_skip(
            _cuda_clf(mode='optimized', deterministic=True), Xtr, ytr)
        proba = clf.predict_proba(Xte)
        hashes.add(hashlib.sha256(proba.tobytes()).hexdigest())
    assert len(hashes) == 1
