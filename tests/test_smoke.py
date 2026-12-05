"""Parity smoke test for triton_histgb.

Fits GPUHistGB on a small synthetic problem and checks it lands within a
loose band of sklearn's HistGradientBoostingClassifier with matching
hyperparameters. Skips cleanly when no CUDA GPU (or torch) is available.
"""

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


def test_api_and_parity_band():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score

    from triton_histgb import GPUHistGB

    X, y = _data()
    Xtr, ytr, Xte, yte = X[:450], y[:450], X[450:], y[450:]

    params = dict(max_iter=50, learning_rate=0.1, max_depth=6,
                  max_leaf_nodes=31, min_samples_leaf=20, max_bins=255)

    gpu = GPUHistGB(**params)
    gpu.fit(Xtr, ytr)
    pred = gpu.predict(Xte)
    proba = gpu.predict_proba(Xte)

    assert pred.shape == yte.shape
    assert proba.shape == (len(yte), 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)

    ref = HistGradientBoostingClassifier(random_state=42, **params)
    ref.fit(Xtr, ytr)
    ref_acc = accuracy_score(yte, ref.predict(Xte))
    gpu_acc = accuracy_score(yte, pred)

    # Loose band: the GPU judge tracks sklearn within ~2 points on the real
    # validation task; synthetic smoke allows a wider margin.
    assert gpu_acc >= ref_acc - 0.15
    assert gpu_acc > 0.5  # well above 1/3 chance on an easy problem
