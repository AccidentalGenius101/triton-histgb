# GPU HistGradientBoosting Judge

A histogram gradient boosting **classifier on GPU** — PyTorch + a Triton
histogram kernel + CUDA-graph execution — that mirrors
scikit-learn's `HistGradientBoostingClassifier` closely enough to serve as a
drop-in *judge* for it: same algorithm family, same hyperparameters,
verdicts within ~2 points, and a better worst-participant floor on the
validation task. Built for the AccelGPT tournament, whose probes judge
token configurations with HistGB fits on wide token-feature matrices
(~8,704 features) where CPU fits are the bottleneck.

## Why

sklearn's HistGB is CPU-only. On wide matrices (thousands of features) a
single fit takes minutes; a tournament needs hundreds. This implementation
moves histogram construction into a Triton kernel (atomic adds of
gradient/hessian/count per bin), split search into vectorized torch, and
the repeating node-evaluation sequences into **CUDA graphs**.

## Validation (RTX 3060, torch 2.13, triton 3.7, sklearn 1.9.1)

Hyperparameters everywhere: `max_iter=300, learning_rate=0.1, max_depth=6,
max_leaf_nodes=31, min_samples_leaf=20, l2=0, max_bins=255`, multinomial
log-loss.

**Parity** — MalWear raw ACC features (21 features), frozen participant
split (test = P07/P14/P16), StandardScaler on train:

| subset | judge | pooled acc | worst-participant floor | fit time |
|---|---|---|---|---|
| Main_Principale | sklearn | 0.8636 | 0.7273 | 6.8 s |
| Main_Principale | **GPU judge** | 0.8455 | **0.7455** | 15.3 s |
| Deux_Mains | sklearn | 0.8011 | 0.6865 | 8.4 s |
| Deux_Mains | **GPU judge** | 0.7942 | **0.6944** | 24.7 s |

**Speed** — wide token matrix (1,870 train × 8,704 features):

| judge | fit time | test acc |
|---|---|---|
| sklearn | 228.5 s | 0.5091 |
| GPU judge v1 | 89.3 s | 0.5242 |
| **GPU judge v2** | **60.8 s** | 0.5242 |

**Honest narrow-matrix note:** on the 21-feature parity matrix the GPU
judge is *slower* than sklearn on a quiet CPU (15.3/24.7 s vs 6.8/8.4 s).
CUDA graphs cut the v1 GPU times by ~41% there, but per-leaf CPU syncs and
prediction-loop launches remain. This judge is for wide matrices; on
narrow ones, use sklearn. (On a CPU-saturated machine the ranking flips —
the numbers above are the quiet-CPU ones.)

The three v2 optimizations, each measured independently: batched binning
(bit-exact vs the per-feature loop), histogram subtraction (build the
smaller child, derive the sibling), CUDA graphs over the build/search
sequences.

## Requirements

- NVIDIA GPU (developed on RTX 3060, CUDA 12.9)
- Python 3.11+, `torch` (with CUDA), `triton`, `numpy`
- Validation scripts additionally need `scikit-learn`, `pandas`

## Quickstart

```python
from gpu_hgb import GPUHistGB

clf = GPUHistGB(max_iter=300, learning_rate=0.1, max_depth=6)  # sklearn-like API
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)
```

`use_cuda_graphs=False` falls back to the eager path. NaN input is
rejected (no missing-value bin); no early stopping (inert below ~10k
training rows, matching how the reference probes run).

## Validation scripts

- `validate_parity.py` — needs a `petra25_features.csv` (env
  `PETRA25_FEATURES_CSV` or `data/petra25_features.csv`); re-runs sklearn
  live and compares pooled + per-participant accuracy on the frozen split.
- `validate_speed.py` — needs `malwear_windows.npz` and `pilot_B.npz`
  (env `MALWEAR_WINDOWS_NPZ` / `PILOT_B_NPZ` or under `data/`); rebuilds
  the wide token matrix and times both judges on the identical matrix.
  Note: the shipped timing used a k-means tokenizer to rebuild the token
  matrix (the original VQ checkpoints are torch pickles and were not
  loaded); dimensions and count structure match the original.

## License

MIT — see `LICENSE`. Copyright (c) 2026 Gabriel Aubin-Moreau.
