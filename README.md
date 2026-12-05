# GPU HistGradientBoosting Judge

A histogram gradient boosting **classifier on GPU** — PyTorch + Triton
histogram kernels + CUDA-graph execution — that mirrors scikit-learn's
`HistGradientBoostingClassifier` closely enough to serve as a drop-in
*judge* for it: same algorithm family, same hyperparameters, verdicts
within ~2 points, and a better worst-participant floor on the validation
task. Built for the AccelGPT tournament, whose probes judge token
configurations with HistGB fits on wide token-feature matrices
(~8,704 features) where CPU fits are the bottleneck.

## Why

sklearn's HistGB is CPU-only. On wide matrices (thousands of features) a
single fit takes minutes; a tournament needs hundreds. This
implementation moves histogram construction into Triton kernels, split
search into vectorized torch, tree growth onto a sync-lean range-based
schedule, prediction into fused walk kernels, and the repeating
node-evaluation sequences into **CUDA graphs**.

## Installation

From GitHub (current):

```bash
pip install git+https://github.com/AccidentalGenius101/triton-histgb
```

From PyPI (once published):

```bash
pip install triton-histgb
```

Requires an NVIDIA GPU, Python 3.10+, and CUDA-enabled `torch`; `triton`
compiles its kernels at import, so no CUDA toolkit / nvcc is needed for
the core package. (A compiled-CUDA accelerator exists in the project's
`cuda/` folder as an optional extra; it is not part of this wheel.)

## Usage

```python
from triton_histgb import GPUHistGB

clf = GPUHistGB(max_iter=300, learning_rate=0.1, max_depth=6)  # sklearn-style API
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)
```

(The implementation module also ships at top level, so the legacy
`from gpu_hgb import GPUHistGB` import keeps working.)

## Validation (RTX 3060, torch 2.13, triton 3.7, sklearn 1.9.1)

Hyperparameters everywhere: `max_iter=300, learning_rate=0.1, max_depth=6,
max_leaf_nodes=31, min_samples_leaf=20, l2=0, max_bins=255`, multinomial
log-loss.

**Parity** — MalWear raw ACC features (21 features), frozen participant
split (test = P07/P14/P16), StandardScaler on train:

| subset | judge | pooled acc | worst-participant floor | fit time |
|---|---|---|---|---|
| Main_Principale | sklearn | 0.8636 | 0.7273 | 6.8 s |
| Main_Principale | GPU judge v2 | 0.8455 | **0.7455** | 15.3 s |
| Main_Principale | **GPU judge v3** | 0.8455 | **0.7364** | 14.2 s (contended run) |
| Deux_Mains | sklearn | 0.8011 | 0.6865 | 8.4 s |
| Deux_Mains | GPU judge v2 | 0.7942 | **0.6944** | 24.7 s |
| Deux_Mains | **GPU judge v3** | 0.7955 | 0.6825 | 21.9 s (contended run) |

**Speed** — wide token matrix (1,870 train × 8,704 features):

| judge | fit time | test acc |
|---|---|---|
| sklearn | 228.5 s | 0.5091 |
| GPU judge v1 | 89.3 s | 0.5242 |
| GPU judge v2 | 60.8 s | 0.5242 |
| **GPU judge v3** | **27.5 s** | 0.5212 |

**Prediction** — 330 rows through all 1,800 trees: 1,437 ms (v2) →
**~120 ms** (v3, one stacked-forest kernel launch).

**Honest narrow-matrix note:** on the 21-feature parity matrix the GPU
judge is *slower* than sklearn on a quiet CPU (see table). v3 narrowed
the gap (sync-lean growth, fused prediction) but did not close it: the
remaining narrow cost is host-side growth bookkeeping inherent to
best-first growth. This judge is for wide matrices; on narrow ones, use
sklearn. (On a CPU-saturated machine the ranking flips — the sklearn
times above are the quiet-CPU ones.)

How v3 got faster, each optimization measured independently (see the
project's RESULTS.md for the full trail): batched leaf valuation and
graph-plumbing cuts; range-based growth (one global permutation,
contiguous node ranges, device-side candidate gains read in one sync
per selection, argsort partition once per chosen split); fused Triton
prediction (one walk kernel per tree in fit, one forest kernel at
predict); and a feature-major layout with a reduction histogram kernel
for small bin counts, dispatched per build against the atomic kernel
by node size. The three v2 optimizations (batched binning, histogram
subtraction, CUDA graphs) are retained.

## Requirements

- NVIDIA GPU (developed on RTX 3060, CUDA 12.9)
- Python 3.11+, `torch` (with CUDA), `triton`, `numpy`
- Validation scripts additionally need `scikit-learn`, `pandas`

## Quickstart

```python
from triton_histgb import GPUHistGB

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
