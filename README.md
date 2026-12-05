# triton-histgb — GPU HistGradientBoosting judges

Histogram gradient boosting **classifiers on GPU** that mirror
scikit-learn's `HistGradientBoostingClassifier` closely enough to serve
as drop-in *judges* for it: same algorithm family, same hyperparameters,
verdicts within the parity gate, and a better worst-participant floor on
the validation task. Built for the AccelGPT tournament, whose probes
judge token configurations with HistGB fits on wide token-feature
matrices (~8,704 features) where CPU fits are the bottleneck.

Two backends ship in one package:

- **`GPUHistGB`** — the Triton judge. PyTorch + Triton histogram
  kernels, CUDA-graph execution. No CUDA toolkit needed; Triton
  compiles its kernels at import.
- **`GPUHistGBCuda`** — the compiled-CUDA judge. `fit()` is a single
  call into a CUDA C++ extension that runs the entire boosting loop
  on-device (no Python orchestration, no per-node host syncs). This is
  the backend that exposes fidelity, speed, and determinism as
  first-class choices (below). The extension compiles on first
  `fit()` from the shipped CUDA source; see Installation.

## The three properties (CUDA judge)

```python
from triton_histgb import GPUHistGBCuda

# Fidelity (default): sklearn semantics, parity-gated.
clf = GPUHistGBCuda(mode='faithful')

# Speed: semantics free — leaf regularization, min_child_weight,
# sparse + bundled histograms; optionally split classes over 2 GPUs.
clf = GPUHistGBCuda(mode='optimized')
clf = GPUHistGBCuda(mode='optimized', shard_devices=['cuda:0', 'cuda:1'])

# Determinism (library default): fixed-point histogram accumulation
# makes repeated fits bit-identical, at +4–10% fit time.
clf = GPUHistGBCuda(mode='faithful', deterministic=True)   # default
clf = GPUHistGBCuda(mode='faithful', deterministic=False)  # faster, wobbles
```

All three share the sklearn-style surface: `fit`, `predict`,
`predict_proba`, `classes_`, and the usual hyperparameters
(`max_iter=300, learning_rate=0.1, max_depth=6, max_leaf_nodes=31,
min_samples_leaf, max_bins=255`).

### Filed numbers (RTX 3060, torch 2.13.0+cu129, sklearn 1.9.1)

Hyperparameters everywhere: `max_iter=300, learning_rate=0.1,
max_depth=6, max_leaf_nodes=31, min_samples_leaf=20, l2=0,
max_bins=255`, multinomial log-loss, unless a mode's own defaults say
otherwise.

**Fidelity** — MalWear raw ACC features (21 features), frozen
participant split (test = P07/P14/P16), StandardScaler on train. The
parity gate (pooled within ±3 pts of sklearn, floor reported first)
has passed four times, most recently for faithful + deterministic:

| subset | judge | pooled acc | worst-participant floor |
|---|---|---|---|
| Main_Principale | sklearn | 0.8636 | 0.7273 |
| Main_Principale | CUDA faithful + det | 0.8394 | **0.7364** |
| Deux_Mains | sklearn | 0.8011 | 0.6865 |
| Deux_Mains | CUDA faithful | 0.8039–0.8053 | **0.6905–0.6944** |

**Speed** — wide token matrix (1,870 train × 8,704 features, 99.87%
zeros), fit wall includes binning/bundling/transfer:

| judge | fit time | test acc |
|---|---|---|
| sklearn (stored) | 228.5 s | 0.5091 |
| Triton judge v3 | 23.5 s | 0.5242 |
| CUDA faithful | 9.27 s | 0.5273 |
| CUDA optimized | 1.15 s | 0.5788 |
| **CUDA optimized, 2-GPU sharded** | **0.79 s** | 0.5818 |
| LightGBM GPU (rival) | 0.74 s | 0.5636 |
| CatBoost GPU (rival) | 1.81 s | 0.5879 |

Sharding is opt-in and optimized-only: it changes the iteration
semantics (classes grow from frozen iteration-start scores, XGBoost
style) and drew the narrow Main floor at the low end of the wobble
band in testing, so it stays off unless asked for.

**Determinism** — with `deterministic=True`, 5 repeated fits produce
exactly 1 distinct prediction hash on every path tested (narrow/wide,
faithful/optimized, sharded); with it off, the same fits produce 5
distinct hashes in 5/5 runs. Deterministic optimized also posted the
best narrow Main floor observed (0.7636, pooled 0.8667) — and unlike
the non-det best draws, it reproduces on demand. Filed price: +4–10%
fit time depending on matrix.

## Installation

```bash
pip install triton-histgb            # Triton judge (+ CUDA judge source)
pip install "triton-histgb[cuda]"    # + nvcc toolchain wheels to build it
```

Or from GitHub:

```bash
pip install git+https://github.com/AccidentalGenius101/triton-histgb
```

Requires an NVIDIA GPU, Python 3.10+, and CUDA-enabled `torch`. The
core (Triton) package needs no CUDA toolkit. The CUDA judge compiles
its extension on first `fit()`: it uses a system CUDA toolkit
(`CUDA_HOME` / `nvcc` on PATH) when present, otherwise the AccelGPT
dev toolchain next to a source checkout. The `[cuda]` extra installs
the runtime/cccl header+lib wheels and ninja, but note the `nvcc`
driver itself ships in no pip wheel (verified with
nvidia-cuda-nvcc-cu12 12.9.86: ptxas and headers only) — a real
toolkit is what provides it.

## Usage

```python
from triton_histgb import GPUHistGB, GPUHistGBCuda

clf = GPUHistGBCuda(mode='faithful')   # or GPUHistGB(...) for Triton
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)
```

(The implementation modules also ship at top level, so the legacy
`from gpu_hgb import GPUHistGB` import keeps working.)

## Tuning

`tune` grid-searches hyperparameters **floor first**: with
participant ids in `groups`, cross-validation is GroupKFold (every
fold holds out whole participants) and each configuration is scored
by its worst held-out participant's accuracy — a judge is only as
good as its worst participant. Pooled accuracy is reported in the
table, never optimized by default (`scoring='pooled'` or
`'balanced'` if you want otherwise). All fits run deterministically,
so configurations are compared bit-for-bit.

```python
from triton_histgb import tune

res = tune(X, y, groups=participants)  # default grid: 24 configs, floor-scored
res.best_params_      # winning hyperparameters
res.best_estimator_   # winner refit on all data
res.cv_results_       # per-config floor / Q1 / pooled table
```

The default grid (λ ∈ {0.1, 1, 10} × min_child_weight ∈ {1, 5} ×
learning_rate ∈ {0.05, 0.1} × max_iter ∈ {200, 300}) comes from the
v5 exam: λ barely moves the score, and min_child_weight is the
dangerous axis — on sparse wide matrices (token counts), mcw ≥ 20
collapsed pooled accuracy to chance, so `tune` warns if a grid
combines mcw ≥ 20 with a sparse-wide matrix. Pass `param_grid=` to
override, `estimator='triton'` to tune the Triton judge instead.
## Validation — Triton judge (RTX 3060, torch 2.13, triton 3.7, sklearn 1.9.1)

**Parity** — same MalWear setup as above:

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
**~120 ms** (v3, one stacked-forest kernel launch). The CUDA judge's
narrow fit (2.31 s, faithful) also beats quiet-CPU sklearn there.

**Honest narrow-matrix note (Triton judge):** on the 21-feature parity
matrix the *Triton* judge is *slower* than sklearn on a quiet CPU (see
table). v3 narrowed the gap (sync-lean growth, fused prediction) but
did not close it: the remaining narrow cost is host-side growth
bookkeeping inherent to best-first growth. For wide matrices either
judge wins big; on narrow ones, the CUDA judge or sklearn are the
right tools. (On a CPU-saturated machine the ranking flips — the
sklearn times above are the quiet-CPU ones.)

How the Triton v3 got faster, each optimization measured independently
(see the project's RESULTS.md for the full trail): batched leaf
valuation and graph-plumbing cuts; range-based growth (one global
permutation, contiguous node ranges, device-side candidate gains read
in one sync per selection, argsort partition once per chosen split);
fused Triton prediction (one walk kernel per tree in fit, one forest
kernel at predict); and a feature-major layout with a reduction
histogram kernel for small bin counts, dispatched per build against
the atomic kernel by node size. The three v2 optimizations (batched
binning, histogram subtraction, CUDA graphs) are retained.

## Requirements

- NVIDIA GPU (developed on RTX 3060, CUDA 12.9)
- Python 3.10+, `torch` (with CUDA), `triton`, `numpy`
- CUDA judge only: a CUDA toolchain (system toolkit or the `[cuda]`
  pip extra) and a host C++ compiler
- Validation scripts additionally need `scikit-learn`, `pandas`

## Quickstart

```python
from triton_histgb import GPUHistGBCuda

clf = GPUHistGBCuda(max_iter=300, learning_rate=0.1, max_depth=6)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
proba = clf.predict_proba(X_test)
```

`use_cuda_graphs=False` on `GPUHistGB` falls back to the eager path.
NaN input is rejected by both judges (no missing-value bin); no early
stopping (inert below ~10k training rows, matching how the reference
probes run).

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
- `tests/` — pytest smoke tests for both backends, including a
  CUDA determinism check (two fits, one hash). They skip cleanly
  without a GPU or toolchain.

## License

MIT — see `LICENSE`. Copyright (c) 2026 Gabriel Aubin-Moreau.
