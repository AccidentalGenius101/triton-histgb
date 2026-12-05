"""triton_histgb: GPU histogram gradient boosting.

Two backends, one sklearn-style surface:

- GPUHistGB -- the Triton judge (gpu_hgb module). Pure
  PyTorch + Triton, compiles at import, no CUDA toolkit needed.
- GPUHistGBCuda -- the compiled-CUDA judge (gpu_hgb_cuda
  module). fit() is a single call into a CUDA C++ extension that
  runs the whole boosting loop on-device. It exposes the three
  properties as first-class choices:

  * fidelity    -- mode='faithful' (default): sklearn semantics,
    parity-gated against HistGradientBoostingClassifier.
  * speed       -- mode='optimized': semantics free (leaf
    regularization, min_child_weight, sparse + bundled histograms),
    plus shard_devices=['cuda:0', 'cuda:1'] to split classes
    across two GPUs.
  * determinism -- deterministic=True (the library default):
    fixed-point histogram accumulation makes repeated fits
    bit-identical, at +4-10% fit time.

  The extension compiles on first fit(); importing this package
  never compiles anything. Toolchain discovery is documented in
  triton_histgb._cuda_build.

- tune -- floor-first grid search over either backend
  (triton_histgb.tuning): GroupKFold when groups are given, scored
  by the worst group's accuracy by default.
"""

from gpu_hgb import GPUHistGB

from triton_histgb.tuning import TuneResult, tune

try:
    from gpu_hgb_cuda import GPUHistGBCuda
except Exception:  # torch missing or CUDA module unavailable
    GPUHistGBCuda = None

try:
    from importlib.metadata import version

    __version__ = version("triton-histgb")
except Exception:  # not installed (e.g. running from a source checkout)
    __version__ = "0.3.0"

__all__ = ["GPUHistGB", "GPUHistGBCuda", "tune", "TuneResult", "__version__"]
