"""triton_histgb: GPU histogram gradient boosting (PyTorch + Triton).

The implementation lives in the top-level ``gpu_hgb`` module (shipped with
this package, and still importable as ``from gpu_hgb import GPUHistGB`` for
the project's validation scripts). This package re-exports the classifier
under the library name.
"""

from gpu_hgb import GPUHistGB

try:
    from importlib.metadata import version

    __version__ = version("triton-histgb")
except Exception:  # not installed (e.g. running from a source checkout)
    __version__ = "0.1.0"

__all__ = ["GPUHistGB", "__version__"]
