"""Loader for the det_gemm CUDA extension.

Strategy (in order):
1. Load a pre-built .so placed next to this file (det_gemm.so / det_gemm.pyd).
   Build once with the companion build_det_gemm.sh / build_det_gemm.py and place
   the output in this directory.
2. Fall back to torch JIT compilation (requires nvcc on PATH and matching CUDA).

Usage:
    from yuki.cuda_ext.load import load_det_gemm
    ext = load_det_gemm()          # ext.det_gemm(a, b), ext.det_gemm_batched(a, b)
    # or returns None if no CUDA / compilation failed
"""
from __future__ import annotations

import ctypes
import logging
import os
import pathlib
import sys
from typing import Any

_THIS_DIR = pathlib.Path(__file__).resolve().parent
_CACHE: dict[str, Any] = {}
_LOG = logging.getLogger(__name__)


def _try_load_prebuilt() -> Any | None:
    """Return the pybind11 module from a pre-built .so/.pyd, or None."""
    for suffix in (".so", ".pyd"):
        so = _THIS_DIR / f"det_gemm{suffix}"
        if so.exists():
            try:
                # Open with RTLD_GLOBAL so CUDA driver symbols are shared.
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                # Insert parent dir so Python finds the module by name.
                parent = str(_THIS_DIR)
                if parent not in sys.path:
                    sys.path.insert(0, parent)
                import importlib
                mod = importlib.import_module("det_gemm")
                _LOG.debug("det_gemm: loaded pre-built %s", so)
                return mod
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("det_gemm: pre-built load failed (%s): %s", so, exc)
    return None


def _try_jit() -> Any | None:
    """Return the pybind11 module via torch JIT compilation, or None."""
    try:
        import torch
        import torch.utils.cpp_extension as _ce

        # Skip the nvcc-vs-torch CUDA version guard (safe for pure-FP32 kernels).
        _ce._check_cuda_version = lambda *a, **k: None  # type: ignore[attr-defined]

        # Ensure ninja is discoverable on Windows (torch bundles it in Scripts/).
        _scripts = str(pathlib.Path(_ce.__file__).parent.parent.parent / "Scripts")
        if _scripts not in os.environ.get("PATH", ""):
            os.environ["PATH"] = _scripts + os.pathsep + os.environ.get("PATH", "")

        sources = [str(_THIS_DIR / "det_gemm.cu")]
        arch = os.environ.get("YUKI_CUDA_ARCH", "sm_86")
        nvcc_flags = ["-O2", f"-arch={arch}", "--ptxas-options=-v"]

        mod = _ce.load(
            name="det_gemm",
            sources=sources,
            extra_cuda_cflags=nvcc_flags,
            verbose=False,
        )
        _LOG.debug("det_gemm: JIT compiled OK")
        return mod
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("det_gemm: JIT compilation failed: %s", exc)
        return None


def load_det_gemm() -> Any | None:
    """Load the det_gemm extension, caching the result.

    Returns the pybind11 module or None if unavailable.
    """
    if "ext" in _CACHE:
        return _CACHE["ext"]

    import torch
    if not torch.cuda.is_available():
        _CACHE["ext"] = None
        return None

    ext = _try_load_prebuilt() or _try_jit()
    _CACHE["ext"] = ext
    if ext is None:
        _LOG.info("det_gemm CUDA extension unavailable; using Python fallback")
    return ext
