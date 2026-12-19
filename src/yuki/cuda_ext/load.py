"""Loader for det_gemm and det_ops CUDA extensions.

Strategy (in order):
1. Load a pre-built .so placed next to this file.
2. Fall back to torch JIT compilation (requires nvcc on PATH and matching CUDA).

Usage:
    from yuki.cuda_ext.load import load_det_gemm, load_det_ops
    gemm = load_det_gemm()   # .det_gemm / .det_gemm_batched
    ops  = load_det_ops()    # .det_sum_dim1 / .det_recip / etc.
    # Either returns None if unavailable.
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


def _ensure_sys_path() -> None:
    parent = str(_THIS_DIR)
    if parent not in sys.path:
        sys.path.insert(0, parent)


def _try_prebuilt(name: str) -> Any | None:
    for suffix in (".so", ".pyd"):
        so = _THIS_DIR / f"{name}{suffix}"
        if so.exists():
            try:
                ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                _ensure_sys_path()
                import importlib
                mod = importlib.import_module(name)
                _LOG.debug("%s: loaded pre-built %s", name, so)
                return mod
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("%s: pre-built load failed (%s): %s", name, so, exc)
    return None


def _try_jit(name: str) -> Any | None:
    try:
        import torch.utils.cpp_extension as _ce

        _ce._check_cuda_version = lambda *a, **k: None  # type: ignore[attr-defined]
        _scripts = str(pathlib.Path(_ce.__file__).parent.parent.parent / "Scripts")
        if _scripts not in os.environ.get("PATH", ""):
            os.environ["PATH"] = _scripts + os.pathsep + os.environ.get("PATH", "")

        arch = os.environ.get("YUKI_CUDA_ARCH", "sm_86")
        nvcc_flags = ["-O2", f"-arch={arch}", "--ptxas-options=-v"]
        mod = _ce.load(
            name=name,
            sources=[str(_THIS_DIR / f"{name}.cu")],
            extra_cuda_cflags=nvcc_flags,
            verbose=False,
        )
        _LOG.debug("%s: JIT compiled OK", name)
        return mod
    except Exception as exc:  # noqa: BLE001
        _LOG.debug("%s: JIT compilation failed: %s", name, exc)
        return None


def _load(name: str) -> Any | None:
    if name in _CACHE:
        return _CACHE[name]
    import torch
    if not torch.cuda.is_available():
        _CACHE[name] = None
        return None
    ext = _try_prebuilt(name) or _try_jit(name)
    _CACHE[name] = ext
    if ext is None:
        _LOG.info("%s CUDA extension unavailable; using Python fallback", name)
    return ext


def load_det_gemm() -> Any | None:
    """Load det_gemm (det_gemm / det_gemm_batched)."""
    return _load("det_gemm")


def load_det_ops() -> Any | None:
    """Load det_ops (det_sum_dim1/0, det_recip, det_sqrt, det_exp, det_log,
    det_softmax_rows, det_embedding_bwd, det_adamw)."""
    return _load("det_ops")

