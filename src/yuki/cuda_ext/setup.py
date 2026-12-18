"""Build the det_gemm CUDA extension.

Usage (from repo root):
    python src/yuki/cuda_ext/setup.py build_ext --inplace

Or via JIT (automatic, first import):
    from yuki.cuda_ext import det_gemm
"""
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os

setup(
    name="det_gemm",
    ext_modules=[
        CUDAExtension(
            name="det_gemm",
            sources=[os.path.join(os.path.dirname(__file__), "det_gemm.cu")],
            extra_compile_args={
                "nvcc": [
                    "-O2",
                    "--use_fast_math=false",   # no fast-math: preserves IEEE-754
                    "-arch=sm_86",             # RTX 3070/5060 (Ampere)
                    "--ptxas-options=-v",
                ],
                "cxx": ["/O2"] if os.name == "nt" else ["-O2"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
