import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Deployment fleet: Turing (dev GPUs, e.g. T1000), Ampere (RTX 30-series /
# A6000 / A100), Ada (RTX 40-series), and Hopper (H100), plus PTX for the
# newest arch so future GPUs can JIT-compile from it.
#
# By default we build for ONLY the local machine's GPU (torch's normal
# auto-detect behavior) so `pip install -e .` during kernel development stays
# fast (~1 arch instead of ~5x the compile time). Set SWA_BUILD_ALL_ARCHS=1 to
# build the full fat binary instead, e.g. for a release/distribution build
# meant to run across the whole fleet:
#
#   SWA_BUILD_ALL_ARCHS=1 pip install -e . --no-build-isolation
#
# An explicit TORCH_CUDA_ARCH_LIST in the environment always wins over both.
_FLEET_ARCH_LIST = "7.5;8.0;8.6;8.9;9.0+PTX"
if os.environ.get("SWA_BUILD_ALL_ARCHS") == "1":
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", _FLEET_ARCH_LIST)

# Metadata and dependencies live in pyproject.toml; this file only declares the CUDA
# extension (setuptools has no declarative form for it).
setup(
    packages=["sliding_window_attention"],
    ext_modules=[
        CUDAExtension(
            name="sliding_window_attention._C",
            sources=[
                "sliding_window_attention/csrc/binding.cpp",
                "sliding_window_attention/csrc/kernel.cu",
            ],
            extra_compile_args={"cxx": ["-g"], "nvcc": ["-O3", "--use_fast_math"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
