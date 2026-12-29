import glob
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request

import torch
from setuptools import Extension, setup
try:
    from setuptools.command.bdist_wheel import bdist_wheel
except ImportError:  # setuptools < 70.1 (pip install --no-build-isolation uses the user's)
    try:
        from wheel.bdist_wheel import bdist_wheel
    except ImportError:  # no wheel support at all: plain builds still work, no prebuilt fetch
        bdist_wheel = None
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension

# Full build: Turing, Ampere, Ada and Hopper, plus PTX for the newest arch so
# future GPUs can JIT-compile from it.
#
# By default only the local GPU is built (torch's auto-detect), which keeps
# `pip install -e .` fast. Set SWA_BUILD_ALL_ARCHS=1 for the full fat binary:
#
#   SWA_BUILD_ALL_ARCHS=1 pip install -e . --no-build-isolation
#
# An explicit TORCH_CUDA_ARCH_LIST in the environment always wins over both.
_FLEET_ARCH_LIST = "7.5;8.0;8.6;8.9;9.0+PTX"
if os.environ.get("SWA_BUILD_ALL_ARCHS") == "1":
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", _FLEET_ARCH_LIST)

# Parallel compile jobs. torch defaults MAX_JOBS to the CPU count, but each heavy unit
# (the fp16/bf16 tensor-core instantiations) peaks at a few GB in nvcc. Default to one
# job per ~4 GB of RAM instead; an explicit MAX_JOBS always wins.
_GB_PER_JOB = 4
if "MAX_JOBS" not in os.environ:
    try:
        _ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        _ram_gb = 8
    os.environ["MAX_JOBS"] = str(max(1, min(os.cpu_count() or 1, int(_ram_gb // _GB_PER_JOB))))
# nvcc --threads N compiles the GPU architectures of ONE unit in parallel - it
# multiplies that unit's memory by N, so it is opt-in (useful on big build machines).
_NVCC_THREADS = os.environ.get("SWA_NVCC_THREADS")

# The extension only uses the CPython limited API (the ops are registered with
# TORCH_LIBRARY, not pybind11 - see csrc/binding.cpp), so the wheel is tagged abi3 and
# one build serves every CPython >= 3.10. Same minimum as torch's own cpp_extension.
_PY_LIMITED_API = "0x030A0000"

# Prebuilt wheels (flash-attn's model). Each GitHub release carries one wheel per
# (CUDA, torch minor) - see .github/workflows/wheels.yml. The wheel's METADATA says the
# plain version; only its file name carries the build, e.g.
#   nd_sliding_window_attention-0.1.0+cu130torch2.14-cp310-abi3-manylinux_2_28_x86_64.whl
# `pip install nd-sliding-window-attention --no-build-isolation` gets the sdist from
# PyPI; building it runs PrebuiltOrCompile below, which fetches the wheel matching the
# installed torch and only compiles when there is none (or SWA_FORCE_BUILD=1).
# SWA_WHEEL_URL overrides the base (a mirror, or a local server for testing this path).
_RELEASE_URL = os.environ.get(
    "SWA_WHEEL_URL", "https://github.com/moerlemans/Nd-sliding-window-attention/releases/download")
_WHEEL_PLATFORM = "manylinux_2_28_x86_64"


def _build_tag():
    """'cu130torch2.14' for the torch in this environment, None if it has no CUDA."""
    if torch.version.cuda is None:
        return None
    cuda = torch.version.cuda.replace(".", "")
    torch_minor = ".".join(torch.__version__.split("+")[0].split(".")[:2])
    return f"cu{cuda}torch{torch_minor}"


class PrebuiltOrCompile(bdist_wheel or object):
    def run(self):
        tag = _build_tag()
        if (os.environ.get("SWA_FORCE_BUILD") == "1" or tag is None
                or not sys.platform.startswith("linux") or os.uname().machine != "x86_64"
                or not torch.compiled_with_cxx11_abi()):
            return super().run()
        version = self.distribution.get_version()
        dist_name = self.distribution.get_name().replace("-", "_")
        impl = f"cp310-abi3-{_WHEEL_PLATFORM}"
        url = f"{_RELEASE_URL}/v{version}/{dist_name}-{version}+{tag}-{impl}.whl"
        print(f"Looking for a prebuilt wheel: {url}")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = os.path.join(tmp, "wheel.whl")
                urllib.request.urlretrieve(url, path)
                os.makedirs(self.dist_dir, exist_ok=True)
                # The name pip expects for this build; the metadata inside already
                # says `version`, so dropping the build tag keeps them consistent.
                shutil.move(path, os.path.join(self.dist_dir, f"{dist_name}-{version}-{impl}.whl"))
            print("Using the prebuilt wheel.")
        except (urllib.error.URLError, OSError) as e:
            if CUDA_HOME is None:
                raise RuntimeError(
                    f"No prebuilt wheel for this torch/CUDA ({tag}): {e}. Compiling from "
                    "source needs the CUDA toolkit (nvcc), which was not found - install it "
                    "and set CUDA_HOME, or use a torch/CUDA combination listed in the "
                    "README.") from None
            print(f"No prebuilt wheel ({e}); compiling from source - this takes a while "
                  f"(see MAX_JOBS / TORCH_CUDA_ARCH_LIST in the README).")
            super().run()


# kernel.cu (dtype dispatch) + one unit per (pass, dtype) instantiation - see
# csrc/kernel_impl.cuh. With ninja they compile in parallel (MAX_JOBS).
_SOURCES = (["sliding_window_attention/csrc/binding.cpp"]
            + sorted(glob.glob("sliding_window_attention/csrc/*.cu")))
if CUDA_HOME is not None:
    _ext = CUDAExtension(
        name="sliding_window_attention._C",
        sources=_SOURCES,
        py_limited_api=True,
        extra_compile_args={
            "cxx": ["-g", f"-DPy_LIMITED_API={_PY_LIMITED_API}"],
            "nvcc": ["-O3", "--use_fast_math"]
            + (["--threads", _NVCC_THREADS] if _NVCC_THREADS else []),
        },
    )
else:
    # No CUDA toolkit (CPU-only torch, or CUDA torch without nvcc): CUDAExtension would
    # raise before PrebuiltOrCompile can fetch the prebuilt wheel. A placeholder keeps
    # the package a binary one; the sdist build (CI) and the prebuilt-wheel path both
    # work, and compiling fails with a clear message in PrebuiltOrCompile.
    _ext = Extension(name="sliding_window_attention._C", sources=_SOURCES, py_limited_api=True)

# Metadata and dependencies live in pyproject.toml; this file only declares the CUDA
# extension (setuptools has no declarative form for it).
setup(
    packages=["sliding_window_attention"],
    ext_modules=[_ext],
    cmdclass={"build_ext": BuildExtension,
              **({"bdist_wheel": PrebuiltOrCompile} if bdist_wheel else {})},
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
