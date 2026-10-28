#!/usr/bin/env bash
# Build one release wheel for (CUDA, torch). Runs inside quay.io/pypa/manylinux_2_28_x86_64
# - glibc 2.28, the same baseline as torch's own wheels, so the wheel also loads on older
# distros.
# No GPU needed. Used by .github/workflows/wheels.yml; runs the same locally:
#
#   docker run --rm -v "$PWD":/src -w /src quay.io/pypa/manylinux_2_28_x86_64 \
#       ci/build_wheel.sh 13.0 2.14.1
#
# Output: dist/nd_sliding_window_attention-<ver>+cu130torch2.14-cp310-abi3-manylinux_2_28_x86_64.whl
set -euo pipefail
CUDA="$1"                                   # e.g. 12.6, 13.0
TORCH="$2"                                  # e.g. 2.14.1
OUT="${3:-dist}"
CU="cu${CUDA/./}"                           # 13.0 -> cu130
TORCH_MINOR="$(echo "$TORCH" | cut -d. -f1,2)"
TAG="${CU}torch${TORCH_MINOR}"

# GPU architectures: every NVIDIA generation torch itself supports for this CUDA, plus
# PTX of the newest so future GPUs can JIT it. CUDA 12.x cannot target Blackwell's
# sm_100/sm_120 before 12.8, and 13.0 dropped everything below sm_75.
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    case "$CUDA" in
        12.6)    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0+PTX" ;;
        12.8|12.9|13.*) TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX" ;;
        *) echo "unknown CUDA $CUDA: set TORCH_CUDA_ARCH_LIST"; exit 1 ;;
    esac
fi
export TORCH_CUDA_ARCH_LIST
echo "== building $TAG for archs $TORCH_CUDA_ARCH_LIST"

# 1. nvcc + headers from NVIDIA's RHEL 8 repo (compiler only, no driver), and a host
#    compiler both CUDA versions accept (CUDA 12.6 supports gcc <= 13; torch needs C++20).
curl -fsSL -o /etc/yum.repos.d/cuda-rhel8.repo \
    https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
V="${CUDA/./-}"
for attempt in 1 2 3 4 5; do   # NVIDIA's repo mirror fails transiently now and then
    dnf install -y -q --setopt=retries=10 "cuda-nvcc-$V" "cuda-cudart-devel-$V" "cuda-cccl-$V" \
        "cuda-cuobjdump-$V" gcc-toolset-13 time >/dev/null && break
    [ "$attempt" = 5 ] && { echo "FATAL: dnf install failed"; exit 1; }
    echo "dnf install failed (attempt $attempt), retrying"; dnf clean all >/dev/null; sleep 30
done
export CUDA_HOME="/usr/local/cuda-$CUDA" PATH="/usr/local/cuda-$CUDA/bin:$PATH"
set +u; source /opt/rh/gcc-toolset-13/enable; set -u
nvcc --version | tail -2; gcc --version | head -1

# 2. torch from the matching CUDA index. abi3: any CPython >= 3.10 works, use 3.12.
/opt/python/cp312-cp312/bin/python -m venv --clear /tmp/venv
source /tmp/venv/bin/activate
pip install -q --upgrade pip
pip install -q "torch==$TORCH+$CU" --index-url "https://download.pytorch.org/whl/$CU"
pip install -q setuptools wheel ninja
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda); assert torch.version.cuda == '$CUDA'"

# 3. build. SWA_FORCE_BUILD: compile, never fetch a prebuilt wheel (see setup.py).
#    Runner has 4 cores / 16 GB; setup.py derives MAX_JOBS from RAM.
rm -rf build "$OUT/tmp"
SWA_FORCE_BUILD=1 /usr/bin/time -f "BUILD %e s wall, %M KB maxrss" \
    pip wheel . --no-build-isolation --no-deps -w "$OUT/tmp"
WHEEL="$(realpath "$OUT"/tmp/*.whl)"

# 4. checks: abi3 tag, glibc baseline, the module loads and registers its ops.
case "$WHEEL" in *-cp310-abi3-*) ;; *) echo "FATAL: not an abi3 wheel: $WHEEL"; exit 1 ;; esac
rm -rf /tmp/unpacked && mkdir /tmp/unpacked && (cd /tmp/unpacked && python -m zipfile -e "$WHEEL" .)
SO="$(ls /tmp/unpacked/sliding_window_attention/_C*.so)"
GLIBC_MAX="$(objdump -T "$SO" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1)"
echo "highest glibc symbol: $GLIBC_MAX"
[ "$(printf '%s\nGLIBC_2.28\n' "$GLIBC_MAX" | sort -V | tail -1)" = "GLIBC_2.28" ] \
    || { echo "FATAL: needs $GLIBC_MAX > 2.28"; exit 1; }
cuobjdump --list-elf "$SO" | sed 's/.*\.\(sm_[0-9a-z]*\)\..*/\1/' | sort | uniq -c
pip install -q --no-deps "$WHEEL"
(cd /tmp && python -c "
import torch, sliding_window_attention as s
from sliding_window_attention.attention import ops
print('import OK:', s.__file__, ops.forward.default._schema)")

# 5. release name: platform tag (verified above) + the build in the file name only
#    (flash-attn's convention; the METADATA keeps the plain version - setup.py relies on it).
RETAGGED="$OUT/tmp/$(python -m wheel tags --remove --platform-tag manylinux_2_28_x86_64 "$WHEEL")"
NAME="$(basename "$RETAGGED")"
VER="$(echo "$NAME" | cut -d- -f2)"
mv "$RETAGGED" "$OUT/${NAME/-$VER-/-$VER+$TAG-}"
rm -rf "$OUT/tmp"
ls -la "$OUT"/*.whl
