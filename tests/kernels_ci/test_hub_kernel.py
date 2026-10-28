"""The kernel as the Hugging Face Kernel Hub serves it: loaded with `kernels.get_kernel`,
forward + backward against the dense masked reference (`reference.py` of the same package).

Run by kernel-builder's `nix run .#ci-test` (it sets LOCAL_KERNELS to the fresh build).
By hand: `LOCAL_KERNELS="<repo-id>=<dir with build/>" pytest tests/kernels_ci -m kernels_ci`;
`SWA_HUB_TEST=1` instead downloads the published kernel from the Hub. Skipped otherwise,
and when `kernels` or a CUDA GPU is missing.
"""

import importlib
import os
import re
from pathlib import Path

import pytest
import torch

kernels = pytest.importorskip("kernels")

_BUILD_TOML = Path(__file__).resolve().parents[2] / "build.toml"
_m = _BUILD_TOML.is_file() and re.search(r'repo-id\s*=\s*"([^"]+)"', _BUILD_TOML.read_text())
REPO_ID = _m.group(1) if _m else "marekkkk/sliding-window-attention"
_vm = _BUILD_TOML.is_file() and re.search(r"(?m)^version\s*=\s*(\d+)", _BUILD_TOML.read_text())
VERSION = int(_vm.group(1)) if _vm else 1

_local = any(e.split("=", 1)[0] == REPO_ID for e in os.environ.get("LOCAL_KERNELS", "").split(":"))

pytestmark = [
    pytest.mark.kernels_ci,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU"),
    pytest.mark.skipif(not (_local or os.environ.get("SWA_HUB_TEST")),
                       reason=f"set LOCAL_KERNELS={REPO_ID}=<path> (or SWA_HUB_TEST=1)"),
]


@pytest.fixture(scope="module")
def swa():
    return kernels.get_kernel(REPO_ID, version=VERSION, trust_remote_code=[REPO_ID])


def _dense(reference, q, k, v, radius, n_reg, spatial_dims):
    mask = reference.build_nd_window_mask(spatial_dims, radius, n_reg, q.device)
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))  # (b, h, t, d)
    s = (qh @ kh.transpose(-2, -1)) * q.shape[-1] ** -0.5
    return (torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ vh).transpose(1, 2)


def test_public_api(swa):
    assert {"sliding_window_attention", "SlidingWindowAttentionWithRegisters",
            "FAST_HEAD_DIMS"} <= set(swa.__all__)


@pytest.mark.parametrize("dtype,atol", [(torch.float32, 2e-4), (torch.bfloat16, 3e-2)])
def test_forward_backward_matches_dense(swa, dtype, atol):
    reference = importlib.import_module(swa.__name__ + ".reference")
    spatial_dims, radius, n_reg = (7, 9), 2, 2
    torch.manual_seed(0)
    t = n_reg + spatial_dims[0] * spatial_dims[1]
    q, k, v = (torch.randn(2, t, 4, 32, device="cuda", dtype=dtype, requires_grad=True)
               for _ in range(3))
    out = swa.sliding_window_attention(q, k, v, radius=radius, num_registers=n_reg,
                                       spatial_dims=spatial_dims)
    qd, kd, vd = (x.detach().double().requires_grad_(True) for x in (q, k, v))
    ref = _dense(reference, qd, kd, vd, radius, n_reg, spatial_dims)
    assert out.shape == q.shape and out.dtype == dtype
    torch.testing.assert_close(out.double(), ref, atol=atol, rtol=0)

    go = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), go)
    grads_ref = torch.autograd.grad(ref, (qd, kd, vd), go.double())
    for name, a, b in zip("qkv", grads, grads_ref):
        torch.testing.assert_close(a.double(), b, atol=atol, rtol=0, msg=lambda m: f"d{name}: {m}")
