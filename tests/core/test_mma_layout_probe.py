"""The mma.m16n8k16 fragment layouts, asserted on the actual device.

WHY THIS EXISTS. The register-resident kernels in kernel_mma.cuh hand-roll
`mma.m16n8k16` and `ldmatrix` instead of using nvcuda::wmma, which means the
fragment layouts — which register of which lane holds which (row, col) — are
OUR responsibility rather than the compiler's. Every one of those mappings came
from reading the PTX ISA tables. A test that only checks attention output would
catch a wrong mapping, but would not tell you *which* mapping.

Two failure modes this is aimed at:

  * a layout assumption being wrong, in which case this fails and the end-to-end
    MMA tests fail with it, and this one says where;
  * the kernel not executing at all. That is not hypothetical: an include-order
    bug once left SWA_ARCH undefined, so every PTX primitive compiled to its
    `#else` stub, which zeroes its outputs. The build was clean, register usage
    looked plausible, and the kernel returned all zeros. A probe that asserts a
    specific non-trivial product cannot pass under those conditions.

mma.m16n8k16 is sm_80+ — Turing has tensor cores and ldmatrix but only the
smaller m8n8k4/m16n8k8 shapes — so these skip on sm_75 GPUs and only run
on the A6000.
"""

import pytest
import torch

from sliding_window_attention import _C

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cc():
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


requires_sm80 = pytest.mark.skipif(
    torch.cuda.is_available() and _cc() < 80,
    reason="mma.m16n8k16 requires sm_80 (Turing only has m8n8k4/m16n8k8)",
)

DTYPES = [
    pytest.param(torch.float16, id="fp16"),
    pytest.param(
        torch.bfloat16,
        id="bf16",
        marks=pytest.mark.skipif(
            torch.cuda.is_available() and _cc() < 80, reason="bf16 needs sm_80"
        ),
    ),
]

# fp16/bf16 inputs accumulated in fp32. bf16 has 8 mantissa bits, so a
# 16-long dot product of N(0,1) values carries more rounding than fp16's 11.
TOL = {torch.float16: 2e-2, torch.bfloat16: 2e-1}


@requires_sm80
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", [0, 1], ids=["B_nk_plain", "B_kn_trans"])
def test_probe_matmul_matches_torch(dtype, mode):
    """D = A @ B through the kernels' own ldmatrix addressing.

    mode 0 exercises the NON-transposed B path — the one used wherever the
    staged tile is already column-major for the gemm (Ks[key][dim] in Q@K^T,
    Qs[q][dim] in K@Q^T).

    mode 1 exercises the ldmatrix.trans path — V in P@V, K in dS@K, Q/dO in the
    dK/dV accumulations.

    Both must reproduce the same product, which is the point: they are two
    different addressings of the same mathematical operand.
    """
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randn(16, 16, device="cuda", dtype=dtype, generator=g)
    # B is (k=16, n=8) mathematically. mode 0 wants it transposed to (n, k).
    b_kn = torch.randn(16, 8, device="cuda", dtype=dtype, generator=g)
    b_in = b_kn.t().contiguous() if mode == 0 else b_kn

    d = _C.mma_probe_matmul(a, b_in, mode)

    assert d.shape == (16, 8)
    ref = (a.double() @ b_kn.double()).float()
    err = (d - ref).abs().max().item()
    assert err < TOL[dtype], f"mode {mode}: max abs err {err:.3e}\ngot\n{d}\nwant\n{ref}"


@requires_sm80
@pytest.mark.parametrize("dtype", DTYPES)
def test_probe_is_not_returning_zeros(dtype):
    """A zeroed-out PTX stub would pass a loose tolerance against a zero input.

    Asserts the probe produces a genuinely non-trivial result, so the
    "every primitive compiled to its #else branch" failure cannot hide.
    """
    a = torch.ones(16, 16, device="cuda", dtype=dtype)
    b = torch.ones(8, 16, device="cuda", dtype=dtype)
    d = _C.mma_probe_matmul(a, b, 0)
    # K = 16, all ones, so every entry must be exactly 16.
    assert torch.allclose(d, torch.full_like(d, 16.0)), f"expected all 16, got\n{d}"


@requires_sm80
@pytest.mark.parametrize("dtype", DTYPES)
def test_probe_two_b_layouts_agree(dtype):
    """The two B addressings must agree element-for-element, not just both be
    'close to' a reference — that catches a transpose that is wrong only on the
    off-diagonal, which a symmetric test input would hide."""
    g = torch.Generator(device="cuda").manual_seed(7)
    a = torch.randn(16, 16, device="cuda", dtype=dtype, generator=g)
    b_kn = torch.randn(16, 8, device="cuda", dtype=dtype, generator=g)

    d_plain = _C.mma_probe_matmul(a, b_kn.t().contiguous(), 0)
    d_trans = _C.mma_probe_matmul(a, b_kn, 1)

    # Identical inputs, identical arithmetic, only the shared-memory addressing
    # differs, so these should match to the bit.
    assert torch.equal(d_plain, d_trans), (
        f"plain vs trans B disagree:\n{d_plain}\n{d_trans}"
    )
