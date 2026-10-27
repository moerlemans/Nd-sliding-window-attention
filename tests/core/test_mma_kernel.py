"""Correctness of the tensor-core (WMMA) path — the SAME checks the scalar
kernel passes, run against the MMA kernel.

WHY THIS EXISTS. The rest of the correctness suite runs in float64 and float32
(test_head_dim_coverage, test_gradcheck). The MMA path only dispatches for
fp16/bf16 with head_dim a multiple of 16, so left alone the suite would stay
green without executing a single line of kernel_mma.cuh. Every test here sets
SWA_FORCE_MMA=1, which makes the dispatcher RAISE rather than quietly fall back
to the scalar kernel — so a test cannot pass on the wrong path.

Two independent oracles, because they fail differently:
  * vs the float64 dense reference — catches the kernel being wrong;
  * vs the scalar CUDA kernel on identical inputs (SWA_DISABLE_MMA=1) — catches
    the MMA path DISAGREEING with the path everything else was validated
    against, which a shared-reference-only test would miss if both drifted.
"""

import math
import os
from contextlib import contextmanager

import pytest
import torch

from sliding_window_attention.attention import SlidingWindowAttentionCudaFunction
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cc():
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


# fp16 WMMA needs sm_70, bf16 needs sm_80. On an sm_75 GPU the bf16 cases
# skip and only run on sm_80+.
DTYPES = [
    pytest.param(torch.float16, id="fp16",
                 marks=pytest.mark.skipif(torch.cuda.is_available() and _cc() < 70,
                                          reason="fp16 WMMA needs sm_70")),
    pytest.param(torch.bfloat16, id="bf16",
                 marks=pytest.mark.skipif(torch.cuda.is_available() and _cc() < 80,
                                          reason="bf16 WMMA needs sm_80")),
]

# fp16/bf16 output tolerances against an fp32 reference.
TOL = {torch.float16: 5e-3, torch.bfloat16: 2e-2}


@contextmanager
def _env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update({k: v for k, v in kw.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _run(dtype, spatial, num_registers, window, head_dim, heads=2, batch=1, seed=0,
         force_mma=True, grad=False):
    total = num_registers + math.prod(spatial)
    dim = heads * head_dim
    g = torch.Generator(device="cuda").manual_seed(seed)
    q, k, v = (torch.randn(batch, total, dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=grad) for _ in range(3))
    flags = {"SWA_FORCE_MMA": "1"} if force_mma else {"SWA_DISABLE_MMA": "1"}
    with _env(**flags):
        out = SlidingWindowAttentionCudaFunction.apply(
            q, k, v, heads, window, num_registers, list(spatial))
        if not grad:
            return out, (q, k, v)
        # Seeded from the SAME generator, so the two paths differentiate the
        # same upstream gradient. torch.randn_like would draw from the global
        # RNG and hand each path a different `go`.
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        grads = torch.autograd.grad(out, (q, k, v), go)
        return out, grads


def _dense_reference(q, k, v, heads, head_dim, window, num_registers, spatial):
    """float64 dense attention restricted to the kernel's own neighbour mask.

    Runs on CPU, not CUDA. torch.softmax on a CUDA float64 tensor silently
    mis-normalizes for some heavily-masked (batch, heads, total, total) shapes
    - found via (5,5,3,9)/reg=2/win=1/rank4: EVERY row's probabilities summed
    to well under 1.0 (0.01-0.80, mean 0.37) despite the masked scores
    themselves being correct, while the identical row computed standalone, or
    the identical full tensor computed on CPU, normalizes correctly (sums to
    1.0). That made this oracle - not the kernel - wrong: the MMA/scalar
    kernels agreed with each other and with the CPU-computed reference to
    within tolerance throughout. torch 2.5.1+cu121 on sm_75. This is cheap
    enough to run on CPU regardless (float64, test-sized shapes only).
    """
    batch, total, dim = q.shape
    mask = build_nd_window_mask(spatial, window, num_registers, device="cpu")

    def split(t):
        return t.double().cpu().view(batch, total, heads, head_dim).transpose(1, 2)

    qq, kk, vv = split(q), split(k), split(v)
    scores = torch.matmul(qq, kk.transpose(-2, -1)) * (head_dim ** -0.5)
    # build_nd_window_mask returns True where the pair is BLOCKED, matching
    # scores.masked_fill(mask, -inf). Do not invert it.
    scores = scores.masked_fill(mask.view(1, 1, total, total), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vv)
    return out.transpose(1, 2).reshape(batch, total, dim).to(q.device)


# (spatial, registers, window) — ranks 1..4, ragged grids, registers on and off,
# and grids whose last axis is not a multiple of the 16-query tile.
CASES = [
    ((256,), 0, 2),
    ((16, 16), 0, 2),
    ((32, 32), 0, 2),
    ((17, 19), 0, 2),          # last axis not a multiple of 16
    ((16, 16), 4, 2),
    ((12, 12), 4, 3),
    ((8, 8, 8), 0, 2),
    ((4, 4, 4, 8), 0, 1),
    ((16, 16), 8, 1),
    ((24, 24), 0, 4),
    # BLOCK-COOPERATIVE TILING coverage. A block of BW warps owns BW adjacent
    # slabs on the SECOND-TO-LAST axis, with BW chosen from the radius (4 at
    # window >= 8, 2 at window 2..4, 1 at window 1 or rank 1). Two new ways to
    # be wrong, neither reachable from the cases above:
    #
    #   * a partial block, G_prev % BW != 0, where the trailing warps own no
    #     queries and must write nothing while still hitting every barrier;
    #   * the mask's SECOND comparison, on the second-to-last axis, which only
    #     exists once the key box is dilated on two axes.
    #
    # Only (17, 19) reached a partial block before, and only at BW=2; nothing
    # reached BW=4 at all.
    ((10, 20), 0, 8),          # BW=4, G_prev % 4 == 2  -> partial block
    ((9, 33), 0, 8),           # BW=4, G_prev % 4 == 1, and G_last % 16 == 1
    ((5, 5, 18), 0, 8),        # BW=4 at rank 3, G_prev % 4 == 1
    # G_last must stay >= 8 or the dispatcher declines the MMA path entirely
    # ("last spatial axis < 8") and SWA_FORCE_MMA turns the case into an error
    # rather than a test. Only the SECOND-to-last axis needs to be ragged here.
    ((7, 18), 4, 8),           # BW=4, G_prev % 4 == 3, with register tokens
    # RANK3 specialization coverage (STATIC_DIMS=3 walk in kernel_mma.cuh,
    # forward/dQ/dKV). (8, 8, 8) and (5, 5, 18) above already exercise rank 3
    # with registers off; this adds registers on, with the second-to-last axis
    # ALSO ragged for the BW=2 partial-block case (window=4 -> BW=2).
    RANK3_EXTRA_CASE := ((9, 13, 20), 4, 4),  # rank 3, BW=2, G_prev % 2 == 1, G_last % 16 == 4, registers on
]

# RANK4 coverage for the STATIC_DIMS=4 specialization (forward, dQ's TPxTL
# tile, and dKV all gained an independent RANK4 template bool alongside their
# existing RANK2/RANK3 ones). window stays at 1 so (2r+1)^4 = 81 neighbors/query,
# well under the 256-neighbor cap tested separately in
# test_neighbor_cap_regression.py - these cases are not meant to exercise it.
RANK4_CASES = [
    ((4, 4, 4, 17), 0, 1),     # last axis not a multiple of 16 (17 % 16 == 1)
    ((5, 5, 3, 9), 2, 1),      # second-to-last axis 3 % 4 == 3 -> partial TP
                               # block for dQ's/dKV's TPxTL tile; ragged last
                               # axis (9 % 16 == 9) too; nonzero registers
]
# RANK5/RANK6 coverage for the STATIC_DIMS=5/6 specialization (forward, dQ's
# TPxTL tile, dKV - all three gained independent RANK5/RANK6 template bools
# alongside RANK1-4). The two minimal cases added when this specialization
# first landed (see GRAD_CASES below) were non-ragged, at the floor last-axis
# size (8), window=1 only (window<4 forces BW=1 at TP=4 - see
# swa_mma_block_warps - so BW>1's cooperative partial-block path was never
# reached), and always registers>0 - the thinnest coverage of any rank in
# this file, unlike RANK3_EXTRA_CASE/RANK4_CASES above. These add the same
# ragged/BW/partial-block/registers-off breadth ranks 3/4 already have.
RANK5_CASES = [
    ((2, 2, 2, 2, 16), 0, 1),       # clean rank-5 baseline, last axis exactly
                                     # one full 16-query tile, registers off
    ((1, 2, 5, 5, 9), 3, 4),        # window=4 -> BW=2 at TP=4 (swa_mma_block_warps);
                                     # second-to-last axis 5 < BW*TP=8 -> partial
                                     # cooperative block; ragged last axis
                                     # (9 % 16 == 9); registers on
]
RANK6_CASES = [
    ((2, 2, 2, 2, 2, 16), 0, 1),    # clean rank-6 baseline, registers off
    ((1, 1, 2, 4, 5, 9), 3, 4),     # same stress combination as the rank-5
                                     # case above, one axis up
]
CASES = CASES + RANK4_CASES + RANK5_CASES + RANK6_CASES

# The rank-2 dKV experiment changes only the spatial walk. Check its ragged
# radius-8 case and both high-rank fallback routes with gradient oracles.
# CASES[6] and CASES[12] add RANK3 gradient coverage ((8,8,8) rank-3 baseline
# and (5,5,18) rank-3 ragged/partial-block); RANK3_EXTRA_CASE is the new
# rank-3 case with registers on; RANK4_CASES adds RANK4 gradient coverage.
# The two bare (1,...,2,2,8) cases are the ORIGINAL rank-5/rank-6 regression
# anchors (kept as-is, not replaced) - RANK5_CASES/RANK6_CASES below add the
# breadth that was missing alongside them.
GRAD_CASES = CASES[:6] + [
    CASES[6],
    CASES[12],
    RANK3_EXTRA_CASE,
    ((10, 20), 8, 8),
    ((1, 1, 2, 2, 8), 2, 1),
    ((1, 1, 1, 2, 2, 8), 2, 1),
] + RANK4_CASES + RANK5_CASES + RANK6_CASES


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", CASES)
def test_mma_matches_float64_reference(dtype, spatial, num_registers, window):
    out, (q, k, v) = _run(dtype, spatial, num_registers, window, head_dim=64)
    ref = _dense_reference(q, k, v, 2, 64, window, num_registers, spatial)
    err = (out.double() - ref).abs().max().item()
    assert torch.isfinite(out).all(), "MMA output has non-finite values"
    assert err < TOL[dtype], f"max abs err {err:.3e} exceeds {TOL[dtype]:.0e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", CASES)
def test_mma_matches_scalar_kernel(dtype, spatial, num_registers, window):
    """Same inputs, both CUDA paths. Catches divergence between the two."""
    mma, _ = _run(dtype, spatial, num_registers, window, head_dim=64, force_mma=True)
    ref, _ = _run(dtype, spatial, num_registers, window, head_dim=64, force_mma=False)
    err = (mma.double() - ref.double()).abs().max().item()
    assert err < TOL[dtype], f"MMA vs scalar max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128])
def test_mma_head_dim_coverage(dtype, head_dim):
    """Every head_dim the MMA dispatcher accepts, against float64."""
    spatial, window, nreg = (16, 16), 2, 4
    out, (q, k, v) = _run(dtype, spatial, nreg, window, head_dim=head_dim, heads=2)
    ref = _dense_reference(q, k, v, 2, head_dim, window, nreg, spatial)
    err = (out.double() - ref).abs().max().item()
    assert err < TOL[dtype], f"head_dim {head_dim}: max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_scalar(dtype, spatial, num_registers, window):
    """Full MMA forward+backward against full scalar forward+backward on
    identical inputs. Both the dq tile and the key-parallel dkv tile are
    exercised, including their register phases."""
    _, g_mma = _run(dtype, spatial, num_registers, window, 64, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 64, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_scalar_hd32(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_scalar but at head_dim=32 - the

    cross-arm audit's newly-specialized RANK2/3/4 walk (10-05). HD64's own
    version of this test is the only gradient coverage the RANK2/3/4
    register-path kernels had before this fix; HD32 had none at all until
    now, despite head_dim=32 being this project's own production config.
    """
    _, g_mma = _run(dtype, spatial, num_registers, window, 32, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 32, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd32(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64 but at head_dim=32 - see
    test_mma_gradients_match_scalar_hd32's docstring for why this matters."""
    head_dim, heads = 32, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = SlidingWindowAttentionCudaFunction.apply(
            q, k, v, heads, window, num_registers, list(spatial))
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        got = torch.autograd.grad(out, (q, k, v), go)
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window,
                                 num_registers, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        err = (a.double() - b).abs().max().item()
        assert err < TOL[dtype] * 4, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_scalar_hd16(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_scalar_hd32 but at head_dim=16 - the
    10-13 widening of the RANK2/3/4/5/6 walk specialization gate to also
    cover HD16 (forward, dQ's TPxTL tile, and dKV's register path all
    gained HD16 alongside HD32/HD64). Before this fix, HD16 had forward-only
    coverage (test_mma_head_dim_coverage) but no gradient coverage at all,
    despite its forward/dQ/dKV register-path kernels reaching every rank.
    """
    _, g_mma = _run(dtype, spatial, num_registers, window, 16, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 16, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd16(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64_hd32 but at head_dim=16 - see
    test_mma_gradients_match_scalar_hd16's docstring for why this matters."""
    head_dim, heads = 16, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = SlidingWindowAttentionCudaFunction.apply(
            q, k, v, heads, window, num_registers, list(spatial))
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        got = torch.autograd.grad(out, (q, k, v), go)
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window,
                                 num_registers, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        err = (a.double() - b).abs().max().item()
        assert err < TOL[dtype] * 4, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_scalar_hd128(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_scalar_hd32 but at head_dim=128 - the
    10-13 widening also covers HD128 for forward and dQ's TPxTL tile.
    Unlike HD16/32/64, dKV's REGISTER path stays HD<=64 only
    (swa_mma_reg_dkv_head_dim_ok in kernel_mma.cuh excludes head_dim=128 on
    register-budget grounds, pre-existing and not touched by this change) -
    so this test's dk/dv gradients exercise the unspecialized WMMA dKV
    kernel, not new code, while dq exercises the new RANK-specialized
    dQ TPxTL walk and the forward pass exercises the new RANK-specialized
    forward walk.
    """
    _, g_mma = _run(dtype, spatial, num_registers, window, 128, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 128, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd128(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64_hd32 but at head_dim=128 -
    see test_mma_gradients_match_scalar_hd128's docstring for scope."""
    head_dim, heads = 128, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = SlidingWindowAttentionCudaFunction.apply(
            q, k, v, heads, window, num_registers, list(spatial))
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        got = torch.autograd.grad(out, (q, k, v), go)
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window,
                                 num_registers, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        err = (a.double() - b).abs().max().item()
        assert err < TOL[dtype] * 4, f"{name} max abs err {err:.3e}"


def test_force_mma_raises_when_path_unavailable():
    """SWA_FORCE_MMA must fail loudly rather than silently using the scalar
    kernel — otherwise every test above could pass on the wrong path."""
    with pytest.raises(RuntimeError, match="SWA_FORCE_MMA"):
        # head_dim 24 is not a multiple of 16, so MMA cannot be selected.
        _run(torch.float16, (16, 16), 0, 2, head_dim=24, heads=2)


def test_disable_mma_takes_scalar_path():
    """The A/B switch the equivalence tests rely on actually does something."""
    with _env(SWA_DISABLE_MMA="1", SWA_FORCE_MMA="1"):
        with pytest.raises(RuntimeError, match="SWA_DISABLE_MMA"):
            _run(torch.float16, (16, 16), 0, 2, head_dim=64, force_mma=False)


def _dense_reference_grads(q, k, v, go, heads, head_dim, window, num_registers, spatial):
    """float64 gradients of the same masked dense attention.

    CPU, not CUDA - see _dense_reference's docstring for why.
    """
    batch, total, dim = q.shape
    mask = build_nd_window_mask(spatial, window, num_registers, device="cpu")
    qq = q.double().cpu().detach().requires_grad_(True)
    kk = k.double().cpu().detach().requires_grad_(True)
    vv = v.double().cpu().detach().requires_grad_(True)

    def split(t):
        return t.view(batch, total, heads, head_dim).transpose(1, 2)

    scores = torch.matmul(split(qq), split(kk).transpose(-2, -1)) * (head_dim ** -0.5)
    scores = scores.masked_fill(mask.view(1, 1, total, total), float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), split(vv))
    out = out.transpose(1, 2).reshape(batch, total, dim)
    grads = torch.autograd.grad(out, (qq, kk, vv), go.double().cpu())
    return tuple(g.to(q.device) for g in grads)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64(dtype, spatial, num_registers, window):
    """The stronger oracle: MMA gradients against float64 autograd, not just
    against the other CUDA kernel. Catches both paths being wrong together."""
    head_dim, heads = 64, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = SlidingWindowAttentionCudaFunction.apply(
            q, k, v, heads, window, num_registers, list(spatial))
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        got = torch.autograd.grad(out, (q, k, v), go)
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window,
                                 num_registers, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        err = (a.double() - b).abs().max().item()
        assert err < TOL[dtype] * 4, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
def test_mma_and_scalar_are_actually_different_kernels(dtype):
    """Guard against the whole suite silently validating ONE kernel twice.

    SWA_FORCE_MMA raising when the path is unavailable proves the flag is read,
    but not that a different kernel ran when it does not raise. Two kernels that
    accumulate in a different order cannot produce bitwise-identical output on
    a non-trivial input; one kernel run twice must. So a bitwise-equal result
    here means the dispatch is not doing what every other test assumes.
    """
    mma, _ = _run(dtype, (32, 32), 4, 2, head_dim=64, force_mma=True)
    ref, _ = _run(dtype, (32, 32), 4, 2, head_dim=64, force_mma=False)
    assert not torch.equal(mma, ref), (
        "MMA and scalar paths produced bitwise-identical output - the same "
        "kernel probably ran both times, so the MMA tests prove nothing"
    )
    # ...but they must still agree numerically.
    assert (mma.double() - ref.double()).abs().max().item() < TOL[dtype]
