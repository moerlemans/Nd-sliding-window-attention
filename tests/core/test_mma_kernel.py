"""Correctness of the tensor-core (MMA) path: the same checks as the scalar kernel.

The MMA path only dispatches for fp16/bf16 with head_dim in {16, 32, 64, 128}, which the
float64/float32 tests never reach. Every test here sets SWA_FORCE_MMA=1, which makes
the dispatcher RAISE rather than fall back to the scalar kernel, so a test cannot pass
on the wrong path.

Two independent oracles, because they fail differently:
  * vs the float64 dense reference: catches the kernel being wrong;
  * vs the scalar CUDA kernel on identical inputs (SWA_DISABLE_MMA=1): catches the
    two paths disagreeing.
"""

import math
import os
from contextlib import contextmanager

import pytest
import torch

from sliding_window_attention.attention import sliding_window_attention_flat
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
        out = sliding_window_attention_flat(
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

    Runs on CPU: torch.softmax on CUDA float64 was seen to mis-normalize some
    heavily-masked shapes (rows summing well under 1.0), making the oracle wrong.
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
    # Block-cooperative tiling: a block of BW warps owns BW adjacent slabs on the
    # second-to-last axis (BW = 4 at window >= 8, 2 at window 2..4, 1 at window 1 or
    # rank 1). These cover a partial block (G_prev % BW != 0: trailing warps own no
    # queries, must write nothing but still hit every barrier) and the mask's
    # comparison on the second-to-last axis.
    ((10, 20), 0, 8),          # BW=4, G_prev % 4 == 2  -> partial block
    ((9, 33), 0, 8),           # BW=4, G_prev % 4 == 1, and G_last % 16 == 1
    ((5, 5, 18), 0, 8),        # BW=4 at rank 3, G_prev % 4 == 1
    # G_last must stay >= 8 or the dispatcher declines the MMA path (an error under
    # SWA_FORCE_MMA). Only the second-to-last axis is ragged here.
    ((7, 18), 4, 8),           # BW=4, G_prev % 4 == 3, with register tokens
    # Rank 3 with registers on and a ragged second-to-last axis (BW=2 partial block).
    RANK3_EXTRA_CASE := ((9, 13, 20), 4, 4),  # rank 3, BW=2, G_prev % 2 == 1, G_last % 16 == 4, registers on
]

# Rank-4 specialization (forward, dQ, dKV). window 1: (2r+1)^4 = 81 neighbors/query.
RANK4_CASES = [
    ((4, 4, 4, 17), 0, 1),     # last axis not a multiple of 16 (17 % 16 == 1)
    ((5, 5, 3, 9), 2, 1),      # second-to-last axis 3 % 4 == 3 -> partial TP
                               # block for dQ's/dKV's TPxTL tile; ragged last
                               # axis (9 % 16 == 9) too; nonzero registers
]
# Rank-5/6 specializations: ragged axes, BW>1 partial blocks, registers on and off.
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

# Gradient cases: rank-2 ragged radius 8, rank 3 (CASES[6], CASES[12],
# RANK3_EXTRA_CASE), minimal rank-5/6 cases, and the rank 4-6 breadth cases.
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
    """Same as test_mma_gradients_match_scalar but at head_dim=32."""
    _, g_mma = _run(dtype, spatial, num_registers, window, 32, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 32, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd32(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64 but at head_dim=32."""
    head_dim, heads = 32, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = sliding_window_attention_flat(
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
    """Same as test_mma_gradients_match_scalar_hd32 but at head_dim=16."""
    _, g_mma = _run(dtype, spatial, num_registers, window, 16, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 16, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd16(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64_hd32 but at head_dim=16."""
    head_dim, heads = 16, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = sliding_window_attention_flat(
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
    """Same as test_mma_gradients_match_scalar_hd32 but at head_dim=128.

    dKV's register path is limited to head_dim <= 64 (swa_mma_reg_dkv_head_dim_ok),
    so dk/dv here go through the generic WMMA dKV kernel.
    """
    _, g_mma = _run(dtype, spatial, num_registers, window, 128, grad=True, force_mma=True)
    _, g_ref = _run(dtype, spatial, num_registers, window, 128, grad=True, force_mma=False)
    for name, a, b in zip(("dq", "dk", "dv"), g_mma, g_ref):
        err = (a.double() - b.double()).abs().max().item()
        assert err < TOL[dtype] * 2, f"{name} max abs err {err:.3e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window", GRAD_CASES)
def test_mma_gradients_match_float64_hd128(dtype, spatial, num_registers, window):
    """Same as test_mma_gradients_match_float64_hd32 but at head_dim=128."""
    head_dim, heads = 128, 2
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(1, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = sliding_window_attention_flat(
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

    CPU, not CUDA; see _dense_reference.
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
        out = sliding_window_attention_flat(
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


# Register-token counts and layouts that the register fusions (fuse_reg_dkv,
# fuse_reg_dq in kernel_impl.cuh) and the register-query tiles (RT=4) treat
# specially: one full 8-wide n-tile (R=8 elsewhere), a partly filled second n-tile
# (9, 13), both full (16), the fusion-off boundary (17), R=1, batch*heads > 1
# (slot/merge offsets), rank 1, and head_dim 128. All gradients against float64,
# under SWA_FORCE_MMA.
REGISTER_COUNT_CASES = [
    # (spatial, num_registers, window, head_dim, batch, heads)
    ((16, 24), 1, 2, 64, 2, 2),
    ((16, 24), 9, 2, 64, 2, 2),
    ((16, 24), 13, 2, 32, 1, 3),
    ((16, 24), 16, 2, 64, 2, 2),
    ((16, 24), 17, 2, 32, 1, 2),
    ((6, 8, 16), 13, 1, 64, 2, 2),
    ((512,), 5, 8, 32, 2, 2),
    ((16, 16), 9, 2, 128, 1, 2),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spatial,num_registers,window,head_dim,batch,heads",
                         REGISTER_COUNT_CASES)
def test_mma_register_counts_gradients(dtype, spatial, num_registers, window,
                                       head_dim, batch, heads):
    total = num_registers + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(3)
    q, k, v = (torch.randn(batch, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    with _env(SWA_FORCE_MMA="1"):
        out = sliding_window_attention_flat(
            q, k, v, heads, window, num_registers, list(spatial))
        go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
        got = torch.autograd.grad(out, (q, k, v), go)
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window,
                                 num_registers, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        assert torch.isfinite(a).all(), f"{name} has non-finite values"
        err = (a.double() - b).abs().max().item()
        reg_err = (a[:, :num_registers].double() - b[:, :num_registers]).abs().max().item()
        assert err < TOL[dtype] * 4, f"{name} max abs err {err:.3e} (register rows {reg_err:.3e})"



@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("head_dim", [48, 96])
def test_non_instantiated_head_dim_falls_back(dtype, head_dim, monkeypatch):
    """head_dim 48/80/96/112 are multiples of 16 but have no MMA instantiation: the
    default dispatch (no SWA_FORCE_MMA / SWA_DISABLE_MMA) must route them to the
    scalar path - forward AND backward with registers, where the HD=128 MMA kernel and
    the register split workspaces would otherwise be used. MMA-eligible grid otherwise."""
    spatial, window, nreg, heads = (16, 16), 2, 4, 2
    total = nreg + math.prod(spatial)
    g = torch.Generator(device="cuda").manual_seed(5)
    q, k, v = (torch.randn(2, total, heads * head_dim, device="cuda", dtype=dtype,
                           generator=g, requires_grad=True) for _ in range(3))
    monkeypatch.delenv("SWA_FORCE_MMA", raising=False)
    monkeypatch.delenv("SWA_DISABLE_MMA", raising=False)
    out = sliding_window_attention_flat(q, k, v, heads, window, nreg, list(spatial))
    go = torch.randn(out.shape, device="cuda", dtype=dtype, generator=g)
    got = torch.autograd.grad(out, (q, k, v), go)
    ref_out = _dense_reference(q, k, v, heads, head_dim, window, nreg, spatial)
    assert (out.double() - ref_out).abs().max().item() < TOL[dtype]
    ref = _dense_reference_grads(q, k, v, go, heads, head_dim, window, nreg, spatial)
    for name, a, b in zip(("dq", "dk", "dv"), got, ref):
        err = (a.double() - b).abs().max().item()
        assert err < TOL[dtype] * 4, f"head_dim {head_dim} {name}: max abs err {err:.3e}"
