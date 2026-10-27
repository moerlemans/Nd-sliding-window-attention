"""Correctness tests for the key-parallel backward pass.

The backward pass computes grad_k / grad_v with a KEY-parallel kernel, which
relies on the window predicate being symmetric: query coord qc attends key
coord kc iff abs(qc_d - kc_d) <= window_size for every axis d. That lets
kernel.cu enumerate "the queries that attended key j" with the same
compute_neighbor_ranges helper the forward pass uses, just called with key
coordinates. If that symmetry argument is ever wrong - or if someone adds an
asymmetric window (causal, dilated, per-axis radius) without updating the
backward - gradients silently stop matching the forward pass rather than
crashing.

These tests exist to catch that. They deliberately concentrate on the cases
where a symmetry bug would show up first:

  * small grids where MOST queries sit on a boundary and the window is clamped,
    since clamping is the only place the forward and reverse neighbor sets
    could plausibly diverge;
  * grids with an even/odd mix of extents, so a query at the low edge and a
    query at the high edge are both exercised;
  * num_registers > 0, because register tokens take a different code path
    (backward_dkv_registers_kernel) that reduces across every query rather
    than a window.

The oracle is autograd through the masked dense attention built from
reference.build_nd_window_mask - the same reference the forward tests use, so
forward and backward are checked against one shared definition of the window.
"""

import pytest
import torch

from sliding_window_attention.attention import SlidingWindowAttentionCudaFunction
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernel tests require a GPU"
)


def _reference_grads(q, k, v, heads, window_size, num_registers, spatial_dims, grad_out):
    """Gradients from masked dense attention, via autograd. Double precision."""
    batch, total_len, embed_dim = q.shape
    head_dim = embed_dim // heads

    qq = q.detach().double().requires_grad_(True)
    kk = k.detach().double().requires_grad_(True)
    vv = v.detach().double().requires_grad_(True)

    def split(t):
        return t.view(batch, total_len, heads, head_dim).transpose(1, 2)

    mask = build_nd_window_mask(spatial_dims, window_size, num_registers, q.device)

    scores = torch.matmul(split(qq), split(kk).transpose(-2, -1)) * (head_dim ** -0.5)
    scores = scores.masked_fill(mask, float("-inf"))
    out = torch.matmul(torch.softmax(scores, dim=-1), split(vv))
    out = out.transpose(1, 2).reshape(batch, total_len, embed_dim)

    out.backward(grad_out.double())
    return qq.grad, kk.grad, vv.grad


def _kernel_grads(q, k, v, heads, window_size, num_registers, spatial_dims, grad_out):
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)
    out = SlidingWindowAttentionCudaFunction.apply(
        qq, kk, vv, heads, window_size, num_registers, list(spatial_dims)
    )
    out.backward(grad_out)
    return qq.grad, kk.grad, vv.grad


def _check(spatial_dims, window_size, num_registers, heads=2, head_dim=8, batch=2):
    seq_len = 1
    for d in spatial_dims:
        seq_len *= d
    total_len = seq_len + num_registers
    embed_dim = heads * head_dim

    torch.manual_seed(0)
    q = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    k = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    v = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    grad_out = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)

    ref = _reference_grads(q, k, v, heads, window_size, num_registers, spatial_dims, grad_out)
    got = _kernel_grads(q, k, v, heads, window_size, num_registers, spatial_dims, grad_out)

    for name, r, g in zip(("grad_q", "grad_k", "grad_v"), ref, got):
        torch.testing.assert_close(
            g, r, rtol=1e-8, atol=1e-8,
            msg=lambda m, name=name: f"{name} mismatch for spatial_dims={spatial_dims}, "
                                     f"window={window_size}, registers={num_registers}\n{m}",
        )


# Small grids: nearly every query is at a boundary, so the window is clamped
# almost everywhere. This is the regime a reverse-enumeration bug shows up in.
@pytest.mark.parametrize(
    "spatial_dims,window_size",
    [
        ((8,), 1),          # 1D, interior + both ends
        ((8,), 3),          # 1D, window wider than the distance to the edge
        ((4, 5), 1),        # 2D, uneven extents
        ((3, 3), 2),        # 2D, window covers the whole grid (fully clamped)
        ((3, 4, 2), 1),     # 3D, one axis smaller than the window diameter
        ((2, 2, 2, 3), 1),  # 4D
    ],
)
def test_backward_matches_reference_at_boundaries(spatial_dims, window_size):
    _check(spatial_dims, window_size, num_registers=2)


@pytest.mark.parametrize("num_registers", [0, 1, 3])
def test_backward_with_varying_register_counts(num_registers):
    """Register keys go through backward_dkv_registers_kernel (a reduction over
    every query) rather than the windowed key-parallel path, and register
    QUERIES contribute to every key. num_registers=0 also checks that the
    register kernel is correctly skipped rather than launched with 0 blocks."""
    _check((4, 4), window_size=1, num_registers=num_registers)


def test_backward_window_larger_than_grid():
    """Every query attends every key. The reverse window is then also the whole
    grid, so this is the degenerate end of the symmetry argument."""
    _check((3, 3), window_size=10, num_registers=2)


def test_backward_single_element_dimensions():
    """Extents of 1 make ranges[d] == 1, the odometer/mixed-radix edge case."""
    _check((1, 5, 1), window_size=1, num_registers=1)


def test_backward_no_spatial_dims_1d_convention():
    """spatial_dims=[] is the documented 'plain 1D sequence' convention; the
    dispatcher expands it to a single axis of (seq_len - num_registers). The
    forward and backward dispatchers must expand it identically."""
    num_registers, seq_len, heads, head_dim, batch = 2, 12, 2, 8, 2
    total_len = seq_len + num_registers
    embed_dim = heads * head_dim

    torch.manual_seed(0)
    q = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    k = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    v = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)
    grad_out = torch.randn(batch, total_len, embed_dim, device="cuda", dtype=torch.float64)

    ref = _reference_grads(q, k, v, heads, 2, num_registers, (seq_len,), grad_out)

    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)
    out = SlidingWindowAttentionCudaFunction.apply(qq, kk, vv, heads, 2, num_registers, [])
    out.backward(grad_out)

    for name, r, g in zip(("grad_q", "grad_k", "grad_v"), ref, (qq.grad, kk.grad, vv.grad)):
        torch.testing.assert_close(g, r, rtol=1e-8, atol=1e-8, msg=f"{name} mismatch")
