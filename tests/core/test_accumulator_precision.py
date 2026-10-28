"""Accumulator width: error must not grow with sequence length.

The online-softmax state, the output accumulator and the gradient accumulators are
running sums over the whole key set (every token, for a register query). In bf16/fp16
they would lose precision as the sum grows: once `l_i` is ~1e3, small terms are
swamped (`1000 + 0.5 == 1000` in bf16) and late keys stop contributing.

Short-sequence tests with a fixed tolerance cannot catch this, since the error is
still small there. So the assertion is that error DOES NOT GROW with sequence length:
that separates one unavoidable rounding into the output dtype from accumulation
that degrades without bound, and it extrapolates to sizes too large to run in CI.
"""

import pytest
import torch

from sliding_window_attention.attention import sliding_window_attention_flat
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernel tests require a GPU"
)

DIM, HEADS, WINDOW, NUM_REGISTERS = 96, 3, 2, 8

# Two grids a factor of 2 apart in edge length, so the key count per register
# query grows 4x. Small enough for CI; the ratio is what carries the signal.
SMALL_GRID, LARGE_GRID = 10, 20

# A fixed rounding into the output dtype is size-independent, so the ratio should sit
# near 1. Anything approaching the ~3.8x growth in key count means accumulation error.
# 1.5 sits clear of seed-to-seed spread (gradient error is normalised, see _grad_error).
MAX_GROWTH = 1.5


_MASK_CACHE = {}


def _mask(grid):
    """Memoized: build_nd_window_mask is slow at these sizes and callers only read it."""
    if grid not in _MASK_CACHE:
        _MASK_CACHE[grid] = build_nd_window_mask(
            [grid, grid], WINDOW, NUM_REGISTERS, "cuda"
        )
    return _MASK_CACHE[grid]


def _inputs(grid, dtype, seed=0):
    """Inputs rounded to `dtype` first, then promoted to fp64 for the reference.

    Otherwise the comparison charges the kernel for input quantisation (~0.4% in
    bf16), which is larger than the effect under test.
    """
    torch.manual_seed(seed)
    n = NUM_REGISTERS + grid * grid
    base = [
        torch.randn(1, n, DIM, device="cuda", dtype=torch.float64).to(dtype).double()
        for _ in range(3)
    ]
    return n, base


def _reference(base, grid, mask):
    hd = DIM // HEADS
    n = base[0].shape[1]
    qh, kh, vh = (t.view(1, n, HEADS, hd).transpose(1, 2) for t in base)
    scores = (qh @ kh.transpose(-2, -1)) / hd**0.5
    scores = scores.masked_fill(mask, float("-inf"))
    return (torch.softmax(scores, -1) @ vh).transpose(1, 2).reshape(1, n, DIM)


def _forward_error(grid, dtype):
    n, base = _inputs(grid, dtype)
    mask = _mask(grid)
    ref = _reference(base, grid, mask)
    ours = sliding_window_attention_flat(
        *[t.to(dtype) for t in base], HEADS, WINDOW, NUM_REGISTERS, [grid, grid]
    )
    return float((ours.double() - ref).abs().max())


def _grad_error(grid, dtype):
    """Worst gradient error, RELATIVE to the gradient's own magnitude.

    grad_k/grad_v are accumulated across every query attending a key (the whole
    sequence for a register key), so they are the sensitive ones.

    The normalisation is load-bearing: a register key's gradient is a sum over all
    queries, so it grows with grid size and absolute error grows with it even when
    the kernel is correct. Relative error is what should be size-independent.
    The forward needs no such treatment: softmax output is a convex combination.
    """
    n, base = _inputs(grid, dtype)
    mask = _mask(grid)
    go = torch.randn(1, n, DIM, device="cuda", dtype=torch.float64).to(dtype).double()

    ref_in = [t.clone().requires_grad_(True) for t in base]
    ref_g = torch.autograd.grad(_reference(ref_in, grid, mask), ref_in, go)

    our_in = [t.to(dtype).clone().requires_grad_(True) for t in base]
    out = sliding_window_attention_flat(
        *our_in, HEADS, WINDOW, NUM_REGISTERS, [grid, grid]
    )
    our_g = torch.autograd.grad(out, our_in, go.to(dtype))
    return max(
        float((a.double() - b).abs().max() / b.abs().max().clamp_min(1e-12))
        for a, b in zip(our_g, ref_g)
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_forward_error_does_not_grow_with_seq_len(dtype):
    small = _forward_error(SMALL_GRID, dtype)
    large = _forward_error(LARGE_GRID, dtype)
    # Guard against a degenerate pass: if the small case is ~0 any ratio looks
    # fine, so compare against a floor rather than the raw value.
    ratio = large / max(small, 1e-8)
    assert ratio <= MAX_GROWTH, (
        f"{dtype} forward error grew {ratio:.1f}x when the grid went "
        f"{SMALL_GRID}^2 -> {LARGE_GRID}^2 ({small:.2e} -> {large:.2e}). "
        "That is the signature of accumulating the softmax state in the storage "
        "dtype instead of fp32 - see swa_acc in kernel.cu."
    )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_gradient_error_does_not_grow_with_seq_len(dtype):
    small = _grad_error(SMALL_GRID, dtype)
    large = _grad_error(LARGE_GRID, dtype)
    ratio = large / max(small, 1e-8)
    assert ratio <= MAX_GROWTH, (
        f"{dtype} gradient error grew {ratio:.1f}x when the grid went "
        f"{SMALL_GRID}^2 -> {LARGE_GRID}^2 ({small:.2e} -> {large:.2e}). "
        "grad_k/grad_v accumulate over every query attending a key, via atomics - "
        "see ATOMIC_ADD_ACC in kernel.cu."
    )


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float64, torch.float64),
    ],
    ids=["fp16", "bf16", "fp32", "fp64"],
)
def test_softmax_stats_buffer_is_promoted(dtype, expected):
    """L (max_logit, l_sum) must be stored in fp32, never in the input dtype.

    As in FlashAttention/SDPA (logsumexp is fp32 even for fp16 inputs): l_sum counts
    up to seq_len, which bf16 would quantise to about three significant figures.
    """
    from sliding_window_attention.attention import ops

    q, k, v = (
        torch.randn(1, 24, DIM, device="cuda", dtype=dtype) for _ in range(3)
    )
    _, L = ops.forward(q, k, v, HEADS, WINDOW, NUM_REGISTERS, [16])
    assert L.dtype is expected, (
        f"L buffer is {L.dtype} for {dtype} inputs, expected {expected}. "
        "Storing the softmax statistics in reduced precision undoes the "
        "in-register widening on the way to backward."
    )


def test_register_query_attends_whole_sequence_accurately():
    """The worst case, isolated.

    A register query attends to EVERY key, so it accumulates the most terms and
    fails first; patch rows only sum ~25 neighbours and could hide a failure.
    """
    grid, dtype = LARGE_GRID, torch.bfloat16
    n, base = _inputs(grid, dtype)
    mask = _mask(grid)
    ref = _reference(base, grid, mask)
    ours = sliding_window_attention_flat(
        *[t.to(dtype) for t in base], HEADS, WINDOW, NUM_REGISTERS, [grid, grid]
    )
    reg_err = float((ours.double() - ref)[:, :NUM_REGISTERS].abs().max())
    patch_err = float((ours.double() - ref)[:, NUM_REGISTERS:].abs().max())

    assert reg_err <= 2e-2, f"register-row error {reg_err:.2e} exceeds bf16 tolerance"
    # Register rows sum ~17x more terms than patch rows here, so with correct
    # accumulation they should be comparable, not orders apart.
    assert reg_err <= 10 * max(patch_err, 1e-8), (
        f"register rows ({reg_err:.2e}) are far worse than patch rows "
        f"({patch_err:.2e}), which means long accumulations are degrading"
    )
