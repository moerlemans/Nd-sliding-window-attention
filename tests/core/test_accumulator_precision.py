"""Accumulator width: error must not grow with sequence length.

WHY THIS EXISTS. The kernel used to accumulate the online-softmax state
(`m_i`, `l_i`, the output accumulator) and the backward gradient accumulators in
`scalar_t` rather than fp32, and `ATOMIC_ADD` accumulated grad_k/grad_v directly
into reduced-precision memory. Those are running sums over the whole key set -
`seq_len` terms for a register query, 50184 of them for a 224x224 patch-1 grid.

bf16 has 8 mantissa bits, so two things went wrong. Rounding compounded at ~0.4%
per add; and worse, once `l_i` reached ~1e3 a term below ~4 was SWAMPED -
`1000 + 0.5 == 1000` exactly - so late keys stopped contributing and the sum
silently stalled. Measured against an fp64 reference, forward error was 2.7e-2 in
bf16 at 204 tokens (tolerance 2e-2) and 8.0e-3 in fp16 at 792 (tolerance 5e-3),
growing with sequence length, while fp32 passed 30x inside tolerance - i.e. the
algorithm was right and only the accumulator width was wrong.

THE EXISTING SUITE DID NOT CATCH THIS, and could not have: every other test uses
a short sequence and a fixed tolerance, and at short sequence lengths the error
is still inside tolerance. A kernel that is correct at 204 tokens and useless at
50184 passes all of them.

So the assertion here is deliberately not "error < tol at size N". It is that the
error DOES NOT GROW as the sequence gets longer. That is the property which
distinguishes a single unavoidable rounding into the output dtype from an
accumulation that degrades without bound, and it is the only form of this test
that extrapolates to sequence lengths too large to run in CI.
"""

import pytest
import torch

from sliding_window_attention.attention import SlidingWindowAttentionCudaFunction
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernel tests require a GPU"
)

DIM, HEADS, WINDOW, NUM_REGISTERS = 96, 3, 2, 8

# Two grids a factor of 2 apart in edge length, so the key count per register
# query grows 4x. Small enough for CI; the ratio is what carries the signal.
SMALL_GRID, LARGE_GRID = 10, 20

# A fixed rounding into the output dtype is dtype-dependent but size-independent,
# so the ratio should sit near 1. Anything approaching the ~3.8x growth in key
# count means accumulation error is back.
#
# Measured on the fixed kernel over 5 seeds: forward 1.04-1.16, gradient
# 0.57-1.16. 1.5 sits clear of that spread while staying well under the growth a
# regression would produce. NB an earlier draft of this file used 2.0 against
# UNNORMALISED gradient error, which ran 1.17-1.86 seed to seed - that would have
# been an intermittently failing test. See _grad_error for why normalising is
# what made the gradient ratio flat.
MAX_GROWTH = 1.5


_MASK_CACHE = {}


def _mask(grid):
    """Memoized. build_nd_window_mask is an O(n^2) Python loop with a tensor
    write per element - 73s at grid 20, which is essentially the whole runtime of
    this file. It is a pure function of its arguments and callers here only read
    it (via masked_fill), so one build per grid is enough.
    """
    if grid not in _MASK_CACHE:
        _MASK_CACHE[grid] = build_nd_window_mask(
            [grid, grid], WINDOW, NUM_REGISTERS, "cuda"
        )
    return _MASK_CACHE[grid]


def _inputs(grid, dtype, seed=0):
    """Inputs rounded to `dtype` first, then promoted to fp64 for the reference.

    Without the round-trip the reference starts from exact values while the
    kernel starts from rounded ones, and the comparison charges the kernel for
    input quantisation it did not cause - ~0.4% in bf16, which is larger than
    the effect under test.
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
    ours = SlidingWindowAttentionCudaFunction.apply(
        *[t.to(dtype) for t in base], HEADS, WINDOW, NUM_REGISTERS, [grid, grid]
    )
    return float((ours.double() - ref).abs().max())


def _grad_error(grid, dtype):
    """Worst gradient error, RELATIVE to the gradient's own magnitude.

    grad_k/grad_v are the sensitive ones: they are accumulated across every query
    that attends a given key - the whole sequence for a register key - via
    atomics, which is where the third instance of this bug lived.

    The normalisation is load-bearing, not cosmetic. A register key's gradient is
    a SUM over every query attending it, so going from a 10^2 to a 20^2 grid puts
    ~3.8x more terms in that sum and the gradient itself gets correspondingly
    larger. Absolute error therefore grows with grid size even when the kernel is
    perfectly correct, which is measuring the wrong thing: unnormalised ratios ran
    1.17-1.86 across seeds, versus 0.57-1.16 normalised. Dividing by the reference
    magnitude leaves only the per-element relative accuracy, which is the quantity
    that is supposed to be size-independent - and it lets the threshold be tight
    enough to actually catch a regression.

    Contrast the forward pass, which needs no such treatment: softmax output is a
    convex combination of values, so its magnitude does not grow with key count.
    """
    n, base = _inputs(grid, dtype)
    mask = _mask(grid)
    go = torch.randn(1, n, DIM, device="cuda", dtype=torch.float64).to(dtype).double()

    ref_in = [t.clone().requires_grad_(True) for t in base]
    ref_g = torch.autograd.grad(_reference(ref_in, grid, mask), ref_in, go)

    our_in = [t.to(dtype).clone().requires_grad_(True) for t in base]
    out = SlidingWindowAttentionCudaFunction.apply(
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

    Structural rather than numerical, so it fails loudly and instantly if the
    allocation regresses. This is what FlashAttention does - torch's own SDPA
    returns its logsumexp as float32 even for fp16 inputs - and the reason is
    range: l_sum counts up to seq_len, and near 50184 the bf16 grid spacing is
    256, which would quantise it to about three significant figures.
    """
    import sliding_window_attention._C as _C

    q, k, v = (
        torch.randn(1, 24, DIM, device="cuda", dtype=dtype) for _ in range(3)
    )
    _, L = _C.forward(q, k, v, HEADS, WINDOW, NUM_REGISTERS, [16])
    assert L.dtype is expected, (
        f"L buffer is {L.dtype} for {dtype} inputs, expected {expected}. "
        "Storing the softmax statistics in reduced precision undoes the "
        "in-register widening on the way to backward."
    )


def test_register_query_attends_whole_sequence_accurately():
    """The worst case, isolated.

    A register query attends to EVERY key (kernel.cu's register branch), so it
    accumulates the most terms of any row and fails first. Checking register
    rows specifically stops a regression from hiding behind the many patch rows,
    which only ever sum ~25 neighbours and stay accurate either way.
    """
    grid, dtype = LARGE_GRID, torch.bfloat16
    n, base = _inputs(grid, dtype)
    mask = _mask(grid)
    ref = _reference(base, grid, mask)
    ours = SlidingWindowAttentionCudaFunction.apply(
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
