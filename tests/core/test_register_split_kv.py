"""Register-query split-KV path: correctness when the key range is actually split.

Register queries attend every key. That scan is split over `num_splits` key chunks
(`forward_kernel_registers_split` / `backward_dq_registers_split_kernel`) and
recombined: by a log-sum-exp merge in the forward, and a plain sum in the backward
(enough there because L is already known).

`swa_register_splits_target()` caps the split count at `seq_len / SWA_REGISTER_SPLIT_MIN_CHUNK`
(256), so num_splits is 1 for any sequence shorter than 512 and the small tests elsewhere
never exercise the merge. These tests are deliberately large: a 64x64 grid is 4104
tokens, num_splits = 16. Do not shrink them.
"""

import math

import pytest
import torch

from sliding_window_attention.attention import sliding_window_attention_flat
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# 64*64 + 8 = 4104 tokens. MIN_CHUNK is 256, so this yields num_splits = 16.
GRID = (64, 64)
NUM_REGISTERS = 8
WINDOW = 2
HEADS = 1
HEAD_DIM = 64
MIN_CHUNK = 256  # keep in sync with SWA_REGISTER_SPLIT_MIN_CHUNK in kernel_impl.cuh


def _dense_reference(q, k, v, heads, head_dim, grid, num_registers, window):
    """Full masked attention in float64. Independent of the kernel's own
    neighbour enumeration, so it cannot share a bug with it."""
    b, n, _ = q.shape
    mask = build_nd_window_mask(list(grid), window, num_registers, q.device)
    qq, kk, vv = (
        t.double().view(b, n, heads, head_dim).permute(0, 2, 1, 3) for t in (q, k, v)
    )
    scores = (qq @ kk.transpose(-2, -1)) / math.sqrt(head_dim)
    scores = scores.masked_fill(mask.view(1, 1, n, n), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ vv
    return out.permute(0, 2, 1, 3).reshape(b, n, heads * head_dim)


def _inputs(dtype, requires_grad=False):
    n = GRID[0] * GRID[1] + NUM_REGISTERS
    gen = torch.Generator(device="cuda").manual_seed(7)
    return [
        torch.randn(
            (1, n, HEADS * HEAD_DIM), device="cuda", dtype=dtype, generator=gen
        ).requires_grad_(requires_grad)
        for _ in range(3)
    ]


def test_split_count_is_actually_greater_than_one():
    """Guards the premise of this file. If MIN_CHUNK or the grid changes such
    that num_splits collapses to 1, the tests below still pass but stop testing
    anything - so assert the regime explicitly rather than assuming it."""
    n = GRID[0] * GRID[1] + NUM_REGISTERS
    assert n // MIN_CHUNK > 1, (
        f"seq_len {n} gives num_splits {n // MIN_CHUNK}; this file only covers "
        "the split-KV merge when that is > 1"
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_register_rows_match_dense_reference(dtype):
    """The register rows are the ones that go through split + LSE merge."""
    q, k, v = _inputs(dtype)
    out = sliding_window_attention_flat(
        q, k, v, HEADS, WINDOW, NUM_REGISTERS, list(GRID)
    ).double()
    ref = _dense_reference(q, k, v, HEADS, HEAD_DIM, GRID, NUM_REGISTERS, WINDOW)

    reg_err = (out[:, :NUM_REGISTERS, :] - ref[:, :NUM_REGISTERS, :]).abs().max().item()
    win_err = (out[:, NUM_REGISTERS:, :] - ref[:, NUM_REGISTERS:, :]).abs().max().item()

    tol = 5e-6 if dtype is torch.float32 else 1e-12
    assert reg_err < tol, f"register rows (split path) off by {reg_err:.3e}"
    # Sanity: the window path must match as well.
    assert win_err < tol, f"window rows off by {win_err:.3e}"


def test_register_grad_q_matches_autograd_reference():
    """backward_dq_registers_split_kernel sums partials rather than merging
    softmax state; a wrong chunk boundary shows up here and nowhere else."""
    q, k, v = _inputs(torch.float64, requires_grad=True)
    out = sliding_window_attention_flat(
        q, k, v, HEADS, WINDOW, NUM_REGISTERS, list(GRID)
    )
    grad_out = torch.randn_like(out)
    (dq,) = torch.autograd.grad(out, (q,), grad_out, retain_graph=False)

    qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = _dense_reference(qr, kr, vr, HEADS, HEAD_DIM, GRID, NUM_REGISTERS, WINDOW)
    (dq_ref,) = torch.autograd.grad(ref, (qr,), grad_out.double())

    reg_err = (dq[:, :NUM_REGISTERS, :].double() - dq_ref[:, :NUM_REGISTERS, :]).abs().max().item()
    assert reg_err < 1e-11, f"register grad_q (split path) off by {reg_err:.3e}"


def test_registers_zero_still_works():
    """num_registers == 0 skips the split launches entirely; make sure the
    dispatcher's guard does not leave the output unwritten."""
    n = GRID[0] * GRID[1]
    gen = torch.Generator(device="cuda").manual_seed(11)
    q, k, v = (
        torch.randn((1, n, HEADS * HEAD_DIM), device="cuda", dtype=torch.float64, generator=gen)
        for _ in range(3)
    )
    out = sliding_window_attention_flat(q, k, v, HEADS, WINDOW, 0, list(GRID))
    ref = _dense_reference(q, k, v, HEADS, HEAD_DIM, GRID, 0, WINDOW)
    assert (out - ref).abs().max().item() < 1e-12


@pytest.mark.parametrize("num_registers", [5, 9])
def test_register_tiles_partial_last_tile(num_registers):
    """The register kernels handle register tokens in tiles of 4 (SWA_*_RT): a
    count that is not a multiple of 4 leaves a partial last tile. Output and ALL
    gradients (register rows go through the fwd/dQ splits and the register dK/dV
    kernel) against the dense float64 reference."""
    gen = torch.Generator(device="cuda").manual_seed(11)
    grid = (32, 48)
    n = grid[0] * grid[1] + num_registers
    q, k, v = (torch.randn((1, n, 2 * 32), device="cuda", dtype=torch.float64,
                           generator=gen).requires_grad_(True) for _ in range(3))
    out = sliding_window_attention_flat(q, k, v, 2, WINDOW, num_registers, list(grid))
    g = torch.randn_like(out)
    grads = torch.autograd.grad(out, (q, k, v), g)
    qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = _dense_reference(qr, kr, vr, 2, 32, grid, num_registers, WINDOW)
    grads_ref = torch.autograd.grad(ref, (qr, kr, vr), g)
    assert (out - ref).abs().max().item() < 1e-11
    for name, a, b in zip("qkv", grads, grads_ref):
        err = (a - b).abs().max().item()
        assert err < 1e-10, f"d{name} off by {err:.3e}"
