"""head_dim coverage across every dispatch branch, forward and backward.

WHY THIS EXISTS. Both dispatchers in kernel.cu branch on head_dim to pick a
compile-time template instantiation, and the forward dispatcher additionally
chooses between two entirely different kernels:

  * `forward_kernel_grouped<scalar_t, PER_LANE>` when head_dim is
    SWA_FWD_GROUP (8) times a power of two - i.e. head_dim in
    {8, 16, 32, 64, 128, 256}. A group of 8 lanes cooperates on one query and
    the score is combined with a warp shuffle.
  * `forward_kernel_fused<scalar_t, MAX_HEAD_DIM>` (one thread per query) for
    everything else - head_dim < 8, odd sizes, and multiples of 8 whose
    per-lane slice is not a power of two (24, 40, ...).

Until this file was added, the entire core suite ran at embed_dim <= 16 with
2-4 heads, so **head_dim never exceeded 8**. Every MAX_HEAD_DIM branch above 8
was unexercised - including head_dim=32 (e.g. dim=256 / heads=8), the most
common configuration in practice. A bug in the branch we benchmark and ship would not have been
caught by any test.

Tensors here are deliberately tiny (a 4x4 grid, batch 2); the point is branch
coverage, not scale. Everything runs in float64 against the shared dense
reference so the comparison can be tight.
"""

import pytest
import torch

from sliding_window_attention.attention import SlidingWindowAttentionCudaFunction
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA kernel tests require a GPU"
)

SPATIAL = (4, 4)
WINDOW = 1
NUM_REGISTERS = 2
HEADS = 2
BATCH = 2

# head_dim -> which forward kernel the dispatcher should select. The comment is
# the branch being covered; the value is not asserted (the kernels must agree),
# it documents intent so a dispatch change shows up as a diff here.
GROUPED_HEAD_DIMS = [8, 16, 32, 64, 128, 256]   # PER_LANE = 1, 2, 4, 8, 16, 32
FALLBACK_HEAD_DIMS = [1, 2, 5, 24, 40, 33]      # not 8 * power-of-two


def _dense_reference(q, k, v, heads, head_dim, mask, grad_out):
    batch, total_len, embed_dim = q.shape
    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)

    def split(t):
        return t.view(batch, total_len, heads, head_dim).transpose(1, 2)

    scores = torch.matmul(split(qq), split(kk).transpose(-2, -1)) * (head_dim ** -0.5)
    out = torch.matmul(torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1), split(vv))
    out = out.transpose(1, 2).reshape(batch, total_len, embed_dim)
    out.backward(grad_out)
    return out.detach(), qq.grad, kk.grad, vv.grad


def _run(head_dim):
    seq_len = SPATIAL[0] * SPATIAL[1]
    total_len = seq_len + NUM_REGISTERS
    embed_dim = HEADS * head_dim

    torch.manual_seed(0)
    make = lambda: torch.randn(BATCH, total_len, embed_dim, device="cuda", dtype=torch.float64)
    q, k, v, grad_out = make(), make(), make(), make()

    mask = build_nd_window_mask(SPATIAL, WINDOW, NUM_REGISTERS, q.device)
    ref_out, ref_dq, ref_dk, ref_dv = _dense_reference(q, k, v, HEADS, head_dim, mask, grad_out)

    qq = q.detach().clone().requires_grad_(True)
    kk = k.detach().clone().requires_grad_(True)
    vv = v.detach().clone().requires_grad_(True)
    out = SlidingWindowAttentionCudaFunction.apply(
        qq, kk, vv, HEADS, WINDOW, NUM_REGISTERS, list(SPATIAL)
    )
    out.backward(grad_out)

    torch.testing.assert_close(out, ref_out, rtol=1e-9, atol=1e-9,
                               msg=f"forward mismatch at head_dim={head_dim}")
    for name, got, ref in (("grad_q", qq.grad, ref_dq),
                           ("grad_k", kk.grad, ref_dk),
                           ("grad_v", vv.grad, ref_dv)):
        torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-9,
                                   msg=f"{name} mismatch at head_dim={head_dim}")


@pytest.mark.parametrize("head_dim", GROUPED_HEAD_DIMS)
def test_grouped_forward_kernel_head_dims(head_dim):
    """head_dim = 8 * 2^n takes forward_kernel_grouped. Covers every PER_LANE
    instantiation, including the warp-shuffle score reduction."""
    _run(head_dim)


@pytest.mark.parametrize("head_dim", FALLBACK_HEAD_DIMS)
def test_fallback_forward_kernel_head_dims(head_dim):
    """head_dim that does not split into 8 power-of-two lanes must fall back to
    the thread-per-query kernel and still be correct. 24 and 40 are the
    interesting ones: multiples of the group size whose per-lane slice (3, 5)
    is not a power of two, so they must NOT take the grouped path."""
    _run(head_dim)


@pytest.mark.parametrize("head_dim", [8, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_grouped_kernel_reduced_precision(head_dim, dtype):
    """The grouped kernel reduces the score dot product in fp32 even for
    fp16/bf16 inputs (__shfl_xor_sync has no reduced-precision overload). Check
    that path runs and stays close to an fp32 dense reference."""
    seq_len = SPATIAL[0] * SPATIAL[1]
    total_len = seq_len + NUM_REGISTERS
    embed_dim = HEADS * head_dim

    torch.manual_seed(0)
    make = lambda: torch.randn(BATCH, total_len, embed_dim, device="cuda", dtype=dtype)
    q, k, v = make(), make(), make()

    mask = build_nd_window_mask(SPATIAL, WINDOW, NUM_REGISTERS, q.device)

    def split(t):
        return t.float().view(BATCH, total_len, HEADS, head_dim).transpose(1, 2)

    scores = torch.matmul(split(q), split(k).transpose(-2, -1)) * (head_dim ** -0.5)
    ref = torch.matmul(torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1), split(v))
    ref = ref.transpose(1, 2).reshape(BATCH, total_len, embed_dim)

    out = SlidingWindowAttentionCudaFunction.apply(
        q, k, v, HEADS, WINDOW, NUM_REGISTERS, list(SPATIAL)
    )

    tol = 2e-2 if dtype is torch.bfloat16 else 5e-3
    torch.testing.assert_close(out.float(), ref, rtol=tol, atol=tol,
                               msg=f"{dtype} mismatch at head_dim={head_dim}")
