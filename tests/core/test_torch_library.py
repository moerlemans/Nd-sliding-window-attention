"""The kernel as a PyTorch custom op (torch.ops.sliding_window_attention).

- opcheck: the schema, the fake (shape-only) implementations torch.compile traces
  with, and the autograd registration are consistent with the real CUDA kernel.
- torch.compile(fullgraph=True) traces the functional API without graph breaks and
  matches eager, forward and backward.
"""
import math

import pytest
import torch

from sliding_window_attention import sliding_window_attention
from sliding_window_attention.attention import ops

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

HEADS, HEAD_DIM, REGS, GRID, RADIUS = 2, 16, 2, (4, 5), 1
TOKENS = REGS + math.prod(GRID)


def _flat(requires_grad=False, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randn(2, TOKENS, HEADS * HEAD_DIM, device="cuda", generator=g,
                        requires_grad=requires_grad) for _ in range(3)]


def test_opcheck_forward():
    q, k, v = _flat(requires_grad=True)
    torch.library.opcheck(ops.forward.default, (q, k, v, HEADS, RADIUS, REGS, list(GRID)))


def test_opcheck_backward():
    q, k, v = _flat()
    out, L = ops.forward(q, k, v, HEADS, RADIUS, REGS, list(GRID))
    grad = torch.randn_like(out)
    torch.library.opcheck(ops.backward.default,
                          (grad, q, k, v, out, L, HEADS, RADIUS, REGS, list(GRID)))


def test_fake_shapes_match_kernel():
    # fp16/bf16: the tensor-core path on sm_80+, what training under autocast uses
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        q, k, v = (t.to(dtype) for t in _flat())
        out, L = ops.forward(q, k, v, HEADS, RADIUS, REGS, list(GRID))
        with torch._subclasses.fake_tensor.FakeTensorMode() as mode:
            fq, fk, fv = (mode.from_tensor(t) for t in (q, k, v))
            f_out, f_L = ops.forward(fq, fk, fv, HEADS, RADIUS, REGS, list(GRID))
        assert (f_out.shape, f_out.dtype, f_out.stride()) == (out.shape, out.dtype, out.stride())
        assert (f_L.shape, f_L.dtype) == (L.shape, L.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_compile_fullgraph_matches_eager(dtype):
    def f(q, k, v):
        return sliding_window_attention(q, k, v, radius=RADIUS, num_registers=REGS,
                                        spatial_dims=GRID)

    def run(fn):
        q, k, v = (t.view(2, TOKENS, HEADS, HEAD_DIM).to(dtype).detach().requires_grad_()
                   for t in _flat(seed=1))
        out = fn(q, k, v)
        out.square().sum().backward()
        return out.detach(), q.grad, k.grad, v.grad

    torch._dynamo.reset()
    # aot_eager: traces through dynamo and AOT autograd (where the fake impls and the
    # autograd registration are exercised) without needing a Triton toolchain.
    compiled = torch.compile(f, fullgraph=True, backend="aot_eager")
    for a, b in zip(run(f), run(compiled)):
        torch.testing.assert_close(b, a)
