"""sliding_window_attention(q, k, v, ...): the public functional API, (batch, tokens,
heads, head_dim) in and out - forward and backward against dense masked attention."""

import pytest
import torch

from sliding_window_attention import sliding_window_attention
from sliding_window_attention.reference import build_nd_window_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the CUDA kernel")


def _dense(q, k, v, radius, n_reg, spatial_dims):
    mask = build_nd_window_mask(spatial_dims, radius, n_reg, q.device)
    qh, kh, vh = (t.transpose(1, 2) for t in (q, k, v))  # (b, h, t, d)
    s = (qh @ kh.transpose(-2, -1)) * q.shape[-1] ** -0.5
    return (torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ vh).transpose(1, 2)


@pytest.mark.parametrize("spatial_dims,radius,n_reg", [((40,), 3, 0), ((7, 9), 2, 2), ((5, 6, 4), 1, 4)])
def test_matches_dense_masked_attention(spatial_dims, radius, n_reg):
    torch.manual_seed(0)
    t = n_reg + torch.tensor(spatial_dims).prod().item()
    q, k, v = (torch.randn(2, t, 4, 32, device="cuda", requires_grad=True) for _ in range(3))
    out = sliding_window_attention(q, k, v, radius, n_reg, spatial_dims if len(spatial_dims) > 1 else None)
    qd, kd, vd = (t.detach().double().requires_grad_(True) for t in (q, k, v))
    ref = _dense(qd, kd, vd, radius, n_reg, spatial_dims)
    assert out.shape == q.shape
    assert torch.allclose(out.double(), ref, atol=2e-4), (out.double() - ref).abs().max()

    go = torch.randn_like(out)
    g = torch.autograd.grad(out, (q, k, v), go)
    gr = torch.autograd.grad(ref, (qd, kd, vd), go.double())
    for a, b in zip(g, gr):
        assert torch.allclose(a.double(), b, atol=2e-4), (a.double() - b).abs().max()


@pytest.mark.parametrize("bad", ["cpu", "shape", "radius"])
def test_rejects_bad_inputs_cleanly(bad):
    q, k, v = (torch.randn(1, 4 + 64, 2, 32, device="cuda") for _ in range(3))
    radius = 1
    if bad == "cpu":
        q, k, v = q.cpu(), k.cpu(), v.cpu()
    elif bad == "shape":
        k = k.reshape(1, 68, 4, 16)
    else:
        radius = -1
    with pytest.raises(ValueError):
        sliding_window_attention(q, k, v, radius, 4, (8, 8))
    torch.cuda.synchronize()  # the CUDA context must still be usable
