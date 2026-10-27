import torch
import pytest
from torch.autograd import gradcheck

from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters
from sliding_window_attention.reference import build_nd_window_mask


@pytest.fixture
def setup_3d():
    """Provides a standard setup for 3D correctness tests.

    Volume is kept small (2x2x2 = 8 spatial elements) with window_size=1 so
    that no query comes anywhere near the kernel's current 256-neighbor
    enumeration cap.
    """
    config = {
        "embed_dim": 4,
        "num_heads": 2,
        "window_size": 1,
        "num_registers": 1,
        "d1": 2,
        "d2": 2,
        "d3": 2,
        "batch_size": 1,
    }
    seq_len = config["d1"] * config["d2"] * config["d3"]
    total_len = seq_len + config["num_registers"]

    torch.manual_seed(0)
    x = torch.randn(
        config["batch_size"],
        total_len,
        config["embed_dim"],
        dtype=torch.float,
        requires_grad=True,
        device="cuda",
    )

    attn = SlidingWindowAttentionWithRegisters(
        dim=config["embed_dim"],
        heads=config["num_heads"],
        radius=config["window_size"],
        num_registers=config["num_registers"],
        spatial_dims=(config["d1"], config["d2"], config["d3"]),
    ).cuda()

    return attn, x, config


def test_3d_forward_correctness(setup_3d):
    """Compares the 3D module's forward pass to a manual reference implementation."""
    attn, x, config = setup_3d
    output = attn(x)

    # --- Reference Implementation ---
    q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
    q = q.reshape(
        config["batch_size"],
        -1,
        config["num_heads"],
        config["embed_dim"] // config["num_heads"],
    ).transpose(1, 2)
    k = k.reshape(
        config["batch_size"],
        -1,
        config["num_heads"],
        config["embed_dim"] // config["num_heads"],
    ).transpose(1, 2)
    v = v.reshape(
        config["batch_size"],
        -1,
        config["num_heads"],
        config["embed_dim"] // config["num_heads"],
    ).transpose(1, 2)

    scale = (config["embed_dim"] // config["num_heads"]) ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale

    mask = build_nd_window_mask(
        (config["d1"], config["d2"], config["d3"]),
        config["window_size"],
        config["num_registers"],
        x.device,
    )
    scores = scores.masked_fill(mask, float("-inf"))

    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output, ref_output, atol=1e-5), (
        "3D Forward pass output does not match reference"
    )


def test_3d_backward_correctness(setup_3d):
    """Uses gradcheck to verify the 3D backward pass.

    gradcheck's finite-difference numerical gradient is unreliable in float32
    (torch itself warns about this) - cast to double, matching test_gradcheck.py.
    """
    attn, x, _ = setup_3d
    attn = attn.double()
    x = x.detach().double().requires_grad_()
    func = lambda inp: attn(inp)
    assert gradcheck(func, (x,), atol=1e-6, rtol=1e-4), "3D Backward pass gradient check failed"
