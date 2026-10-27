import torch
import pytest
from torch.autograd import gradcheck

from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters
from sliding_window_attention.reference import build_nd_window_mask


@pytest.fixture
def setup_2d():
    """Provides a standard setup for 2D correctness tests."""
    config = {
        "embed_dim": 4,
        "num_heads": 2,
        "window_size": 1,
        "num_registers": 1,
        "height": 3,
        "width": 3,
        "batch_size": 1,
    }
    seq_len = config["height"] * config["width"]
    total_len = seq_len + config["num_registers"]

    x = torch.randn(
        config["batch_size"],
        total_len,
        config["embed_dim"],
        dtype=torch.float,
        requires_grad=True,
        device='cuda'
    )

    attn = SlidingWindowAttentionWithRegisters(
        dim=config["embed_dim"],
        heads=config["num_heads"],
        radius=config["window_size"],
        num_registers=config["num_registers"],
        spatial_dims=(config["height"], config["width"]),
    ).cuda()

    return attn, x, config


def test_2d_forward_correctness(setup_2d):
    """Compares the 2D module's forward pass to a reference."""
    attn, x, config = setup_2d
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
        (config["height"], config["width"]),
        config["window_size"],
        config["num_registers"],
        x.device,
    )
    scores = scores.masked_fill(mask, float("-inf"))

    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output, ref_output, atol=1e-5), (
        "2D Forward pass output does not match reference"
    )


def test_2d_backward_correctness(setup_2d):
    """Uses gradcheck to verify the 2D backward pass.

    gradcheck's finite-difference numerical gradient is unreliable in float32
    (torch itself warns about this) - cast to double, matching test_gradcheck.py.
    """
    attn, x, _ = setup_2d
    attn = attn.double()
    x = x.detach().double().requires_grad_()
    func = lambda inp: attn(inp)
    assert gradcheck(func, (x,), atol=1e-6, rtol=1e-4), "2D Backward pass gradient check failed"


# Sweep over window size / register count / batch size. Grid kept at 3x2=6
# spatial elements so no query gets anywhere near the kernel's 256-neighbor cap
# even at window_size=2 (which covers the whole grid).
@pytest.mark.parametrize("window_size", [0, 1, 2])
@pytest.mark.parametrize("num_registers", [0, 1, 2])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_2d_forward_correctness_sweep(window_size, num_registers, batch_size):
    embed_dim, num_heads = 4, 2
    height, width = 3, 2
    seq_len = height * width
    total_len = seq_len + num_registers
    device = "cuda"

    torch.manual_seed(0)
    x = torch.randn(batch_size, total_len, embed_dim, dtype=torch.float, device=device)

    attn = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=num_heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=(height, width),
    ).to(device)
    torch.manual_seed(1)
    attn.to_qkv.weight.data = torch.randn_like(attn.to_qkv.weight.data)
    attn.to_out.weight.data = torch.randn_like(attn.to_out.weight.data)

    output = attn(x)

    q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
    head_dim = embed_dim // num_heads
    q = q.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)

    scale = head_dim ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale
    mask = build_nd_window_mask((height, width), window_size, num_registers, device)
    scores = scores.masked_fill(mask, float("-inf"))
    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output, ref_output, atol=1e-5), (
        f"2D sweep mismatch (window_size={window_size}, num_registers={num_registers}, "
        f"batch_size={batch_size})"
    )
