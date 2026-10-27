
import torch
import pytest

from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters
from sliding_window_attention.reference import build_nd_window_mask
from tests.core.test_attention_1d import setup_1d
from tests.core.test_attention_2d import setup_2d

def test_1d_forward_correctness(setup_1d):
    """Compares the module's forward pass to a manual reference implementation."""
    attn, x, config = setup_1d
    
    # Get module output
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
        (x.shape[1] - config["num_registers"],),
        config["window_size"],
        config["num_registers"],
        x.device,
    )
    scores = scores.masked_fill(mask, float("-inf"))
    
    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output, ref_output, atol=1e-2), (
        "Forward pass output does not match reference"
    )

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
