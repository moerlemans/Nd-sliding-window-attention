import torch
import pytest

# The module to be tested (will be created later)
from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters


@pytest.fixture
def config():
    """Provides a standard configuration for I/O tests."""
    return {
        "embed_dim": 8,
        "num_heads": 2,
        "window_size": 1,
        "num_registers": 2,
        "seq_len": 6,
        "batch_size": 2,
    }


def test_forward_pass_shape(config):
    """Tests that the output shape is correct for a 1D input."""
    attn = SlidingWindowAttentionWithRegisters(
        dim=config["embed_dim"],
        heads=config["num_heads"],
        radius=config["window_size"],
        num_registers=config["num_registers"],
    ).cuda()

    total_len = config["seq_len"] + config["num_registers"]
    x = torch.randn(config["batch_size"], total_len, config["embed_dim"], device="cuda")

    output = attn(x)

    assert output.shape == x.shape, "Output shape should match input shape"


def test_gradient_flow(config):
    """Tests that gradients flow back to the input and weights."""
    attn = SlidingWindowAttentionWithRegisters(
        dim=config["embed_dim"],
        heads=config["num_heads"],
        radius=config["window_size"],
        num_registers=config["num_registers"],
    ).cuda()

    total_len = config["seq_len"] + config["num_registers"]
    x = torch.randn(
        config["batch_size"], total_len, config["embed_dim"], requires_grad=True, device="cuda"
    )

    output = attn(x)
    dummy_loss = output.sum()
    dummy_loss.backward()

    assert x.grad is not None, "Input tensor should have gradients"
    assert x.grad.shape == x.shape, "Input gradient shape should match input shape"

    # Check a parameter in the module
    assert attn.to_qkv.weight.grad is not None, "Model parameter should have gradients"
