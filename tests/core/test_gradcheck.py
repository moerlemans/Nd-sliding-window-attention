import torch
import pytest
from torch.autograd import gradcheck
from sliding_window_attention.attention import SlidingWindowAttentionCudaFunction

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gradcheck_cuda_function():
    """Test that the CUDA forward and backward passes are mathematically correct."""
    device = torch.device('cuda')

    # Simple configuration for gradcheck
    batch_size, seq_len, embed_dim = 1, 3, 4
    heads = 2
    window_size = 1
    num_registers = 1

    # Create test tensors with double precision for gradcheck
    q = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)
    k = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)
    v = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)

    # Test gradcheck on the CUDA function with backward mode AD
    test = gradcheck(
        SlidingWindowAttentionCudaFunction.apply,
        (q, k, v, heads, window_size, num_registers, []),  # Empty list for 1D case
        eps=1e-5,
        atol=1e-3,
        rtol=1e-2,
        check_forward_ad=False,  # Disable forward AD (requires JVP implementation)
        check_backward_ad=True,   # Enable backward AD (uses our backward implementation)
        check_undefined_grad=False,
        fast_mode=True
    )

    assert test, "Gradcheck failed - mathematical correctness not verified"

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_backward_pass_explicit():
    """Test that the backward pass completes without errors and produces gradients."""
    device = torch.device('cuda')

    batch_size, seq_len, embed_dim = 1, 3, 4
    heads = 2
    window_size = 1
    num_registers = 1

    # Create test tensors
    q = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)
    k = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)
    v = torch.randn(batch_size, seq_len, embed_dim, dtype=torch.double, device=device, requires_grad=True)

    # Forward pass
    output = SlidingWindowAttentionCudaFunction.apply(q, k, v, heads, window_size, num_registers, [])

    # Backward pass
    loss = output.sum()
    loss.backward()

    # Check that gradients were computed
    assert q.grad is not None, "q gradient is None"
    assert k.grad is not None, "k gradient is None"
    assert v.grad is not None, "v gradient is None"

    # Check that gradients have reasonable values (not all zeros)
    assert q.grad.norm() > 0, "q gradient is all zeros"
    assert k.grad.norm() > 0, "k gradient is all zeros"
    assert v.grad.norm() > 0, "v gradient is all zeros"