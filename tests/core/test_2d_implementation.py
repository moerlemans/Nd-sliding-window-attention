import torch
import pytest
from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_2d_implementation():
    """Test to verify 2D CUDA implementation works and differs from 1D."""
    
    # Small 2D test
    batch_size = 1
    height, width = 3, 3
    num_registers = 1
    # Registers occupy real token slots: the kernel's layout is
    # num_registers + prod(spatial_dims) == seq_len. This used to be
    # height*width, one short, so the kernel indexed past the end.
    seq_len = num_registers + height * width  # 1 + 9
    embed_dim = 16
    heads = 2
    window_size = 1
    
    print(f"2D Grid: {height}x{width} = {seq_len} positions")
    print(f"Config: embed_dim={embed_dim}, heads={heads}, registers={num_registers}, window={window_size}")
    
    # Create 2D module
    attn_2d = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=(height, width)  # 2D
    ).cuda()

    # Create 1D module for comparison
    attn_1d = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=None  # 1D
    ).cuda()
    
    # Same input for both
    torch.manual_seed(42)
    x = torch.randn(batch_size, seq_len, embed_dim, device='cuda')
    
    print("\n=== 2D Forward Pass ===")
    output_2d = attn_2d(x)
    print(f"2D output shape: {output_2d.shape}")

    # Check output diversity
    unique_rows = 0
    for i in range(seq_len):
        is_unique = True
        for j in range(i):
            if torch.allclose(output_2d[0, i, :], output_2d[0, j, :], atol=1e-6):
                is_unique = False
                break
        if is_unique:
            unique_rows += 1

    print(f"Unique output patterns: {unique_rows}/{seq_len}")

    print("\n=== 1D Forward Pass ===")
    output_1d = attn_1d(x)
    print(f"1D output shape: {output_1d.shape}")

    # Compare 1D vs 2D
    print(f"\n=== 1D vs 2D Comparison ===")
    diff = torch.abs(output_1d - output_2d)
    max_diff = diff.max().item()
    print(f"Max difference between 1D and 2D: {max_diff:.2e}")

    if max_diff < 1e-6:
        print("⚠️ WARNING: 1D and 2D produce nearly identical results")
        print("This might indicate 2D masking isn't working properly")
    else:
        print("✅ Good: 1D and 2D produce different results (as expected)")

    # Show sample outputs
    print(f"\n=== Sample Outputs ===")
    print("2D outputs (first 4 positions, first 6 dimensions):")
    for i in range(min(4, seq_len)):
        row = i // width
        col = i % width
        print(f"  Pos {i} ({row},{col}): {output_2d[0, i, :6].tolist()}")

    print("1D outputs (first 4 positions, first 6 dimensions):")
    for i in range(min(4, seq_len)):
        print(f"  Pos {i}: {output_1d[0, i, :6].tolist()}")

    # Assert that the test completed successfully
    assert output_2d.shape == (batch_size, seq_len, embed_dim), "2D output has wrong shape"
    assert output_1d.shape == (batch_size, seq_len, embed_dim), "1D output has wrong shape"

    # Assert that 1D and 2D produce different results (they should for different masking)
    assert max_diff > 1e-6, f"1D and 2D produce nearly identical results (max diff: {max_diff:.2e}), 2D masking might not be working"