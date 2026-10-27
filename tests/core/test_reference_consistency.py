import torch

from sliding_window_attention.reference import (
    build_nd_window_mask,
    naive_nd_sliding_window_attention_reference,
)


def test_mask_based_and_naive_loop_references_agree():
    """Cross-check the two reference styles in reference.py against each other
    on one tiny CPU config, so future edits to either one can't silently drift
    apart without a test catching it.
    """
    torch.manual_seed(0)
    batch, heads, head_dim = 1, 2, 4
    spatial_dims = (2, 2)
    window_size = 1
    num_registers = 1
    seq_len = spatial_dims[0] * spatial_dims[1]
    total_len = seq_len + num_registers
    device = "cpu"

    q = torch.randn(batch, heads, total_len, head_dim, device=device)
    k = torch.randn(batch, heads, total_len, head_dim, device=device)
    v = torch.randn(batch, heads, total_len, head_dim, device=device)

    # --- Mask-based reference ---
    scale = head_dim ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale
    mask = build_nd_window_mask(spatial_dims, window_size, num_registers, device)
    scores = scores.masked_fill(mask, float("-inf"))
    mask_based_output = torch.softmax(scores, dim=-1) @ v

    # --- Naive nested-loop reference ---
    naive_output = naive_nd_sliding_window_attention_reference(
        q, k, v, window_size, num_registers, spatial_dims
    )

    assert torch.allclose(mask_based_output, naive_output, atol=1e-6), (
        "mask-based and naive-loop reference implementations disagree"
    )
