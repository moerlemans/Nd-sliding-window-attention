import torch

from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters


def test_window_larger_than_256_neighbors_matches_reference():
    """Regression test for a fixed bug: the CUDA kernel used to enumerate
    in-window neighbors into a fixed-size 256-element buffer and silently
    truncate anything beyond that, producing wrong (non-normalized) output
    for any query whose window exceeded 256 keys. The kernel now computes
    attention inline per-neighbor with no such buffer, so window size is no
    longer capped. This test uses a window with ~401 neighbors per query
    (window_size=200) to positively confirm the fix, not just that nothing
    crashes.
    """
    torch.manual_seed(0)
    embed_dim, num_heads, num_registers = 8, 2, 1
    window_size, seq_len, batch_size = 200, 400, 1
    total_len = seq_len + num_registers
    device = "cuda"

    x = torch.randn(batch_size, total_len, embed_dim, device=device)
    attn = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=num_heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=None,
    ).cuda()
    output = attn(x)

    # --- Reference implementation (manual masked-softmax attention) ---
    q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
    head_dim = embed_dim // num_heads
    q = q.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    scale = head_dim ** -0.5
    scores = (q @ k.transpose(-2, -1)) * scale

    mask = torch.ones(total_len, total_len, device=device, dtype=torch.bool)
    mask[:num_registers, :] = False
    mask[:, :num_registers] = False
    for i in range(seq_len):
        start = max(num_registers, num_registers + i - window_size)
        end = min(total_len, num_registers + i + window_size + 1)
        mask[num_registers + i, start:end] = False
    scores = scores.masked_fill(mask, float("-inf"))
    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output, ref_output, atol=1e-4), (
        "Forward pass output does not match reference for a >256-neighbor window "
        "(the old 256-neighbor cap would fail this)"
    )
