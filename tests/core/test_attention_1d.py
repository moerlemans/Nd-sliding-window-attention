import torch
import pytest
from torch.autograd import gradcheck

from sliding_window_attention.attention import SlidingWindowAttentionWithRegisters
from sliding_window_attention.reference import build_nd_window_mask

@pytest.fixture
def setup_1d():
    """Provides a standard setup for 1D correctness tests using float32."""
    config = {
        "embed_dim": 4, # Must be divisible by num_heads
        "num_heads": 2,
        "window_size": 1,
        "num_registers": 1,
        "seq_len": 3,
        "batch_size": 1
    }
    total_len = config["seq_len"] + config["num_registers"]
    
    # Use a deterministic input for reproducibility
    torch.manual_seed(0)
    x = torch.randn(config["batch_size"], total_len, config["embed_dim"], dtype=torch.float, requires_grad=True, device='cuda')

    attn = SlidingWindowAttentionWithRegisters(
        dim=config["embed_dim"],
        heads=config["num_heads"],
        radius=config["window_size"],
        num_registers=config["num_registers"],
        spatial_dims=None  # 1D case
    ).cuda()
    # Use deterministic weights
    torch.manual_seed(0)
    attn.to_qkv.weight.data = torch.randn_like(attn.to_qkv.weight.data)
    attn.to_out.weight.data = torch.randn_like(attn.to_out.weight.data)

    return attn, x, config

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

    assert torch.allclose(output, ref_output, atol=1e-5), (
        "Forward pass output does not match reference"
    )

def test_1d_backward_correctness(setup_1d):
    """Uses gradcheck to verify the backward pass.

    gradcheck's finite-difference numerical gradient is unreliable in float32
    (torch itself warns: "This check will likely fail if all the inputs are
    not ... double precision") - a prior float32 version of this test failed
    even though the analytical gradient is correct, confirmed by the same
    check passing cleanly in double precision. Cast to double here instead.
    """
    attn, x, _ = setup_1d
    attn = attn.double()
    x = x.detach().double().requires_grad_()
    func = lambda inp: attn(inp)

    assert gradcheck(func, (x,), atol=1e-6, rtol=1e-4), "1D Backward pass gradient check failed"


def _run_1d_forward_reference(embed_dim, num_heads, window_size, num_registers, seq_len, batch_size, device="cuda"):
    """Builds a fresh module + reference output for a given 1D config. Shared by the sweep below."""
    total_len = seq_len + num_registers

    torch.manual_seed(0)
    x = torch.randn(batch_size, total_len, embed_dim, dtype=torch.float, device=device)

    attn = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=num_heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=None,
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
    mask = build_nd_window_mask((seq_len,), window_size, num_registers, device)
    scores = scores.masked_fill(mask, float("-inf"))
    attn_probs = scores.softmax(dim=-1)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    return output, ref_output


# Sweep over window size / register count / batch size. Kept small (seq_len=6,
# window_size<=2) so no query gets anywhere near the kernel's 256-neighbor cap.
@pytest.mark.parametrize("window_size", [0, 1, 2])
@pytest.mark.parametrize("num_registers", [0, 1, 2])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_1d_forward_correctness_sweep(window_size, num_registers, batch_size):
    output, ref_output = _run_1d_forward_reference(
        embed_dim=4,
        num_heads=2,
        window_size=window_size,
        num_registers=num_registers,
        seq_len=6,
        batch_size=batch_size,
    )
    assert torch.allclose(output, ref_output, atol=1e-5), (
        f"1D sweep mismatch (window_size={window_size}, num_registers={num_registers}, "
        f"batch_size={batch_size})"
    )


# Dtype coverage: fp32 gets tight tolerances; fp16/bf16 are reduced-precision so
# tolerances are loosened accordingly. Gradcheck is intentionally NOT run here -
# it requires double precision and is meaningless for fp16/bf16.
_DTYPE_CASES = [
    pytest.param(torch.float32, 1e-5, 1e-5, id="float32"),
    pytest.param(torch.float16, 1e-2, 1e-2, id="float16"),
    pytest.param(torch.bfloat16, 1e-2, 1e-2, id="bfloat16"),
]


@pytest.mark.parametrize("dtype,atol,rtol", _DTYPE_CASES)
def test_1d_forward_correctness_dtype(dtype, atol, rtol):
    embed_dim, num_heads = 4, 2
    window_size, num_registers, seq_len, batch_size = 1, 1, 4, 1
    total_len = seq_len + num_registers
    device = "cuda"

    torch.manual_seed(0)
    x = torch.randn(batch_size, total_len, embed_dim, dtype=dtype, device=device)

    attn = SlidingWindowAttentionWithRegisters(
        dim=embed_dim,
        heads=num_heads,
        radius=window_size,
        num_registers=num_registers,
        spatial_dims=None,
    ).to(device=device, dtype=dtype)

    try:
        output = attn(x)
    except RuntimeError as e:
        msg = str(e)
        if dtype != torch.float32 and (
            "not implemented" in msg or "BFloat16" in msg or "not supported" in msg.lower()
        ):
            pytest.skip(f"CUDA kernel does not support dtype {dtype}: {msg}")
        raise

    q, k, v = attn.to_qkv(x).chunk(3, dim=-1)
    head_dim = embed_dim // num_heads
    q = q.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    k = k.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch_size, -1, num_heads, head_dim).transpose(1, 2)

    scale = head_dim ** -0.5
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    mask = build_nd_window_mask((seq_len,), window_size, num_registers, device)
    scores = scores.masked_fill(mask, float("-inf"))
    attn_probs = scores.softmax(dim=-1).to(dtype)
    ref_output = (attn_probs @ v).transpose(1, 2).reshape(x.shape)
    ref_output = attn.to_out(ref_output)

    assert torch.allclose(output.float(), ref_output.float(), atol=atol, rtol=rtol), (
        f"1D forward mismatch for dtype={dtype}"
    )