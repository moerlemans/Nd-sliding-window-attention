import warnings
import torch
from torch import nn
from typing import Optional, Tuple

# `ops` is torch.ops.sliding_window_attention for the setuptools build (see _ops.py) and a
# per-build unique namespace under HF kernel-builder. Fake impls and autograd below are
# registered through add_op_namespace_prefix so they land in the right one in both builds.
from ._ops import add_op_namespace_prefix, ops


# head_dims the grouped CUDA kernels are instantiated for. MUST stay in sync with
# swa_use_grouped() in csrc/kernel_impl.cuh; duplicated here so the slow fallback can
# be reported at construction time. Other head_dims are correct but markedly slower.
FAST_HEAD_DIMS = (8, 16, 32, 64, 128, 256)


def _fast_head_counts(dim: int) -> list:
    """Head counts that would put `dim` on the grouped kernels, descending."""
    return sorted(
        (dim // hd for hd in FAST_HEAD_DIMS if hd <= dim and dim % hd == 0),
        reverse=True,
    )


@torch.library.register_fake(add_op_namespace_prefix("forward"))
def _forward_fake(q, k, v, heads, radius, num_registers, spatial_dims):
    # Shapes/dtypes only, for torch.compile tracing. L is fp32 (fp64 for fp64 inputs).
    batch, tokens, _ = q.shape
    acc_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    return torch.empty_like(q), q.new_empty((batch, heads, tokens, 2), dtype=acc_dtype)


@torch.library.register_fake(add_op_namespace_prefix("backward"))
def _backward_fake(grad_output, q, k, v, output, L, heads, radius, num_registers, spatial_dims):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


@torch.library.register_fake(add_op_namespace_prefix("mma_probe_matmul"))
def _mma_probe_fake(a, b, mode):
    return a.new_empty((16, 8), dtype=torch.float32)


def _setup_context(ctx, inputs, output):
    q, k, v, heads, radius, num_registers, spatial_dims = inputs
    out, L = output
    ctx.save_for_backward(q, k, v, out, L)
    ctx.params = (heads, radius, num_registers, spatial_dims)


def _backward(ctx, grad_output, grad_L):
    # L is internal (softmax statistics); its gradient is never used.
    q, k, v, out, L = ctx.saved_tensors
    grad_q, grad_k, grad_v = ops.backward(grad_output.contiguous(), q, k, v, out, L, *ctx.params)
    return grad_q, grad_k, grad_v, None, None, None, None


torch.library.register_autograd(
    add_op_namespace_prefix("forward"), _backward, setup_context=_setup_context
)


def sliding_window_attention_flat(q, k, v, heads, radius, num_registers, spatial_dims):
    """The kernel on (batch, tokens, heads * head_dim) tensors, heads given explicitly.

    The layer and the functional API below both go through here. Differentiable.
    """
    # Checked here, not in the kernel: a CPU tensor reaching the kernel is an
    # illegal memory access that poisons the CUDA context for the whole process.
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("sliding_window_attention: q, k and v must be CUDA tensors")
    if not (q.shape == k.shape == v.shape):
        raise ValueError(f"sliding_window_attention: q, k, v shapes differ: "
                         f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if radius < 0 or num_registers < 0:
        raise ValueError(f"sliding_window_attention: radius ({radius}) and "
                         f"num_registers ({num_registers}) must be >= 0")
    output, _ = ops.forward(q.contiguous(), k.contiguous(), v.contiguous(),
                            heads, radius, num_registers, list(spatial_dims))
    return output


class SlidingWindowAttentionWithRegisters(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        radius: int,
        num_registers: int = 0,
        spatial_dims: Optional[Tuple[int, ...]] = None,
    ):
        """
        Dimension-agnostic sliding window attention with registers.

        Input x is (batch, num_registers + prod(spatial_dims), dim): the register
        tokens first, then the grid flattened row-major. Grid tokens attend to the
        cells within `radius` of them along every axis (a (2*radius+1)^N window,
        cut off at the grid edges) plus all registers; registers attend to every
        token.

        Args:
            dim: Embedding dimension
            heads: Number of attention heads
            radius: Window radius per axis; radius=2 is a 5-wide window
            num_registers: Number of register tokens at the start of the sequence
            spatial_dims: Optional spatial dimensions.
                         None = 1D sequence
                         (height, width) = 2D grid (vision)
                         (height, width, depth) = 3D volume
                         (dim1, dim2, ..., dimN) = N-dimensional
        """
        super().__init__()
        assert dim % heads == 0, (
            "Embedding dimension must be divisible by number of heads."
        )
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.radius = radius
        self.num_registers = num_registers
        self.spatial_dims = spatial_dims

        # Warn at construction, where the user can still act on it.
        # head_dims outside FAST_HEAD_DIMS that are multiples of 16 (<= 128) still get
        # the tensor-core path in fp16/bf16, so only warn when neither applies.
        self.uses_grouped_kernel = self.head_dim in FAST_HEAD_DIMS
        tensor_core_ok = self.head_dim % 16 == 0 and self.head_dim <= 128
        if not self.uses_grouped_kernel and not tensor_core_ok:
            alternatives = _fast_head_counts(dim)
            hint = (
                f" With dim={dim}, heads={alternatives} would give a supported "
                f"head_dim."
                if alternatives
                else f" No head count divides dim={dim} into a supported "
                f"head_dim; change dim as well."
            )
            warnings.warn(
                f"SlidingWindowAttentionWithRegisters: head_dim="
                f"{self.head_dim} (dim={dim} / heads={heads}) is not one of "
                f"{FAST_HEAD_DIMS}, so this layer falls back to the "
                f"thread-per-query CUDA kernels. Results stay correct, but the "
                f"fallback spills accumulators to local memory and does not "
                f"use the register split-KV decomposition, so it is "
                f"substantially slower.{hint}",
                RuntimeWarning,
                stacklevel=2,
            )

        # Convert spatial_dims to list for CUDA interface
        if spatial_dims is None:
            self.spatial_dims_list = []  # 1D case
        else:
            self.spatial_dims_list = list(spatial_dims)  # N-dimensional case

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass supporting multiple dimensions.

        Args:
            x: Input tensor of shape:
               - 1D: (batch, seq_len, dim)
               - 2D: (batch, height*width, dim) or (batch, seq_len, dim)
               - 3D+: (batch, total_elements, dim) - flattened spatial dims
        """
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        # Use CUDA implementation
        output = sliding_window_attention_flat(
            q, k, v, self.heads, self.radius, self.num_registers, self.spatial_dims_list
        )
        return self.to_out(output)


def sliding_window_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    radius: int,
    num_registers: int = 0,
    spatial_dims: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    """Functional sliding window attention with registers, for your own projections.

    q, k, v: (batch, tokens, heads, head_dim), tokens = num_registers +
    prod(spatial_dims) (registers first, then the grid flattened row-major; for a
    1D sequence leave spatial_dims None). Returns the same shape. Differentiable.
    Attention pattern as in SlidingWindowAttentionWithRegisters. head_dim in
    FAST_HEAD_DIMS takes the fast kernels.
    """
    if not (q.shape == k.shape == v.shape) or q.dim() != 4:
        raise ValueError(f"sliding_window_attention: q, k, v must share one (batch, tokens, "
                         f"heads, head_dim) shape, got {tuple(q.shape)}, {tuple(k.shape)}, "
                         f"{tuple(v.shape)}")
    b, t, h, d = q.shape
    out = sliding_window_attention_flat(
        q.reshape(b, t, h * d), k.reshape(b, t, h * d), v.reshape(b, t, h * d),
        h, radius, num_registers, list(spatial_dims) if spatial_dims else [],
    )
    return out.view(b, t, h, d)
