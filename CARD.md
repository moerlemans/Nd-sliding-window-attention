---
library_name: kernels
{% if license %}license: {{ license }}
{% endif %}tags:
- kernels
- attention
- cuda
---

# Nd sliding window attention with registers

`{{ repo_id }}` is a fused CUDA kernel (forward and backward) for N-dimensional sliding
window attention with register tokens, built for the
[`kernels`](https://github.com/huggingface/kernels) library. Source, issues and the pip
package: [github.com/moerlemans/Nd-sliding-window-attention](https://github.com/moerlemans/Nd-sliding-window-attention).

Every token of a 1D sequence, 2D image, 3D volume or any grid up to 8D attends to the grid
cells within `radius` along each axis (a box window, cut off at the edges), plus a few
global register tokens. Registers attend to every token. The cost is `tokens x window`
instead of `tokens^2`.

## How to use

```python
# pip install -U kernels
import torch
from kernels import get_kernel

swa = get_kernel("{{ repo_id }}", version={{ version }}, trust_remote_code=True)

# q, k, v: (batch, tokens, heads, head_dim); tokens = num_registers + H*W,
# registers first, then the grid flattened row-major.
q, k, v = (torch.randn(2, 4 + 64 * 64, 8, 32, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3))
out = swa.sliding_window_attention(q, k, v, radius=3, num_registers=4,
                                   spatial_dims=(64, 64))   # 7x7 window
out.float().sum().backward()
```

`trust_remote_code=True` is needed because this publisher is not a trusted `kernels`
publisher; `trust_remote_code=["{{ repo_id }}"]` allows only this repository.

`SlidingWindowAttentionWithRegisters` is a drop-in `nn.Module` with its own q/k/v and
output projections. Both work under `torch.compile` (custom op, `fullgraph=True` works).

## Available functions
{% if functions %}
{% for func in functions %}
- `{{ func }}`
{% endfor %}
{% endif %}

## Support

- **GPUs**: NVIDIA, compiled for sm_75, sm_80, sm_86, sm_89, sm_90, sm_100, sm_120
  (sm_100/sm_120 only in CUDA >= 12.8 builds). Tensor-core path for bf16 on sm_80+ and
  fp16 on sm_70+ with `head_dim` a multiple of 16 and <= 128; other `head_dim` up to 256
  run on CUDA cores.
- **dtypes**: float32, float16, bfloat16 (float64 is also accepted).
- **Inputs**: CUDA tensors, `q`, `k`, `v` of one shape; anything else raises `ValueError`.
  No causal masking, no dropout, one radius for all axes, no periodic wrap.
- Below a few thousand tokens, dense attention is often as fast.

A plain-PyTorch dense reference (`reference.build_nd_window_mask`) ships in the package
for checking results on small grids.

## License

MIT.
