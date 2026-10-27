# Sliding Window Attention with Registers

Fast N-dimensional sliding window attention for PyTorch, as a CUDA kernel, with forward
and backward passes.

Every token of a 1D sequence, 2D image, 3D volume, or any grid up to 8D attends to its
neighbours within a fixed radius, plus a few global **register** tokens. The registers
attend to everything, so information can still cross the whole grid in one layer.

- **Linear cost.** The cost is `tokens × window` instead of `tokens²`, so grids with
  hundreds of thousands of tokens fit where dense attention runs out of memory.
- **Any dimensionality.** One kernel covers 1D to 8D.
- **Trainable.** Fused CUDA forward and backward, fp32/fp16/bf16, with a tensor-core path
  on Ampere and newer GPUs.

```
 2D, radius 1, 2 registers       sequence layout passed to the kernel
 . . . . .
 . o o o .                       [ R R | x x x x x x x x x x ... ]
 . o X o .                         ^       ^
 . o o o .                         |       grid cells, flattened row-major
 . . . . .                         registers first
 X attends to the 3x3 block around it (X included) and to every R.  R attends to everything.
```

## Install

Requirements:
- An NVIDIA GPU. Ampere or newer (sm_80+: A100, A6000, RTX 30/40, H100) is recommended.
  Volta/Turing (sm_70/75) work too, with tensor cores only in fp16 and a slower variant.
- PyTorch with CUDA.
- A CUDA toolkit (`nvcc`) of the same major version as your PyTorch build.

Prebuilt wheels are planned. For now the kernel compiles at install time:

```bash
pip install torch ninja      # skip torch if you already have a CUDA build of it
git clone <repository-url> sliding_window_attention
cd sliding_window_attention
pip install . --no-build-isolation
```

`--no-build-isolation` makes the extension compile against the torch you already have.
Without it, pip builds against a fresh torch download, which may not match yours. It also
means pip won't install the build tools for you, hence `ninja` above; without it the
build is much slower.

The build targets only the GPU in your machine. It is a large kernel: expect 10-20
minutes, and more on a laptop. `MAX_JOBS=<n>` caps the parallel compile jobs if you run
low on RAM. To build for other GPUs, set the architecture list first, e.g.
`TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0" pip install . --no-build-isolation`. Each
extra architecture adds to the build time.

Check the install:

```bash
python -c "import torch, sliding_window_attention; print('ok', torch.cuda.get_device_name())"
```

## Quick start

### As a layer

`SlidingWindowAttentionWithRegisters` is a drop-in attention layer, including the q/k/v and
output projections:

```python
import torch
from sliding_window_attention import SlidingWindowAttentionWithRegisters

H, W, R = 64, 64, 4                       # a 64x64 grid and 4 register tokens
attn = SlidingWindowAttentionWithRegisters(
    dim=256, heads=8,                     # head_dim = 32
    radius=3,                             # 7x7 window around every cell
    num_registers=R,
    spatial_dims=(H, W),
).cuda()

x = torch.randn(2, R + H * W, 256, device="cuda")   # registers first, then the grid
with torch.autocast("cuda", dtype=torch.bfloat16):  # bf16/fp16 takes the tensor-core path
    y = attn(x)                                      # (2, 4 + 4096, 256)
y.float().sum().backward()
```

The layer doesn't create the register tokens. Like a ViT's `[CLS]` token, they are usually
learned parameters that your model prepends:

```python
registers = torch.nn.Parameter(torch.zeros(1, R, 256, device="cuda"))
grid = torch.randn(2, H, W, 256, device="cuda")                   # your features per cell
x = torch.cat([registers.expand(2, -1, -1), grid.flatten(1, 2)], dim=1)   # (2, R + H*W, 256)
```

### As a function

If you have your own projections, call the attention op directly, much like
`flash_attn_func`:

```python
import torch
from sliding_window_attention import sliding_window_attention

# q, k, v: (batch, tokens, heads, head_dim), tokens = num_registers + D*H*W
q, k, v = (torch.randn(1, 4 + 32**3, 8, 32, device="cuda", dtype=torch.bfloat16,
                       requires_grad=True) for _ in range(3))
out = sliding_window_attention(q, k, v, radius=2, num_registers=4,
                               spatial_dims=(32, 32, 32))   # 5x5x5 window, 3D
```

The same call works for every rank:

| data | `spatial_dims` | window with `radius=r` |
|---|---|---|
| 1D sequence | `None` (length = tokens − registers) | `2r+1` tokens |
| 2D image | `(H, W)` | `(2r+1)²` |
| 3D volume | `(D, H, W)` | `(2r+1)³` |
| N-D, up to 8 | `(n1, ..., nN)` | `(2r+1)^N` |

## How the attention is defined

- **Grid tokens** attend to every grid cell within `radius` along *each* axis (a box
  window), and to all registers.
- **Registers** attend to every token.
- **At the grid edges** the window is cut off, not wrapped or padded. Corner cells see
  fewer neighbours.
- The token count must equal `num_registers + prod(spatial_dims)`; otherwise you get an
  error.
- Scaling is the usual `1/sqrt(head_dim)`. There is no causal masking and no attention
  dropout.

Inputs must be CUDA tensors, and `q`, `k` and `v` must have the same shape. Anything else
raises a `ValueError`.

`sliding_window_attention/reference.py` has a plain-PyTorch reference.
`build_nd_window_mask(spatial_dims, radius, num_registers, device)` builds the same
pattern as a dense `(tokens, tokens)` mask, for checking your own use on small grids. Two
things to know: it is a slow Python loop, so keep it to a few thousand tokens. And `True`
means *blocked*, which is the opposite of SDPA's boolean `attn_mask`, so pass `~mask`
there.

## Which kernel runs

| condition | path |
|---|---|
| bf16 on sm_80+, or fp16 on sm_70+; `head_dim` a multiple of 16 and ≤ 128; last spatial axis ≥ 8 | **tensor cores** (fastest on sm_80+) |
| otherwise, `head_dim` in 8, 16, 32, 64, 128, 256 | CUDA cores, grouped |
| otherwise (`head_dim` ≤ 256) | CUDA cores, one thread per query (slow; the layer warns you) |

In practice: use bf16 (autocast) and `head_dim` 32 or 64. The op runs in the dtype of
its inputs, so with the functional form inside autocast, pass bf16 q/k/v; fp32 inputs
take the slow path.

## Benchmark

To see what it does on your GPU:

```bash
python -m sliding_window_attention.benchmark            # default (--quick): a few minutes
python -m sliding_window_attention.benchmark --full     # more sizes, plus FlexAttention
python -m sliding_window_attention.benchmark --dtype fp16 --json results.json
```

The benchmark first checks correctness for 1D, 2D, 3D, 4D and 6D (forward and gradients)
against dense attention in float64. It then times a forward + backward step against:

- PyTorch's dense `scaled_dot_product_attention` over all tokens;
- with `--full`, FlexAttention using the same window mask.

Sizes that run out of memory show as `OOM` in the table. The default dtype is bf16;
`--dtype fp16` is the better choice on pre-Ampere GPUs.

<!-- TODO: A6000 --full results table goes here -->

## Limitations

- **Small inputs.** Below roughly a few thousand tokens, dense attention is often just as
  fast or faster. The win grows with the token count.
- **One radius for all axes.** There are no per-axis radii, dilation or causal windows.
- **Not periodic.** Windows don't wrap around the edges.
- **CUDA only.** There is no CPU or ROCm kernel. `reference.py` runs anywhere, but it is
  dense.

## Tests

```bash
pip install pytest
pytest tests/core      # needs a CUDA GPU; most tensor-core tests need sm_80+
```

## License

MIT, see `LICENSE`.
