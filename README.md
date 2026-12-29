# Sliding Window Attention with Registers

Fast N-dimensional sliding window attention for PyTorch, as a CUDA kernel, with forward
and backward passes.

![How it works: full attention is quadratic; a sliding window plus register tokens is linear, in 1D, 2D, 3D and up to 8D](assets/explainer.gif)

Every token of a 1D sequence, 2D image, 3D volume, or any grid up to 8D attends to its
neighbours within a fixed radius, plus a few global **register** tokens. The registers
attend to everything, so information can still cross the whole grid in one layer.

- **Linear cost.** The cost is `tokens × window` instead of `tokens²`, so grids with
  hundreds of thousands of tokens fit where dense attention runs out of memory.
- **Any dimensionality.** One kernel covers 1D to 8D.
- **Trainable.** Fused CUDA forward and backward, fp32/fp16/bf16, with a tensor-core path
  on Ampere and newer GPUs.

For plain 1D sequences, [FlashAttention](https://github.com/Dao-AILab/flash-attention)
already supports sliding windows (`window_size`). This kernel is for everything from 2D up:
images, volumes, video and higher-dimensional grids.

```
 2D, radius 1, 2 registers       sequence layout passed to the kernel
 . . . . .
 . o o o .                       [ R R | x x x x x x x x x x ... ]
 . o X o .                         ^       ^
 . o o o .                         |       grid cells, flattened row-major
 . . . . .                         registers first
 X attends to the 3x3 block around it (X included) and to every R.  R attends to everything.
```

## Support this project

The kernel was built and tested on a few rented GPUs. The next step, training real models
in every dimension (see the [roadmap](#roadmap)), needs a lot more compute. If this kernel
is useful to you, you can help:

- **GPU time.** Any NVIDIA GPU from the A6000 class up (A6000, L40S, A100, H100, B200) is
  welcome. If you are a company or individual with considerable GPU capacity, I would be very
  happy to hear from you. Get in touch via [my website](https://moerlemans.github.io).
- **Sponsoring.** Only if you can spare it: a one-time contribution through
  [GitHub Sponsors](https://github.com/sponsors/moerlemans), no monthly sponsoring
  needed.
- **Ideas and discussion.** Want a dimension, dataset or feature supported? Open an
  [issue](https://github.com/moerlemans/Nd-sliding-window-attention/issues); that is the
  place for discussion, bug reports and benchmarks on your GPU. Pull requests are welcome
  too.

## Install

Requirements: Linux x86_64, an NVIDIA GPU (Turing/sm_75 or newer; Ampere/sm_80+ such as
A100, A6000, RTX 30/40/50, H100 is recommended), Python >= 3.10 and PyTorch with CUDA.

### Prebuilt wheel (no compiling)

```bash
pip install nd-sliding-window-attention --no-build-isolation
```

This picks the prebuilt wheel for your installed torch and CUDA from the
[GitHub releases](https://github.com/moerlemans/Nd-sliding-window-attention/releases) and
installs it in seconds. Wheels exist for torch 2.12, 2.13 and 2.14 with CUDA 12.6
(sm_75-sm_90) or 13.0 (sm_75-sm_120), any Python >= 3.10. `--no-build-isolation` is what
lets pip see your torch; without it pip would pick a wheel for a freshly downloaded torch.
You can also download the matching wheel from the release page and `pip install` the file.

For other torch/CUDA combinations it falls back to compiling, below.

### From source

Needs a CUDA toolkit (`nvcc`) of the same major version as your PyTorch build, and for
torch >= 2.10 a C++20 compiler (gcc >= 11).

```bash
pip install torch ninja      # skip torch if you already have a CUDA build of it
git clone https://github.com/moerlemans/Nd-sliding-window-attention
cd Nd-sliding-window-attention
SWA_FORCE_BUILD=1 pip install . --no-build-isolation
```

`--no-build-isolation` compiles against the torch you already have; it also means pip
won't install the build tools for you, hence `ninja` (without it the build is much slower).

The build targets only the GPU in your machine. It is a large kernel: expect 10-20
minutes, and more on a laptop. Parallel compile jobs default to one per 4 GB of RAM;
`MAX_JOBS=<n>` overrides that. To build for other GPUs, set the architecture list first,
e.g. `TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0"`. Each extra architecture adds build time.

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

Both the layer and the function work under `torch.compile` (also with `fullgraph=True`):
the kernel is registered as a PyTorch custom op (`torch.ops.sliding_window_attention`).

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
| bf16 on sm_80+, or fp16 on sm_75+; `head_dim` 16, 32, 64 or 128; last spatial axis ≥ 8 | **tensor cores** (fastest on sm_80+) |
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

Results on an NVIDIA RTX A6000 (`--full`, bf16, 8 heads, head_dim 32, 4 registers;
forward + backward, median ms, the faster of two passes):

| rank | grid | tokens | window | ours (ms) | dense SDPA (ms) | FlexAttention (ms) | vs dense | vs Flex |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1D | 4096 | 4,096 | 129 | 0.59 | 0.89 | 0.63 | 1.5× | 1.1× |
| 1D | 16384 | 16,384 | 129 | 0.86 | 11.42 | 2.27 | 13.3× | 2.6× |
| 1D | 65536 | 65,536 | 129 | 2.32 | 170.93 | 7.68 | 73.7× | 3.3× |
| 1D | 262144 | 262,144 | 129 | 8.40 | 2939.64 | 31.09 | 350.2× | 3.7× |
| 2D | 64×64 | 4,096 | 225 | 0.92 | 0.89 | 1.06 | 1.0× | 1.2× |
| 2D | 128×128 | 16,384 | 225 | 1.01 | 11.58 | 4.81 | 11.5× | 4.8× |
| 2D | 256×256 | 65,536 | 225 | 3.06 | 173.37 | 27.84 | 56.7× | 9.1× |
| 2D | 512×512 | 262,144 | 225 | 12.17 | 2943.00 | 154.62 | 241.9× | 12.7× |
| 3D | 16×16×16 | 4,096 | 125 | 0.83 | 0.87 | 1.33 | 1.1× | 1.6× |
| 3D | 32×32×32 | 32,768 | 125 | 1.58 | 44.28 | 9.28 | 28.1× | 5.9× |
| 3D | 48×48×48 | 110,592 | 125 | 5.08 | 497.38 | 35.98 | 97.8× | 7.1× |
| 3D | 64×64×64 | 262,144 | 125 | 11.94 | 2944.45 | 108.24 | 246.5× | 9.1× |
| 4D | 8×8×8×8 | 4,096 | 81 | 0.84 | 0.87 | 1.13 | 1.0× | 1.3× |
| 4D | 12×12×12×12 | 20,736 | 81 | 1.08 | 17.88 | 7.47 | 16.6× | 6.9× |
| 4D | 16×16×16×16 | 65,536 | 81 | 2.80 | 172.61 | 26.36 | 61.7× | 9.4× |
| 4D | 20×20×20×20 | 160,000 | 81 | 7.24 | 1065.19 | 75.45 | 147.2× | 10.4× |
| 6D | 4×4×4×4×4×8 | 8,192 | 729 | 1.46 | 3.08 | 5.22 | 2.1× | 3.6× |
| 6D | 5×5×5×5×5×8 | 25,000 | 729 | 5.16 | 25.34 | 22.49 | 4.9× | 4.4× |
| 6D | 6×6×6×6×6×8 | 62,208 | 729 | 12.01 | 155.83 | 72.04 | 13.0× | 6.0× |
| 6D | 7×7×7×7×7×8 | 134,456 | 729 | 26.06 | 741.97 | 190.53 | 28.5× | 7.3× |

At a few thousand tokens it is about as fast as dense attention; the advantage grows with
the token count. Ranks 1 to 6 have specialised, tested kernels; ranks 7 and 8 run a
generic path that the test suite does not cover yet.

## Roadmap

The kernel is done. Next is training real models with it, one domain per dimension, all
with local attention only so the cost stays linear in the number of tokens:

- **2D, high-resolution images.** This is where the kernel matters most in 2D: at normal
  ViT resolutions dense attention is cheap enough, at 1024 px and up it is not. Plan:
  distill DINOv2 into a local-attention student, then segment at full resolution on
  ADE20K, Cityscapes and DeepGlobe satellite images.
- **3D, long video and medical volumes.** Distill V-JEPA 2 into a 3D local-attention model
  for long videos (Something-Something v2, Breakfast), and segment CT volumes (AMOS22) with
  a SwinUNETR-style model. The kernel handles 3D natively: every voxel attends to a window
  centred on itself, with no fixed window partitions or shifted windows as in Swin, so
  there are no window borders. 3D neighbourhood attention also exists in
  [NATTEN](https://github.com/SHI-Labs/NATTEN); in our tests on an RTX A6000 this kernel
  was faster than NATTEN's 3D kernel (we have not yet compared against its newer H100/B200
  kernels). It also adds register tokens fused into the same
  kernel, so information still crosses the whole volume in one layer, and the same kernel
  goes on to 4D and beyond.
- **3D and 4D, physics.** PDE surrogates on [The Well](https://polymathic-ai.org/the_well/)
  (MHD turbulence at 64³, in space and as 4D space + time). The attention works on the
  native 3D or 4D grid, without flattening it to a sequence or splitting it into axes,
  and its cost stays linear in the number of grid cells. That lets transformers scale
  to resolutions where global attention runs out of memory.
- **6D, phase space.** A demo on 6D position + velocity grids. As far as we know, attention
  over a full 6D grid has not been tried before.

Each of these needs days of GPU time; see [Support this project](#support-this-project).

## Tests

```bash
pip install pytest
pytest tests/core      # needs a CUDA GPU; most tensor-core tests need sm_80+
```

## License

MIT, see `LICENSE`.
