"""Reference (non-CUDA) implementations of sliding-window-attention-with-registers.

Two distinct uses:
- `build_nd_window_mask`: a vectorized, mask-based reference used by the
  correctness tests (compares the CUDA kernel's output against this). N-D
  generalization of the per-dimension `create_1d_mask`/`create_2d_mask`/
  `create_3d_mask` helpers that used to be duplicated across test files.
- `naive_nd_sliding_window_attention_reference`: a deliberately naive,
  nested-loop, CPU-only reference, useful as a "what would this cost without
  a custom CUDA kernel" baseline. Mirrors the CUDA kernel's own per-query
  neighbor enumeration (kernel.cu's linear_to_coords/coords_to_linear +
  window-range logic) rather than building a full (N, N) score matrix.
"""

import itertools
import time

import torch


def _unravel(idx, spatial_dims):
    """Row-major unravel of a flat spatial index, matching kernel.cu's linear_to_coords."""
    num_dims = len(spatial_dims)
    coords = [0] * num_dims
    rem = idx
    for d in range(num_dims - 1, -1, -1):
        coords[d] = rem % spatial_dims[d]
        rem //= spatial_dims[d]
    return coords


def build_nd_window_mask(spatial_dims, radius, num_registers, device):
    """N-D generalization of create_1d_mask / create_2d_mask / create_3d_mask.

    A query at spatial coords (i_1, ..., i_d) may attend to a key at
    (j_1, ..., j_d) iff abs(i_k - j_k) <= radius for every axis k (a box
    / Chebyshev window) - the same rule the CUDA kernel implements. Registers
    (the first `num_registers` tokens) unconditionally attend to, and are
    attended by, everything.

    Args:
        spatial_dims: tuple/list of ints, e.g. (seq_len,) for 1D, (h, w) for
            2D, (d1, d2, d3) for 3D, etc. The product is the sequence length
            excluding registers.
        radius: int, per-axis (Chebyshev) window radius.
        num_registers: int, number of leading register tokens.
        device: torch device for the returned mask.

    Returns:
        BoolTensor of shape (total_len, total_len) where True means "this
        (query, key) pair is forbidden" - i.e. usable directly as
        `scores.masked_fill(mask, float("-inf"))`, matching the polarity of
        the mask helpers this replaces.
    """
    spatial_dims = tuple(spatial_dims)
    num_dims = len(spatial_dims)
    seq_len = 1
    for d in spatial_dims:
        seq_len *= d
    total_len = seq_len + num_registers

    mask = torch.ones(total_len, total_len, device=device, dtype=torch.bool)

    # Registers attend to all, and all attend to registers.
    mask[:num_registers, :] = False
    mask[:, :num_registers] = False

    coords_list = [_unravel(i, spatial_dims) for i in range(seq_len)]

    for i in range(seq_len):
        ci = coords_list[i]
        for j in range(seq_len):
            cj = coords_list[j]
            if all(abs(ci[d] - cj[d]) <= radius for d in range(num_dims)):
                mask[num_registers + i, num_registers + j] = False

    return mask


def _spatial_neighbor_key_indices(query_seq_idx, spatial_dims, window_size, num_registers):
    """Yields global key indices (offset by num_registers) of a query's in-window
    spatial neighbors, mirroring kernel.cu's per-axis clamped-range enumeration."""
    coords = _unravel(query_seq_idx, spatial_dims)
    ranges = []
    for d in range(len(spatial_dims)):
        start = max(0, coords[d] - window_size)
        end = min(spatial_dims[d], coords[d] + window_size + 1)
        ranges.append(range(start, end))

    for combo in itertools.product(*ranges):
        key_seq_idx = 0
        for d in range(len(spatial_dims)):
            key_seq_idx = key_seq_idx * spatial_dims[d] + combo[d]
        yield num_registers + key_seq_idx


def naive_nd_sliding_window_attention_reference(
    q, k, v, window_size, num_registers, spatial_dims, max_seconds=None
):
    """Naive, nested-loop, CPU-only reference implementation of sliding-window
    attention with registers - what this algorithm costs without a custom
    CUDA kernel.

    For each (batch, head, query), builds the query's exact neighbor set
    (all keys if it's a register query; else all registers plus in-window
    spatial neighbors) and scores only against that set - no full (N, N)
    score matrix is ever built, matching the CUDA kernel's own neighbor
    enumeration. "Naive" here means no batching across queries or neighbors
    (a Python-level loop over each (query, neighbor) pair) - not "no
    vectorization at all": each pair's score still uses one vectorized
    head_dim reduction rather than a further scalar loop.

    Args:
        q, k, v: (batch, heads, total_len, head_dim) CPU tensors.
        window_size: int, per-axis Chebyshev window radius.
        num_registers: int, number of leading register tokens.
        spatial_dims: tuple of ints; prod(spatial_dims) + num_registers must
            equal total_len.
        max_seconds: optional wall-clock safety cap. If set, elapsed time is
            checked every ~5000 query iterations and a TimeoutError is raised
            if exceeded - a defensive fallback for callers (e.g. the
            dimension-scaling benchmark) that also do their own upfront
            pair-count estimate but want protection against that estimate
            being wrong for a config they didn't anticipate. None (default)
            means no cap, for plain correctness-test use.

    Returns:
        Tensor of the same shape as q.
    """
    assert q.device.type == "cpu" and k.device.type == "cpu" and v.device.type == "cpu", (
        "naive reference must run on CPU tensors end-to-end for a real wall-clock cost"
    )
    batch, heads, total_len, head_dim = q.shape
    spatial_dims = tuple(spatial_dims)
    seq_len = 1
    for d in spatial_dims:
        seq_len *= d
    assert seq_len + num_registers == total_len, (
        f"spatial_dims {spatial_dims} + num_registers {num_registers} != total_len {total_len}"
    )

    scale = head_dim ** -0.5
    output = torch.zeros_like(q)

    start_time = time.time() if max_seconds is not None else None
    query_counter = 0

    for b in range(batch):
        for h in range(heads):
            for i in range(total_len):
                if max_seconds is not None:
                    query_counter += 1
                    if query_counter % 5000 == 0 and time.time() - start_time > max_seconds:
                        raise TimeoutError(
                            f"naive_nd_sliding_window_attention_reference exceeded "
                            f"max_seconds={max_seconds} (spatial_dims={spatial_dims})"
                        )

                q_i = q[b, h, i]

                if i < num_registers:
                    neighbor_list = list(range(total_len))  # register: attends to ALL keys
                else:
                    seq_i = i - num_registers
                    neighbor_list = list(range(num_registers)) + list(
                        _spatial_neighbor_key_indices(seq_i, spatial_dims, window_size, num_registers)
                    )

                scores = torch.empty(len(neighbor_list), dtype=q.dtype)
                for idx, j in enumerate(neighbor_list):
                    scores[idx] = (q_i * k[b, h, j]).sum() * scale
                probs = torch.softmax(scores, dim=0)

                o_i = torch.zeros(head_dim, dtype=q.dtype)
                for w, j in zip(probs, neighbor_list):
                    o_i = o_i + w * v[b, h, j]
                output[b, h, i] = o_i

    return output


def estimate_naive_pair_count(spatial_dims, window_size, num_registers, batch, heads):
    """Analytically estimates the total (query, neighbor) pair count that
    naive_nd_sliding_window_attention_reference would iterate over, without
    running it - pure integer arithmetic, instant even for large configs.
    Used by the benchmark to skip configs that would take too long."""
    spatial_dims = tuple(spatial_dims)
    seq_len = 1
    for d in spatial_dims:
        seq_len *= d
    total_len = seq_len + num_registers

    register_pairs = num_registers * total_len  # register queries attend to all keys
    spatial_pairs = 0
    for i in range(seq_len):
        coords = _unravel(i, spatial_dims)
        ranges_product = 1
        for d, c in enumerate(coords):
            start = max(0, c - window_size)
            end = min(spatial_dims[d], c + window_size + 1)
            ranges_product *= (end - start)
        spatial_pairs += num_registers + ranges_product

    return (register_pairs + spatial_pairs) * batch * heads
