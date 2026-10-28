
#pragma once

#include <ATen/core/Tensor.h>
#include <vector>

// Forward returns {output, L} (L: per-row softmax statistics).
std::vector<at::Tensor> sliding_window_attention_forward_cuda(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims
);

// Backward takes the forward's output and L.
std::vector<at::Tensor> sliding_window_attention_backward_cuda(
    at::Tensor grad_output,
    at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims
);

// Layout probe for the raw-mma path: D = A @ B through the real kernels'
// ldmatrix addressing, so a test can verify the fragment layouts on-device.
// mode 0: B is [8][16] (n,k), the non-transposed path.
// mode 1: B is [16][8] (k,n), the ldmatrix.trans path.
at::Tensor swa_mma_probe_matmul_cuda(at::Tensor a, at::Tensor b, int64_t mode);
