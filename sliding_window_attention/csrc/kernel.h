
#pragma once

#include <torch/extension.h>
#include <vector>

// Forward pass now returns a vector containing: {output, L_tensor}
std::vector<torch::Tensor> sliding_window_attention_forward_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims
);

// Backward pass now accepts the output and L_tensor instead of attn_probs
std::vector<torch::Tensor> sliding_window_attention_backward_cuda(
    torch::Tensor grad_output,
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor output, torch::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims
);

// Layout probe for the raw-mma path: D = A @ B through the real kernels'
// ldmatrix addressing, so a test can verify the fragment layouts on-device.
// mode 0: B is [8][16] (n,k), the non-transposed path.
// mode 1: B is [16][8] (k,n), the ldmatrix.trans path.
torch::Tensor swa_mma_probe_matmul_cuda(torch::Tensor a, torch::Tensor b, int64_t mode);
