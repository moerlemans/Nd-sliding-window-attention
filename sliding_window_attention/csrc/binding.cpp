
#include <torch/extension.h>
#include "kernel.h"

#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

std::vector<torch::Tensor> sliding_window_attention_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {
    CHECK_CONTIGUOUS(q); CHECK_CONTIGUOUS(k); CHECK_CONTIGUOUS(v);
    return sliding_window_attention_forward_cuda(q, k, v, heads, window_size, num_registers, spatial_dims);
}

std::vector<torch::Tensor> sliding_window_attention_backward(
    torch::Tensor grad_output, torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor output, torch::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {
    CHECK_CONTIGUOUS(grad_output); CHECK_CONTIGUOUS(q); CHECK_CONTIGUOUS(k); CHECK_CONTIGUOUS(v);
    CHECK_CONTIGUOUS(output); CHECK_CONTIGUOUS(L);
    return sliding_window_attention_backward_cuda(
        grad_output, q, k, v, output, L,
        heads, window_size, num_registers, spatial_dims
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &sliding_window_attention_forward, "Sliding Window Attention forward pass (CUDA)");
    m.def("backward", &sliding_window_attention_backward, "Sliding Window Attention backward pass (CUDA)");
    m.def("mma_probe_matmul", &swa_mma_probe_matmul_cuda,
          "Layout probe: one warp mma.m16n8k16 through the real ldmatrix addressing");
}
