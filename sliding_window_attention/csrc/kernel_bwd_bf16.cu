// Instantiates the backward for c10::BFloat16. See kernel_impl.cuh for why this is split.
#include "kernel_impl.cuh"

template std::vector<at::Tensor> swa_backward_typed<c10::BFloat16>(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
