// Instantiates the forward for float. See kernel_impl.cuh for why this is split.
#include "kernel_impl.cuh"

template std::vector<at::Tensor> swa_forward_typed<float>(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
