// Entry points: runtime dtype dispatch to the per-dtype instantiations of
// swa_forward_typed / swa_backward_typed, which live in kernel_{fwd,bwd}_*.cu.
// The extern template declarations stop this unit from instantiating them again.
#include "kernel_impl.cuh"
#include "kernel.h"
#include <ATen/Dispatch.h>   // AT_DISPATCH_SWITCH in the probe below

extern template std::vector<at::Tensor> swa_forward_typed<float>(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_forward_typed<double>(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_forward_typed<c10::Half>(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_forward_typed<c10::BFloat16>(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_backward_typed<float>(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_backward_typed<double>(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_backward_typed<c10::Half>(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);
extern template std::vector<at::Tensor> swa_backward_typed<c10::BFloat16>(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims);

// Equivalent of AT_DISPATCH_FLOATING_TYPES_AND2(Half, BFloat16, ...).
#define SWA_DTYPE_DISPATCH(FN, NAME, ...)                                              switch (q.scalar_type()) {                                                             case at::ScalarType::Float:    return FN<float>(__VA_ARGS__);                      case at::ScalarType::Double:   return FN<double>(__VA_ARGS__);                     case at::ScalarType::Half:     return FN<c10::Half>(__VA_ARGS__);                  case at::ScalarType::BFloat16: return FN<c10::BFloat16>(__VA_ARGS__);              default: TORCH_CHECK(false, NAME, " not implemented for '",                                             c10::toString(q.scalar_type()), "'");                     }

std::vector<at::Tensor> sliding_window_attention_forward_cuda(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {
    SWA_DTYPE_DISPATCH(swa_forward_typed, "sliding_window_attention_forward_cuda",
                       q, k, v, heads, window_size, num_registers, spatial_dims)
}

std::vector<at::Tensor> sliding_window_attention_backward_cuda(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {
    SWA_DTYPE_DISPATCH(swa_backward_typed, "sliding_window_attention_backward_cuda",
                       grad_output, q, k, v, output, L, heads, window_size,
                       num_registers, spatial_dims)
}

at::Tensor swa_mma_probe_matmul_cuda(at::Tensor a, at::Tensor b, int64_t mode) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "probe: tensors must be CUDA");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "probe: tensors must be contiguous");
    TORCH_CHECK(a.numel() == 256, "probe: A must be 16x16");
    TORCH_CHECK(b.numel() == 128, "probe: B must be 8x16 (mode 0) or 16x8 (mode 1)");
    TORCH_CHECK(mode == 0 || mode == 1, "probe: mode must be 0 or 1");
    auto d = at::zeros({16, 8}, a.options().dtype(at::kFloat));
    AT_DISPATCH_SWITCH(a.scalar_type(), "swa_mma_probe_matmul",
        AT_DISPATCH_CASE(at::ScalarType::Half, [&] {
            swa_mma_probe_matmul_kernel<scalar_t><<<1, 32>>>(
                a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                d.data_ptr<float>(), (int)mode); })
        AT_DISPATCH_CASE(at::ScalarType::BFloat16, [&] {
            swa_mma_probe_matmul_kernel<scalar_t><<<1, 32>>>(
                a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                d.data_ptr<float>(), (int)mode); })
    );
    CUDA_CHECK(cudaGetLastError());
    return d;
}
