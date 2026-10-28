#pragma once

// The op schemas and their CUDA implementations, shared by the two builds so they
// cannot drift apart:
//   - csrc/binding.cpp (setuptools): namespace torch.ops.sliding_window_attention;
//   - torch-ext/torch_binding.cpp (HF kernel-builder): a per-build unique namespace,
//     so several versions of the kernel can be loaded into one process.
// Include from exactly one translation unit per build.
#include <torch/library.h>

#include <tuple>
#include <vector>

#include "kernel.h"

namespace swa_binding {

#define SWA_CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

inline std::vector<int> to_int_dims(c10::IntArrayRef dims) {
    return std::vector<int>(dims.begin(), dims.end());
}

inline std::tuple<at::Tensor, at::Tensor> forward(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    int64_t heads, int64_t radius, int64_t num_registers, c10::IntArrayRef spatial_dims) {
    SWA_CHECK_CONTIGUOUS(q); SWA_CHECK_CONTIGUOUS(k); SWA_CHECK_CONTIGUOUS(v);
    auto out = sliding_window_attention_forward_cuda(
        q, k, v, heads, radius, num_registers, to_int_dims(spatial_dims));
    return {out[0], out[1]};
}

inline std::tuple<at::Tensor, at::Tensor, at::Tensor> backward(
    const at::Tensor& grad_output, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& output, const at::Tensor& L,
    int64_t heads, int64_t radius, int64_t num_registers, c10::IntArrayRef spatial_dims) {
    SWA_CHECK_CONTIGUOUS(grad_output); SWA_CHECK_CONTIGUOUS(q); SWA_CHECK_CONTIGUOUS(k);
    SWA_CHECK_CONTIGUOUS(v); SWA_CHECK_CONTIGUOUS(output); SWA_CHECK_CONTIGUOUS(L);
    auto grads = sliding_window_attention_backward_cuda(
        grad_output, q, k, v, output, L, heads, radius, num_registers, to_int_dims(spatial_dims));
    return {grads[0], grads[1], grads[2]};
}

#undef SWA_CHECK_CONTIGUOUS

// Called from the build's TORCH_LIBRARY block. The Python side (fake impls for
// torch.compile, autograd) is registered in attention.py against the same names.
inline void register_ops(torch::Library& m) {
    // q, k, v: (batch, tokens, heads * head_dim). Returns (output, L) where L holds the
    // per-row softmax statistics (batch, heads, tokens, 2) in fp32 (fp64 for fp64).
    m.def("forward(Tensor q, Tensor k, Tensor v, int heads, int radius, int num_registers, "
          "int[] spatial_dims) -> (Tensor, Tensor)");
    m.def("backward(Tensor grad_output, Tensor q, Tensor k, Tensor v, Tensor output, Tensor L, "
          "int heads, int radius, int num_registers, int[] spatial_dims) -> (Tensor, Tensor, Tensor)");
    // Layout probe for the raw-mma path (tests only), see kernel.h.
    m.def("mma_probe_matmul(Tensor a, Tensor b, int mode) -> Tensor");

    // c10::kCUDA, not torch::kCUDA: the latter needs the heavy <torch/torch.h>.
    m.impl("forward", c10::kCUDA, &forward);
    m.impl("backward", c10::kCUDA, &backward);
    m.impl("mma_probe_matmul", c10::kCUDA, &swa_mma_probe_matmul_cuda);
}

}  // namespace swa_binding
