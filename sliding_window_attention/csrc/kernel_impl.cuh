#pragma once
// The whole kernel implementation: device helpers, kernels, and the dtype-templated
// host dispatchers swa_forward_typed / swa_backward_typed. Included by the per-dtype
// instantiation units (kernel_{fwd,bwd}_{f32,f64,f16,bf16}.cu) and by kernel.cu, which
// holds the runtime dtype dispatch. Split this way so the heavy fp16/bf16 tensor-core
// instantiations compile in parallel instead of in one translation unit.
//
// MAP (in file order):
//   window geometry      compute_neighbor_ranges (the ONE neighbour-set definition;
//                        dK/dV reuse it on key coordinates via window symmetry),
//                        walk_begin / SWA_WALK_NEXT, resolve_kernel_arm (rank 1-6
//                        compile-time walk, 7/8 generic)
//   scalar forward       forward_kernel_fused (thread per query, any head_dim <= 256),
//                        forward_kernel_grouped (GROUP lanes per query, head_dim a
//                        power of two 8..256)
//   register queries     forward_kernel_registers_split + merge_register_splits_kernel
//                        (split-KV over all keys, exact log-sum-exp merge)
//   swa_forward_typed    path choice, then launch: tensor cores (kernel_mma.cuh,
//                        see swa_use_mma) > grouped > thread-per-query; register
//                        queries take the split kernels (the thread-per-query
//                        kernel handles them itself)
//   scalar backward      backward_dot_do_o_kernel (D = rowsum(dO*O)),
//                        backward_dq_kernel(_grouped), backward_dkv_kernel(_grouped)
//   register-token grads backward_dq_registers_split_kernel + merge_register_dq_kernel,
//                        backward_dkv_registers_kernel(_grouped), merge_register_dkv_kernel
//                        (sums the fused partials)
//   swa_backward_typed   same path choice as the forward (the two must agree), plus
//                        the register-gradient fusions into the tensor-core dQ / dK/dV
//                        kernels (fuse_reg_dkv, fuse_reg_dq)
// fp32/fp64 inputs always take the scalar kernels; they serve as correctness
// references and are not tuned.
//
// Slim per-operator ATen headers instead of <torch/extension.h>: this file is compiled
// by many units, once per GPU architecture, and the full torch headers dominate parse time.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/zeros.h>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        TORCH_CHECK(err == cudaSuccess, "CUDA error: ", cudaGetErrorString(err)); \
    } while (0)

// Atomic accumulate into an acc_t (fp32/fp64) buffer. grad_k/grad_v of a register
// key are accumulated over every query; doing that in half/bf16 memory would lose
// precision (see swa_acc), so those buffers are acc_t and narrowed once at the end.
#define ATOMIC_ADD_ACC(ptr, val) \
    do { \
        if (std::is_same<acc_t, double>::value) { \
            atomicAdd_double((double*)(ptr), (double)(val)); \
        } else { \
            atomicAdd((float*)(ptr), (float)(val)); \
        } \
    } while(0)

#define ATOMIC_ADD(ptr, val) \
    do { \
        if (std::is_same<scalar_t, float>::value) { \
            atomicAdd((float*)(ptr), (float)(val)); \
        } else if (std::is_same<scalar_t, double>::value) { \
            atomicAdd_double((double*)(ptr), (double)(val)); \
        } else if (std::is_same<scalar_t, c10::Half>::value) { \
            atomicAdd_half((__half*)(ptr), __float2half((float)(val))); \
        } else if (std::is_same<scalar_t, c10::BFloat16>::value) { \
            atomicAdd_bf16((__nv_bfloat16*)(ptr), __float2bfloat16((float)(val))); \
        } \
    } while(0)

// ============================================================================
// Atomic operations for different precisions
// ============================================================================

__device__ inline double atomicAdd_double(double* address, double val) {
#if __CUDA_ARCH__ >= 600
    return atomicAdd(address, val);
#else
    unsigned long long int* address_as_ull = (unsigned long long int*)address;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

__device__ inline void atomicAdd_half(__half* address, __half val) {
    unsigned int *base_address = (unsigned int *)((size_t)address & ~2);
    unsigned int old = *base_address;
    unsigned int assumed;

    do {
        assumed = old;
        __half2 old_val = *(__half2*)&old;
        __half2 new_val;

        if ((size_t)address & 2) {
            new_val = __halves2half2(old_val.x, __hadd(old_val.y, val));
        } else {
            new_val = __halves2half2(__hadd(old_val.x, val), old_val.y);
        }

        old = atomicCAS(base_address, assumed, *((unsigned int*)&new_val));
    } while (assumed != old);
}

// Same unaligned-pointer CAS trick as atomicAdd_half above. bf16 packed arithmetic
// intrinsics are sm_80+ only, so add in float and convert back (works on sm_75).
__device__ inline void atomicAdd_bf16(__nv_bfloat16* address, __nv_bfloat16 val) {
    unsigned int *base_address = (unsigned int *)((size_t)address & ~2);
    unsigned int old = *base_address;
    unsigned int assumed;
    float val_f = __bfloat162float(val);

    do {
        assumed = old;
        __nv_bfloat16* old_halves = (__nv_bfloat16*)&assumed;
        unsigned int new_bits;
        __nv_bfloat16* new_halves = (__nv_bfloat16*)&new_bits;

        if ((size_t)address & 2) {
            new_halves[0] = old_halves[0];
            new_halves[1] = __float2bfloat16(__bfloat162float(old_halves[1]) + val_f);
        } else {
            new_halves[0] = __float2bfloat16(__bfloat162float(old_halves[0]) + val_f);
            new_halves[1] = old_halves[1];
        }

        old = atomicCAS(base_address, assumed, new_bits);
    } while (assumed != old);
}

// Forward keys per chunk = 8 * SWA_FWD_NKT, for the register forward kernel (used by
// its smem sizing and its launch). Must be even; 2 is the only measured-best value.
#ifndef SWA_FWD_NKT
#define SWA_FWD_NKT 2
#endif

// ============================================================================
// Kernel arm selection: names the consequence of num_spatial_dims for dispatch, so
// forward and backward derive it the same way and cannot disagree. Each launch macro
// (forward, dQ, dKV) additionally keeps its own head_dim eligibility guard.
//
// Numeric values are pinned (not just declaration order); a collision would
// silently misroute dispatch.
//
// Ranks 1-6 use the STATIC_DIMS specializations in kernel_mma.cuh; ranks 7/8 take
// kGeneric.
enum class SwaKernelArm {
    kGeneric = 0,  // unspecialized N-D neighbor walk: ranks 7/8.
    kRank2 = 1,    // kernel_mma.cuh STATIC_DIMS=2 walk.
    kRank3 = 2,    // kernel_mma.cuh STATIC_DIMS=3 walk.
    kRank4 = 3,    // kernel_mma.cuh STATIC_DIMS=4 walk.
    kRank1 = 4,    // kernel_mma.cuh STATIC_DIMS=1 walk. 1D sequences
                   // (spatial_dims=None) resolve to num_spatial_dims=1.
    kRank5 = 5,    // kernel_mma.cuh STATIC_DIMS=5 walk.
    kRank6 = 6,    // kernel_mma.cuh STATIC_DIMS=6 walk.
};

__host__ __device__ inline SwaKernelArm resolve_kernel_arm(int num_spatial_dims) {
    if (num_spatial_dims == 1) return SwaKernelArm::kRank1;
    if (num_spatial_dims == 2) return SwaKernelArm::kRank2;
    if (num_spatial_dims == 3) return SwaKernelArm::kRank3;
    if (num_spatial_dims == 4) return SwaKernelArm::kRank4;
    if (num_spatial_dims == 5) return SwaKernelArm::kRank5;
    if (num_spatial_dims == 6) return SwaKernelArm::kRank6;
    return SwaKernelArm::kGeneric;
}

// ============================================================================
// Coordinate conversion utilities
// ============================================================================

__device__ inline void linear_to_coords(int linear_idx, const int* dims, int num_dims, int* coords) {
    for (int i = num_dims - 1; i >= 0; i--) {
        coords[i] = linear_idx % dims[i];
        linear_idx /= dims[i];
    }
}

// ============================================================================
// Per-axis window ranges, clamped to the grid. Works for any N-D. Callers walk the
// box themselves (walk_begin / walk_next) and compute attention inline, so there
// is no neighbor buffer and no cap on the window size.
// ============================================================================

template <int STATIC_DIMS = 0>
__device__ inline int compute_neighbor_ranges(
    const int* query_coords, const int* spatial_dims, int num_spatial_dims,
    int window_size, int* ranges, int* range_starts) {

    int total_neighbors = 1;
    const int dims = STATIC_DIMS ? STATIC_DIMS : num_spatial_dims;
    for (int d = 0; d < dims; d++) {
        int start = max(0, query_coords[d] - window_size);
        int end = min(spatial_dims[d], query_coords[d] + window_size + 1);
        range_starts[d] = start;
        ranges[d] = end - start;
        total_neighbors *= ranges[d];
    }
    return total_neighbors;
}

// ============================================================================
// Neighbor walk (odometer)
//
// The enumeration is an odometer over the per-axis window ranges, advanced
// incrementally alongside the running linear key index: the common step is
// "increment the last axis, add its stride", with no division. Decoding a flat
// neighbor index instead costs a runtime `%` and `/` per axis per neighbor, which
// is slow (integer division is emulated). Carries are rare and amortize to O(1).
// ============================================================================

template <int STATIC_DIMS = 0>
__device__ inline void compute_strides(const int* dims, int num_dims, int* strides) {
    int s = 1;
    const int count = STATIC_DIMS ? STATIC_DIMS : num_dims;
    for (int d = count - 1; d >= 0; --d) {
        strides[d] = s;
        s *= dims[d];
    }
}

// Start the walk at the low corner of the window box. Returns the linear key
// index of the first neighbor.
template <int STATIC_DIMS = 0>
__device__ inline int walk_begin(
    const int* range_starts, const int* strides, int num_dims, int* offsets) {

    int linear = 0;
    const int dims = STATIC_DIMS ? STATIC_DIMS : num_dims;
    for (int d = 0; d < dims; ++d) {
        offsets[d] = 0;
        linear += range_starts[d] * strides[d];
    }
    return linear;
}

// Carry path of the walk: the innermost axis has just wrapped, so undo its
// contribution and ripple into the outer axes. Runs once every ranges[last] steps.
template <int STATIC_DIMS = 0>
__device__ inline int walk_carry(
    int linear, const int* ranges, const int* strides, int* offsets,
    int num_dims, int range_last) {

    linear -= range_last;                 // strides[num_dims-1] is always 1
    const int dims = STATIC_DIMS ? STATIC_DIMS : num_dims;
    for (int d = dims - 2; d >= 0; --d) {
        ++offsets[d];
        linear += strides[d];
        if (offsets[d] < ranges[d]) return linear;
        linear -= ranges[d] * strides[d];
        offsets[d] = 0;
    }
    return linear;                        // wrapped past the end; the caller
}                                         // stops via its own counter

// Advance one step of the neighbor walk.
//
// The innermost axis is kept in registers (`linear`, `off_last`, `range_last`);
// the offsets[]/ranges[]/strides[] arrays are indexed by a runtime `d` and live in
// local memory. Since strides[num_dims-1] == 1, the common step is
// "++offset, ++linear, compare" with no memory traffic.
//
// A macro, not a function, so `linear`/`off_last` stay in the caller's
// registers instead of having their addresses taken.
#define SWA_WALK_NEXT_RANK(rank, linear, off_last, range_last, ranges, strides, offsets, num_dims) \
    do {                                                                       \
        ++(off_last);                                                          \
        ++(linear);                                                            \
        if ((off_last) >= (range_last)) {                                      \
            (linear) = walk_carry<rank>((linear), (ranges), (strides), (offsets), \
                                        (num_dims), (range_last));              \
            (off_last) = 0;                                                    \
        }                                                                      \
    } while (0)

#define SWA_WALK_NEXT(linear, off_last, range_last, ranges, strides, offsets, num_dims) \
    SWA_WALK_NEXT_RANK(0, linear, off_last, range_last, ranges, strides, offsets, num_dims)

// The arrays above are indexed by a runtime `d`, so ptxas puts them in local
// memory. This general walk is kept rank-agnostic on purpose; unrolling it to a
// compile-time 8 axes costs too many registers. The tensor-core path has fixed-rank
// specializations instead (STATIC_DIMS in kernel_mma.cuh).

// ============================================================================
// Row addressing, layout-agnostic.
//
// head_dim is contiguous in both supported layouts; only the distance between
// consecutive sequence positions differs:
//
//     [batch, heads, seq, head_dim]   head_stride = seq*hd   row_stride = hd
//     [batch, seq, heads, head_dim]   head_stride = hd       row_stride = heads*hd
//
// and the batch stride is seq*heads*hd in both. Passing the two strides lets one
// kernel read the caller's [batch, seq, heads, head_dim] tensors without transposes;
// every load is still `head_dim` contiguous elements.
//
// Deliberately ONE formula rather than a layout enum: a second addressing path is
// a second place for forward and backward to disagree about where a row lives.
__device__ __forceinline__ size_t swa_row_base(
    int batch_head_idx, int heads, int seq_len, int head_dim, int head_stride) {
    const int b = batch_head_idx / heads;
    const int h = batch_head_idx - b * heads;
    return (size_t)b * (size_t)seq_len * heads * head_dim
         + (size_t)h * (size_t)head_stride;
}

// Element offset of sequence position `s` within a (batch, head) slice.
#define SWA_ROW(base, stride, s) ((base) + (size_t)(s) * (size_t)(stride))

// ============================================================================

// Online-softmax rescale factors for one new score, using ONE exponential.
//
// m_new = max(m_prev, score), so one of (m_prev - m_new) and (score - m_new) is
// zero; compute only the non-trivial exponential and select.
// The first iteration (m_prev == -INFINITY) gives alpha=0, beta=1.
#define SWA_SOFTMAX_RESCALE(acc_t, m_state, score, out_alpha, out_beta)        \
    acc_t out_alpha, out_beta;                                                 \
    {                                                                          \
        const acc_t _mprev = (m_state);                                        \
        const bool _keep = (_mprev >= (score));                                \
        (m_state) = _keep ? _mprev : (score);                                  \
        const acc_t _e = exp(_keep ? ((score) - _mprev) : (_mprev - (score))); \
        out_alpha = _keep ? static_cast<acc_t>(1.0) : _e;                      \
        out_beta  = _keep ? _e : static_cast<acc_t>(1.0);                      \
    }

// The online-softmax state (m_i, l_i, the output accumulator, and the gradient
// accumulators in backward) is kept in THIS type, never in scalar_t.
//
// Those are running sums over the whole key set (every token, for a register
// query). In bf16, once l_i reaches ~1e3 a term below ~4 is swamped
// (`1000 + 0.5 == 1000`) and the sum silently stalls. As in FlashAttention:
// accumulate in fp32, narrow only on the final store.
template <typename scalar_t>
struct swa_acc {
    using type = typename std::conditional<
        std::is_same<scalar_t, double>::value, double, float>::type;
};

// ---------------------------------------------------------------------------
// grad_k / grad_v destination, fp32 accumulator OR narrowed.
//
// The fp32 buffer is only needed when REGISTER keys accumulate into it with
// ATOMIC_ADD_ACC across every query. Sequence keys are key-parallel and store
// each element once, so without register keys the caller allocates in scalar_t
// and skips the narrowing pass.
//
// Exactly one pointer is non-null. A runtime branch (uniform, once per key) rather
// than a template parameter, to avoid doubling the dkv kernel instantiations.
// ---------------------------------------------------------------------------
template <typename scalar_t>
struct swa_grad_dst {
    using acc_t = typename swa_acc<scalar_t>::type;
    acc_t* __restrict__ acc;      // fp32 buffer, when register keys need atomics
    scalar_t* __restrict__ nar;   // scalar_t buffer, when they do not

    // Takes acc_t, NOT float: for double inputs acc_t is double, and a float
    // parameter would truncate fp64 gradients.
    __device__ __forceinline__ void store(size_t i, acc_t x) const {
        if (nar) nar[i] = static_cast<scalar_t>(x);
        else     acc[i] = x;
    }

    // Stores two ADJACENT values (i, i+1) as one aligned transaction; nvcc does
    // not merge two store() calls by itself. Only called from
    // backward_dkv_kernel_mma_reg (scalar_t is half/bf16, acc_t is float); the
    // static_asserts make any other use a compile error.
    __device__ __forceinline__ void store2(size_t i, acc_t x0, acc_t x1) const {
        if (nar) {
            static_assert(sizeof(scalar_t) * 2 == sizeof(uint32_t),
                          "store2's nar path assumes scalar_t is 2 bytes (half/bf16)");
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = static_cast<scalar_t>(x0);
            pk.h2[1] = static_cast<scalar_t>(x1);
            *reinterpret_cast<uint32_t*>(nar + i) = pk.u;
        } else {
            static_assert(sizeof(acc_t) == sizeof(float2) / 2,
                          "store2's acc path assumes acc_t == float");
            *reinterpret_cast<float2*>(acc + i) = make_float2(x0, x1);
        }
    }
};

// ---------------------------------------------------------------------------
// Online-softmax running (m, l) state: the adjacent pair is stored/loaded as one
// vector access (nvcc does not merge the two scalar accesses). L is always acc_t.
// ---------------------------------------------------------------------------
template <typename acc_t>
__device__ __forceinline__ void swa_l_store2(acc_t* __restrict__ l, size_t i, acc_t x0, acc_t x1) {
    static_assert(std::is_same<acc_t, float>::value || std::is_same<acc_t, double>::value,
                  "swa_l_store2 assumes acc_t is float or double (see swa_acc)");
    using vec2_t = typename std::conditional<std::is_same<acc_t, float>::value, float2, double2>::type;
    vec2_t v; v.x = x0; v.y = x1;
    *reinterpret_cast<vec2_t*>(l + i) = v;
}

template <typename acc_t>
__device__ __forceinline__ void swa_l_load2(const acc_t* __restrict__ l, size_t i, acc_t& x0, acc_t& x1) {
    static_assert(std::is_same<acc_t, float>::value || std::is_same<acc_t, double>::value,
                  "swa_l_load2 assumes acc_t is float or double (see swa_acc)");
    using vec2_t = typename std::conditional<std::is_same<acc_t, float>::value, float2, double2>::type;
    vec2_t v = *reinterpret_cast<const vec2_t*>(l + i);
    x0 = v.x; x1 = v.y;
}

// A PER_LANE-wide bundle of scalar_t, aligned so a lane's whole slice of the
// head vector is ONE load instead of PER_LANE of them. nvcc does not widen the
// contiguous per-lane loads by itself; only an explicitly aligned load does.
//
// alignas is min(16, sizeof(scalar_t) * N): 16 bytes is the widest single load.
//
// Alignment is guaranteed: every pointer comes from a fresh .contiguous() or
// at::zeros() allocation, head_dim is one of {8,16,32,64,128,256} and
// off = lane * PER_LANE, so the byte offset is a multiple of the bundle size.
//
// operator[] lets the arithmetic macros index a bundle like a raw pointer. It
// returns by value and is __forceinline__ so the bundle stays in registers;
// taking its address would demote it to local memory.
template <typename scalar_t, int N>
struct alignas((sizeof(scalar_t) * N < 16) ? sizeof(scalar_t) * N : 16) swa_vec {
    scalar_t v[N];
    __device__ __forceinline__ scalar_t operator[](int i) const { return v[i]; }
};

// Read/write a lane's slice as one aligned bundle. `vec_t` is declared by the
// grouped kernels' preamble.
#define SWA_VEC_LD(p) (*reinterpret_cast<const vec_t*>(p))
#define SWA_VEC_ST(p, bundle) (*reinterpret_cast<vec_t*>(p) = (bundle))

// Boilerplate shared by every grouped kernel (forward, the register split-KV
// kernels, and all three backward kernels): lane/group indices
// and the group-local shuffle mask. Masked to the group, not the warp, because
// the grid's last warp can be partly exited - see forward_kernel_grouped.
#define SWA_G_PREAMBLE()                                                       \
    using red_t = typename std::conditional<                                   \
        std::is_same<scalar_t, double>::value, double, float>::type;           \
    using acc_t = typename swa_acc<scalar_t>::type;                            \
    using vec_t = swa_vec<scalar_t, PER_LANE>;                                 \
    constexpr unsigned _gbits = (GROUP >= 32) ? 0xffffffffu : ((1u << GROUP) - 1u); \
    const unsigned _liw = threadIdx.x & 31u;                                   \
    const unsigned group_mask = _gbits << (_liw - _liw % GROUP);               \
    const acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim))

// ============================================================================
// Forward kernel
// ============================================================================

// MAX_HEAD_DIM is a COMPILE-TIME bound on head_dim (the dispatcher picks the
// smallest instantiation that fits). With a compile-time size and fully unrolled
// loops, output_accumulator lives in registers; a runtime-bounded array would be
// placed in local memory.
template <typename scalar_t, int MAX_HEAD_DIM>
__global__ void forward_kernel_fused(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {

    int total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (total_thread_id >= batch_size * heads * seq_len) return;

    int batch_head_idx = total_thread_id / seq_len;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int query_idx = total_thread_id % seq_len;

    // Loop-invariant across every key.
    using acc_t = typename swa_acc<scalar_t>::type;

    const acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));

    const scalar_t* q_i = q_ptr + SWA_ROW(row_base, row_stride, query_idx);

    // Online softmax state - acc_t, never scalar_t. See swa_acc above.
    acc_t m_i = -INFINITY;
    acc_t l_i = 0.0;
    acc_t output_accumulator[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) output_accumulator[d] = 0.0;
    }

    if (query_idx < num_registers) {
        // Register tokens attend to ALL keys
        for (int key_idx = 0; key_idx < seq_len; ++key_idx) {
            const scalar_t* k_j = k_ptr + SWA_ROW(row_base, row_stride, key_idx);
            const scalar_t* v_j = v_ptr + SWA_ROW(row_base, row_stride, key_idx);

            acc_t score = 0.0;
            for (int d = 0; d < head_dim; ++d)
                score += static_cast<acc_t>(q_i[d]) * static_cast<acc_t>(k_j[d]);
            score *= scale;

            SWA_SOFTMAX_RESCALE(acc_t, m_i, score, alpha, beta)

            l_i = alpha * l_i + beta;
            #pragma unroll
            for (int d = 0; d < MAX_HEAD_DIM; ++d) {
                if (d < head_dim) {
                    output_accumulator[d] =
                        alpha * output_accumulator[d] + beta * static_cast<acc_t>(v_j[d]);
                }
            }
        }
    } else {
        // Sequence tokens attend to registers + spatial window neighbors
        // Phase 1: Attend to all register tokens
        for (int key_idx = 0; key_idx < num_registers; ++key_idx) {
            const scalar_t* k_j = k_ptr + SWA_ROW(row_base, row_stride, key_idx);
            const scalar_t* v_j = v_ptr + SWA_ROW(row_base, row_stride, key_idx);

            acc_t score = 0.0;
            for (int d = 0; d < head_dim; ++d)
                score += static_cast<acc_t>(q_i[d]) * static_cast<acc_t>(k_j[d]);
            score *= scale;

            SWA_SOFTMAX_RESCALE(acc_t, m_i, score, alpha, beta)

            l_i = alpha * l_i + beta;
            #pragma unroll
            for (int d = 0; d < MAX_HEAD_DIM; ++d) {
                if (d < head_dim) {
                    output_accumulator[d] =
                        alpha * output_accumulator[d] + beta * static_cast<acc_t>(v_j[d]);
                }
            }
        }

        // Phase 2: Attend to spatial window neighbors (universal N-D approach)
        if (num_spatial_dims > 0) {
            int seq_query_idx = query_idx - num_registers;
            int query_coords[8];
            linear_to_coords(seq_query_idx, spatial_dims, num_spatial_dims, query_coords);

            int ranges[8], range_starts[8], strides[8], offsets[8];
            int total_neighbors = compute_neighbor_ranges(query_coords, spatial_dims, num_spatial_dims,
                                                          window_size, ranges, range_starts);
            compute_strides(spatial_dims, num_spatial_dims, strides);

            // Compute attention for all neighbors, inline (no intermediate
            // buffer, so no cap on how many there can be). The walk is an
            // odometer, so `seq_key_idx` is advanced incrementally rather than
            // decoded from a flat index - see walk_next. No bounds check is
            // needed on key_idx: compute_neighbor_ranges already clamps every
            // axis to [0, spatial_dims[d]).
            int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
            int off_last = 0;
            const int range_last = ranges[num_spatial_dims - 1];
            for (int idx = 0; idx < total_neighbors; ++idx) {
                int key_idx = num_registers + seq_key_idx;

                const scalar_t* k_j = k_ptr + SWA_ROW(row_base, row_stride, key_idx);
                const scalar_t* v_j = v_ptr + SWA_ROW(row_base, row_stride, key_idx);

                acc_t score = 0.0;
                for (int d = 0; d < head_dim; ++d)
                    score += static_cast<acc_t>(q_i[d]) * static_cast<acc_t>(k_j[d]);
                score *= scale;

                SWA_SOFTMAX_RESCALE(acc_t, m_i, score, alpha, beta)

                l_i = alpha * l_i + beta;
                #pragma unroll
                for (int d = 0; d < MAX_HEAD_DIM; ++d) {
                    if (d < head_dim) {
                        output_accumulator[d] =
                            alpha * output_accumulator[d] + beta * static_cast<acc_t>(v_j[d]);
                    }
                }
                SWA_WALK_NEXT(seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
    }

    // No re-validation: batch_head_idx and query_idx were bounded at kernel entry,
    // and head_dim is TORCH_CHECK'd in the dispatcher.
    scalar_t* output_i = output_ptr + SWA_ROW(row_base, row_stride, query_idx);

    if (l_i == 0.0 || isinf(m_i)) {
        for (int d = 0; d < head_dim; ++d) output_i[d] = 0.0;
        acc_t* l_i_ptr = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        swa_l_store2(l_i_ptr, (size_t)0, m_i, l_i);
        return;
    }

    // The single narrowing point: divide in acc_t, round once.
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim)
            output_i[d] = static_cast<scalar_t>(output_accumulator[d] / l_i);
    }

    acc_t* l_i_ptr = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    swa_l_store2(l_i_ptr, (size_t)0, m_i, l_i);
}

// ============================================================================
// Forward kernel, GROUP-PER-QUERY
// ============================================================================
//
// A GROUP of lanes cooperates on one query, lane l taking the contiguous slice
// [l*PER_LANE, (l+1)*PER_LANE) of the head vector. A group's loads then span one
// contiguous head_dim*sizeof(scalar_t) run (coalesced), q and the output
// accumulator fit in registers (PER_LANE elements each), and the score dot product
// is PER_LANE FMAs per lane plus log2(GROUP) shuffles.
//
// Every lane of a group runs the neighbor walk redundantly: identical indices, so
// no divergence and no per-neighbor broadcast. Affordable because the walk is an
// odometer.
//
// LANE SLICE POLICY: PER_LANE is held constant (SWA_LANE_SLICE) and GROUP is
// derived from head_dim, which caps register pressure at every head_dim.
//   larger GROUP  -> fewer registers, more shuffle steps, fewer queries per warp
//   smaller GROUP -> more registers, fewer shuffle steps, more queries per warp
// GROUP is clamped to 32 so a group never straddles a warp (the shuffle
// reduction depends on that) and to >= 1 for tiny head_dims.
#define SWA_LANE_SLICE 4

#define SWA_GROUP_FOR(hd)  ((hd) / SWA_LANE_SLICE > 32 ? 32 :                  \
                            ((hd) / SWA_LANE_SLICE < 1 ? 1 : (hd) / SWA_LANE_SLICE))
#define SWA_SLICE_FOR(hd)  ((hd) / SWA_GROUP_FOR(hd))

// Host-side twin of SWA_GROUP_FOR, for grid sizing.
static inline int swa_group_for(int head_dim) {
    int g = head_dim / SWA_LANE_SLICE;
    if (g > 32) g = 32;
    if (g < 1) g = 1;
    return g;
}

// head_dims the grouped kernels are instantiated for. Anything else falls back
// to the thread-per-query kernels.
static inline bool swa_use_grouped(int head_dim) {
    switch (head_dim) {
        case 8: case 16: case 32: case 64: case 128: case 256: return true;
        default: return false;
    }
}

#include "kernel_mma.cuh"

// ---------------------------------------------------------------------------
// Tensor-core path selection.
//
// Gated on the DEVICE's capability, not just on compile-time arch: below the
// minimum arch the kernel bodies compile away, so a launch there would silently
// write nothing. ldmatrix is sm_75; mma.m16n8k16 is sm_80.
// ---------------------------------------------------------------------------
// Current device's compute capability x100 (e.g. 860, 900), cached; 0 if the
// query fails.
static inline int swa_device_arch_x100() {
    // Cached on success only: a failed query (e.g. no context yet) is retried.
    static int arch = -1;
    if (arch < 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            arch = prop.major * 100 + prop.minor * 10;
        else
            return 0;
    }
    return arch;
}

static inline bool swa_device_supports_mma(bool need_bf16) {
    const int arch = swa_device_arch_x100();
    return need_bf16 ? (arch >= 800) : (arch >= 700);
}

// sm_80 for fp16 too: mma.m16n8k16 does not exist on Turing (see kernel_mma_ptx.cuh).
static inline bool swa_device_supports_mma_reg(bool need_bf16) {
    return swa_device_supports_mma(need_bf16) && swa_device_arch_x100() >= 800;
}

static inline bool swa_env_flag(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0';
}

// Integer tuning knob read from the environment, CLAMPED to [lo, hi]. Lets kernel
// variants be compared within one build. An out-of-range or unparseable value
// silently falls back to `dflt`.
static inline int swa_env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || (end && *end != '\0')) return dflt;
    if (parsed < lo || parsed > hi) return dflt;
    return static_cast<int>(parsed);
}

// Synchronizing after each launch is not needed for correctness (everything that
// follows is ordered on the same stream) and stalls until the whole device is
// idle. Opt-in via env for debugging: it turns an asynchronous fault into a
// synchronous one at the launch site. cudaGetLastError() always runs.
static inline bool swa_sync_after_launch() {
    static const bool on = swa_env_flag("SWA_SYNC_AFTER_LAUNCH");
    return on;
}

// Warps per block for the per-warp MMA kernels (all but the register forward,
// which sizes its own cooperative block).
//
// Shared memory is carved PER WARP and the warps of a block never cooperate, so
// the block size is a pure packing decision. Maximise warps per SM, not warps per
// block: e.g. at 12,672 B/warp and 100 KB of shared per SM, 3 warps/block gives
// 6 warps/SM but 2 warps/block gives 8.
static inline int swa_mma_warps_per_block(size_t per_warp) {
    if (per_warp == 0) return 1;
    static size_t smem_per_sm = 0;
    // The driver reserves this much shared memory per resident block (1 KB on
    // sm_80+); not counting it overestimated residency on the A6000 (100 KB/SM),
    // e.g. 3 x 33 KB blocks "fit" but only 2 x (33 + 1) KB do.
    static size_t smem_reserved = 0;
    if (smem_per_sm == 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            smem_per_sm = (size_t)prop.sharedMemPerMultiprocessor;
            smem_reserved = (size_t)prop.reservedSharedMemPerBlock;
        }
        if (smem_per_sm == 0) smem_per_sm = 48u * 1024u;
    }
    // No opt-in carveout is requested, so a block may not exceed 48 KB.
    const size_t per_block_cap = 48u * 1024u;
    int best = 1, best_warps_per_sm = 0;
    for (int w = 1; w <= 4; ++w) {
        const size_t need = per_warp * (size_t)w;
        if (need > per_block_cap) break;
        const int blocks = (int)(smem_per_sm / (need + smem_reserved));
        if (blocks < 1) break;
        const int warps = blocks * w;
        // >= so ties go to the LARGER block: same residency, fewer blocks to
        // schedule.
        if (warps >= best_warps_per_sm) { best_warps_per_sm = warps; best = w; }
    }
    return best;
}

// `reason` is filled in when the answer is false and SWA_FORCE_MMA is set, so
// a forced test fails loudly with the actual cause instead of quietly running
// the scalar kernel and passing.
static inline bool swa_use_mma(at::ScalarType dtype, int head_dim,
                               int num_spatial_dims, const std::vector<int>& spatial,
                               std::string* reason) {
    if (swa_env_flag("SWA_DISABLE_MMA")) { if (reason) *reason = "SWA_DISABLE_MMA set"; return false; }
    const bool is_half = (dtype == at::ScalarType::Half);
    const bool is_bf16 = (dtype == at::ScalarType::BFloat16);
    if (!is_half && !is_bf16) { if (reason) *reason = "dtype has no tensor-core path (need fp16/bf16)"; return false; }
    if (!swa_mma_head_dim_ok(head_dim)) { if (reason) *reason = "head_dim must be 16, 32, 64 or 128"; return false; }
    if (num_spatial_dims < 1) { if (reason) *reason = "no spatial dims"; return false; }
    // A last axis shorter than half a tile is mostly padding; the scalar path
    // is better there.
    if (spatial.back() < 8) { if (reason) *reason = "last spatial axis < 8"; return false; }
    if (!swa_device_supports_mma(is_bf16)) { if (reason) *reason = "device compute capability too low"; return false; }
    return true;
}

template <typename scalar_t, int PER_LANE, int GROUP>
__global__ void forward_kernel_grouped(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    if (group_id >= batch_size * heads * seq_len) return;

    const int lane = thread_id % GROUP;
    const int batch_head_idx = group_id / seq_len;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int query_idx = group_id % seq_len;
    const int off = lane * PER_LANE;   // this lane's slice of the head vector

    // Shuffles are masked to THIS GROUP only, not the whole warp: the early-return
    // above is uniform within a group but not across the warp, so a full mask would
    // be undefined behaviour on the grid's last, partly-exited warp.
    // (1u << 32) is undefined behaviour, so the GROUP == 32 case is spelled out.
    constexpr unsigned GROUP_BITS = (GROUP >= 32) ? 0xffffffffu : ((1u << GROUP) - 1u);
    const unsigned lane_in_warp = threadIdx.x & 31u;
    const unsigned group_mask = GROUP_BITS << (lane_in_warp - lane_in_warp % GROUP);

    // Reduce in fp32 even for fp16/bf16 inputs: __shfl_xor_sync has no
    // reduced-precision overload, and a head_dim-wide dot product accumulated
    // in half is needlessly lossy.
    using red_t = typename std::conditional<
        std::is_same<scalar_t, double>::value, double, float>::type;
    // Same width as red_t by construction; named separately because it governs
    // the seq_len-long softmax accumulation (see swa_acc).
    using acc_t = typename swa_acc<scalar_t>::type;

    const acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));

    // One aligned load for this lane's whole slice of q - see swa_vec.
    using vec_t = swa_vec<scalar_t, PER_LANE>;
    const scalar_t* q_i = q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;
    const vec_t q_reg = SWA_VEC_LD(q_i);
    acc_t acc[PER_LANE];
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) acc[t] = 0.0;

    acc_t m_i = -INFINITY;
    acc_t l_i = 0.0;

    // Macro rather than an inline helper: passing q_reg/acc to a function
    // takes their address, which makes ptxas demote them to local memory.
#define SWA_FWD_ONE_KEY(key_idx)                                               \
    {                                                                          \
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, (key_idx)) + off); \
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, (key_idx)) + off); \
        red_t _partial = 0;                                                    \
        _Pragma("unroll")                                                      \
        for (int _t = 0; _t < PER_LANE; ++_t)                                  \
            _partial += static_cast<red_t>(q_reg[_t]) * static_cast<red_t>(_k[_t]); \
        _Pragma("unroll")                                                      \
        for (int _m = GROUP / 2; _m > 0; _m >>= 1)                             \
            _partial += __shfl_xor_sync(group_mask, _partial, _m);             \
        acc_t _score = static_cast<acc_t>(_partial) * scale;                   \
        SWA_SOFTMAX_RESCALE(acc_t, m_i, _score, _alpha, _beta)                 \
        l_i = _alpha * l_i + _beta;                                            \
        _Pragma("unroll")                                                      \
        for (int _t = 0; _t < PER_LANE; ++_t)                                  \
            acc[_t] = _alpha * acc[_t] + _beta * static_cast<acc_t>(_v[_t]);   \
    }

    if (query_idx < num_registers) {
        // Register queries are NOT handled here: they attend every key, which is
        // spread across the GPU by the split-KV path (forward_kernel_registers_split
        // + merge). See swa_register_splits_target.
        return;
    } else {
        // Phase 1: all register keys.
        for (int key_idx = 0; key_idx < num_registers; ++key_idx) SWA_FWD_ONE_KEY(key_idx)

        // Phase 2: spatial window neighbors.
        if (num_spatial_dims > 0) {
            int seq_query_idx = query_idx - num_registers;
            int query_coords[8];
            linear_to_coords(seq_query_idx, spatial_dims, num_spatial_dims, query_coords);

            int ranges[8], range_starts[8], strides[8], offsets[8];
            int total_neighbors = compute_neighbor_ranges(query_coords, spatial_dims,
                                                          num_spatial_dims, window_size,
                                                          ranges, range_starts);
            compute_strides(spatial_dims, num_spatial_dims, strides);

            int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
            int off_last = 0;
            const int range_last = ranges[num_spatial_dims - 1];
            for (int idx = 0; idx < total_neighbors; ++idx) {
                int key_idx = num_registers + seq_key_idx;
                SWA_FWD_ONE_KEY(key_idx)
                SWA_WALK_NEXT(seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
    }
#undef SWA_FWD_ONE_KEY

    scalar_t* output_i = output_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;
    const bool degenerate = (l_i == 0.0 || isinf(m_i));
    vec_t out_bundle;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) {
        out_bundle.v[t] = degenerate ? static_cast<scalar_t>(0.0)
                                     : static_cast<scalar_t>(acc[t] / l_i);
    }
    SWA_VEC_ST(output_i, out_bundle);

    // m_i and l_i are identical across the group (the score is reduced over
    // all lanes before the softmax update), so one lane writes them.
    if (lane == 0) {
        acc_t* l_i_ptr = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        swa_l_store2(l_i_ptr, (size_t)0, m_i, l_i);
    }
}

// ============================================================================
// Register queries: split-KV, then merge (as in Flash-Decoding).
//
// A register query attends every key, but only batch*heads*num_registers groups
// do that work, which would serialise it on a few warps. So the key range is cut
// into `num_splits` chunks, one group each. Every chunk runs the online softmax
// over its slice and writes an UNNORMALISED partial accumulator plus its (m, l);
// the merge kernel combines them exactly with the log-sum-exp identity
//
//     m   = max_s m_s
//     l   = sum_s l_s * exp(m_s - m)
//     out = sum_s acc_s * exp(m_s - m) / l
// ============================================================================

// Chosen so the split path fills a large GPU without shrinking chunks into
// launch-overhead territory. MIN_CHUNK keeps num_splits at 1 for short sequences.
// TARGET/MAX are sized for the largest GPUs: at 128 splits the forward and
// register-dQ splits left a 132-SM sm_90 part at ~12% occupancy.
#ifndef SWA_REGISTER_SPLIT_TARGET_GROUPS
#define SWA_REGISTER_SPLIT_TARGET_GROUPS 65536
#endif
#ifndef SWA_REGISTER_SPLIT_MIN_CHUNK
#define SWA_REGISTER_SPLIT_MIN_CHUNK     256
#endif
#ifndef SWA_REGISTER_SPLIT_MAX
#define SWA_REGISTER_SPLIT_MAX           1024
#endif
// The register dK/dV kernel accumulates every split into the SAME num_registers rows
// per head with atomicAdd, so more splits serialise on those addresses (1024 instead
// of 128 splits: ~+18% bwd, +24% step at 262k tokens). Hence its own, lower target
// and cap.
#ifndef SWA_DKV_REG_SPLIT_TARGET
#define SWA_DKV_REG_SPLIT_TARGET         8192
#endif
#ifndef SWA_DKV_REG_SPLIT_MAX
#define SWA_DKV_REG_SPLIT_MAX            128
#endif
// Register dK/dV fused into the TPxTL dQ kernel (see backward_dq_kernel_mma_reg_tp):
// spatial queries' contributions go to SWA_REG_DKV_SLOTS fp32 partial buffers per
// head (atomics, contention / SLOTS), summed by merge_register_dkv_kernel; the
// grouped register kernel then only covers the register queries.
// Register-QUERY dQ fused into the dKV kernel's phase 1 (see backward_dkv_kernel_mma_reg)
// uses the same slot count; the register dQ split kernel then only covers the
// register keys.
#ifndef SWA_REG_DKV_SLOTS
#define SWA_REG_DKV_SLOTS 32
#endif

// Number of key (or query) chunks a register-token split kernel cuts the sequence
// into: enough groups to reach `target_groups`, but no chunk shorter than
// SWA_REGISTER_SPLIT_MIN_CHUNK and at most `max_splits` chunks.
static inline int swa_register_splits_target(
        int64_t base_groups, int seq_len,
        int target_groups = SWA_REGISTER_SPLIT_TARGET_GROUPS,
        int max_splits = SWA_REGISTER_SPLIT_MAX) {
    if (base_groups <= 0) return 1;
    int64_t want = (target_groups + base_groups - 1) / base_groups;
    int64_t cap  = seq_len / SWA_REGISTER_SPLIT_MIN_CHUNK;
    if (cap < 1) cap = 1;
    if (want > cap) want = cap;
    if (want > max_splits) want = max_splits;
    if (want < 1) want = 1;
    return static_cast<int>(want);
}

// REGISTER-QUERY TILE for the forward split: one group computes RT register
// queries against its key chunk, so each key's K/V is read once per tile instead of
// once per register query, and the RT softmax chains give the serial key loop RT
// independent dependency chains. Partial rows are per register query:
// row = (bh * num_registers + rq) * num_splits + split.
#ifndef SWA_REG_FWD_RT
#define SWA_REG_FWD_RT 4
#endif

template <typename scalar_t, int PER_LANE, int GROUP, int RT = SWA_REG_FWD_RT>
__global__ void forward_kernel_registers_split(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ partial_out,
    typename swa_acc<scalar_t>::type* __restrict__ partial_ml,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits) {

    SWA_G_PREAMBLE();

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    const int rtiles = (num_registers + RT - 1) / RT;
    const int64_t total_groups =
        static_cast<int64_t>(batch_size) * heads * rtiles * num_splits;
    if (group_id >= total_groups) return;

    const int lane = thread_id % GROUP;
    const int off = lane * PER_LANE;

    // group_id = (tslot * num_splits) + split_idx, tslot = batch_head * rtiles + rtile
    const int split_idx = group_id % num_splits;
    const int tslot = group_id / num_splits;
    const int q0 = (tslot % rtiles) * RT;             // register queries are tokens [0, nreg)
    const int nr = min(RT, num_registers - q0);
    const int batch_head_idx = tslot / rtiles;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int key_begin = split_idx * chunk;
    int key_end = key_begin + chunk;
    if (key_end > seq_len) key_end = seq_len;

    vec_t q_reg[RT];
    acc_t acc[RT][PER_LANE];
    acc_t m_i[RT], l_i[RT];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        // Past num_registers: re-read the tile's first query; never stored.
        const int qj = q0 + (j < nr ? j : 0);
        q_reg[j] = SWA_VEC_LD(q_ptr + SWA_ROW(row_base, row_stride, qj) + off);
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) acc[j][t] = 0.0;
        m_i[j] = -INFINITY;
        l_i[j] = 0.0;
    }

    // Identical body to SWA_FWD_ONE_KEY (per register query of the tile);
    // duplicated because that macro is #undef'd at the end of
    // forward_kernel_grouped and depends on its locals.
    for (int key_idx = key_begin; key_idx < key_end; ++key_idx) {
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        red_t _partial[RT];
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            _partial[j] = 0;
            #pragma unroll
            for (int _t = 0; _t < PER_LANE; ++_t)
                _partial[j] += static_cast<red_t>(q_reg[j][_t]) * static_cast<red_t>(_k[_t]);
        }
        #pragma unroll
        for (int _m = GROUP / 2; _m > 0; _m >>= 1)
            #pragma unroll
            for (int j = 0; j < RT; ++j)
                _partial[j] += __shfl_xor_sync(group_mask, _partial[j], _m, GROUP);
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            acc_t _score = static_cast<acc_t>(_partial[j]) * scale;
            SWA_SOFTMAX_RESCALE(acc_t, m_i[j], _score, _alpha, _beta)
            l_i[j] = _alpha * l_i[j] + _beta;
            #pragma unroll
            for (int _t = 0; _t < PER_LANE; ++_t)
                acc[j][_t] = _alpha * acc[j][_t] + _beta * static_cast<acc_t>(_v[_t]);
        }
    }

    // UNNORMALISED - the merge divides once, after combining every split.
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        if (j >= nr) break;
        const int64_t prow = (static_cast<int64_t>(batch_head_idx) * num_registers + q0 + j)
                             * num_splits + split_idx;
        acc_t* po = partial_out + prow * head_dim + off;
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) po[t] = acc[j][t];
        if (lane == 0) {
            acc_t* pml = partial_ml + prow * 2;
            pml[0] = m_i[j];
            pml[1] = l_i[j];
        }
    }
}

// One block per register query, with the splits spread over the block (one
// thread per head dim looping serially over every split was latency-bound:
// 129 us for 256 splits on sm_90). Threads = SWA_MERGE_THREADS, split into
// G = threads / D groups of D head-dim lanes (D = min(head_dim, threads));
// group g sums splits g, g + G, ...; the groups are then reduced in shared memory.
#define SWA_MERGE_THREADS 256
template <typename scalar_t>
__global__ void __launch_bounds__(SWA_MERGE_THREADS) merge_register_splits_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ partial_out,
    const typename swa_acc<scalar_t>::type* __restrict__ partial_ml,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits) {

    using acc_t = typename swa_acc<scalar_t>::type;
    constexpr int T = SWA_MERGE_THREADS;
    __shared__ acc_t red[T];

    const int slot = blockIdx.x;                       // batch_head * nreg + rq
    if (slot >= batch_size * heads * num_registers) return;   // uniform per block
    const int tid = threadIdx.x;
    const int query_idx = slot % num_registers;
    const int batch_head_idx = slot / num_registers;
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int64_t base = static_cast<int64_t>(slot) * num_splits;

    // 1. m = max over non-empty splits (block reduction).
    acc_t m_loc = -INFINITY;
    for (int s = tid; s < num_splits; s += T) {
        const acc_t ms = partial_ml[(base + s) * 2];
        const acc_t ls = partial_ml[(base + s) * 2 + 1];
        if (ls > 0.0 && ms > m_loc) m_loc = ms;
    }
    red[tid] = m_loc;
    __syncthreads();
    for (int w = T / 2; w > 0; w >>= 1) {
        if (tid < w && red[tid + w] > red[tid]) red[tid] = red[tid + w];
        __syncthreads();
    }
    const acc_t m = red[0];
    __syncthreads();
    const bool empty = isinf(m);

    // 2. l = sum_s l_s * exp(m_s - m).
    acc_t l_loc = 0.0;
    if (!empty) {
        for (int s = tid; s < num_splits; s += T) {
            const acc_t ls = partial_ml[(base + s) * 2 + 1];
            if (ls > 0.0) l_loc += ls * exp(partial_ml[(base + s) * 2] - m);
        }
    }
    red[tid] = l_loc;
    __syncthreads();
    for (int w = T / 2; w > 0; w >>= 1) {
        if (tid < w) red[tid] += red[tid + w];
        __syncthreads();
    }
    const acc_t l = red[0];
    __syncthreads();
    const bool degenerate = (l == 0.0 || empty);

    // 3. out[d] = sum_s acc_s[d] * exp(m_s - m) / l, D lanes x G split groups.
    const int D = head_dim < T ? head_dim : T;
    const int G = T / D;
    const int dl = tid % D, g = tid / D;
    for (int d0 = 0; d0 < head_dim; d0 += D) {
        const int d = d0 + dl;
        acc_t tot = 0.0;
        if (!empty && g < G && d < head_dim) {
            for (int s = g; s < num_splits; s += G) {
                const acc_t ls = partial_ml[(base + s) * 2 + 1];
                if (ls <= 0.0) continue;               // empty or all -inf split
                tot += partial_out[(base + s) * head_dim + d]
                     * exp(partial_ml[(base + s) * 2] - m);
            }
        }
        red[tid] = tot;
        __syncthreads();
        if (g == 0 && d < head_dim) {
            acc_t sum = 0.0;
            for (int k = 0; k < G; ++k) sum += red[k * D + dl];
            output_ptr[SWA_ROW(row_base, row_stride, query_idx) + d] =
                degenerate ? static_cast<scalar_t>(0.0) : static_cast<scalar_t>(sum / l);
        }
        __syncthreads();
    }

    // Matches forward_kernel_grouped: one writer per (query, stat).
    if (tid == 0) {
        acc_t* l_i_ptr = l_ptr + (static_cast<int64_t>(batch_head_idx) * seq_len + query_idx) * 2;
        swa_l_store2(l_i_ptr, (size_t)0, m, l);
    }
}

// C++ dispatcher for forward pass
// ============================================================================

// One instantiation per dtype, each in its own translation unit (kernel_fwd_*.cu) so
// they compile in parallel; kernel.cu dispatches on the runtime dtype.
template <typename scalar_t>
std::vector<at::Tensor> swa_forward_typed(
    at::Tensor q, at::Tensor k, at::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {

    const int batch_size = q.size(0);
    const int seq_len = q.size(1);
    const int embed_dim = q.size(2);
    const int head_dim = embed_dim / heads;

    TORCH_CHECK(head_dim <= 256, "head_dim cannot exceed 256");
    TORCH_CHECK(spatial_dims.size() <= 8, "spatial_dims supports at most 8 dimensions");


    // ---- row addressing (see swa_row_base) --------------------------------
    // The caller's native layout: q/k/v/output/grad_* are [batch, seq, heads,
    // head_dim], i.e. [batch, seq, embed_dim] viewed with the heads split out.
    const int head_stride = head_dim;
    const int row_stride  = heads * head_dim;

    auto q_cont = q.contiguous();
    auto k_cont = k.contiguous();
    auto v_cont = v.contiguous();

    // .view() only - no transpose, no copy. The kernels read this layout
    // directly via (head_stride, row_stride).
    auto q_reshaped = q_cont.view({batch_size, seq_len, heads, head_dim});
    auto k_reshaped = k_cont.view({batch_size, seq_len, heads, head_dim});
    auto v_reshaped = v_cont.view({batch_size, seq_len, heads, head_dim});

    // Every real row IS written (a degenerate row with l_sum == 0 is written as
    // zero), so no zero-fill is needed.
    auto output = at::empty({batch_size, seq_len, heads, head_dim}, q.options());
    // L (max_logit, l_sum) is stored in fp32, NOT in q's dtype, as in
    // FlashAttention/SDPA. l_sum counts up to seq_len, which bf16 would quantise
    // to ~3 significant figures, and backward divides every probability by it.
    auto acc_dtype = (q.scalar_type() == at::kDouble) ? at::kDouble : at::kFloat;
    auto L = at::zeros({batch_size, heads, seq_len, 2}, q.options().dtype(acc_dtype));

    // An empty spatial_dims is the "plain 1D sequence" convention: treat it as
    // one spatial axis spanning the non-register tokens (otherwise the windowed
    // phase is skipped and queries only see the registers).
    std::vector<int> effective_spatial_dims = spatial_dims;
    if (effective_spatial_dims.empty()) {
        effective_spatial_dims.push_back(seq_len - num_registers);
    }

    // Keep spatial_dims_tensor alive for kernel duration
    at::Tensor spatial_dims_tensor;
    const int* spatial_dims_ptr = nullptr;
    int num_spatial_dims = effective_spatial_dims.size();
    const SwaKernelArm swa_kernel_arm = resolve_kernel_arm(num_spatial_dims);

    if (num_spatial_dims > 0) {
        spatial_dims_tensor = at::tensor(effective_spatial_dims, at::dtype(at::kInt).device(q.device()));
        spatial_dims_ptr = spatial_dims_tensor.data_ptr<int>();
    }

    // Key indices are num_registers + <index within the spatial grid>, which is
    // only in bounds if the token count matches the declared layout. A mismatch
    // reads (and in backward, writes) past the end of the tensors, so check it
    // once here.
    {
        int64_t spatial = 1;
        for (int d : effective_spatial_dims) spatial *= d;
        int64_t declared = num_registers + spatial;
        TORCH_CHECK(declared == seq_len,
            "sliding_window_attention: token count does not match the declared layout. "
            "Got seq_len=", seq_len, " but num_registers(", num_registers,
            ") + prod(spatial_dims)=", spatial, " = ", declared,
            ". Every token must be either a register or a spatial grid cell.");
    }

    const dim3 threads(256, 1, 1);
    const dim3 blocks((batch_size * heads * seq_len + 255) / 256, 1, 1);

    // The grouped kernel puts swa_group_for(head_dim) lanes on each query. 256 is a
    // multiple of every group size (powers of two up to 32), so a group never
    // straddles a warp. Other head_dims take the thread-per-query kernel below.
    const bool use_grouped = swa_use_grouped(head_dim);
    const int fwd_group = use_grouped ? swa_group_for(head_dim) : 1;
    const int64_t grouped_threads_total =
        static_cast<int64_t>(batch_size) * heads * seq_len * fwd_group;
    const dim3 grouped_blocks(static_cast<unsigned>((grouped_threads_total + 255) / 256), 1, 1);


    // ---- tensor-core path geometry -------------------------------------
    std::string mma_reason;
    const bool use_mma = swa_use_mma(q.scalar_type(), head_dim, num_spatial_dims,
                                     effective_spatial_dims, &mma_reason);
    if (!use_mma && swa_env_flag("SWA_FORCE_MMA")) {
        TORCH_CHECK(false, "SWA_FORCE_MMA is set but the tensor-core path was "
                    "not selected: ", mma_reason);
    }
    // The register-resident kernel needs mma.m16n8k16 (sm_80, for fp16 too) and a
    // compile-time head_dim (16/32/64/128) so its accumulator stays in registers.
    // Otherwise (fp16 on sm_70/sm_75, or SWA_DISABLE_MMA_REG=1) the WMMA kernel runs.
    const bool use_mma_reg = use_mma
        && swa_mma_reg_head_dim_ok(head_dim)
        && swa_device_supports_mma_reg(q.scalar_type() == at::ScalarType::BFloat16)
        && !swa_env_flag("SWA_DISABLE_MMA_REG");

    int mma_tiles_per_row = 0, mma_tiles_total = 0, mma_warps_per_block = 0;
    int mma_prev_blocks = 1, mma_blocks_per_bh = 0;
    int64_t mma_blocks = 0; size_t mma_smem = 0;
    // Register-kernel query tile: TP rows on the second-to-last axis x 16/TP on the
    // last. A square 4x4 tile issues fewer q-k pairs for the same output than a
    // 1x16 strip; rank 1 has no second-to-last axis, so it uses the strip (TP=1).
    // SWA_LAUNCH_MMA_REG instantiates exactly these two.
    const int mma_tp = (num_spatial_dims >= 2) ? 4 : 1;
    if (use_mma) {
        const int G_last = (int)effective_spatial_dims.back();
        int n_spatial = 1;
        for (auto d : effective_spatial_dims) n_spatial *= (int)d;
        mma_tiles_per_row = (G_last + SWA_MMA_TILE - 1) / SWA_MMA_TILE;
        mma_tiles_total = mma_tiles_per_row * (n_spatial / G_last);

        if (use_mma_reg) {
            // BLOCK-COOPERATIVE geometry. A block of BW warps owns a BW x 16
            // query patch and shares ONE key box, so the grid gains a second
            // tiled axis and shared memory is sized per BLOCK, not per warp.
            // SWA_MMA_BW overrides the heuristic; clamped to {1,2,4,8} because the
            // kernel derives BW from blockDim.x/32 and indexes per-warp slabs with it.
            mma_warps_per_block = swa_mma_block_warps(window_size, num_spatial_dims);
            // Rank 1 has no second-to-last axis to tile, so BW>1 would leave
            // every extra warp with no queries; the override must not force that.
            if (num_spatial_dims >= 2) {
                static const int bw_env = swa_env_int("SWA_MMA_BW", 0, 1, 8);
                if (bw_env == 1 || bw_env == 2 || bw_env == 4 || bw_env == 8)
                    mma_warps_per_block = bw_env;
            }
            // The double-buffered key box must fit the 48 KB per-block default
            // (no opt-in is requested): e.g. SWA_MMA_BW=8 at hd128 needs ~53 KB.
            while (mma_warps_per_block > 1 &&
                   swa_mma_fwd_coop_smem(head_dim, mma_warps_per_block, SWA_FWD_NKT) > 49152)
                mma_warps_per_block /= 2;
            const int G_prev = (num_spatial_dims >= 2)
                             ? (int)effective_spatial_dims[num_spatial_dims - 2] : 1;
            // The register path's tiling is TPx(16/TP), so it does NOT share
            // mma_tiles_per_row with the WMMA path, which is still 1x16.
            const int tl = SWA_MMA_TILE / mma_tp;
            mma_tiles_per_row = (G_last + tl - 1) / tl;
            const int prev_span = mma_warps_per_block * mma_tp;
            mma_prev_blocks = (G_prev + prev_span - 1) / prev_span;
            const int outer = n_spatial / (G_last * G_prev);
            mma_blocks_per_bh = outer * mma_prev_blocks * mma_tiles_per_row;
            // mma_smem stays unused here: the register launch sizes its shared
            // memory from its own template arguments (SWA_LAUNCH_MMA_REG_RANK).
            mma_blocks = (int64_t)batch_size * heads * mma_blocks_per_bh;
        } else {
            // WMMA path: one INDEPENDENT tile per warp, shared memory per warp,
            // so warps_per_block is only a packing choice.
            const size_t per_warp = swa_mma_fwd_smem(head_dim);
            mma_warps_per_block = swa_mma_warps_per_block(per_warp);
            mma_smem = per_warp * mma_warps_per_block;
            const int64_t warps_needed = (int64_t)batch_size * heads * mma_tiles_total;
            mma_blocks = (warps_needed + mma_warps_per_block - 1) / mma_warps_per_block;
        }
    }

// The grouped forward does not handle register queries; they are launched
// separately over `reg_splits` key-chunks and merged. Both launches live in one
// macro so the switch below cannot dispatch one without the other.
#define LAUNCH_GROUPED(PL, GRP)                                                      \
    do {                                                                             \
        forward_kernel_grouped<scalar_t, PL, GRP><<<grouped_blocks, threads>>>(      \
            q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),        \
            v_reshaped.data_ptr<scalar_t>(),                                         \
            output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                    \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                    \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims);         \
        SWA_LAUNCH_REGISTER_SPLIT(PL, GRP);                                          \
    } while (0)

// Register queries use the scalar split-KV path in every case; the tensor-core
// window paths call this too.
#define SWA_LAUNCH_REGISTER_SPLIT(PL, GRP)                                           \
        if (num_registers > 0) {                                                     \
            const int64_t _rthreads = reg_base / num_registers                      \
                * ((num_registers + SWA_REG_FWD_RT - 1) / SWA_REG_FWD_RT) * reg_splits * (GRP); \
            const dim3 _rblocks(static_cast<unsigned>((_rthreads + 255) / 256), 1, 1); \
            forward_kernel_registers_split<scalar_t, PL, GRP><<<_rblocks, threads>>>( \
                q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),    \
                v_reshaped.data_ptr<scalar_t>(),                                     \
                partial_out.data_ptr<acc_ptr_t>(), partial_ml.data_ptr<acc_ptr_t>(), \
                batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);    \
            const dim3 _mblocks(static_cast<unsigned>(reg_base), 1, 1);              \
            const dim3 _mthreads(static_cast<unsigned>(SWA_MERGE_THREADS), 1, 1); \
            merge_register_splits_kernel<scalar_t><<<_mblocks, _mthreads>>>(         \
                partial_out.data_ptr<acc_ptr_t>(), partial_ml.data_ptr<acc_ptr_t>(), \
                output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                \
                batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);    \
        }

// Tensor-core window queries + the usual register split.
// head_dim must be a COMPILE-TIME constant for the register kernel: its output
// accumulator is a register array, which a runtime index would push to local memory.
// The shared-memory size is computed HERE from the same SWA_FWD_NKT the template is
// instantiated with; a mismatch would silently corrupt the staged key box.
#define SWA_LAUNCH_MMA_REG_RANK(HDV, TPV, R1, R2, R3, R4, R5, R6)                    \
    forward_kernel_mma_reg<scalar_t, HDV, SWA_FWD_NKT, TPV, R1, R2, R3, R4, R5, R6>  \
        <<<(unsigned)mma_blocks, (unsigned)(32 * mma_warps_per_block),               \
           swa_mma_fwd_coop_smem(HDV, mma_warps_per_block, SWA_FWD_NKT)>>>(          \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),            \
        v_reshaped.data_ptr<scalar_t>(),                                             \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                        \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,               \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, mma_prev_blocks, mma_blocks_per_bh)

// RANK* booleans only make the walk's axis count compile-time. Rank 1 takes the
// 1x16 strip (TP=1), every other rank the 4x4 tile (TP=4); this must match mma_tp,
// from which the grid was sized.
#define SWA_LAUNCH_MMA_REG(HDV)                                                      \
    do {                                                                             \
        if (swa_kernel_arm == SwaKernelArm::kRank1) {                                \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 1, true, false, false, false, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank2) {                         \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, true, false, false, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                         \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, false, true, false, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                         \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, false, false, true, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                         \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, false, false, false, true, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                         \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, false, false, false, false, true); \
        } else {                                                                     \
            SWA_LAUNCH_MMA_REG_RANK(HDV, 4, false, false, false, false, false, false); \
        }                                                                            \
    } while (0)

#define LAUNCH_MMA(PL, GRP)                                                          \
    do {                                                                             \
        if (use_mma_reg) {                                                           \
            switch (head_dim) {                                                      \
                case 16:  SWA_LAUNCH_MMA_REG(16);  break;                            \
                case 32:  SWA_LAUNCH_MMA_REG(32);  break;                            \
                case 64:  SWA_LAUNCH_MMA_REG(64);  break;                            \
                default:  SWA_LAUNCH_MMA_REG(128); break;                            \
            }                                                                        \
        } else {                                                                     \
            forward_kernel_mma<scalar_t>                                             \
                <<<(unsigned)mma_blocks, (unsigned)(32 * mma_warps_per_block), mma_smem>>>( \
                q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),    \
                v_reshaped.data_ptr<scalar_t>(),                                     \
                output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                \
                batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                \
                num_registers, window_size, spatial_dims_ptr, num_spatial_dims,      \
                mma_tiles_per_row, mma_tiles_total);                                 \
        }                                                                            \
        SWA_LAUNCH_REGISTER_SPLIT(PL, GRP);                                          \
    } while (0)

    // Dispatch to the smallest compile-time MAX_HEAD_DIM that fits, so the
    // per-thread output accumulator lands in registers (see forward_kernel_fused).
#define LAUNCH_FORWARD(MAX_HD)                                                       \
    forward_kernel_fused<scalar_t, MAX_HD><<<blocks, threads>>>(                     \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),            \
        v_reshaped.data_ptr<scalar_t>(),                                             \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                         \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims)

    ([&] {
        using acc_ptr_t = typename swa_acc<scalar_t>::type;
        // Workspace for the register split-KV path:
        // (batch*heads*num_registers) x reg_splits, small next to q/k/v.
        const int64_t reg_base = static_cast<int64_t>(batch_size) * heads * num_registers;
        // Splits sized from the TILED group count (bh * ceil(nreg / RT)), so a register-
        // query tile does not shrink the grid (MIN_CHUNK / MAX still cap it).
        const int reg_splits = (num_registers > 0)
            ? swa_register_splits_target(static_cast<int64_t>(batch_size) * heads
                                  * ((num_registers + SWA_REG_FWD_RT - 1) / SWA_REG_FWD_RT), seq_len)
            : 1;
        at::Tensor partial_out, partial_ml;
        if (num_registers > 0 && use_grouped) {
            auto acc_opts = q.options().dtype(acc_dtype);
            partial_out = at::empty({reg_base * reg_splits, head_dim}, acc_opts);
            partial_ml  = at::empty({reg_base * reg_splits, 2}, acc_opts);
        }
        // `if constexpr`: this template is instantiated for fp32/fp64
        // too, and the MMA kernel has no operand type there. use_mma is already
        // false at runtime for those, but the code must not even be COMPILED.
        constexpr bool kHasMma = std::is_same<scalar_t, c10::Half>::value ||
                                 std::is_same<scalar_t, c10::BFloat16>::value;
        bool mma_launched = false;
        if constexpr (kHasMma) {
            if (use_mma) {
                switch (head_dim) {
                    case 16:  LAUNCH_MMA(SWA_SLICE_FOR(16),  SWA_GROUP_FOR(16));  break;
                    case 32:  LAUNCH_MMA(SWA_SLICE_FOR(32),  SWA_GROUP_FOR(32));  break;
                    case 64:  LAUNCH_MMA(SWA_SLICE_FOR(64),  SWA_GROUP_FOR(64));  break;
                    default:  LAUNCH_MMA(SWA_SLICE_FOR(128), SWA_GROUP_FOR(128)); break;
                }
                mma_launched = true;
            }
        }
        if (mma_launched) {
            // nothing further: LAUNCH_MMA already did the register split too
        } else if (use_grouped) {
            // (PER_LANE, GROUP) both derive from head_dim via the lane-slice
            // policy, so this stays six instantiations.
            switch (head_dim) {
                case 8:   LAUNCH_GROUPED(SWA_SLICE_FOR(8),   SWA_GROUP_FOR(8));   break;
                case 16:  LAUNCH_GROUPED(SWA_SLICE_FOR(16),  SWA_GROUP_FOR(16));  break;
                case 32:  LAUNCH_GROUPED(SWA_SLICE_FOR(32),  SWA_GROUP_FOR(32));  break;
                case 64:  LAUNCH_GROUPED(SWA_SLICE_FOR(64),  SWA_GROUP_FOR(64));  break;
                case 128: LAUNCH_GROUPED(SWA_SLICE_FOR(128), SWA_GROUP_FOR(128)); break;
                default:  LAUNCH_GROUPED(SWA_SLICE_FOR(256), SWA_GROUP_FOR(256)); break;
            }
        } else if (head_dim <= 8) {
            LAUNCH_FORWARD(8);
        } else if (head_dim <= 16) {
            LAUNCH_FORWARD(16);
        } else if (head_dim <= 32) {
            LAUNCH_FORWARD(32);
        } else if (head_dim <= 64) {
            LAUNCH_FORWARD(64);
        } else if (head_dim <= 128) {
            LAUNCH_FORWARD(128);
        } else {
            LAUNCH_FORWARD(256);
        }
    })();
#undef LAUNCH_FORWARD
#undef LAUNCH_GROUPED
#undef LAUNCH_MMA
#undef SWA_LAUNCH_REGISTER_SPLIT

    CUDA_CHECK(cudaGetLastError());
    if (swa_sync_after_launch()) CUDA_CHECK(cudaDeviceSynchronize());

    auto final_output = output.view({batch_size, seq_len, embed_dim});
    return {final_output, L};
}


// ============================================================================
// Backward kernels
// ============================================================================

// D_i = dO_i . O_i, one warp per query row (FlashAttention-2's dot_do_o).
// Reads each input once, writes one scalar per row; accumulates in acc_t.
template <typename scalar_t>
__global__ void backward_dot_do_o_kernel(
    const scalar_t* __restrict__ go_ptr, const scalar_t* __restrict__ o_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    int64_t rows, int head_dim, int heads, int seq_len,
    int head_stride, int row_stride) {

    using acc_t = typename swa_acc<scalar_t>::type;
    const int warps_per_block = blockDim.x / 32;
    const int lane = threadIdx.x & 31;
    const int64_t row = (int64_t)blockIdx.x * warps_per_block + (threadIdx.x / 32);
    if (row >= rows) return;

    // D is [batch, heads, seq] and keeps the flat row index; go/o are strided,
    // so recover (batch_head, seq) to address them.
    const int batch_head_idx = (int)(row / seq_len);
    const int query_idx      = (int)(row - (int64_t)batch_head_idx * seq_len);
    const size_t base = SWA_ROW(
        swa_row_base(batch_head_idx, heads, seq_len, head_dim, head_stride),
        row_stride, query_idx);
    const scalar_t* go = go_ptr + base;
    const scalar_t* o  = o_ptr  + base;

    acc_t partial = 0;
    for (int d = lane; d < head_dim; d += 32)
        partial += static_cast<acc_t>(go[d]) * static_cast<acc_t>(o[d]);

    // Full-warp reduction: every lane of this warp is live (the early return is
    // uniform across the warp, since `row` depends only on threadIdx.x / 32).
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1)
        partial += __shfl_xor_sync(0xffffffffu, partial, m);

    if (lane == 0) d_ptr[row] = partial;
}
//
// The backward is three kernels with no atomics on the windowed path:
//
//   1. backward_dq_kernel             - query-parallel; grad_q in registers
//   2. backward_dkv_kernel            - KEY-parallel; grad_k/grad_v in registers
//   3. backward_dkv_registers_kernel  - the register keys, which every query
//                                       attends and so need a cross-query reduction
//
// Kernel 2 relies on the window predicate being SYMMETRIC: query coord qc attends
// key coord kc iff |qc_d - kc_d| <= window_size for every d, and the grid-boundary
// clamps do not break that. So the queries that attended key j are exactly
// compute_neighbor_ranges(key_coords, ...), the same helper the forward uses.
// Do NOT write a separate reverse-enumeration routine: forward and backward must
// enumerate the same neighbour set or gradients silently disagree with the
// forward. tests/core/test_backward_kv_symmetry.py checks this.
//
// The per-key work is written as macros, not __device__ functions: passing a
// register array to a helper takes its address and demotes it to local memory.

// Shared preamble: recompute the score for one (query, key) pair and derive
// the softmax probability and the score gradient. Consumes q_reg/go_reg (the
// query-side vectors held in registers) and k_j/v_j (global pointers).
#define SWA_SCORE_AND_DS(k_j, v_j, q_reg, go_reg, out_p, out_ds)               \
    acc_t out_p, out_ds;                                                       \
    {                                                                          \
        acc_t _score = 0.0;                                                 \
        _Pragma("unroll")                                                      \
        for (int _d = 0; _d < MAX_HEAD_DIM; ++_d) {                            \
            if (_d < head_dim) _score += static_cast<acc_t>((q_reg)[_d])       \
                                       * static_cast<acc_t>((k_j)[_d]);         \
        }                                                                      \
        _score *= scale;                                                       \
        out_p = exp(_score - max_logit) * exp_sum_inv;                         \
        acc_t _dp = 0.0;                                                       \
        _Pragma("unroll")                                                      \
        for (int _d = 0; _d < MAX_HEAD_DIM; ++_d) {                            \
            if (_d < head_dim) _dp += static_cast<acc_t>((go_reg)[_d])         \
                                    * static_cast<acc_t>((v_j)[_d]);            \
        }                                                                      \
        out_ds = out_p * (_dp - d_i) * scale;                                  \
    }

// Backward for grad_q. Query-parallel, so each thread owns query i outright:
// nothing else writes grad_q[i], hence no atomics and no read-modify-write -
// the accumulator lives in registers and is stored once at the end.
template <typename scalar_t, int MAX_HEAD_DIM>
__global__ void backward_dq_kernel(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {
    using acc_t = typename swa_acc<scalar_t>::type;

    int total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (total_thread_id >= batch_size * heads * seq_len) return;

    int batch_head_idx = total_thread_id / seq_len;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int query_idx = total_thread_id % seq_len;

    const acc_t* l_i = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    // l_sum MUST stay in acc_t (see the L allocation in the dispatcher): every
    // probability below is divided by it.
    acc_t max_logit, l_sum;
    swa_l_load2(l_i, (size_t)0, max_logit, l_sum);
    // No keys attended => no gradient, and the row is not written: grad_q is
    // zero-filled when num_registers > 0. Without registers every query attends at
    // least itself, so this exit is only reached for non-finite scores.
    if (l_sum == 0.0 || isinf(max_logit)) return;

    acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;
    acc_t d_i = d_ptr[batch_head_idx * seq_len + query_idx];
    acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));

    const scalar_t* q_g = q_ptr + SWA_ROW(row_base, row_stride, query_idx);
    const scalar_t* go_g = grad_output_ptr + SWA_ROW(row_base, row_stride, query_idx);

    // q and grad_output are loop-invariant across every neighbor. Holding them
    // in registers removes 2 of the 4 head_dim-sized global reads per neighbor.
    scalar_t q_reg[MAX_HEAD_DIM], go_reg[MAX_HEAD_DIM];
    acc_t dq_acc[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) {
            q_reg[d] = q_g[d];
            go_reg[d] = go_g[d];
            dq_acc[d] = 0.0;
        }
    }

#define SWA_DQ_ONE_KEY(key_idx)                                                \
    {                                                                          \
        const scalar_t* _k = k_ptr + SWA_ROW(row_base, row_stride, (key_idx)); \
        const scalar_t* _v = v_ptr + SWA_ROW(row_base, row_stride, (key_idx)); \
        SWA_SCORE_AND_DS(_k, _v, q_reg, go_reg, _p, _ds)                       \
        _Pragma("unroll")                                                      \
        for (int _d = 0; _d < MAX_HEAD_DIM; ++_d) {                            \
            if (_d < head_dim) dq_acc[_d] += _ds * static_cast<acc_t>(_k[_d]); \
        }                                                                      \
    }

    if (query_idx < num_registers) {
        // Register queries attend every key.
        for (int key_idx = 0; key_idx < seq_len; ++key_idx) SWA_DQ_ONE_KEY(key_idx)
    } else {
        // Phase 1: all register keys.
        for (int key_idx = 0; key_idx < num_registers; ++key_idx) SWA_DQ_ONE_KEY(key_idx)

        // Phase 2: spatial window neighbors.
        if (num_spatial_dims > 0) {
            int seq_query_idx = query_idx - num_registers;
            int query_coords[8];
            linear_to_coords(seq_query_idx, spatial_dims, num_spatial_dims, query_coords);

            int ranges[8], range_starts[8], strides[8], offsets[8];
            int total_neighbors = compute_neighbor_ranges(query_coords, spatial_dims,
                                                          num_spatial_dims, window_size,
                                                          ranges, range_starts);
            compute_strides(spatial_dims, num_spatial_dims, strides);

            int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
            int off_last = 0;
            const int range_last = ranges[num_spatial_dims - 1];
            for (int idx = 0; idx < total_neighbors; ++idx) {
                int key_idx = num_registers + seq_key_idx;
                SWA_DQ_ONE_KEY(key_idx)
                SWA_WALK_NEXT(seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
    }
#undef SWA_DQ_ONE_KEY

    scalar_t* grad_q_i = grad_q_ptr + SWA_ROW(row_base, row_stride, query_idx);
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) grad_q_i[d] = static_cast<scalar_t>(dq_acc[d]);
    }
}

// Backward for grad_k / grad_v of the SEQUENCE keys (key_idx >= num_registers).
// Key-parallel, so each thread owns key j outright and both accumulators live
// in registers - this is what removes the atomics. The queries that attended
// key j are enumerated with the same compute_neighbor_ranges helper, called
// with j's coordinates (see the symmetry argument above).
template <typename scalar_t, int MAX_HEAD_DIM>
__global__ void backward_dkv_kernel(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    // Sequence keys store each element once, so the destination may be the
    // narrowed scalar_t buffer. See swa_grad_dst.
    swa_grad_dst<scalar_t> grad_k_dst, swa_grad_dst<scalar_t> grad_v_dst,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {
    using acc_t = typename swa_acc<scalar_t>::type;

    int num_seq_keys = seq_len - num_registers;
    int total_thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (total_thread_id >= batch_size * heads * num_seq_keys) return;

    int batch_head_idx = total_thread_id / num_seq_keys;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int seq_key_idx = total_thread_id % num_seq_keys;
    int key_idx = num_registers + seq_key_idx;

    acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));

    const scalar_t* k_g = k_ptr + SWA_ROW(row_base, row_stride, key_idx);
    const scalar_t* v_g = v_ptr + SWA_ROW(row_base, row_stride, key_idx);

    scalar_t k_reg[MAX_HEAD_DIM], v_reg[MAX_HEAD_DIM];
    acc_t dk_acc[MAX_HEAD_DIM], dv_acc[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) {
            k_reg[d] = k_g[d];
            v_reg[d] = v_g[d];
            dk_acc[d] = 0.0;
            dv_acc[d] = 0.0;
        }
    }

    // Mirror image of SWA_DQ_ONE_KEY: here the query-side vectors come from
    // global and the key-side ones are the registers we own.
#define SWA_DKV_ONE_QUERY(query_idx)                                           \
    {                                                                          \
        const acc_t* _l = l_ptr + (batch_head_idx * seq_len + (query_idx)) * 2; \
        acc_t max_logit, l_sum;                                                \
        swa_l_load2(_l, (size_t)0, max_logit, l_sum);                          \
        if (!(l_sum == 0.0 || isinf(max_logit))) {                             \
            acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;          \
            acc_t d_i = d_ptr[batch_head_idx * seq_len + (query_idx)];      \
            const scalar_t* _q = q_ptr + SWA_ROW(row_base, row_stride, (query_idx));  \
            const scalar_t* _go = grad_output_ptr + SWA_ROW(row_base, row_stride, (query_idx)); \
            SWA_SCORE_AND_DS(k_reg, v_reg, _q, _go, _p, _ds)                   \
            _Pragma("unroll")                                                  \
            for (int _d = 0; _d < MAX_HEAD_DIM; ++_d) {                        \
                if (_d < head_dim) {                                           \
                    dk_acc[_d] += _ds * static_cast<acc_t>(_q[_d]);            \
                    dv_acc[_d] += _p  * static_cast<acc_t>(_go[_d]);           \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }

    // Register queries attend every key, so they contribute to this one too.
    for (int query_idx = 0; query_idx < num_registers; ++query_idx) SWA_DKV_ONE_QUERY(query_idx)

    // Sequence queries whose window covers this key - the box is symmetric, so
    // the same enumeration as the forward serves here.
    if (num_spatial_dims > 0) {
        int key_coords[8];
        linear_to_coords(seq_key_idx, spatial_dims, num_spatial_dims, key_coords);

        int ranges[8], range_starts[8], strides[8], offsets[8];
        int total_queries = compute_neighbor_ranges(key_coords, spatial_dims,
                                                    num_spatial_dims, window_size,
                                                    ranges, range_starts);
        compute_strides(spatial_dims, num_spatial_dims, strides);

        int seq_query_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0;
        const int range_last = ranges[num_spatial_dims - 1];
        for (int idx = 0; idx < total_queries; ++idx) {
            int query_idx = num_registers + seq_query_idx;
            SWA_DKV_ONE_QUERY(query_idx)
            SWA_WALK_NEXT(seq_query_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
    }
#undef SWA_DKV_ONE_QUERY

    const size_t krow = SWA_ROW(row_base, row_stride, key_idx);
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) {
            grad_k_dst.store(krow + d, dk_acc[d]);
            grad_v_dst.store(krow + d, dv_acc[d]);
        }
    }
}

// Backward for grad_k / grad_v of the REGISTER keys. Every query attends every
// register key, so these need a reduction across all seq_len queries. One block
// per (batch, head, register key): threads stride the query range and combine
// their partial sums with atomicAdd (few atomics in total). A shared-memory tree
// reduction would index the accumulator by a runtime `d` and push it to local
// memory.
#define SWA_DKV_REG_THREADS 128

template <typename scalar_t, int MAX_HEAD_DIM>
__global__ void backward_dkv_registers_kernel(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr,
    const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ grad_k_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ grad_v_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride, int num_registers) {
    using acc_t = typename swa_acc<scalar_t>::type;

    int batch_head_idx = blockIdx.x / num_registers;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int key_idx = blockIdx.x % num_registers;
    if (batch_head_idx >= batch_size * heads) return;

    acc_t scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));

    const scalar_t* k_g = k_ptr + SWA_ROW(row_base, row_stride, key_idx);
    const scalar_t* v_g = v_ptr + SWA_ROW(row_base, row_stride, key_idx);

    scalar_t k_reg[MAX_HEAD_DIM], v_reg[MAX_HEAD_DIM];
    acc_t dk_acc[MAX_HEAD_DIM], dv_acc[MAX_HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) {
            k_reg[d] = k_g[d];
            v_reg[d] = v_g[d];
            dk_acc[d] = 0.0;
            dv_acc[d] = 0.0;
        }
    }

    for (int query_idx = threadIdx.x; query_idx < seq_len; query_idx += blockDim.x) {
        const acc_t* _l = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        acc_t max_logit, l_sum;
        swa_l_load2(_l, (size_t)0, max_logit, l_sum);
        if (l_sum == 0.0 || isinf(max_logit)) continue;
        acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;
        acc_t d_i = d_ptr[batch_head_idx * seq_len + query_idx];
        const scalar_t* _q = q_ptr + SWA_ROW(row_base, row_stride, query_idx);
        const scalar_t* _go = grad_output_ptr + SWA_ROW(row_base, row_stride, query_idx);

        SWA_SCORE_AND_DS(k_reg, v_reg, _q, _go, _p, _ds)
        #pragma unroll
        for (int d = 0; d < MAX_HEAD_DIM; ++d) {
            if (d < head_dim) {
                dk_acc[d] += _ds * static_cast<acc_t>(_q[d]);
                dv_acc[d] += _p  * static_cast<acc_t>(_go[d]);
            }
        }
    }

    // Unrolled over the compile-time bound so dk_acc/dv_acc keep register
    // indices; a runtime `d` here would demote them to local memory.
    acc_t* grad_k_j = grad_k_ptr + SWA_ROW(row_base, row_stride, key_idx);
    acc_t* grad_v_j = grad_v_ptr + SWA_ROW(row_base, row_stride, key_idx);
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim) {
            ATOMIC_ADD_ACC(&grad_k_j[d], dk_acc[d]);
            ATOMIC_ADD_ACC(&grad_v_j[d], dv_acc[d]);
        }
    }
}

// ============================================================================
// Backward kernels, GROUP-PER-QUERY / GROUP-PER-KEY
// ============================================================================
//
// Same restructure as forward_kernel_grouped: a GROUP of lanes per query (or key)
// for coalesced loads, and the four head_dim-sized arrays of backward_dkv_kernel
// (k, v, dk, dv) split across the group so they fit in registers.
//
// Each per-neighbor step needs TWO group reductions: the score dot(q, k) and the
// output-gradient dot(dout, v). Both butterflies run over the same group mask.

// Shared per-pair preamble for the grouped backward kernels: reduce the score
// and the dO.v dot product across the group, then derive p and ds. `KVEC` and
// `QVEC` name whichever side is in registers vs global at the call site.
#define SWA_G_SCORE_AND_DS(qv, gov, kv, vv, out_p, out_ds)                     \
    acc_t out_p, out_ds;                                                       \
    {                                                                          \
        red_t _s = 0, _dp = 0;                                                 \
        _Pragma("unroll")                                                      \
        for (int _t = 0; _t < PER_LANE; ++_t) {                                \
            _s  += static_cast<red_t>((qv)[_t])  * static_cast<red_t>((kv)[_t]); \
            _dp += static_cast<red_t>((gov)[_t]) * static_cast<red_t>((vv)[_t]); \
        }                                                                      \
        _Pragma("unroll")                                                      \
        for (int _m = GROUP / 2; _m > 0; _m >>= 1) {                           \
            _s  += __shfl_xor_sync(group_mask, _s, _m);                        \
            _dp += __shfl_xor_sync(group_mask, _dp, _m);                       \
        }                                                                      \
        acc_t _score = static_cast<acc_t>(_s) * scale;                         \
        out_p = exp(_score - max_logit) * exp_sum_inv;                          \
        out_ds = out_p * (static_cast<acc_t>(_dp) - d_i) * scale;              \
    }


template <typename scalar_t, int PER_LANE, int GROUP>
__global__ void backward_dq_kernel_grouped(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {

    SWA_G_PREAMBLE();

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    if (group_id >= batch_size * heads * seq_len) return;

    const int lane = thread_id % GROUP;
    const int batch_head_idx = group_id / seq_len;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int query_idx = group_id % seq_len;
    const int off = lane * PER_LANE;

    const acc_t* l_i = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    acc_t max_logit, l_sum;
    swa_l_load2(l_i, (size_t)0, max_logit, l_sum);
    // Uniform across the group (same query), so exiting here cannot strand a
    // subset of the group's lanes in a later shuffle. The row is not written (see
    // backward_dq_kernel).
    if (l_sum == 0.0 || isinf(max_logit)) return;

    const acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;
    const acc_t d_i = d_ptr[batch_head_idx * seq_len + query_idx];

    const scalar_t* q_g = q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;
    const scalar_t* go_g = grad_output_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;

    const vec_t q_reg = SWA_VEC_LD(q_g);
    const vec_t go_reg = SWA_VEC_LD(go_g);
    acc_t dq_acc[PER_LANE];
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) dq_acc[t] = 0.0;

#define SWA_DQG_ONE_KEY(key_idx)                                               \
    {                                                                          \
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, (key_idx)) + off); \
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, (key_idx)) + off); \
        SWA_G_SCORE_AND_DS(q_reg, go_reg, _k, _v, _p, _ds)                     \
        _Pragma("unroll")                                                      \
        for (int _t = 0; _t < PER_LANE; ++_t)                                  \
            dq_acc[_t] += _ds * static_cast<acc_t>(_k[_t]);                    \
    }

    if (query_idx < num_registers) {
        // Handled by backward_dq_registers_split_kernel (see swa_register_splits_target).
        return;
    } else {
        for (int key_idx = 0; key_idx < num_registers; ++key_idx) SWA_DQG_ONE_KEY(key_idx)

        if (num_spatial_dims > 0) {
            int seq_query_idx = query_idx - num_registers;
            int query_coords[8];
            linear_to_coords(seq_query_idx, spatial_dims, num_spatial_dims, query_coords);

            int ranges[8], range_starts[8], strides[8], offsets[8];
            int total_neighbors = compute_neighbor_ranges(query_coords, spatial_dims,
                                                          num_spatial_dims, window_size,
                                                          ranges, range_starts);
            compute_strides(spatial_dims, num_spatial_dims, strides);

            int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
            int off_last = 0;
            const int range_last = ranges[num_spatial_dims - 1];
            for (int idx = 0; idx < total_neighbors; ++idx) {
                int key_idx = num_registers + seq_key_idx;
                SWA_DQG_ONE_KEY(key_idx)
                SWA_WALK_NEXT(seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
    }
#undef SWA_DQG_ONE_KEY

    scalar_t* grad_q_i = grad_q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;
    vec_t dq_bundle;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t)
        dq_bundle.v[t] = static_cast<scalar_t>(dq_acc[t]);
    SWA_VEC_ST(grad_q_i, dq_bundle);
}

// Register-query dQ, split over key chunks.
//
// Simpler than the forward split: the softmax statistics (max_logit, l_sum)
// are already known from the saved L, so each chunk's contribution to dq is
// independent and the partials just SUM. No log-sum-exp merge, and no atomics -
// the merge is a plain deterministic reduction.
// REGISTER-QUERY TILE for the register dQ split (as SWA_REG_FWD_RT): one group
// handles RT register queries, each key's K/V read once per tile.
#ifndef SWA_REG_DQ_RT
#define SWA_REG_DQ_RT 4
#endif
template <typename scalar_t, int PER_LANE, int GROUP, int RT = SWA_REG_DQ_RT>
__global__ void backward_dq_registers_split_kernel(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ partial_dq,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits, int k_limit) {

    SWA_G_PREAMBLE();

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    const int rtiles = (num_registers + RT - 1) / RT;
    const int64_t total_groups =
        static_cast<int64_t>(batch_size) * heads * rtiles * num_splits;
    if (group_id >= total_groups) return;

    const int lane = thread_id % GROUP;
    const int off = lane * PER_LANE;

    const int split_idx = group_id % num_splits;
    const int tslot = group_id / num_splits;            // bh * rtiles + rtile
    const int q0 = (tslot % rtiles) * RT;
    const int nr = min(RT, num_registers - q0);
    const int batch_head_idx = tslot / rtiles;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);

    // Per register query of the tile: softmax stats, q, dO. A query that attended
    // nothing (or a slot past num_registers) gets inv = 0, so p = dS = 0 and it
    // adds nothing (partial_dq is allocated zeroed). No early return: the group's
    // other queries still need every lane for the shuffles.
    vec_t q_reg[RT], go_reg[RT];
    acc_t mlog[RT], inv[RT], dd[RT];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        const int qj = q0 + (j < nr ? j : 0);
        acc_t ml, ls;
        swa_l_load2(l_ptr + (batch_head_idx * seq_len + qj) * 2, (size_t)0, ml, ls);
        const bool live = j < nr && !(ls == 0.0 || isinf(ml));
        mlog[j] = live ? ml : static_cast<acc_t>(0.0f);
        inv[j]  = live ? static_cast<acc_t>(1.0f) / ls : static_cast<acc_t>(0.0f);
        dd[j]   = d_ptr[batch_head_idx * seq_len + qj];
        q_reg[j]  = SWA_VEC_LD(q_ptr + SWA_ROW(row_base, row_stride, qj) + off);
        go_reg[j] = SWA_VEC_LD(grad_output_ptr + SWA_ROW(row_base, row_stride, qj) + off);
    }

    acc_t dq_acc[RT][PER_LANE];
    #pragma unroll
    for (int j = 0; j < RT; ++j)
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) dq_acc[j][t] = 0.0;

    // Keys [0, k_limit): seq_len, or num_registers when the spatial keys' part is
    // fused into the dKV kernel (fuse_reg_dq).
    const int chunk = (k_limit + num_splits - 1) / num_splits;
    const int key_begin = split_idx * chunk;
    int key_end = key_begin + chunk;
    if (key_end > k_limit) key_end = k_limit;

    for (int key_idx = key_begin; key_idx < key_end; ++key_idx) {
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        red_t _s[RT], _dp[RT];
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            _s[j] = 0; _dp[j] = 0;
            #pragma unroll
            for (int _t = 0; _t < PER_LANE; ++_t) {
                _s[j]  += static_cast<red_t>(q_reg[j][_t])  * static_cast<red_t>(_k[_t]);
                _dp[j] += static_cast<red_t>(go_reg[j][_t]) * static_cast<red_t>(_v[_t]);
            }
        }
        #pragma unroll
        for (int _m = GROUP / 2; _m > 0; _m >>= 1)
            #pragma unroll
            for (int j = 0; j < RT; ++j) {
                _s[j]  += __shfl_xor_sync(group_mask, _s[j], _m);
                _dp[j] += __shfl_xor_sync(group_mask, _dp[j], _m);
            }
        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            // inv == 0 marks a dead query: skip exp (it could overflow to inf; inf * 0 = NaN).
            const acc_t _p  = (inv[j] != static_cast<acc_t>(0.0f))
                ? exp(static_cast<acc_t>(_s[j]) * scale - mlog[j]) * inv[j] : static_cast<acc_t>(0.0f);
            const acc_t _ds = _p * (static_cast<acc_t>(_dp[j]) - dd[j]) * scale;
            #pragma unroll
            for (int _t = 0; _t < PER_LANE; ++_t)
                dq_acc[j][_t] += _ds * static_cast<acc_t>(_k[_t]);
        }
    }

    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        if (j >= nr) break;
        const int64_t prow = (static_cast<int64_t>(batch_head_idx) * num_registers + q0 + j)
                             * num_splits + split_idx;
        acc_t* pdq = partial_dq + prow * head_dim + off;
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) pdq[t] = dq_acc[j][t];
    }
}

template <typename scalar_t>
__global__ void merge_register_dq_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ partial_dq,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits,
    const float* __restrict__ fused_slots = nullptr, int nslots = 0) {

    using acc_t = typename swa_acc<scalar_t>::type;

    const int slot = blockIdx.x;
    if (slot >= batch_size * heads * num_registers) return;
    const int d = threadIdx.x;
    if (d >= head_dim) return;

    const int query_idx = slot % num_registers;
    const int batch_head_idx = slot / num_registers;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int64_t base = static_cast<int64_t>(slot) * num_splits;

    acc_t s = 0.0;
    for (int i = 0; i < num_splits; ++i)
        s += partial_dq[(base + i) * head_dim + d];
    // Fused partials (fuse_reg_dq): [bh][slot][register][head_dim].
    for (int sl = 0; sl < nslots; ++sl)
        s += fused_slots[(((size_t)batch_head_idx * nslots + sl) * num_registers + query_idx)
                         * head_dim + d];

    grad_q_ptr[SWA_ROW(row_base, row_stride, query_idx) + d] =
        static_cast<scalar_t>(s);
}

template <typename scalar_t, int PER_LANE, int GROUP>
__global__ void backward_dkv_kernel_grouped(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    // Sequence keys store each element once, so the destination may be the
    // narrowed scalar_t buffer. See swa_grad_dst.
    swa_grad_dst<scalar_t> grad_k_dst, swa_grad_dst<scalar_t> grad_v_dst,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims) {

    SWA_G_PREAMBLE();

    const int num_seq_keys = seq_len - num_registers;
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    if (group_id >= batch_size * heads * num_seq_keys) return;

    const int lane = thread_id % GROUP;
    const int batch_head_idx = group_id / num_seq_keys;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int seq_key_idx = group_id % num_seq_keys;
    const int key_idx = num_registers + seq_key_idx;
    const int off = lane * PER_LANE;

    const scalar_t* k_g = k_ptr + SWA_ROW(row_base, row_stride, key_idx) + off;
    const scalar_t* v_g = v_ptr + SWA_ROW(row_base, row_stride, key_idx) + off;

    const vec_t k_reg = SWA_VEC_LD(k_g);
    const vec_t v_reg = SWA_VEC_LD(v_g);
    acc_t dk_acc[PER_LANE], dv_acc[PER_LANE];
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) {
        dk_acc[t] = 0.0;
        dv_acc[t] = 0.0;
    }

    // The l_sum/max_logit guard below depends only on query_idx, which is
    // identical across the group, so no lane can skip a shuffle its peers run.
#define SWA_DKVG_ONE_QUERY(query_idx)                                          \
    {                                                                          \
        const acc_t* _l = l_ptr + (batch_head_idx * seq_len + (query_idx)) * 2; \
        acc_t max_logit, l_sum;                                                \
        swa_l_load2(_l, (size_t)0, max_logit, l_sum);                          \
        if (!(l_sum == 0.0 || isinf(max_logit))) {                             \
            const acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;    \
            const acc_t d_i = d_ptr[batch_head_idx * seq_len + (query_idx)]; \
            const vec_t _q = SWA_VEC_LD(q_ptr + SWA_ROW(row_base, row_stride, (query_idx)) + off); \
            const vec_t _go = SWA_VEC_LD(grad_output_ptr + SWA_ROW(row_base, row_stride, (query_idx)) + off); \
            SWA_G_SCORE_AND_DS(_q, _go, k_reg, v_reg, _p, _ds)                 \
            _Pragma("unroll")                                                  \
            for (int _t = 0; _t < PER_LANE; ++_t) {                            \
                dk_acc[_t] += _ds * static_cast<acc_t>(_q[_t]);                \
                dv_acc[_t] += _p  * static_cast<acc_t>(_go[_t]);               \
            }                                                                  \
        }                                                                      \
    }

    for (int query_idx = 0; query_idx < num_registers; ++query_idx) SWA_DKVG_ONE_QUERY(query_idx)

    if (num_spatial_dims > 0) {
        int key_coords[8];
        linear_to_coords(seq_key_idx, spatial_dims, num_spatial_dims, key_coords);

        int ranges[8], range_starts[8], strides[8], offsets[8];
        int total_queries = compute_neighbor_ranges(key_coords, spatial_dims,
                                                    num_spatial_dims, window_size,
                                                    ranges, range_starts);
        compute_strides(spatial_dims, num_spatial_dims, strides);

        int seq_query_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0;
        const int range_last = ranges[num_spatial_dims - 1];
        for (int idx = 0; idx < total_queries; ++idx) {
            int query_idx = num_registers + seq_query_idx;
            SWA_DKVG_ONE_QUERY(query_idx)
            SWA_WALK_NEXT(seq_query_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
    }
#undef SWA_DKVG_ONE_QUERY

    const size_t kbase = SWA_ROW(row_base, row_stride, key_idx) + off;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) {
        grad_k_dst.store(kbase + t, dk_acc[t]);
        grad_v_dst.store(kbase + t, dv_acc[t]);
    }
}

// REGISTER-KEY TILE: one block handles RT register keys at once, so each query's
// q, dO, L and D are read ONCE per tile instead of once per register key (with one
// key per block this kernel was 16-21% of the step at 1D/2D, memory-latency bound,
// re-reading the whole Q/dO num_registers times). RT=4: step -1.6..-10%, mean -6.0%.
#ifndef SWA_DKV_REG_RT
#define SWA_DKV_REG_RT 4
#endif

template <typename scalar_t, int PER_LANE, int GROUP, int RT = SWA_DKV_REG_RT>
__global__ void backward_dkv_registers_kernel_grouped(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ grad_k_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ grad_v_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride, int num_registers, int q_splits,
    int grad_seq_len, int q_limit) {

    SWA_G_PREAMBLE();

    // SPLIT OVER THE QUERY RANGE: otherwise the grid is only
    // batch*heads*num_registers blocks, each serially scanning all seq_len
    // queries. No merge kernel is needed: the epilogue accumulates with
    // ATOMIC_ADD_ACC, so the partial sums of each split add into the same buffer.
    // Grid: batch*heads * ceil(num_registers / RT) * q_splits.
    const int rtiles  = (num_registers + RT - 1) / RT;
    const int split   = blockIdx.x % q_splits;
    const int slot    = blockIdx.x / q_splits;           // bh * rtiles + rtile
    const int batch_head_idx = slot / rtiles;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int key0 = (slot % rtiles) * RT;               // first register key of the tile
    const int nr   = min(RT, num_registers - key0);      // keys in this tile (<= RT)
    if (batch_head_idx >= batch_size * heads) return;

    const int lane = threadIdx.x % GROUP;
    const int group_in_block = threadIdx.x / GROUP;
    const int groups_per_block = blockDim.x / GROUP;
    const int off = lane * PER_LANE;

    vec_t k_reg[RT], v_reg[RT];
    acc_t dk_acc[RT][PER_LANE], dv_acc[RT][PER_LANE];
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        // A tile past num_registers re-reads the tile's first key (always valid)
        // and its result is never stored.
        const int kj = key0 + (j < nr ? j : 0);
        k_reg[j] = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, kj) + off);
        v_reg[j] = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, kj) + off);
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) {
            dk_acc[j][t] = 0.0;
            dv_acc[j][t] = 0.0;
        }
    }

    // Every query attends every register key. Each split owns a contiguous slice
    // of the query range; groups stride within it. All lanes of a group share
    // group_in_block, so they take the same number of iterations and stay
    // converged for the shuffles.
    // Queries [0, q_limit): seq_len, or num_registers when the spatial queries'
    // part is fused into the dQ kernel (fuse_reg_dkv).
    const int q_per_split = (q_limit + q_splits - 1) / q_splits;
    const int q_begin = split * q_per_split;
    const int q_end   = min(q_limit, q_begin + q_per_split);
    for (int query_idx = q_begin + group_in_block; query_idx < q_end;
         query_idx += groups_per_block) {
        const acc_t* _l = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        acc_t max_logit, l_sum;
        swa_l_load2(_l, (size_t)0, max_logit, l_sum);
        if (l_sum == 0.0 || isinf(max_logit)) continue;
        // acc_t literal: an unsuffixed 1.0 would make this an fp64 division.
        const acc_t exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;
        const acc_t d_i = d_ptr[batch_head_idx * seq_len + query_idx];
        const vec_t _q = SWA_VEC_LD(q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off);
        const vec_t _go = SWA_VEC_LD(grad_output_ptr + SWA_ROW(row_base, row_stride, query_idx) + off);

        #pragma unroll
        for (int j = 0; j < RT; ++j) {
            SWA_G_SCORE_AND_DS(_q, _go, k_reg[j], v_reg[j], _p, _ds)
            #pragma unroll
            for (int t = 0; t < PER_LANE; ++t) {
                dk_acc[j][t] += _ds * static_cast<acc_t>(_q[t]);
                dv_acc[j][t] += _p  * static_cast<acc_t>(_go[t]);
            }
        }
    }

    // The full-size path writes [B,S,H,D] fp32 tensors (grad_seq_len=S); the
    // compact path writes [B,R,H,D] (grad_seq_len=R). Input addressing still
    // uses the original seq_len above.
    const size_t grad_row_base = swa_row_base(batch_head_idx, heads, grad_seq_len,
                                              head_dim, head_stride);
    #pragma unroll
    for (int j = 0; j < RT; ++j) {
        if (j >= nr) break;
        acc_t* grad_k_j = grad_k_ptr + SWA_ROW(grad_row_base, row_stride, key0 + j) + off;
        acc_t* grad_v_j = grad_v_ptr + SWA_ROW(grad_row_base, row_stride, key0 + j) + off;
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) {
            ATOMIC_ADD_ACC(&grad_k_j[t], dk_acc[j][t]);
            ATOMIC_ADD_ACC(&grad_v_j[t], dv_acc[j][t]);
        }
    }
}

template <typename scalar_t>
__global__ void merge_register_dkv_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ compact_k,
    const typename swa_acc<scalar_t>::type* __restrict__ compact_v,
    scalar_t* __restrict__ grad_k, scalar_t* __restrict__ grad_v,
    int heads, int seq_len, int head_dim, int num_registers,
    int head_stride, int row_stride,
    const float* __restrict__ slots_k = nullptr, const float* __restrict__ slots_v = nullptr,
    int nslots = 0) {
    const int batch_head_idx = blockIdx.x / num_registers;
    const int key_idx = blockIdx.x % num_registers;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const size_t src_base = swa_row_base(batch_head_idx, heads, num_registers,
                                         head_dim, head_stride);
    const size_t src = SWA_ROW(src_base, row_stride, key_idx) + d;
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                         head_dim, head_stride);
    const size_t dst = SWA_ROW(row_base, row_stride, key_idx) + d;
    auto gk = compact_k[src], gv = compact_v[src];
    // Fused partials (fuse_reg_dkv): [bh][slot][register][head_dim].
    for (int sl = 0; sl < nslots; ++sl) {
        const size_t o = (((size_t)batch_head_idx * nslots + sl) * num_registers + key_idx)
                         * head_dim + d;
        gk += slots_k[o];
        gv += slots_v[o];
    }
    grad_k[dst] = static_cast<scalar_t>(gk);
    grad_v[dst] = static_cast<scalar_t>(gv);
}

// C++ dispatcher for backward pass
// Same split as swa_forward_typed: one instantiation per dtype (kernel_bwd_*.cu).
template <typename scalar_t>
std::vector<at::Tensor> swa_backward_typed(
    at::Tensor grad_output, at::Tensor q, at::Tensor k, at::Tensor v,
    at::Tensor output, at::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {

    const int batch_size = q.size(0);
    const int seq_len = q.size(1);
    const int embed_dim = q.size(2);
    const int head_dim = embed_dim / heads;

    // Same checks as the forward dispatcher (fixed-size per-thread arrays).
    TORCH_CHECK(head_dim <= 256, "head_dim cannot exceed 256");
    TORCH_CHECK(spatial_dims.size() <= 8, "spatial_dims supports at most 8 dimensions");



    // ---- row addressing (see swa_row_base) --------------------------------
    // The caller's native layout: q/k/v/output/grad_* are [batch, seq, heads,
    // head_dim], i.e. [batch, seq, embed_dim] viewed with the heads split out.
    const int head_stride = head_dim;
    const int row_stride  = heads * head_dim;

    auto grad_output_cont = grad_output.contiguous();
    auto q_cont = q.contiguous();
    auto k_cont = k.contiguous();
    auto v_cont = v.contiguous();

    // .view() only, as in the forward.
    auto grad_output_reshaped = grad_output_cont.view({batch_size, seq_len, heads, head_dim});
    auto q_reshaped = q_cont.view({batch_size, seq_len, heads, head_dim});
    auto k_reshaped = k_cont.view({batch_size, seq_len, heads, head_dim});
    auto v_reshaped = v_cont.view({batch_size, seq_len, heads, head_dim});

    // Zeros (not empty) where needed: the dq kernel returns early for queries
    // that attended nothing, and the dkv kernels only launch when there is at
    // least one key of that kind.
    auto opts = q.options();
    // grad_q needs no zero fill without registers: every query then attends at
    // least itself, so the dQ kernels write every row (the scalar/grouped ones skip
    // a row only for non-finite scores).
    const bool skip_zero_fill = num_registers == 0;
    auto grad_q_reshaped = skip_zero_fill
                ? at::empty({batch_size, seq_len, heads, head_dim}, opts)
                : at::zeros({batch_size, seq_len, heads, head_dim}, opts);
    // fp32 accumulation buffers (see ATOMIC_ADD_ACC), narrowed to q's dtype at
    // the end of this function once every atomic has landed.
    auto gacc_dtype = (q.scalar_type() == at::kDouble) ? at::kDouble : at::kFloat;
    auto gopts = opts.dtype(gacc_dtype);   // still fp32: partial_dq needs it
    // grad_k/grad_v need fp32 only for the register keys' ATOMIC_ADD_ACC. Sequence
    // keys are stored exactly once by a key-parallel kernel, so they go straight
    // into scalar_t buffers; register-key rows get a compact fp32 buffer
    // (see swa_grad_dst). The grouped register kernel writes that compact layout;
    // the thread-per-key fallback (head_dims without a grouped instantiation)
    // accumulates into full-sequence fp32 buffers instead.
    const bool compact_register_grads = num_registers > 0 && swa_use_grouped(head_dim);
    const bool narrow_grads = (num_registers == 0) || compact_register_grads;
    auto gbuf_opts = opts.dtype(narrow_grads ? q.scalar_type() : gacc_dtype);
    auto grad_k_reshaped = compact_register_grads
        ? at::empty({batch_size, seq_len, heads, head_dim}, gbuf_opts)
        : at::zeros({batch_size, seq_len, heads, head_dim}, gbuf_opts);
    auto grad_v_reshaped = compact_register_grads
        ? at::empty({batch_size, seq_len, heads, head_dim}, gbuf_opts)
        : at::zeros({batch_size, seq_len, heads, head_dim}, gbuf_opts);
    // Only register-key rows need atomic accumulation: the compact path keeps
    // those R rows in fp32 and lets spatial dKV write the full scalar buffers.
    auto register_grad_k = compact_register_grads
        ? at::zeros({batch_size, num_registers, heads, head_dim}, gopts)
        : grad_k_reshaped;
    auto register_grad_v = compact_register_grads
        ? at::zeros({batch_size, num_registers, heads, head_dim}, gopts)
        : grad_v_reshaped;
    const int register_grad_seq_len = compact_register_grads ? num_registers : seq_len;

    // Same "empty spatial_dims means plain 1D" convention as forward. Must match
    // exactly, or forward and backward disagree on which keys each query attended.
    std::vector<int> effective_spatial_dims = spatial_dims;
    if (effective_spatial_dims.empty()) {
        effective_spatial_dims.push_back(seq_len - num_registers);
    }

    // Keep spatial_dims_tensor alive for kernel duration
    at::Tensor spatial_dims_tensor;
    const int* spatial_dims_ptr = nullptr;
    int num_spatial_dims = effective_spatial_dims.size();
    const SwaKernelArm swa_kernel_arm = resolve_kernel_arm(num_spatial_dims);

    if (num_spatial_dims > 0) {
        spatial_dims_tensor = at::tensor(effective_spatial_dims, at::dtype(at::kInt).device(q.device()));
        spatial_dims_ptr = spatial_dims_tensor.data_ptr<int>();
    }

    // The forward returns this layout, so a view suffices.
    auto output_reshaped = output.view({batch_size, seq_len, heads, head_dim});
    // L stays in the [batch, heads, seq, 2] layout the forward wrote it in; do
    // not view it as [batch, seq, heads, 2] (same element count, wrong mapping).
    auto L_reshaped = L.contiguous();

    // D_i = dL/dO_i . O_i, needed by all three kernels; computed once here.
    // Fused kernel rather than `(dO * O).sum(-1)`, which would materialise the full
    // elementwise product in DRAM. Kept in fp32 (acc_t), not narrowed to scalar_t.
    auto d_dtype = (q.scalar_type() == at::kDouble) ? at::kDouble : at::kFloat;
    auto D = at::empty({batch_size, heads, seq_len}, opts.dtype(d_dtype));
    {
        const int64_t d_rows = (int64_t)batch_size * heads * seq_len;
        const int d_threads = 128;                       // 4 warps, one row each
        const dim3 d_blocks((unsigned)((d_rows + (d_threads / 32) - 1) / (d_threads / 32)), 1, 1);
        ([&] {
            using acc_ptr_t = typename swa_acc<scalar_t>::type;
            backward_dot_do_o_kernel<scalar_t><<<d_blocks, d_threads>>>(
                grad_output_reshaped.data_ptr<scalar_t>(),
                output_reshaped.data_ptr<scalar_t>(),
                D.data_ptr<acc_ptr_t>(), d_rows, head_dim, heads, seq_len,
                head_stride, row_stride);
        })();
        CUDA_CHECK(cudaGetLastError());
    }


    // Same token-count check as the forward dispatcher: a mismatch would read and
    // write past the end of the tensors.
    {
        int64_t spatial = 1;
        for (int d : effective_spatial_dims) spatial *= d;
        int64_t declared = num_registers + spatial;
        TORCH_CHECK(declared == seq_len,
            "sliding_window_attention: token count does not match the declared layout. "
            "Got seq_len=", seq_len, " but num_registers(", num_registers,
            ") + prod(spatial_dims)=", spatial, " = ", declared,
            ". Every token must be either a register or a spatial grid cell.");
    }

    const int num_seq_keys = seq_len - num_registers;
    const int dq_threads = 256;
    const dim3 dq_blocks((batch_size * heads * seq_len + dq_threads - 1) / dq_threads, 1, 1);

    // Grouped-kernel geometry. Same head_dim rule as the forward: both dispatchers
    // must take the same path (the neighbour sets are identical either way, but
    // rounding differs).
    const bool use_grouped = swa_use_grouped(head_dim);
    const int bwd_group = use_grouped ? swa_group_for(head_dim) : 1;
    const int64_t dq_g_total =
        static_cast<int64_t>(batch_size) * heads * seq_len * bwd_group;
    const dim3 dq_g_blocks(static_cast<unsigned>((dq_g_total + dq_threads - 1) / dq_threads), 1, 1);
    const int64_t dkv_g_total =
        static_cast<int64_t>(batch_size) * heads * (num_seq_keys > 0 ? num_seq_keys : 1) * bwd_group;
    const dim3 dkv_g_blocks(static_cast<unsigned>((dkv_g_total + dq_threads - 1) / dq_threads), 1, 1);
    // The dkv kernel holds four head_dim-sized register arrays (k, v, dk, dv)
    // versus dq's three; a 128-thread block packs better at that register count.
    const int dkv_threads = 128;
    const dim3 dkv_blocks(
        (batch_size * heads * (num_seq_keys > 0 ? num_seq_keys : 1) + dkv_threads - 1) / dkv_threads, 1, 1);

#define LAUNCH_BACKWARD(MAX_HD)                                                          \
    backward_dq_kernel<scalar_t, MAX_HD><<<dq_blocks, dq_threads>>>(                     \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),      \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),                \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                         \
        grad_q_reshaped.data_ptr<scalar_t>(),                                            \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                            \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims);                 \
    if (num_seq_keys > 0) {                                                              \
        backward_dkv_kernel<scalar_t, MAX_HD><<<dkv_blocks, dkv_threads>>>(              \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                     \
            gk_dst, gv_dst,  \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims);             \
    }                                                                                    \
    if (num_registers > 0) {                                                             \
        backward_dkv_registers_kernel<scalar_t, MAX_HD>                                  \
            <<<batch_size * heads * num_registers, SWA_DKV_REG_THREADS>>>(               \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                     \
            grad_k_reshaped.data_ptr<acc_ptr_t>(), grad_v_reshaped.data_ptr<acc_ptr_t>(),  \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers);                        \
    }

    // ---- tensor-core backward geometry ---------------------------------
    // Same tiling as the forward; both dispatchers must agree on the path.
    std::string mma_reason_b;
    const bool use_mma = swa_use_mma(q.scalar_type(), head_dim, num_spatial_dims,
                                     effective_spatial_dims, &mma_reason_b);
    if (!use_mma && swa_env_flag("SWA_FORCE_MMA")) {
        TORCH_CHECK(false, "SWA_FORCE_MMA is set but the tensor-core backward "
                    "was not selected: ", mma_reason_b);
    }
    // The two backward passes gate INDEPENDENTLY: the dK/dV kernel holds two
    // head_dim accumulators plus tile-resident K and V fragments, which does not
    // fit in registers at head_dim 128, so it keeps the WMMA path there while dQ
    // still gets the register one.
    const bool bwd_is_bf16 = (q.scalar_type() == at::ScalarType::BFloat16);
    const bool use_reg_common = use_mma
        && swa_device_supports_mma_reg(bwd_is_bf16)
        && !swa_env_flag("SWA_DISABLE_MMA_REG");
    const bool use_bdq_reg  = use_reg_common && swa_mma_reg_head_dim_ok(head_dim);
    const bool use_bdkv_reg = use_reg_common && swa_mma_reg_dkv_head_dim_ok(head_dim);

    int mma_tiles_per_row = 0, mma_tiles_total = 0;
    // WMMA kernels and the per-warp register dQ use independent 1x16 tiles
    // (mma_tiles_*). The register dQ (ranks 2-6) and dKV kernels use TPxTL tiles
    // with their own grids: TP rows on the second-to-last axis x 16/TP on the last.
    // The tile only dilates the last two axes, so the geometry is rank-independent.
    // dQ: TP=4 (beat 2 and 8). dKV: TP=4 (beat 1 and 8); rank 1 has no
    // second-to-last axis, so its dKV key tile is the 1x16 strip (TP=1).
    // SWA_LAUNCH_BDQ_REG / SWA_LAUNCH_BDKV_REG instantiate exactly these.
    const bool bdq_tp_tile = swa_kernel_arm == SwaKernelArm::kRank2
        || swa_kernel_arm == SwaKernelArm::kRank3 || swa_kernel_arm == SwaKernelArm::kRank4
        || swa_kernel_arm == SwaKernelArm::kRank5 || swa_kernel_arm == SwaKernelArm::kRank6;
    constexpr int bdq_tp = 4;
    const int bdkv_tp = (num_spatial_dims >= 2) ? 4 : 1;
    int bdkv_tiles_per_row = 0, bdkv_prev_blocks = 1;
    int64_t bdkv_tiles_total = 0;
    int bdq_tp_tiles_per_row = 0, bdq_tp_prev_blocks = 1;
    int64_t bdq_tp_tiles_total = 0;
    int bdq_warps = 0, bdkv_warps = 0;
    int64_t bdq_blocks = 0, bdkv_blocks = 0;
    size_t bdq_smem = 0, bdkv_smem = 0;
    if (use_mma) {
        const int G_last = (int)effective_spatial_dims.back();
        int n_spatial = 1;
        for (auto d : effective_spatial_dims) n_spatial *= (int)d;
        mma_tiles_per_row = (G_last + SWA_MMA_TILE - 1) / SWA_MMA_TILE;
        mma_tiles_total = mma_tiles_per_row * (n_spatial / G_last);
        {
            const int G_prev = (num_spatial_dims >= 2)
                             ? (int)effective_spatial_dims[num_spatial_dims - 2] : 1;
            const int64_t outer = (int64_t)n_spatial / G_last / G_prev;
            const int dkv_tl = SWA_MMA_TILE / bdkv_tp;
            bdkv_tiles_per_row = (G_last + dkv_tl - 1) / dkv_tl;
            bdkv_prev_blocks   = (G_prev + bdkv_tp - 1) / bdkv_tp;
            bdkv_tiles_total   = (int64_t)bdkv_tiles_per_row * bdkv_prev_blocks * outer;
        }
        if (bdq_tp_tile) {
            const int G_prev = (int)effective_spatial_dims[num_spatial_dims - 2];
            const int64_t outer = (int64_t)n_spatial / G_last / G_prev;
            const int dq_tl = SWA_MMA_TILE / bdq_tp;
            bdq_tp_tiles_per_row = (G_last + dq_tl - 1) / dq_tl;
            bdq_tp_prev_blocks   = (G_prev + bdq_tp - 1) / bdq_tp;
            bdq_tp_tiles_total   = (int64_t)bdq_tp_tiles_per_row * bdq_tp_prev_blocks * outer;
        }
        // The pipelined dKV kernel needs a second Q/dO buffer per warp, but only on
        // the specialized ranks (the generic walk, ranks 7/8, keeps the single-buffer
        // layout) and only on SWA_DKV_PIPE_MIN_ARCH+. The host size must be >= the
        // kernel's per-warp stride. The kernel checks __CUDA_ARCH__, which can only
        // be >= the minimum on such a device; the other mismatch (a newer GPU running
        // PTX built for an older arch) over-allocates, which is safe.
        const bool dkv_pipe = swa_kernel_arm != SwaKernelArm::kGeneric &&
                              swa_device_arch_x100() >= SWA_DKV_PIPE_MIN_ARCH;
        const size_t dq_per_warp  = use_bdq_reg  ? swa_mma_bdq_reg_smem(head_dim)
                                                 : swa_mma_bdq_smem(head_dim);
        const size_t dkv_per_warp = use_bdkv_reg ? swa_mma_bdkv_reg_smem(head_dim, dkv_pipe)
                                                 : swa_mma_bdkv_smem(head_dim);
        bdq_warps  = swa_mma_warps_per_block(dq_per_warp);
        bdkv_warps = swa_mma_warps_per_block(dkv_per_warp);
        bdq_smem  = dq_per_warp  * bdq_warps;
        bdkv_smem = dkv_per_warp * bdkv_warps;
        // The register dQ launches the TPxTL kernel exactly when bdq_tp_tile
        // (SWA_LAUNCH_BDQ_REG), whose grid is bdq_tp_tiles_total; every other dQ
        // kernel uses the 1x16 grid.
        const int64_t dq_need = (use_bdq_reg && bdq_tp_tile)
                              ? (int64_t)batch_size * heads * bdq_tp_tiles_total
                              : (int64_t)batch_size * heads * mma_tiles_total;
        bdq_blocks = (dq_need + bdq_warps - 1) / bdq_warps;
        const int64_t dkv_need = use_bdkv_reg
                               ? (int64_t)batch_size * heads * bdkv_tiles_total
                               : (int64_t)batch_size * heads * mma_tiles_total;
        bdkv_blocks = (dkv_need + bdkv_warps - 1) / bdkv_warps;
    }

// Per-warp register dQ (1x16 strip, mma_tiles_* grid): rank 1 (RANK1) and the
// generic ranks 7/8. The head dimension is a compile-time constant so the
// accumulator stays in registers.
#define SWA_LAUNCH_BDQ_REG_PERWARP(HDV, R1)                                          \
    backward_dq_kernel_mma_reg_perwarp<scalar_t, HDV, R1>                            \
        <<<(unsigned)bdq_blocks, (unsigned)(32 * bdq_warps), bdq_smem>>>(             \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                   \
        grad_q_reshaped.data_ptr<scalar_t>(),                                        \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,               \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, (int)mma_tiles_total)

// TPxTL register dQ (ranks 2-6, TP = bdq_tp). The tile only dilates the last two
// axes, so one kernel body covers every rank. Needs its OWN tile-count grid
// (bdq_tp_*), never mma_tiles_*/bdkv_*.
#define SWA_LAUNCH_BDQ_REG_TP(HDV, R2, R3, R4, R5, R6)                              \
    backward_dq_kernel_mma_reg_tp<scalar_t, HDV, bdq_tp, R2, R3, R4, R5, R6>         \
        <<<(unsigned)bdq_blocks, (unsigned)(32 * bdq_warps), bdq_smem>>>(            \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),           \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                  \
        grad_q_reshaped.data_ptr<scalar_t>(),                                       \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,              \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,             \
        bdq_tp_tiles_per_row, (int)bdq_tp_tiles_total, bdq_tp_prev_blocks,          \
        fuse_reg_dkv ? reg_dk_slots.data_ptr<float>() : nullptr,                    \
        fuse_reg_dkv ? reg_dv_slots.data_ptr<float>() : nullptr,                    \
        SWA_REG_DKV_SLOTS)

// Must take the TPxTL kernel exactly when bdq_tp_tile (the grid was sized from it).
#define SWA_LAUNCH_BDQ_REG(HDV)                                                      \
    do {                                                                             \
        if (swa_kernel_arm == SwaKernelArm::kRank1) {                                \
            SWA_LAUNCH_BDQ_REG_PERWARP(HDV, true);                                   \
        } else if (swa_kernel_arm == SwaKernelArm::kRank2) {                         \
            SWA_LAUNCH_BDQ_REG_TP(HDV, true, false, false, false, false);            \
        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                         \
            SWA_LAUNCH_BDQ_REG_TP(HDV, false, true, false, false, false);            \
        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                         \
            SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, true, false, false);            \
        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                         \
            SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, false, true, false);            \
        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                         \
            SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, false, false, true);            \
        } else {                                                                     \
            SWA_LAUNCH_BDQ_REG_PERWARP(HDV, false);                                  \
        }                                                                            \
    } while (0)

#define SWA_BDKV_REG_ARGS                                                            \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            gk_dst, gv_dst,                                                          \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,           \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims,          \
            bdkv_tiles_per_row, (int)bdkv_tiles_total, bdkv_prev_blocks,             \
            fuse_reg_dq ? reg_dq_slots.data_ptr<float>() : nullptr, SWA_REG_DKV_SLOTS

#define SWA_LAUNCH_BDKV_REG_K(HDV, TPV, I32, R1, R2, R3, R4, R5, R6)                \
    backward_dkv_kernel_mma_reg<scalar_t, HDV, TPV, I32, R1, R2, R3, R4, R5, R6>     \
        <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS)

// Ranks 2-6 (compile-time walk) and the generic ranks 7/8, all at TP=4.
#define SWA_LAUNCH_BDKV_REG_TP4(HDV, I32)                                            \
    do {                                                                             \
        if (swa_kernel_arm == SwaKernelArm::kRank2) {                                \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, true, false, false, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                         \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, false, true, false, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                         \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, false, false, true, false, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                         \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, false, false, false, true, false); \
        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                         \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, false, false, false, false, true); \
        } else {                                                                     \
            SWA_LAUNCH_BDKV_REG_K(HDV, 4, I32, false, false, false, false, false, false); \
        }                                                                            \
    } while (0)

// Register dK/dV. Must match bdkv_tp, from which the grid was sized: rank 1 takes
// the 1x16 key strip (TP=1), every other rank the 4x4 tile (TP=4). HD64 uses
// signed-32 staging offsets (INDEX32) when every element offset of the tensor fits;
// a larger HD64 tensor falls back to the generic walk (no 64-bit rank-specialized
// instantiation).
#define SWA_LAUNCH_BDKV_REG(HDV)                                                     \
    do {                                                                             \
        if (swa_kernel_arm == SwaKernelArm::kRank1) {                                \
            SWA_LAUNCH_BDKV_REG_K(HDV, 1, false, true, false, false, false, false, false); \
        } else if constexpr ((HDV) == 64) {                                          \
            if ((int64_t)batch_size * seq_len * heads * head_dim <= 0x7fffffffLL) {  \
                SWA_LAUNCH_BDKV_REG_TP4(64, true);                                   \
            } else {                                                                 \
                SWA_LAUNCH_BDKV_REG_K(64, 4, false, false, false, false, false, false, false); \
            }                                                                        \
        } else {                                                                     \
            SWA_LAUNCH_BDKV_REG_TP4(HDV, false);                                     \
        }                                                                            \
    } while (0)

// Register-token gradients, shared by the tensor-core and grouped paths:
//   * register KEYS' dK/dV: backward_dkv_registers_kernel_grouped over the query
//     range [0, dkv_reg_qlimit) (the spatial queries' part is fused into the dQ
//     kernel when fuse_reg_dkv), atomics into the compact fp32 buffers;
//   * register QUERIES' dQ: split over key chunks, then summed by the merge (the
//     dQ kernels skip these queries; the spatial keys' part is fused into the dKV
//     kernel when fuse_reg_dq).
#define SWA_LAUNCH_REGISTER_GRADS(PL, GRP)                                           \
    if (num_registers > 0) {                                                         \
        backward_dkv_registers_kernel_grouped<scalar_t, PL, GRP>                     \
            <<<batch_size * heads * ((num_registers + SWA_DKV_REG_RT - 1) / SWA_DKV_REG_RT) \
               * dkv_reg_splits, SWA_DKV_REG_THREADS>>>(                             \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            register_grad_k.data_ptr<acc_ptr_t>(), register_grad_v.data_ptr<acc_ptr_t>(), \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, \
            dkv_reg_splits, register_grad_seq_len, dkv_reg_qlimit);                  \
        const int64_t _rthreads = reg_base / num_registers                          \
            * ((num_registers + SWA_REG_DQ_RT - 1) / SWA_REG_DQ_RT) * reg_splits * (GRP); \
        const dim3 _rblocks(static_cast<unsigned>((_rthreads + 255) / 256), 1, 1);   \
        backward_dq_registers_split_kernel<scalar_t, PL, GRP><<<_rblocks, dq_threads>>>( \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            partial_dq.data_ptr<acc_ptr_t>(),                                        \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits, \
            fuse_reg_dq ? num_registers : seq_len);                                  \
        const dim3 _mblocks(static_cast<unsigned>(reg_base), 1, 1);                  \
        const dim3 _mthreads(static_cast<unsigned>(head_dim), 1, 1);                 \
        merge_register_dq_kernel<scalar_t><<<_mblocks, _mthreads>>>(                 \
            partial_dq.data_ptr<acc_ptr_t>(), grad_q_reshaped.data_ptr<scalar_t>(),  \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits, \
            fuse_reg_dq ? reg_dq_slots.data_ptr<float>() : nullptr,                  \
            fuse_reg_dq ? SWA_REG_DKV_SLOTS : 0);                                    \
    }

#define LAUNCH_BACKWARD_MMA(PL, GRP)                                                 \
    if (use_bdq_reg) {                                                               \
        switch (head_dim) {                                                          \
            case 16:  SWA_LAUNCH_BDQ_REG(16);  break;                                \
            case 32:  SWA_LAUNCH_BDQ_REG(32);  break;                                \
            case 64:  SWA_LAUNCH_BDQ_REG(64);  break;                                \
            default:  SWA_LAUNCH_BDQ_REG(128); break;                                \
        }                                                                            \
    } else                                                                           \
    backward_dq_kernel_mma<scalar_t>                                                 \
        <<<(unsigned)bdq_blocks, (unsigned)(32 * bdq_warps), bdq_smem>>>(            \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                   \
        grad_q_reshaped.data_ptr<scalar_t>(),                                        \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,               \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, mma_tiles_total);                                         \
    if (num_seq_keys > 0) {                                                          \
        if (use_bdkv_reg) {                                                          \
            /* swa_mma_reg_dkv_head_dim_ok: 16/32/64 only (two accumulators   */    \
            /* plus tile-resident K/V fragments do not fit at 128).            */    \
            switch (head_dim) {                                                      \
                case 16:  SWA_LAUNCH_BDKV_REG(16); break;                            \
                case 32:  SWA_LAUNCH_BDKV_REG(32); break;                            \
                default:  SWA_LAUNCH_BDKV_REG(64); break;                            \
            }                                                                        \
        } else                                                                       \
        backward_dkv_kernel_mma<scalar_t>                                            \
            <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(     \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            gk_dst, gv_dst,                                                          \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,           \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims,          \
            mma_tiles_per_row, mma_tiles_total);                                     \
    }                                                                                \
    SWA_LAUNCH_REGISTER_GRADS(PL, GRP)

#define LAUNCH_BACKWARD_GROUPED(PL, GRP)                                                      \
    backward_dq_kernel_grouped<scalar_t, PL, GRP><<<dq_g_blocks, dq_threads>>>(               \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),      \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),                \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                         \
        grad_q_reshaped.data_ptr<scalar_t>(),                                            \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                   \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims);                 \
    if (num_seq_keys > 0) {                                                              \
        backward_dkv_kernel_grouped<scalar_t, PL, GRP><<<dkv_g_blocks, dq_threads>>>(    \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                   \
            gk_dst, gv_dst,                                                              \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,               \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims);             \
    }                                                                                    \
    SWA_LAUNCH_REGISTER_GRADS(PL, GRP)

    ([&] {
        using acc_ptr_t = typename swa_acc<scalar_t>::type;
        // Exactly one pointer of each pair is live; data_ptr<T>() THROWS on a
        // dtype mismatch, and the ternary only evaluates the branch it selects,
        // so this must stay a conditional expression rather than two calls.
        const swa_grad_dst<scalar_t> gk_dst{
            narrow_grads ? nullptr : grad_k_reshaped.data_ptr<acc_ptr_t>(),
            narrow_grads ? grad_k_reshaped.data_ptr<scalar_t>() : nullptr};
        const swa_grad_dst<scalar_t> gv_dst{
            narrow_grads ? nullptr : grad_v_reshaped.data_ptr<acc_ptr_t>(),
            narrow_grads ? grad_v_reshaped.data_ptr<scalar_t>() : nullptr};
        constexpr bool kFuseDtype = std::is_same<scalar_t, c10::Half>::value ||
                                    std::is_same<scalar_t, c10::BFloat16>::value;
        // Fused register-query dQ: the register dKV kernel (ranks 1-4) also runs
        // phase 1 (the register queries) for every spatial key tile; one register
        // chunk. bf16 only: register queries attend all N keys, so dS ~ 1/N, which
        // is fp16-subnormal at long sequences once cast for the MMA; the unfused
        // split kernel keeps fp32 for fp16.
        const bool fuse_reg_dq = std::is_same<scalar_t, c10::BFloat16>::value
            && use_mma && use_bdkv_reg
            && use_grouped && num_seq_keys > 0
            && num_registers > 0 && num_registers <= SWA_MMA_TILE
            // Not at ranks 5+: there the extra phase-1 work in dKV cost more than the
            // split kernel it replaces (6D: dKV 8.6 -> 10.3 ms).
            && swa_kernel_arm != SwaKernelArm::kRank5 && swa_kernel_arm != SwaKernelArm::kRank6
            && swa_kernel_arm != SwaKernelArm::kGeneric;
        at::Tensor reg_dq_slots;
        if (fuse_reg_dq)
            reg_dq_slots = at::zeros({(int64_t)batch_size * heads * SWA_REG_DKV_SLOTS
                                      * num_registers * head_dim}, opts.dtype(at::kFloat));
        const int64_t reg_base = static_cast<int64_t>(batch_size) * heads * num_registers;
        const int reg_splits = (num_registers > 0 && !fuse_reg_dq)
            ? swa_register_splits_target(static_cast<int64_t>(batch_size) * heads
                                  * ((num_registers + SWA_REG_DQ_RT - 1) / SWA_REG_DQ_RT), seq_len)
            : 1;
        // Fused register dK/dV: exactly the conditions under which
        // SWA_LAUNCH_BDQ_REG launches backward_dq_kernel_mma_reg_tp (register dQ,
        // which implies head_dim 16/32/64/128, at ranks 2-6), one register chunk,
        // compact fp32 register grads (the merge sums the slots).
        const bool fuse_reg_dkv = kFuseDtype && use_mma && use_bdq_reg && bdq_tp_tile
            && compact_register_grads
            && num_registers > 0 && num_registers <= SWA_MMA_TILE;
        at::Tensor reg_dk_slots, reg_dv_slots;
        if (fuse_reg_dkv) {
            const int64_t n = (int64_t)batch_size * heads * SWA_REG_DKV_SLOTS * num_registers * head_dim;
            reg_dk_slots = at::zeros({n}, opts.dtype(at::kFloat));
            reg_dv_slots = at::zeros({n}, opts.dtype(at::kFloat));
        }
        // Fused: the grouped kernel only covers the register queries [0, R).
        const int dkv_reg_qlimit = fuse_reg_dkv ? num_registers : seq_len;
        // Splits for the register dK/dV kernel, whose grid would otherwise be only
        // batch*heads*ceil(R/RT) blocks. It accumulates with ATOMIC_ADD_ACC, so
        // splitting the query range needs no merge pass. Fused, it only scans the R
        // register queries: one split.
        const int dkv_reg_splits = (num_registers > 0 && !fuse_reg_dkv)
            ? swa_register_splits_target((int64_t)batch_size * heads * num_registers, seq_len,
                                         SWA_DKV_REG_SPLIT_TARGET, SWA_DKV_REG_SPLIT_MAX)
            : 1;
        // Workspace for the register-query dQ split: one row per (register query,
        // split). The split kernel writes every row (zeros for a query that attended
        // nothing), and the merge sums them.
        at::Tensor partial_dq;
        if (num_registers > 0 && use_grouped) {
            partial_dq = at::zeros({reg_base * reg_splits, head_dim}, gopts);
        }
        // Same MAX_HEAD_DIM ladder as forward, for the same reason: a
        // compile-time bound is what lets the accumulators live in registers.
        constexpr bool kHasMma = std::is_same<scalar_t, c10::Half>::value ||
                                 std::is_same<scalar_t, c10::BFloat16>::value;
        bool mma_launched = false;
        if constexpr (kHasMma) {
            if (use_mma) {
                switch (head_dim) {
                    case 16:  LAUNCH_BACKWARD_MMA(SWA_SLICE_FOR(16),  SWA_GROUP_FOR(16));  break;
                    case 32:  LAUNCH_BACKWARD_MMA(SWA_SLICE_FOR(32),  SWA_GROUP_FOR(32));  break;
                    case 64:  LAUNCH_BACKWARD_MMA(SWA_SLICE_FOR(64),  SWA_GROUP_FOR(64));  break;
                    default:  LAUNCH_BACKWARD_MMA(SWA_SLICE_FOR(128), SWA_GROUP_FOR(128)); break;
                }
                mma_launched = true;
            }
        }
        if (mma_launched) {
            // LAUNCH_BACKWARD_MMA covered dq, dkv and both register paths.
        } else if (use_grouped) {
            switch (head_dim) {
                case 8:   LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(8),   SWA_GROUP_FOR(8));   break;
                case 16:  LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(16),  SWA_GROUP_FOR(16));  break;
                case 32:  LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(32),  SWA_GROUP_FOR(32));  break;
                case 64:  LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(64),  SWA_GROUP_FOR(64));  break;
                case 128: LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(128), SWA_GROUP_FOR(128)); break;
                default:  LAUNCH_BACKWARD_GROUPED(SWA_SLICE_FOR(256), SWA_GROUP_FOR(256)); break;
            }
        } else if (head_dim <= 8) {
            LAUNCH_BACKWARD(8);
        } else if (head_dim <= 16) {
            LAUNCH_BACKWARD(16);
        } else if (head_dim <= 32) {
            LAUNCH_BACKWARD(32);
        } else if (head_dim <= 64) {
            LAUNCH_BACKWARD(64);
        } else if (head_dim <= 128) {
            LAUNCH_BACKWARD(128);
        } else {
            LAUNCH_BACKWARD(256);
        }
        if (compact_register_grads) {
            const int64_t merge_blocks = static_cast<int64_t>(batch_size) * heads * num_registers;
            merge_register_dkv_kernel<scalar_t>
                <<<static_cast<unsigned>(merge_blocks), static_cast<unsigned>(head_dim)>>>(
                    register_grad_k.data_ptr<acc_ptr_t>(),
                    register_grad_v.data_ptr<acc_ptr_t>(),
                    grad_k_reshaped.data_ptr<scalar_t>(),
                    grad_v_reshaped.data_ptr<scalar_t>(),
                    heads, seq_len, head_dim, num_registers, head_stride, row_stride,
                    fuse_reg_dkv ? reg_dk_slots.data_ptr<float>() : nullptr,
                    fuse_reg_dkv ? reg_dv_slots.data_ptr<float>() : nullptr,
                    fuse_reg_dkv ? SWA_REG_DKV_SLOTS : 0);
        }
    })();
#undef LAUNCH_BACKWARD
#undef LAUNCH_BACKWARD_GROUPED
#undef LAUNCH_BACKWARD_MMA

    CUDA_CHECK(cudaGetLastError());
    if (swa_sync_after_launch()) CUDA_CHECK(cudaDeviceSynchronize());

    // grad_k/grad_v are already in the output layout; narrow only if they
    // were accumulated in fp32.
    auto final_grad_q = grad_q_reshaped.view({batch_size, seq_len, embed_dim});
    auto final_grad_k = (narrow_grads ? grad_k_reshaped
                                      : grad_k_reshaped.to(q.scalar_type()))
                            .view({batch_size, seq_len, embed_dim});
    auto final_grad_v = (narrow_grads ? grad_v_reshaped
                                      : grad_v_reshaped.to(q.scalar_type()))
                            .view({batch_size, seq_len, embed_dim});

    return {final_grad_q, final_grad_k, final_grad_v};
}
