#pragma once
// The whole kernel implementation: device helpers, kernels, and the dtype-templated
// host dispatchers swa_forward_typed / swa_backward_typed. Included by the per-dtype
// instantiation units (kernel_{fwd,bwd}_{f32,f64,f16,bf16}.cu) and by kernel.cu, which
// holds the runtime dtype dispatch. Split this way so the heavy fp16/bf16 tensor-core
// instantiations compile in parallel instead of in one translation unit.
// Slim per-operator ATen headers instead of <torch/extension.h>: this file is compiled
// by many units, once per GPU architecture, and the full torch headers dominate parse time.
#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/core/Tensor.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/tensor.h>
#include <ATen/ops/zeros.h>
#include <cstdlib>
#include <string>
#include <algorithm>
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

// ============================================================================
// Kernel arm selection: names the consequence of num_spatial_dims for dispatch, so
// forward and backward derive it the same way and cannot disagree. Each launch macro
// (forward, dQ, dKV) additionally keeps its own head_dim/TP eligibility guard.
//
// Numeric values are pinned (not just declaration order); a collision would
// silently misroute dispatch.
//
// Ranks 1-5 use the STATIC_DIMS specializations in kernel_mma.cuh. Rank 6 has one
// (kRank6) but it is slower than the generic walk, so it is not dispatched to;
// ranks 6 and 7/8 take kGeneric.
enum class SwaKernelArm {
    kGeneric = 0,  // unspecialized N-D neighbor walk: ranks 6, 7/8.
    kRank2 = 1,    // kernel_mma.cuh STATIC_DIMS=2 walk.
    kRank3 = 2,    // kernel_mma.cuh STATIC_DIMS=3 walk.
    kRank4 = 3,    // kernel_mma.cuh STATIC_DIMS=4 walk.
    kRank1 = 4,    // kernel_mma.cuh STATIC_DIMS=1 walk. 1D sequences
                   // (spatial_dims=None) resolve to num_spatial_dims=1.
    kRank5 = 5,    // kernel_mma.cuh STATIC_DIMS=5 walk.
    kRank6 = 6,    // kernel_mma.cuh STATIC_DIMS=6 walk. Correct but slower than
                   // kGeneric; not returned by resolve_kernel_arm().
};

__host__ __device__ inline SwaKernelArm resolve_kernel_arm(int num_spatial_dims) {
    if (num_spatial_dims == 1) return SwaKernelArm::kRank1;
    if (num_spatial_dims == 2) return SwaKernelArm::kRank2;
    if (num_spatial_dims == 3) return SwaKernelArm::kRank3;
    if (num_spatial_dims == 4) return SwaKernelArm::kRank4;
    if (num_spatial_dims == 5) return SwaKernelArm::kRank5;
    // num_spatial_dims == 6 falls through to kGeneric (see SwaKernelArm).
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

__device__ inline int coords_to_linear(const int* coords, const int* dims, int num_dims) {
    int linear_idx = 0;
    int multiplier = 1;
    for (int i = num_dims - 1; i >= 0; i--) {
        linear_idx += coords[i] * multiplier;
        multiplier *= dims[i];
    }
    return linear_idx;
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
static inline bool swa_device_supports_mma_reg(bool need_bf16);

static inline bool swa_device_supports_mma(bool need_bf16) {
    static int cc_major = -1, cc_minor = -1;
    if (cc_major < 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
        cc_major = prop.major; cc_minor = prop.minor;
    }
    const int cc = cc_major * 10 + cc_minor;
    return need_bf16 ? (cc >= 80) : (cc >= 70);
}

// sm_80 for fp16 too: mma.m16n8k16 does not exist on Turing (see kernel_mma_ptx.cuh).
static inline bool swa_device_supports_mma_reg(bool need_bf16) {
    if (!swa_device_supports_mma(need_bf16)) return false;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
    return (prop.major * 10 + prop.minor) >= 80;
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

// Warps per block for the MMA kernels.
//
// Shared memory is carved PER WARP and the warps of a block never cooperate, so
// the block size is a pure packing decision. Maximise warps per SM, not warps per
// block: e.g. at 12,672 B/warp and 100 KB of shared per SM, 3 warps/block gives
// 6 warps/SM but 2 warps/block gives 8.
static inline int swa_mma_warps_per_block(size_t per_warp) {
    if (per_warp == 0) return 1;
    static size_t smem_per_sm = 0;
    if (smem_per_sm == 0) {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            smem_per_sm = (size_t)prop.sharedMemPerMultiprocessor;
        if (smem_per_sm == 0) smem_per_sm = 48u * 1024u;
    }
    // No opt-in carveout is requested, so a block may not exceed 48 KB.
    const size_t per_block_cap = 48u * 1024u;
    int best = 1, best_warps_per_sm = 0;
    for (int w = 1; w <= 4; ++w) {
        const size_t need = per_warp * (size_t)w;
        if (need > per_block_cap) break;
        const int blocks = (int)(smem_per_sm / need);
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
    if (!swa_mma_head_dim_ok(head_dim)) { if (reason) *reason = "head_dim must be a multiple of 16 and <= 128"; return false; }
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
        // + merge). See SWA_REGISTER_SPLITS.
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
#define SWA_REGISTER_SPLIT_TARGET_GROUPS 8192
#define SWA_REGISTER_SPLIT_MIN_CHUNK     256
#define SWA_REGISTER_SPLIT_MAX           128

static inline int swa_register_splits(int64_t base_groups, int seq_len) {
    if (base_groups <= 0) return 1;
    int64_t want = (SWA_REGISTER_SPLIT_TARGET_GROUPS + base_groups - 1) / base_groups;
    int64_t cap  = seq_len / SWA_REGISTER_SPLIT_MIN_CHUNK;
    if (cap < 1) cap = 1;
    if (want > cap) want = cap;
    if (want > SWA_REGISTER_SPLIT_MAX) want = SWA_REGISTER_SPLIT_MAX;
    if (want < 1) want = 1;
    return static_cast<int>(want);
}

static inline int swa_register_splits_target(int64_t base_groups, int seq_len,
                                             int target_groups) {
    if (base_groups <= 0) return 1;
    int64_t want = (target_groups + base_groups - 1) / base_groups;
    int64_t cap  = seq_len / SWA_REGISTER_SPLIT_MIN_CHUNK;
    if (cap < 1) cap = 1;
    if (want > cap) want = cap;
    if (want > SWA_REGISTER_SPLIT_MAX) want = SWA_REGISTER_SPLIT_MAX;
    if (want < 1) want = 1;
    return static_cast<int>(want);
}

template <typename scalar_t, int PER_LANE, int GROUP>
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
    const int64_t total_groups =
        static_cast<int64_t>(batch_size) * heads * num_registers * num_splits;
    if (group_id >= total_groups) return;

    const int lane = thread_id % GROUP;
    const int off = lane * PER_LANE;

    // group_id = (slot * num_splits) + split_idx, slot = batch_head * nreg + rq
    const int split_idx = group_id % num_splits;
    const int slot = group_id / num_splits;
    const int query_idx = slot % num_registers;       // register queries are tokens [0, nreg)
    const int batch_head_idx = slot / num_registers;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int key_begin = split_idx * chunk;
    int key_end = key_begin + chunk;
    if (key_end > seq_len) key_end = seq_len;

    const scalar_t* q_i = q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off;
    const vec_t q_reg = SWA_VEC_LD(q_i);
    acc_t acc[PER_LANE];
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) acc[t] = 0.0;

    acc_t m_i = -INFINITY;
    acc_t l_i = 0.0;

    // Identical body to SWA_FWD_ONE_KEY; duplicated because that macro is
    // #undef'd at the end of forward_kernel_grouped and depends on its locals.
    for (int key_idx = key_begin; key_idx < key_end; ++key_idx) {
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        red_t _partial = 0;
        #pragma unroll
        for (int _t = 0; _t < PER_LANE; ++_t)
            _partial += static_cast<red_t>(q_reg[_t]) * static_cast<red_t>(_k[_t]);
        #pragma unroll
        for (int _m = GROUP / 2; _m > 0; _m >>= 1)
            _partial += __shfl_xor_sync(group_mask, _partial, _m, GROUP);
        acc_t _score = static_cast<acc_t>(_partial) * scale;
        SWA_SOFTMAX_RESCALE(acc_t, m_i, _score, _alpha, _beta)
        l_i = _alpha * l_i + _beta;
        #pragma unroll
        for (int _t = 0; _t < PER_LANE; ++_t)
            acc[_t] = _alpha * acc[_t] + _beta * static_cast<acc_t>(_v[_t]);
    }

    // UNNORMALISED - the merge divides once, after combining every split.
    acc_t* po = partial_out + static_cast<int64_t>(group_id) * head_dim + off;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) po[t] = acc[t];

    if (lane == 0) {
        acc_t* pml = partial_ml + static_cast<int64_t>(group_id) * 2;
        pml[0] = m_i;
        pml[1] = l_i;
    }
}

template <typename scalar_t>
__global__ void merge_register_splits_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ partial_out,
    const typename swa_acc<scalar_t>::type* __restrict__ partial_ml,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits) {

    using acc_t = typename swa_acc<scalar_t>::type;

    const int slot = blockIdx.x;                       // batch_head * nreg + rq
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

    acc_t m = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        acc_t ms = partial_ml[(base + s) * 2];
        acc_t ls = partial_ml[(base + s) * 2 + 1];
        if (ls > 0.0 && ms > m) m = ms;
    }

    acc_t l = 0.0, total = 0.0;
    if (!isinf(m)) {
        for (int s = 0; s < num_splits; ++s) {
            acc_t ms = partial_ml[(base + s) * 2];
            acc_t ls = partial_ml[(base + s) * 2 + 1];
            if (ls <= 0.0) continue;                   // empty or all -inf split
            acc_t w = exp(ms - m);
            l += ls * w;
            total += partial_out[(base + s) * head_dim + d] * w;
        }
    }

    const bool degenerate = (l == 0.0 || isinf(m));
    output_ptr[SWA_ROW(row_base, row_stride, query_idx) + d] =
        degenerate ? static_cast<scalar_t>(0.0) : static_cast<scalar_t>(total / l);

    // Matches forward_kernel_grouped: one writer per (query, stat).
    if (d == 0) {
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
    // The register-resident kernel needs ldmatrix (sm_75) on top of the mma
    // itself, and is only instantiated for head_dims whose accumulator register
    // count is a compile-time constant. Anything else keeps the wmma kernel
    // (also forced by SWA_DISABLE_MMA_REG=1).
    const bool use_mma_reg = use_mma
        && swa_mma_reg_head_dim_ok(head_dim)
        && swa_device_supports_mma_reg(q.scalar_type() == at::ScalarType::BFloat16)
        && !swa_env_flag("SWA_DISABLE_MMA_REG");

    int mma_tiles_per_row = 0, mma_tiles_total = 0, mma_warps_per_block = 0;
    int mma_prev_blocks = 1, mma_blocks_per_bh = 0;
    int64_t mma_blocks = 0; size_t mma_smem = 0;
    // Volumetric DL tile (rank 3/4 forward only, see forward_kernel_mma_reg_dl).
    // Off unless SWA_MMA_DL>1, the shape is rank 3/4, and the smem fits 48 KB.
    bool use_mma_dl = false;
    int mma_dl = 1, mma_depth_blocks = 1, mma_blocks_per_bh_dl = 0;
    int64_t mma_blocks_dl = 0; size_t mma_smem_dl = 0;
    // Cooperative-BW forward extended to axis 0 (rank 4 only, see
    // forward_kernel_mma_reg_bw4): more warps sharing a bigger staged key box.
    bool use_mma_bw4 = false;
    int mma_bw0 = 1, mma_axis0_blocks = 1, mma_blocks_per_bh_bw4 = 0;
    int64_t mma_blocks_bw4 = 0; size_t mma_smem_bw4 = 0;
    // Keys-per-chunk (NKT) is a template parameter but only NKT=2 is instantiated,
    // so there is deliberately no env knob for it.
    // Query tile is TP (second-to-last axis) x 16/TP (last axis); a square tile
    // issues fewer q-k pairs for the same output. Default TP=4.
    constexpr int mma_skip = 1;
    constexpr int mma_walk_all = 0;
    static const int mma_tp_env = swa_env_int("SWA_MMA_TP", 4, 1, 4);
    int mma_tp = mma_tp_env;
    if (mma_tp != 1 && mma_tp != 2 && mma_tp != 4) mma_tp = 4;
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
            if (num_spatial_dims < 2) mma_tp = 1;
            mma_warps_per_block = swa_mma_block_warps(window_size, num_spatial_dims,
                                                      mma_tp);
            // Rank 1 has no second-to-last axis to tile, so BW>1 would leave
            // every extra warp with no queries; the override must not force that.
            if (num_spatial_dims >= 2) {
                static const int bw_env = swa_env_int("SWA_MMA_BW", 0, 1, 8);
                if (bw_env == 1 || bw_env == 2 || bw_env == 4 || bw_env == 8)
                    mma_warps_per_block = bw_env;
            }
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
            // Only used by the occupancy/limit checks below; the register
            // launch computes its own from its template arguments.
            mma_smem = swa_mma_fwd_coop_smem(head_dim, mma_warps_per_block, 2);
            mma_blocks = (int64_t)batch_size * heads * mma_blocks_per_bh;

            // Volumetric DL tile: dilate one more axis (last_ax-2, "depth") beyond
            // TP/TL. Rank 3/4 only, and only at HD64/TP4 (the instantiated
            // combination, see SWA_LAUNCH_MMA_REG_DL). DL=3 is rank-3 only.
            //
            // NOT `static` (unlike SWA_MMA_TP/SWA_MMA_BW): callers may change this
            // env var between calls within one process.
            const int mma_dl_env = swa_env_int("SWA_MMA_DL", 1, 1, 3);
            mma_dl = (mma_dl_env == 3) ? 3 : (mma_dl_env == 2) ? 2 : 1;
            if (mma_dl == 3 && swa_kernel_arm != SwaKernelArm::kRank3) mma_dl = 2;
            if (mma_dl > 1 && head_dim == 64 && mma_tp == 4
                && (swa_kernel_arm == SwaKernelArm::kRank3
                    || swa_kernel_arm == SwaKernelArm::kRank4)) {
                const int depth_ax = num_spatial_dims - 3;
                const int G_depth = (int)effective_spatial_dims[depth_ax];
                mma_depth_blocks = (G_depth + mma_dl - 1) / mma_dl;
                const int outer_rest = n_spatial / (G_last * G_prev * G_depth);
                mma_blocks_per_bh_dl = outer_rest * mma_depth_blocks
                                     * mma_prev_blocks * mma_tiles_per_row;
                mma_smem_dl = swa_mma_fwd_coop_smem_dl(head_dim, mma_warps_per_block,
                                                       2, mma_dl);
                // No cudaFuncSetAttribute opt-in for this kernel family: fall back to
                // the non-DL kernel rather than exceed the 48 KB static limit.
                if (mma_smem_dl <= 49152) {
                    use_mma_dl = true;
                    mma_blocks_dl = (int64_t)batch_size * heads * mma_blocks_per_bh_dl;
                }
            }

            // Cooperative-BW forward, axis 0 (rank 4 only). Not combined with DL:
            // DL wins if both are requested. NOT `static`, same as mma_dl_env.
            const int mma_bw0_env = swa_env_int("SWA_MMA_BW0", 1, 1, 2);
            mma_bw0 = (mma_bw0_env == 2) ? 2 : 1;
            if (mma_bw0 > 1 && head_dim == 64 && mma_tp == 4 && !use_mma_dl
                && swa_kernel_arm == SwaKernelArm::kRank4) {
                const int G0 = (int)effective_spatial_dims[0];
                const int G1 = (int)effective_spatial_dims[1];
                mma_axis0_blocks = (G0 + mma_bw0 - 1) / mma_bw0;
                mma_blocks_per_bh_bw4 = G1 * mma_axis0_blocks
                                      * mma_prev_blocks * mma_tiles_per_row;
                mma_smem_bw4 = swa_mma_fwd_coop_smem_bw4(
                    head_dim, mma_warps_per_block * mma_bw0, 2);
                // Same 48 KB static-limit fallback as DL above.
                if (mma_smem_bw4 <= 49152) {
                    use_mma_bw4 = true;
                    mma_blocks_bw4 = (int64_t)batch_size * heads * mma_blocks_per_bh_bw4;
                }
            }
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
            const int64_t _rthreads = reg_base * reg_splits * (GRP);                 \
            const dim3 _rblocks(static_cast<unsigned>((_rthreads + 255) / 256), 1, 1); \
            forward_kernel_registers_split<scalar_t, PL, GRP><<<_rblocks, threads>>>( \
                q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),    \
                v_reshaped.data_ptr<scalar_t>(),                                     \
                partial_out.data_ptr<acc_ptr_t>(), partial_ml.data_ptr<acc_ptr_t>(), \
                batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);    \
            const dim3 _mblocks(static_cast<unsigned>(reg_base), 1, 1);              \
            const dim3 _mthreads(static_cast<unsigned>(head_dim), 1, 1);             \
            merge_register_splits_kernel<scalar_t><<<_mblocks, _mthreads>>>(         \
                partial_out.data_ptr<acc_ptr_t>(), partial_ml.data_ptr<acc_ptr_t>(), \
                output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                \
                batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);    \
        }

// Tensor-core window queries + the usual register split.
// head_dim must be a COMPILE-TIME constant for the register kernel: its output
// accumulator is a register array, which a runtime index would push to local memory.
// The shared-memory size is computed HERE from the same NKTV the template is
// instantiated with; a mismatch would silently corrupt the staged key box.
#define SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, R1, R2, R3, R4, R5, R6)          \
    forward_kernel_mma_reg<scalar_t, HDV, NKTV, TPV, R1, R2, R3, R4, R5, R6>         \
        <<<(unsigned)mma_blocks, (unsigned)(32 * mma_warps_per_block),               \
           swa_mma_fwd_coop_smem(HDV, mma_warps_per_block, NKTV)>>>(                  \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),            \
        v_reshaped.data_ptr<scalar_t>(),                                             \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                        \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, mma_prev_blocks, mma_blocks_per_bh, mma_skip,       \
        mma_walk_all)

#define SWA_LAUNCH_MMA_REG_NKT(HDV, NKTV, TPV)                                       \
    do {                                                                             \
        /* RANK* booleans only make the walk's axis count compile-time; they    */ \
        /* are head_dim-independent. Rank 1 forces TP=1 upstream, so it has     */ \
        /* its own branch; ranks 2-6 share the TP=4 gate (head_dim <= 128).     */ \
        if constexpr ((TPV) == 1) {                                                  \
            if (swa_kernel_arm == SwaKernelArm::kRank1) {                            \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, true, false, false, false, false, false); \
            } else {                                                                 \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, false, false, false); \
            }                                                                        \
        } else if constexpr (((HDV) == 64 || (HDV) == 32 || (HDV) == 16 || (HDV) == 128) && (TPV) == 4) {          \
            if (swa_kernel_arm == SwaKernelArm::kRank2) {                            \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, true, false, false, false, false); \
            } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                     \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, true, false, false, false); \
            } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                     \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, true, false, false); \
            } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                     \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, false, true, false); \
            } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                     \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, false, false, true); \
            } else {                                                                 \
                SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, false, false, false); \
            }                                                                        \
        } else {                                                                     \
            SWA_LAUNCH_MMA_REG_NKT_RANK(HDV, NKTV, TPV, false, false, false, false, false, false); \
        }                                                                            \
    } while (0)

// Only (NKT=2, TP=1) and (NKT=2, TP=4) are instantiated, to keep build time
// down. NKT=4 is supported by kernel_mma.cuh but was not faster; re-enabling it
// is one line here.
#define SWA_LAUNCH_MMA_REG(HDV)                                                      \
    do {                                                                             \
        if constexpr ((HDV) == 64) {                                                 \
            if (mma_tp == 4)      { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 4); }             \
            else if (mma_tp == 2) { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 2); }             \
            else                  { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 1); }             \
        } else {                                                                     \
            if (mma_tp == 4)      { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 4); }             \
            else if (mma_tp == 2) { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 2); }             \
            else                  { SWA_LAUNCH_MMA_REG_NKT(HDV, 2, 1); }             \
        }                                                                            \
    } while (0)

// Volumetric forward (rank 3/4 only, SWA_MMA_DL=2; DL=3 is rank 3 only).
// HD64/TP4/NKT2 is the only instantiated combination; use_mma_dl is only set under
// that gate, but DL itself is runtime-selected (2 vs 3).
#define SWA_LAUNCH_MMA_REG_DL_RANK(DLV, R3, R4)                                     \
    forward_kernel_mma_reg_dl<scalar_t, 64, 2, 4, DLV, R3, R4>                      \
        <<<(unsigned)mma_blocks_dl, (unsigned)(32 * mma_warps_per_block),           \
           mma_smem_dl>>>(                                                          \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),           \
        v_reshaped.data_ptr<scalar_t>(),                                            \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                       \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,              \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,             \
        mma_tiles_per_row, mma_prev_blocks, mma_depth_blocks, mma_blocks_per_bh_dl)

#define SWA_LAUNCH_MMA_REG_DL()                                                     \
    do {                                                                            \
        if (swa_kernel_arm == SwaKernelArm::kRank3) {                               \
            if (mma_dl == 3) { SWA_LAUNCH_MMA_REG_DL_RANK(3, true, false); }        \
            else             { SWA_LAUNCH_MMA_REG_DL_RANK(2, true, false); }        \
        } else {                                                                    \
            SWA_LAUNCH_MMA_REG_DL_RANK(2, false, true);                             \
        }                                                                           \
    } while (0)

// Cooperative-BW forward, axis 0 (rank 4 only, SWA_MMA_BW0=2; the only
// instantiated value).
#define SWA_LAUNCH_MMA_REG_BW4()                                                    \
    forward_kernel_mma_reg_bw4<scalar_t, 64, 2, 4, 2>                               \
        <<<(unsigned)mma_blocks_bw4, (unsigned)(32 * mma_warps_per_block * mma_bw0), \
           mma_smem_bw4>>>(                                                         \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),           \
        v_reshaped.data_ptr<scalar_t>(),                                            \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                       \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,              \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,             \
        mma_tiles_per_row, mma_prev_blocks, mma_axis0_blocks, mma_blocks_per_bh_bw4)

#define LAUNCH_MMA(PL, GRP)                                                          \
    do {                                                                             \
        if (use_mma_dl) {                                                            \
            SWA_LAUNCH_MMA_REG_DL();                                                 \
        } else if (use_mma_bw4) {                                                    \
            SWA_LAUNCH_MMA_REG_BW4();                                                \
        } else if (use_mma_reg) {                                                    \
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
        const int reg_splits = (num_registers > 0) ? swa_register_splits(reg_base, seq_len) : 1;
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
    // No keys attended => no gradient. grad_q was allocated zeroed.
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
    // subset of the group's lanes in a later shuffle. grad_q was zeroed.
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
        // Handled by backward_dq_registers_split_kernel (see SWA_REGISTER_SPLITS).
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
template <typename scalar_t, int PER_LANE, int GROUP>
__global__ void backward_dq_registers_split_kernel(
    const scalar_t* __restrict__ grad_output_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ partial_dq,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits) {

    SWA_G_PREAMBLE();

    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int group_id = thread_id / GROUP;
    const int64_t total_groups =
        static_cast<int64_t>(batch_size) * heads * num_registers * num_splits;
    if (group_id >= total_groups) return;

    const int lane = thread_id % GROUP;
    const int off = lane * PER_LANE;

    const int split_idx = group_id % num_splits;
    const int slot = group_id / num_splits;
    const int query_idx = slot % num_registers;
    const int batch_head_idx = slot / num_registers;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);

    const acc_t* l_i = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    acc_t max_logit, l_sum;
    swa_l_load2(l_i, (size_t)0, max_logit, l_sum);
    // Uniform across the group, so this cannot strand lanes in a later shuffle.
    // partial_dq is allocated zeroed, so returning here contributes nothing.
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

    const int chunk = (seq_len + num_splits - 1) / num_splits;
    const int key_begin = split_idx * chunk;
    int key_end = key_begin + chunk;
    if (key_end > seq_len) key_end = seq_len;

    for (int key_idx = key_begin; key_idx < key_end; ++key_idx) {
        const vec_t _k = SWA_VEC_LD(k_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        const vec_t _v = SWA_VEC_LD(v_ptr + SWA_ROW(row_base, row_stride, key_idx) + off);
        SWA_G_SCORE_AND_DS(q_reg, go_reg, _k, _v, _p, _ds)
        #pragma unroll
        for (int _t = 0; _t < PER_LANE; ++_t)
            dq_acc[_t] += _ds * static_cast<acc_t>(_k[_t]);
    }

    acc_t* pdq = partial_dq + static_cast<int64_t>(group_id) * head_dim + off;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) pdq[t] = dq_acc[t];
}

template <typename scalar_t>
__global__ void merge_register_dq_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ partial_dq,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int num_splits) {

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

// Keep constants in the accumulator type. Unsuffixed literals otherwise
// promote fp32 accumulator arithmetic to fp64 in generic CUDA arms.
#define SWA_G_PREAMBLE_EXPERIMENT(USE_FLOAT_LITERALS)                           \
    using red_t = typename std::conditional<                                   \
        std::is_same<scalar_t, double>::value, double, float>::type;            \
    using acc_t = typename swa_acc<scalar_t>::type;                             \
    using vec_t = swa_vec<scalar_t, PER_LANE>;                                  \
    constexpr unsigned _gbits = (GROUP >= 32) ? 0xffffffffu : ((1u << GROUP) - 1u); \
    const unsigned _liw = threadIdx.x & 31u;                                    \
    const unsigned group_mask = _gbits << (_liw - _liw % GROUP);                \
    acc_t scale;                                                                 \
    if constexpr (USE_FLOAT_LITERALS)                                            \
        scale = static_cast<acc_t>(1.0f) / sqrt(static_cast<acc_t>(head_dim));   \
    else                                                                         \
        scale = 1.0 / sqrt(static_cast<acc_t>(head_dim))

template <typename scalar_t, int PER_LANE, int GROUP, bool REDUCE_BLOCK = false,
          bool FLOAT_LITERALS = false>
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
    int grad_seq_len) {

    SWA_G_PREAMBLE_EXPERIMENT(FLOAT_LITERALS);

    // SPLIT OVER THE QUERY RANGE: otherwise the grid is only
    // batch*heads*num_registers blocks, each serially scanning all seq_len
    // queries. No merge kernel is needed: the epilogue accumulates with
    // ATOMIC_ADD_ACC, so the partial sums of each split add into the same buffer.
    const int split   = blockIdx.x % q_splits;
    const int slot    = blockIdx.x / q_splits;
    const int batch_head_idx = slot / num_registers;
    // Addressed by stride (see swa_row_base). L and D stay row-indexed
    // ([batch, heads, seq]) via batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int key_idx = slot % num_registers;
    if (batch_head_idx >= batch_size * heads) return;

    const int lane = threadIdx.x % GROUP;
    const int group_in_block = threadIdx.x / GROUP;
    const int groups_per_block = blockDim.x / GROUP;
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

    // Every query attends every register key. Each split owns a contiguous slice
    // of the query range; groups stride within it. All lanes of a group share
    // group_in_block, so they take the same number of iterations and stay
    // converged for the shuffles.
    const int q_per_split = (seq_len + q_splits - 1) / q_splits;
    const int q_begin = split * q_per_split;
    const int q_end   = min(seq_len, q_begin + q_per_split);
    for (int query_idx = q_begin + group_in_block; query_idx < q_end;
         query_idx += groups_per_block) {
        const acc_t* _l = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        acc_t max_logit, l_sum;
        swa_l_load2(_l, (size_t)0, max_logit, l_sum);
        if (l_sum == 0.0 || isinf(max_logit)) continue;
        acc_t exp_sum_inv;
        if constexpr (FLOAT_LITERALS)
            exp_sum_inv = static_cast<acc_t>(1.0f) / l_sum;
        else
            exp_sum_inv = 1.0 / l_sum;
        const acc_t d_i = d_ptr[batch_head_idx * seq_len + query_idx];
        const vec_t _q = SWA_VEC_LD(q_ptr + SWA_ROW(row_base, row_stride, query_idx) + off);
        const vec_t _go = SWA_VEC_LD(grad_output_ptr + SWA_ROW(row_base, row_stride, query_idx) + off);

        SWA_G_SCORE_AND_DS(_q, _go, k_reg, v_reg, _p, _ds)
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) {
            dk_acc[t] += _ds * static_cast<acc_t>(_q[t]);
            dv_acc[t] += _p  * static_cast<acc_t>(_go[t]);
        }
    }

    if constexpr (REDUCE_BLOCK) {
        // Compile-time t indices keep the accumulators in registers. Reduce
        // equal dimensions across groups within a warp, then across warps.
        constexpr int HD = PER_LANE * GROUP;
        constexpr int WARPS = SWA_DKV_REG_THREADS / 32;
        __shared__ acc_t partial_k[WARPS][HD];
        __shared__ acc_t partial_v[WARPS][HD];
        const int warp = threadIdx.x / 32;
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) {
            #pragma unroll
            for (int delta = GROUP; delta < 32; delta *= 2) {
                dk_acc[t] += __shfl_xor_sync(0xffffffffu, dk_acc[t], delta);
                dv_acc[t] += __shfl_xor_sync(0xffffffffu, dv_acc[t], delta);
            }
            if ((threadIdx.x & 31) < GROUP) {
                partial_k[warp][off + t] = dk_acc[t];
                partial_v[warp][off + t] = dv_acc[t];
            }
        }
        __syncthreads();
        if (threadIdx.x >= GROUP) return;
        #pragma unroll
        for (int t = 0; t < PER_LANE; ++t) {
            dk_acc[t] = partial_k[0][off + t];
            dv_acc[t] = partial_v[0][off + t];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                dk_acc[t] += partial_k[w][off + t];
                dv_acc[t] += partial_v[w][off + t];
            }
        }
    }
    // The full-size path writes [B,S,H,D] fp32 tensors (grad_seq_len=S); the
    // compact path writes [B,R,H,D] (grad_seq_len=R). Input addressing still
    // uses the original seq_len above.
    const size_t grad_row_base = swa_row_base(batch_head_idx, heads, grad_seq_len,
                                              head_dim, head_stride);
    acc_t* grad_k_j = grad_k_ptr + SWA_ROW(grad_row_base, row_stride, key_idx) + off;
    acc_t* grad_v_j = grad_v_ptr + SWA_ROW(grad_row_base, row_stride, key_idx) + off;
    #pragma unroll
    for (int t = 0; t < PER_LANE; ++t) {
        ATOMIC_ADD_ACC(&grad_k_j[t], dk_acc[t]);
        ATOMIC_ADD_ACC(&grad_v_j[t], dv_acc[t]);
    }
}

template <typename scalar_t>
__global__ void merge_register_dkv_kernel(
    const typename swa_acc<scalar_t>::type* __restrict__ compact_k,
    const typename swa_acc<scalar_t>::type* __restrict__ compact_v,
    scalar_t* __restrict__ grad_k, scalar_t* __restrict__ grad_v,
    int heads, int seq_len, int head_dim, int num_registers,
    int head_stride, int row_stride) {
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
    grad_k[dst] = static_cast<scalar_t>(compact_k[src]);
    grad_v[dst] = static_cast<scalar_t>(compact_v[src]);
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
    // See the forward. grad_q is fully written by the dQ kernel for every row
    // with qrows >= 0; rows past the grid edge have no tensor row.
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
    // (see swa_grad_dst).
    const bool compact_register_grads = num_registers > 0
        && swa_use_grouped(head_dim)
        && swa_env_int("SWA_REG_GRAD_COMPACT", 1, 0, 1) != 0;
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
    // dQ uses the independent-warp tile; dKV is key-parallel and has its own TP
    // geometry below.
    int bdkv_tiles_per_row = 0, bdkv_prev_blocks = 1;
    int64_t bdkv_tiles_total = 0;
    // dQ's own TPxTL tile (ranks 2-6): TP=4 by default, independent of dKV's TP.
    // SWA_MMA_BDQ_TP selects 2/4/8. The tile only dilates the last two axes, so
    // the geometry is rank-independent.
    int bdq_tp_tiles_per_row = 0, bdq_tp_prev_blocks = 1;
    int64_t bdq_tp_tiles_total = 0;
    static const int bdq_tp_env = swa_env_int("SWA_MMA_BDQ_TP", 4, 2, 8);
    int bdq_tp = bdq_tp_env;
    if (bdq_tp != 2 && bdq_tp != 4 && bdq_tp != 8) bdq_tp = 4;
    // dQ's volumetric DL tile (rank 3/4 only, same SWA_MMA_DL knob as the
    // forward; see backward_dq_kernel_mma_reg_tp_dl).
    bool use_bdq_dl = false;
    int bdq_depth_blocks = 1, bdq_tp_tiles_total_dl_perbh = 0, bdq_warps_dl = 0;
    int64_t bdq_blocks_dl = 0; size_t bdq_smem_dl = 0;
    // dKV has its own TP control (SWA_MMA_BDKV_TP). The TP=4/8 arms keep the
    // prev-axis mask because their key tile spans more than one row.
    static const int bdkv_tp_env = swa_env_int("SWA_MMA_BDKV_TP", 4, 1, 8);
    // Narrow spatial dK/dV staging offsets when every element offset in the
    // logical tensor fits signed int. Keep 64-bit addressing for larger tensors.
    int bdkv_tp = bdkv_tp_env;
    if (bdkv_tp != 1 && bdkv_tp != 4 && bdkv_tp != 8) bdkv_tp = 1;
    int bdq_warps = 0, bdkv_warps = 0;
    int64_t bdq_blocks = 0, bdkv_blocks = 0;
    size_t bdq_smem = 0, bdkv_smem = 0;
    if (use_mma) {
        const int G_last = (int)effective_spatial_dims.back();
        int n_spatial = 1;
        for (auto d : effective_spatial_dims) n_spatial *= (int)d;
        mma_tiles_per_row = (G_last + SWA_MMA_TILE - 1) / SWA_MMA_TILE;
        mma_tiles_total = mma_tiles_per_row * (n_spatial / G_last);
        // Rank 1 has no second-to-last axis for dKV's TP=4 tile.
        if (num_spatial_dims < 2) bdkv_tp = 1;
        {
            const int G_prev = (num_spatial_dims >= 2)
                             ? (int)effective_spatial_dims[num_spatial_dims - 2] : 1;
            const int64_t outer = (int64_t)n_spatial / G_last / G_prev;
            // dKV's key-parallel tile spans BDKV_TP rows.
            const int dkv_tl = SWA_MMA_TILE / bdkv_tp;
            bdkv_tiles_per_row = (G_last + dkv_tl - 1) / dkv_tl;
            bdkv_prev_blocks   = (G_prev + bdkv_tp - 1) / bdkv_tp;
            bdkv_tiles_total   = (int64_t)bdkv_tiles_per_row * bdkv_prev_blocks * outer;
        }
        if (swa_kernel_arm == SwaKernelArm::kRank2 || swa_kernel_arm == SwaKernelArm::kRank3
            || swa_kernel_arm == SwaKernelArm::kRank4 || swa_kernel_arm == SwaKernelArm::kRank5
            || swa_kernel_arm == SwaKernelArm::kRank6) {
            const int G_prev = (int)effective_spatial_dims[num_spatial_dims - 2];
            const int64_t outer = (int64_t)n_spatial / G_last / G_prev;
            const int dq_tl = SWA_MMA_TILE / bdq_tp;
            bdq_tp_tiles_per_row = (G_last + dq_tl - 1) / dq_tl;
            bdq_tp_prev_blocks   = (G_prev + bdq_tp - 1) / bdq_tp;
            bdq_tp_tiles_total   = (int64_t)bdq_tp_tiles_per_row * bdq_tp_prev_blocks * outer;
        }
        // Accepts 3 so SWA_MMA_DL=3 (forward, rank 3) does not disable dQ's DL=2;
        // dQ itself caps at 2. NOT `static`, same as the forward's mma_dl_env.
        const int bdq_dl_env = swa_env_int("SWA_MMA_DL", 1, 1, 3);
        const int bdq_dl = (bdq_dl_env >= 2) ? 2 : 1;
        if (use_bdq_reg && bdq_dl > 1 && head_dim == 64 && bdq_tp == 4
            && (swa_kernel_arm == SwaKernelArm::kRank3 || swa_kernel_arm == SwaKernelArm::kRank4)) {
            const int depth_ax = num_spatial_dims - 3;
            const int G_depth = (int)effective_spatial_dims[depth_ax];
            const int G_prev2 = (int)effective_spatial_dims[num_spatial_dims - 2];
            bdq_depth_blocks = (G_depth + bdq_dl - 1) / bdq_dl;
            const int outer_rest = n_spatial / (G_last * G_prev2 * G_depth);
            bdq_tp_tiles_total_dl_perbh = (int)((int64_t)outer_rest * bdq_depth_blocks
                                               * bdq_tp_prev_blocks * bdq_tp_tiles_per_row);
            const size_t dq_per_warp_dl = swa_mma_bdq_reg_smem_dl(head_dim, bdq_dl);
            bdq_warps_dl = swa_mma_warps_per_block(dq_per_warp_dl);
            bdq_smem_dl  = dq_per_warp_dl * bdq_warps_dl;
                // Same 48 KB static-limit fallback as the forward's DL gate.
            if (bdq_smem_dl <= 49152) {
                use_bdq_dl = true;
                const int64_t dl_need = (int64_t)batch_size * heads * bdq_tp_tiles_total_dl_perbh;
                bdq_blocks_dl = (dl_need + bdq_warps_dl - 1) / bdq_warps_dl;
            }
        }
        const size_t dq_per_warp  = use_bdq_reg  ? swa_mma_bdq_reg_smem(head_dim)
                                                 : swa_mma_bdq_smem(head_dim);
        const size_t dkv_per_warp = use_bdkv_reg ? swa_mma_bdkv_reg_smem(head_dim)
                                                 : swa_mma_bdkv_smem(head_dim);
        bdq_warps  = swa_mma_warps_per_block(dq_per_warp);
        bdkv_warps = swa_mma_warps_per_block(dkv_per_warp);
        bdq_smem  = dq_per_warp  * bdq_warps;
        bdkv_smem = dkv_per_warp * bdkv_warps;
        const int64_t need = (int64_t)batch_size * heads * mma_tiles_total;
        if (use_bdq_reg) {
            bdq_warps  = swa_mma_warps_per_block(dq_per_warp);
            bdq_smem   = dq_per_warp * bdq_warps;
            if ((swa_kernel_arm == SwaKernelArm::kRank2 || swa_kernel_arm == SwaKernelArm::kRank3
                 || swa_kernel_arm == SwaKernelArm::kRank4 || swa_kernel_arm == SwaKernelArm::kRank5
                 || swa_kernel_arm == SwaKernelArm::kRank6)
                && (head_dim == 64 || head_dim == 32 || head_dim == 16 || head_dim == 128)) {
                // TPxTL tiles: the grid is bdq_tp_tiles_total, NOT mma_tiles_total.
                // The head_dim condition must match SWA_LAUNCH_BDQ_REG's dispatch
                // (16/32/64/128), or the grid is sized for the wrong tile space.
                const int64_t tp_need = (int64_t)batch_size * heads * bdq_tp_tiles_total;
                bdq_blocks = (tp_need + bdq_warps - 1) / bdq_warps;
            } else {
                // Per-warp packing: independent 1x16 tiles (no TP), so the grid is
                // mma_tiles_total, NOT the TP-sized bdkv_*/bdq_tp_*.
                const int64_t pw_need = (int64_t)batch_size * heads * mma_tiles_total;
                bdq_blocks = (pw_need + bdq_warps - 1) / bdq_warps;
            }
        } else {
            bdq_blocks = (need + bdq_warps - 1) / bdq_warps;
        }
        const int64_t dkv_need = use_bdkv_reg
                               ? (int64_t)batch_size * heads * bdkv_tiles_total : need;
        bdkv_blocks = (dkv_need + bdkv_warps - 1) / bdkv_warps;
    }

// The per-warp dQ kernel requires the 1x16 mma_tiles_* grid. Its accumulator
// head dimension is compile-time constant so it stays in registers. No RANK4+
// arm here: those route to the TPxTL kernel below.
#define SWA_LAUNCH_BDQ_REG_PERWARP_RANK(HDV, R1, R2, R3)                             \
    backward_dq_kernel_mma_reg_perwarp<scalar_t, HDV, R1, R2, R3>                    \
        <<<(unsigned)bdq_blocks, (unsigned)(32 * bdq_warps), bdq_smem>>>(             \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                   \
        grad_q_reshaped.data_ptr<scalar_t>(),                                        \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,               \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, (int)mma_tiles_total)

// TPxTL 2-D query tile (ranks 2-6). The tile only dilates the last two axes, so
// the same kernel body covers every rank; SWA_MMA_BDQ_TP selects TP=2/4/8.
// Needs its OWN tile-count grid (bdq_tp_*), never mma_tiles_*/bdkv_*.
#define SWA_LAUNCH_BDQ_REG_TP_RANK(HDV, TPV, R2, R3, R4, R5, R6)                    \
    backward_dq_kernel_mma_reg_tp<scalar_t, HDV, TPV, true, R2, R3, R4, R5, R6>     \
        <<<(unsigned)bdq_blocks, (unsigned)(32 * bdq_warps), bdq_smem>>>(            \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),           \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                  \
        grad_q_reshaped.data_ptr<scalar_t>(),                                       \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,              \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,             \
        bdq_tp_tiles_per_row, (int)bdq_tp_tiles_total, bdq_tp_prev_blocks)

#define SWA_LAUNCH_BDQ_REG_TP(HDV, R2, R3, R4, R5, R6)                              \
    do {                                                                            \
        if (bdq_tp == 2)      { SWA_LAUNCH_BDQ_REG_TP_RANK(HDV, 2, R2, R3, R4, R5, R6); } \
        else if (bdq_tp == 8) { SWA_LAUNCH_BDQ_REG_TP_RANK(HDV, 8, R2, R3, R4, R5, R6); } \
        else                  { SWA_LAUNCH_BDQ_REG_TP_RANK(HDV, 4, R2, R3, R4, R5, R6); } \
    } while (0)

// Volumetric dQ (rank 3/4 only, SWA_MMA_DL=2), dQ's counterpart of
// SWA_LAUNCH_MMA_REG_DL. use_bdq_dl is only true under the HD64/TP4 gate.
#define SWA_LAUNCH_BDQ_REG_DL_RANK(R3, R4)                                          \
    backward_dq_kernel_mma_reg_tp_dl<scalar_t, 64, 4, 2, true, R3, R4>              \
        <<<(unsigned)bdq_blocks_dl, (unsigned)(32 * bdq_warps_dl), bdq_smem_dl>>>(  \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),           \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                  \
        grad_q_reshaped.data_ptr<scalar_t>(),                                      \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,              \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,             \
        bdq_tp_tiles_per_row, bdq_tp_prev_blocks, bdq_depth_blocks, bdq_tp_tiles_total_dl_perbh)

#define SWA_LAUNCH_BDQ_REG_DL()                                                     \
    do {                                                                            \
        if (swa_kernel_arm == SwaKernelArm::kRank3) {                               \
            SWA_LAUNCH_BDQ_REG_DL_RANK(true, false);                                \
        } else {                                                                    \
            SWA_LAUNCH_BDQ_REG_DL_RANK(false, true);                                \
        }                                                                           \
    } while (0)

#define SWA_LAUNCH_BDQ_REG(HDV)                                                      \
    do {                                                                             \
        /* head_dim 16/32/64/128 use the TPxTL tile (DL only at 64). Rank 1   */   \
        /* has no second-to-last axis and always takes the 1x16 per-warp      */   \
        /* kernel; ranks 5/6 join the TPxTL tile like rank 4.                 */   \
        if constexpr ((HDV) == 64 || (HDV) == 32 || (HDV) == 16 || (HDV) == 128) {  \
            if (use_bdq_dl) {                                                        \
                SWA_LAUNCH_BDQ_REG_DL();                                             \
            } else if (swa_kernel_arm == SwaKernelArm::kRank1) {                     \
                SWA_LAUNCH_BDQ_REG_PERWARP_RANK(HDV, true, false, false);            \
            } else if (swa_kernel_arm == SwaKernelArm::kRank2) {                     \
                SWA_LAUNCH_BDQ_REG_TP(HDV, true, false, false, false, false);        \
            } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                     \
                SWA_LAUNCH_BDQ_REG_TP(HDV, false, true, false, false, false);        \
            } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                     \
                SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, true, false, false);        \
            } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                     \
                SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, false, true, false);        \
            } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                     \
                SWA_LAUNCH_BDQ_REG_TP(HDV, false, false, false, false, true);        \
            } else {                                                                 \
                SWA_LAUNCH_BDQ_REG_PERWARP_RANK(HDV, false, false, false);           \
            }                                                                        \
        } else if (swa_kernel_arm == SwaKernelArm::kRank1) {                         \
            SWA_LAUNCH_BDQ_REG_PERWARP_RANK(HDV, true, false, false);                \
        } else {                                                                     \
            SWA_LAUNCH_BDQ_REG_PERWARP_RANK(HDV, false, false, false);               \
        }                                                                            \
    } while (0)

#define SWA_BDKV_REG_ARGS                                                            \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            gk_dst, gv_dst, \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                    \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims,          \
            bdkv_tiles_per_row, (int)bdkv_tiles_total, bdkv_prev_blocks

#define SWA_LAUNCH_BDKV_REG_TP(HDV, TPV, PMV)                                        \
    backward_dkv_kernel_mma_reg<scalar_t, HDV, TPV, PMV>                             \
        <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS)

// RANK2-6 walk specialization, plain (no INDEX32/STORE2), for any HDV at TP=4/8.
// PREV_MASK is always true: at TP=4/8 the key tile spans more than one row of the
// prev axis. Boolean order follows backward_dkv_kernel_mma_reg's template.
#define SWA_LAUNCH_BDKV_REG_RANK(HDV, TPV, R2, R3, R4, R5, R6)                      \
    backward_dkv_kernel_mma_reg<scalar_t, HDV, TPV, true, false, R2, R3, R4, true, false, R5, R6> \
        <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS)

#define SWA_LAUNCH_BDKV_REG_RANK_TP(HDV, R2, R3, R4, R5, R6)                        \
    do {                                                                            \
        if (bdkv_tp == 8) { SWA_LAUNCH_BDKV_REG_RANK(HDV, 8, R2, R3, R4, R5, R6); } \
        else              { SWA_LAUNCH_BDKV_REG_RANK(HDV, 4, R2, R3, R4, R5, R6); } \
    } while (0)

// bdkv_tp selects TP=4 vs TP=8 (never 1: see the gate at the call site). Both
// keep PREV_MASK on.
#define SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2(R2, R3, R4, S2, R5, R6)                 \
    do {                                                                            \
        if (bdkv_tp == 8) {                                                         \
            backward_dkv_kernel_mma_reg<scalar_t, 64, 8, true, true, R2, R3, R4, S2, false, R5, R6>\
                <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS); \
        } else {                                                                    \
            backward_dkv_kernel_mma_reg<scalar_t, 64, 4, true, true, R2, R3, R4, S2, false, R5, R6>\
                <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS); \
        }                                                                            \
    } while (0)

#define SWA_LAUNCH_BDKV_REG_INDEX32_RANK(R2, R3, R4, R5, R6)                        \
    SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2(R2, R3, R4, true, R5, R6)

// HD64 dKV with INDEX32/STORE2. SWA_DKV_STORE2 (rank 2 only, default on) can turn
// off the paired store; read per call (not `static`) so it can change within a
// process. Ranks 3-6 always use STORE2.
#define SWA_LAUNCH_BDKV_REG_INDEX32()                                                \
    do {                                                                             \
        if (swa_kernel_arm == SwaKernelArm::kRank2) {                                \
            const int dkv_store2_env = swa_env_int("SWA_DKV_STORE2", 1, 0, 1);       \
            if (dkv_store2_env != 0) {                                               \
                SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2(true, false, false, true, false, false); \
            } else {                                                                 \
                SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2(true, false, false, false, false, false); \
            }                                                                        \
        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {                         \
            SWA_LAUNCH_BDKV_REG_INDEX32_RANK(false, true, false, false, false);      \
        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {                         \
            SWA_LAUNCH_BDKV_REG_INDEX32_RANK(false, false, true, false, false);      \
        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {                         \
            SWA_LAUNCH_BDKV_REG_INDEX32_RANK(false, false, false, true, false);      \
        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {                         \
            SWA_LAUNCH_BDKV_REG_INDEX32_RANK(false, false, false, false, true);      \
        } else {                                                                     \
            SWA_LAUNCH_BDKV_REG_INDEX32_RANK(false, false, false, false, false);     \
        }                                                                            \
    } while (0)

// TP=4/TP=8 must keep the prev-axis mask because their key tile spans more
// than one row. The mask is vacuous at TP=1. See PREV_MASK in kernel_mma.cuh.
// Rank 1 forces bdkv_tp=1 (no second-to-last axis), so it always takes the TP=1
// arm here; other ranks at TP=1 keep the unspecialized walk.
#define SWA_LAUNCH_BDKV_REG(HDV)                                                     \
    do {                                                                             \
        if (bdkv_tp == 8)        { SWA_LAUNCH_BDKV_REG_TP(HDV, 8, true); }           \
        else if (bdkv_tp == 4)   { SWA_LAUNCH_BDKV_REG_TP(HDV, 4, true); }           \
        else if (swa_kernel_arm == SwaKernelArm::kRank1) {                           \
            backward_dkv_kernel_mma_reg<scalar_t, HDV, 1, false, false, false, false, false, true, true> \
                <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS); \
        }                                                                             \
        else                     { SWA_LAUNCH_BDKV_REG_TP(HDV, 1, false); }          \
    } while (0)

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
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims,              \
        mma_tiles_per_row, mma_tiles_total);                                         \
    if (num_seq_keys > 0) {                                                          \
        if (use_bdkv_reg) {                                                          \
            switch (head_dim) {                                                      \
                case 16:                                                             \
                    /* RANK2-6 walk specialization at TP=4/8. head_dim 128 */      \
                    /* never gets here: swa_mma_reg_dkv_head_dim_ok excludes */      \
                    /* it (too many registers for two accumulators).        */      \
                    if (bdkv_tp == 4 || bdkv_tp == 8) {                             \
                        if (swa_kernel_arm == SwaKernelArm::kRank2) {               \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(16, true, false, false, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(16, false, true, false, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(16, false, false, true, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(16, false, false, false, true, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(16, false, false, false, false, true); \
                        } else { SWA_LAUNCH_BDKV_REG(16); }                         \
                    } else { SWA_LAUNCH_BDKV_REG(16); }                             \
                    break;                                                          \
                case 32:                                                             \
                    /* RANK2-6 walk specialization at TP=4/8.               */      \
                    if (bdkv_tp == 4 || bdkv_tp == 8) {                             \
                        if (swa_kernel_arm == SwaKernelArm::kRank2) {               \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(32, true, false, false, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank3) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(32, false, true, false, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank4) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(32, false, false, true, false, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank5) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(32, false, false, false, true, false); \
                        } else if (swa_kernel_arm == SwaKernelArm::kRank6) {        \
                            SWA_LAUNCH_BDKV_REG_RANK_TP(32, false, false, false, false, true); \
                        } else { SWA_LAUNCH_BDKV_REG(32); }                         \
                    } else { SWA_LAUNCH_BDKV_REG(32); }                             \
                    break;                                                          \
                default:                                                              \
                    if ((bdkv_tp == 4 || bdkv_tp == 8) &&                             \
                        (int64_t)batch_size * seq_len * heads * head_dim <= 0x7fffffffLL) { \
                        SWA_LAUNCH_BDKV_REG_INDEX32();                               \
                    } else { SWA_LAUNCH_BDKV_REG(64); }                               \
                    break;                                                            \
            }                                                                        \
        } else                                                                       \
        backward_dkv_kernel_mma<scalar_t>                                            \
            <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(     \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            gk_dst, gv_dst, \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                    \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims,          \
            mma_tiles_per_row, mma_tiles_total);                                     \
    }                                                                                \
    if (num_registers > 0) {                                                         \
        if constexpr ((PL) == 4 && (GRP) == 16 && (std::is_same<scalar_t, c10::Half>::value || std::is_same<scalar_t, c10::BFloat16>::value)) { \
        backward_dkv_registers_kernel_grouped<scalar_t, PL, GRP, false, true>      \
            <<<batch_size * heads * num_registers * dkv_reg_splits,               \
               SWA_DKV_REG_THREADS>>>(           \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            register_grad_k.data_ptr<acc_ptr_t>(), register_grad_v.data_ptr<acc_ptr_t>(), \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, dkv_reg_splits, register_grad_seq_len); \
        } else { \
        backward_dkv_registers_kernel_grouped<scalar_t, PL, GRP>                     \
            <<<batch_size * heads * num_registers * dkv_reg_splits,               \
               SWA_DKV_REG_THREADS>>>(           \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            register_grad_k.data_ptr<acc_ptr_t>(), register_grad_v.data_ptr<acc_ptr_t>(), \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, dkv_reg_splits, register_grad_seq_len); \
        } \
        const int64_t _rthreads = reg_base * reg_splits * (GRP);                     \
        const dim3 _rblocks(static_cast<unsigned>((_rthreads + 255) / 256), 1, 1);   \
        backward_dq_registers_split_kernel<scalar_t, PL, GRP><<<_rblocks, dq_threads>>>( \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(), \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),        \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),               \
            partial_dq.data_ptr<acc_ptr_t>(),                                        \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);        \
        const dim3 _mblocks(static_cast<unsigned>(reg_base), 1, 1);                  \
        const dim3 _mthreads(static_cast<unsigned>(head_dim), 1, 1);                 \
        merge_register_dq_kernel<scalar_t><<<_mblocks, _mthreads>>>(                 \
            partial_dq.data_ptr<acc_ptr_t>(), grad_q_reshaped.data_ptr<scalar_t>(),  \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);        \
    }

#define LAUNCH_BACKWARD_GROUPED(PL, GRP)                                                      \
    backward_dq_kernel_grouped<scalar_t, PL, GRP><<<dq_g_blocks, dq_threads>>>(               \
        grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),      \
        k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),                \
        L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                         \
        grad_q_reshaped.data_ptr<scalar_t>(),                                            \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                            \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims);                 \
    if (num_seq_keys > 0) {                                                              \
        backward_dkv_kernel_grouped<scalar_t, PL, GRP><<<dkv_g_blocks, dq_threads>>>(         \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                     \
            gk_dst, gv_dst,  \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
            num_registers, window_size, spatial_dims_ptr, num_spatial_dims);             \
    }                                                                                    \
    if (num_registers > 0) {                                                             \
        if constexpr ((PL) == 4 && (GRP) == 16 && (std::is_same<scalar_t, c10::Half>::value || std::is_same<scalar_t, c10::BFloat16>::value)) { \
        backward_dkv_registers_kernel_grouped<scalar_t, PL, GRP, false, true>                \
            <<<batch_size * heads * num_registers * dkv_reg_splits,               \
               SWA_DKV_REG_THREADS>>>(               \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                     \
            register_grad_k.data_ptr<acc_ptr_t>(), register_grad_v.data_ptr<acc_ptr_t>(), \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, dkv_reg_splits, register_grad_seq_len); \
        } else { \
        backward_dkv_registers_kernel_grouped<scalar_t, PL, GRP>                              \
            <<<batch_size * heads * num_registers * dkv_reg_splits,               \
               SWA_DKV_REG_THREADS>>>(               \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                     \
            register_grad_k.data_ptr<acc_ptr_t>(), register_grad_v.data_ptr<acc_ptr_t>(), \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, dkv_reg_splits, register_grad_seq_len); \
        } \
        /* Register-query dQ: split over key chunks, then summed. The grouped   */ \
        /* dq kernel above returns immediately for these queries.               */ \
        const int64_t _rthreads = reg_base * reg_splits * (GRP);                         \
        const dim3 _rblocks(static_cast<unsigned>((_rthreads + 255) / 256), 1, 1);       \
        backward_dq_registers_split_kernel<scalar_t, PL, GRP><<<_rblocks, dq_threads>>>( \
            grad_output_reshaped.data_ptr<scalar_t>(), q_reshaped.data_ptr<scalar_t>(),  \
            k_reshaped.data_ptr<scalar_t>(), v_reshaped.data_ptr<scalar_t>(),            \
            L_reshaped.data_ptr<acc_ptr_t>(), D.data_ptr<acc_ptr_t>(),                   \
            partial_dq.data_ptr<acc_ptr_t>(),                                            \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);            \
        const dim3 _mblocks(static_cast<unsigned>(reg_base), 1, 1);                      \
        const dim3 _mthreads(static_cast<unsigned>(head_dim), 1, 1);                     \
        merge_register_dq_kernel<scalar_t><<<_mblocks, _mthreads>>>(                     \
            partial_dq.data_ptr<acc_ptr_t>(), grad_q_reshaped.data_ptr<scalar_t>(),      \
            batch_size, heads, seq_len, head_dim, head_stride, row_stride, num_registers, reg_splits);            \
    }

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
        // Workspace for the register-query dQ split. ZEROED, not empty: a
        // degenerate register query (l_sum == 0) returns before writing its
        // slice, and the merge sums every slice unconditionally.
        const int64_t reg_base = static_cast<int64_t>(batch_size) * heads * num_registers;
        const int reg_splits = (num_registers > 0) ? swa_register_splits(reg_base, seq_len) : 1;
        // Splits for the register dK/dV kernel, whose grid would otherwise be only
        // batch*heads*num_registers blocks. It accumulates with ATOMIC_ADD_ACC, so
        // splitting the query range needs no merge pass.
        const int64_t dkv_reg_base = (int64_t)batch_size * heads * num_registers;
        // SWA_DKV_REG_SPLITS=1 forces a single split.
        const int dkv_target = swa_env_int("SWA_DKV_REG_TARGET",
                                           SWA_REGISTER_SPLIT_TARGET_GROUPS,
                                           256, 65536);
        const int dkv_reg_splits =
            (num_registers > 0 && swa_env_int("SWA_DKV_REG_SPLITS", 0, 0, 1) == 0)
                ? swa_register_splits_target(dkv_reg_base, seq_len, dkv_target) : 1;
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
                    heads, seq_len, head_dim, num_registers, head_stride, row_stride);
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
