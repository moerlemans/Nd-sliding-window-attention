#include <torch/extension.h>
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

// Atomic add helper macro for template functions
// Atomic accumulate into an acc_t (fp32/fp64) buffer.
//
// grad_k/grad_v are accumulated across every query that attends a given
// key - seq_len of them for a register key. ATOMIC_ADD's half/bf16 branches
// round into reduced-precision memory on each one, which reintroduces
// exactly the swamping swa_acc exists to prevent. So the gradient buffers
// are allocated in acc_t and narrowed once, after all atomics have landed.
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

// Same unaligned-pointer bit-packing CAS trick as atomicAdd_half above.
// Unlike fp16, bf16's packed-arithmetic intrinsics (__hadd, __halves2bfloat162
// on __nv_bfloat162) are only declared for sm_80+ (Ampere) - they don't exist
// at all in cuda_bf16.h for older targets like sm_75 (Turing), so using them
// here would fail to compile for part of this project's target fleet
// (confirmed: "identifier '__halves2bfloat162' is undefined" when building
// for sm_75). __bfloat162float/__float2bfloat16 are plain bit-format
// conversions (not hardware arithmetic) and ARE available on every target
// architecture, so do the actual add in float and convert back - portable
// everywhere, at the cost of a conversion instead of a native packed op.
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
// Kernel arm selection.
//
// `num_spatial_dims` is not computed here - it is `effective_spatial_dims.size()`,
// a direct pass-through of the `spatial_dims` tuple the Python module already
// received from the caller. This enum only names the *consequence* of that
// value for kernel dispatch, so forward and backward derive it from the same
// input the same way and cannot disagree.
//
// Each spatial-kernel launch macro (forward, dQ, dKV) still keeps its own
// head_dim/TP eligibility guard alongside this check - those are separately
// validated, per-kernel constraints (e.g. forward's RANK2 arm is only proven
// at HD=64/TP=4), not part of the rank decision, and folding them into this
// enum would just move the "must agree forever" risk rather than remove it.
// Numeric values are pinned (not just declaration order): rank-specific arms
// were developed independently before merging, and a value collision there
// would silently misroute dispatch.
//
// Status (all rows: forward/dQ/dKV implemented and correctness-tested on an
// A6000; "verdict" is the measured whole-step performance call):
//
//   dims  arm      fwd/dQ/dKV        verdict
//   1     kRank1   all specialized   kept (faster than the generic walk)
//   2     kRank2   all specialized   kept (faster than the generic walk)
//   3     kRank3   all specialized   correct, not separately timed
//   4     kRank4   all specialized   correct, not separately timed
//   5     kRank5   all specialized   kept (faster than the generic walk)
//   6     kGeneric unspecialized walk  kRank6 measured as a net regression
//                                      (+0.4-4.3% whole-step, growing with shape
//                                      size), so rank 6 is routed to the generic
//                                      walk. The kRank6 specialization is still
//                                      correct and kept in kernel_mma.cuh, just
//                                      not dispatched to.
//   7/8+  kGeneric unspecialized walk  n/a (no specialization attempted)
enum class SwaKernelArm {
    kGeneric = 0,  // unspecialized N-D neighbor walk: ranks 6 (see table above), 7/8+.
    kRank2 = 1,    // kernel_mma.cuh STATIC_DIMS=2 walk.
    kRank3 = 2,    // kernel_mma.cuh STATIC_DIMS=3 walk.
    kRank4 = 3,    // kernel_mma.cuh STATIC_DIMS=4 walk.
    kRank1 = 4,    // kernel_mma.cuh STATIC_DIMS=1 walk. 1D sequences
                   // (spatial_dims=None) resolve to num_spatial_dims=1.
    kRank5 = 5,    // kernel_mma.cuh STATIC_DIMS=5 walk.
    kRank6 = 6,    // kernel_mma.cuh STATIC_DIMS=6 walk. Correct but a measured
                   // net regression - not reachable from resolve_kernel_arm()
                   // below; kept in the tree, unreachable, same convention as
                   // the retracted DL/BW4 experiments. Root cause not yet
                   // investigated.
};

__host__ __device__ inline SwaKernelArm resolve_kernel_arm(int num_spatial_dims) {
    if (num_spatial_dims == 1) return SwaKernelArm::kRank1;
    if (num_spatial_dims == 2) return SwaKernelArm::kRank2;
    if (num_spatial_dims == 3) return SwaKernelArm::kRank3;
    if (num_spatial_dims == 4) return SwaKernelArm::kRank4;
    if (num_spatial_dims == 5) return SwaKernelArm::kRank5;
    // num_spatial_dims == 6 falls through to kGeneric: kRank6 is a measured net
    // regression (+0.4-4.3% whole-step), not a default win - see the
    // SwaKernelArm table above.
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
// Helper: per-axis window ranges, clamped to the grid. Works for any N-D.
// Unlike the old enumerate_neighbor_indices, this does NOT materialize a
// neighbor-index array - callers walk the box themselves (see walk_begin /
// walk_next below) and compute attention inline. That removes the need for any
// fixed-size buffer here, so there is no longer an artificial cap on window
// size / number of spatial dimensions' worth of neighbors.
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
// Replaces the previous `neighbor_idx_to_key`, which decoded a flat neighbor
// index with mixed-radix arithmetic: `num_spatial_dims` `%` and `/` operations
// by RUNTIME divisors, per neighbor. 32-bit integer division is emulated on
// NVIDIA hardware at roughly 20 instructions each, so a 6D walk paid ~150
// instructions of index arithmetic per neighbor - against ~128 for the actual
// attention math at head_dim=32 - plus a `coords_temp[8]` array that ptxas
// placed in local memory and rewrote on every neighbor.
//
// The enumeration is just an odometer over the per-axis window ranges, so it
// can be advanced incrementally instead of decoded from scratch. Keeping the
// running linear key index alongside the odometer means the common step is
// "increment the last axis, add its stride" - about four instructions and no
// division at all. Carries are rare and amortize to O(1).
//
// Measured caveat, so nobody over-invests here: per-neighbor cost was already
// FLAT from 1D to 6D before this change (PERFORMANCE_NOTES section 3d), so the
// index arithmetic was NOT the dominant per-neighbor cost - roughly 10-17%.
// The larger reason to do this is that it makes a group-per-query
// restructuring viable: there, every lane in a group would otherwise redo the
// whole mixed-radix decode redundantly.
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
// contribution and ripple into the outer axes. Only this path touches the
// local-memory offsets[]/ranges[]/strides[] arrays, and it runs once every
// ranges[last] steps.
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
// The innermost axis is kept in REGISTERS (`linear`, `off_last`, `range_last`)
// rather than in the offsets[]/ranges[]/strides[] arrays. Those arrays are
// indexed by a runtime `d`, so ptxas puts them in local memory - the earlier
// version of this walk did roughly four local-memory round trips per neighbor,
// on the critical path for the key index, which in turn gates the k/v loads.
//
// Because row-major makes strides[num_dims-1] == 1 unconditionally, the common
// step is just "++offset, ++linear, compare" - three register operations and no
// memory traffic. This matters more than it looks: after the group-per-query
// restructure, ~70% of forward runtime is per-neighbor fixed cost rather than
// per-element work (measured via a head_dim sweep, PERFORMANCE_NOTES section
// 3j), so latency on this path is a first-order cost.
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

// NOT DONE, and the reasoning is worth keeping so it is not re-proposed.
//
// The arrays above (ranges[8], range_starts[8], strides[8], offsets[8]) are
// indexed by a RUNTIME `d`, so ptxas puts all four in local memory: exactly 128
// bytes of stack frame in every grouped kernel, and 184 local load/store
// instructions in the walk (both measured with cuobjdump). Two ways to remove
// that were evaluated and BOTH rejected:
//
//  1. Fixed-rank loop nests for 2D/3D. Verified to work - at a known rank the
//     odometer degenerates into a plain loop nest with zero local traffic.
//     Rejected on design grounds: this kernel's whole proposition is general
//     N-D, and special-casing two ranks means three walk implementations that
//     must agree forever, with any divergence showing up as a rank-dependent
//     bug. That is a poor trade for a modest win - the carry runs only once
//     every ranges[last] steps, i.e. 1 in 5 for a 2D radius-2 window, so most
//     of the local traffic here is per-query setup, not per-neighbor.
//
//  2. Keeping ONE general path but unrolling it to a compile-time MAXD=8 with
//     predication, which would make every index a constant and let ptxas use
//     registers. Rank-agnostic, but it costs ~24 registers for ranges/strides/
//     offsets. At 63 registers today that lands near 87, dropping occupancy from
//     4 blocks/SM to 2-3 - a worse trade than the local memory it removes.
//
// If this is revisited, revisit it with a measurement of what the walk actually
// costs, not with the instruction counts alone.

// ============================================================================
// ROW ADDRESSING, layout-agnostic. See swa_row_base below.
//
// q/k/v/output/grad_* arrive from the caller as [batch, seq, heads, head_dim] -
// that is how a transformer block lays out its projections - but every kernel
// in this file used to REQUIRE [batch, heads, seq, head_dim]. Bridging that cost
// four .transpose(1,2).contiguous() copies on the way into the backward and
// three on the way out, plus the forward's own output transpose which the
// backward then immediately undid. At the 200,704-token A6000 benchmark config
// that is ~4.3 GB of pure layout traffic per backward against a 25.9 ms
// backward, and it is window-INDEPENDENT: it is most of the 11.7 ms fixed term
// that the cost fit could not attribute to any kernel.
//
// The copies are avoidable because head_dim is CONTIGUOUS IN BOTH LAYOUTS. A
// row is always `head_dim` consecutive elements; only the distance between
// consecutive sequence positions differs:
//
//     [batch, heads, seq, head_dim]   head_stride = seq*hd   row_stride = hd
//     [batch, seq, heads, head_dim]   head_stride = hd       row_stride = heads*hd
//
// and the batch stride is seq*heads*hd in BOTH, so it needs no argument. Passing
// the two strides lets one kernel read either layout with no change to its
// access pattern: every load is still `head_dim` contiguous elements, so the
// 16-byte vectorisation (84f7697) and the per-row coalescing are untouched.
// What changes is only that a staged 16-row tile is 16 aligned 128-byte
// segments instead of one 2048-byte run - still one full transaction per row.
//
// There is deliberately ONE formula here rather than a layout enum with a
// branch per access: a second addressing path is a second place for the forward
// and backward to disagree about where a row lives, which is the same argument
// kernel.cu:1439 makes about neighbour enumeration.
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
// m_new = max(m_prev, score), so exactly one of (m_prev - m_new) and
// (score - m_new) is zero and the other is negative. The naive form evaluates
// exp() twice, once of which is always exp(0) == 1. This computes the single
// non-trivial exponential and selects.
//
// The first iteration (m_prev == -INFINITY, score finite) falls out correctly:
// keep is false, the difference is -inf, exp gives 0, so alpha=0 and beta=1.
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
// Why: those are running sums over the whole key set - seq_len terms for a
// register query, which at a 224x224 patch-1 grid is 50184. In bf16 (8 mantissa
// bits) each += rounds at ~0.4%, and worse, once l_i reaches ~1e3 a new term
// below ~4 is swamped: `1000 + 0.5 == 1000` exactly, so late keys stop
// contributing at all and the sum silently stalls. Measured against an fp64
// reference before this change: bf16 failed its 2e-2 tolerance at just 204
// tokens (2.7e-2) and fp16 failed 5e-3 at 792 tokens (8.0e-3), with the error
// growing with sequence length, while fp32 passed 30x inside tolerance - i.e.
// the algorithm was right and only the accumulator width was wrong.
//
// This is what FlashAttention does too: accumulate in fp32, narrow only on the
// final store. It is the same argument red_t already makes below for the
// head_dim-wide dot product, and it applies far more strongly here because
// these sums are seq_len-wide rather than head_dim-wide.
//
// Cost is small: half/bfloat16 scalars already occupy a full 32-bit register
// unless explicitly packed as half2, so widening them is close to free. The
// exception is the fallback kernel's output_accumulator[MAX_HEAD_DIM], which
// genuinely doubles in size - that is the slow path, and correctness there is
// worth more than its occupancy.
template <typename scalar_t>
struct swa_acc {
    using type = typename std::conditional<
        std::is_same<scalar_t, double>::value, double, float>::type;
};

// ---------------------------------------------------------------------------
// grad_k / grad_v destination, fp32 accumulator OR narrowed.
//
// Those two buffers are fp32 ONLY because the REGISTER-key kernels accumulate
// into them with ATOMIC_ADD_ACC across every query in the sequence. Sequence
// keys are key-parallel: they accumulate in registers and store each element
// exactly once, so they never needed the wider buffer. When there are no
// register keys the caller allocates in scalar_t instead, which deletes the
// separate fp32->scalar_t narrowing pass (1.351 ms) and halves the zero-fill
// (0.880 -> ~0.44 ms) - measured when those two were the entire remaining
// "layout" cost after the transposes went.
//
// Exactly one pointer is non-null. This is a struct with a branch rather than a
// template parameter on purpose: templating four dkv kernels on the output type
// would double their instantiation count, and kernel.cu is a single translation
// unit that already dominates the ~12 minute build. The branch is uniform
// across the block and taken once per KEY, not per element.
// ---------------------------------------------------------------------------
template <typename scalar_t>
struct swa_grad_dst {
    using acc_t = typename swa_acc<scalar_t>::type;
    acc_t* __restrict__ acc;      // fp32 buffer, when register keys need atomics
    scalar_t* __restrict__ nar;   // scalar_t buffer, when they do not

    // Takes acc_t, NOT float. For double inputs acc_t IS double, and a float
    // parameter silently truncated fp64 gradients to single precision - caught
    // by test_head_dim_coverage's rtol=1e-9 fp64 comparison, which is exactly
    // what that test is for.
    __device__ __forceinline__ void store(size_t i, acc_t x) const {
        if (nar) nar[i] = static_cast<scalar_t>(x);
        else     acc[i] = x;
    }

    // Packs two ADJACENT accumulator values (i, i+1) into one aligned
    // transaction instead of two calls to store() above. Measured with
    // cuobjdump -sass on backward_dkv_kernel_mma_reg's writeback: despite
    // grad_k/grad_v being "2 consecutive floats per lane," nvcc emitted two
    // separate 4-byte STG.E (acc path) / 2-byte STG.E.U16 (nar path)
    // instructions, never one wider store - the same auto-vectorization
    // failure swa_vec documents for loads below, now confirmed at a store
    // site too. Only called from backward_dkv_kernel_mma_reg, which is
    // gated by swa_mma_reg_ok - so scalar_t is always 2 bytes (half/bf16,
    // packs into one uint32_t) and acc_t is always float (packs into one
    // float2) at every instantiation that actually calls this; the
    // static_asserts turn a future mismatched call into a compile error
    // instead of a silent misaligned/wrong-width store.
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
// Online-softmax running (m, l) state - fused store/load of the adjacent pair.
//
// Every forward write and backward read of this buffer touched the pair as
// two separate scalar accesses (confirmed with cuobjdump -sass: two 4-byte
// STG.E for the writes, two 4-byte LDG.E.CONSTANT for the reads) - the same
// auto-vectorization failure already fixed for grad_k/grad_v (see
// swa_grad_dst::store2 above). L is always acc_t, never narrowed (see
// swa_acc), so this is simpler than store2: no nar-path branch, one
// reinterpret_cast either way.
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
// head vector is ONE load instead of PER_LANE of them.
//
// Each lane already owns PER_LANE CONTIGUOUS elements (off = lane * PER_LANE),
// which looks like something nvcc would widen by itself. It does not. Measured
// with `cuobjdump -sass` on the built extension: the hot bf16 forward kernel
// emitted 108 x LDG.E.U16 - four separate 16-bit loads per lane per key, for K
// and again for V - and there were ZERO 128-bit loads anywhere in the whole
// extension. Making head_dim a compile-time constant does NOT fix it either
// (verified in isolation); only an explicitly aligned load does.
//
// alignas is min(16, sizeof(scalar_t) * N) because 16 bytes is the widest single
// load the hardware has. Every instantiation we build improves: one LDG.E.64 for
// half/bf16 at PER_LANE=4, one LDG.E.128 for bf16 at PER_LANE=8 and for float at
// PER_LANE=4, two for the wider float/double cases.
//
// ALIGNMENT is guaranteed, not hoped for: every pointer these kernels receive
// comes from a fresh .contiguous() or torch::zeros() allocation (>=16B aligned,
// checked at runtime across four dtypes), head_dim is one of {8,16,32,64,128,256}
// and off = lane * PER_LANE, so the element offset is always a multiple of
// PER_LANE and the byte offset a multiple of the bundle size.
//
// operator[] exists so the arithmetic macros (SWA_G_SCORE_AND_DS and friends)
// index a bundle exactly like the raw pointer they used to be handed - only the
// LOAD sites change, not the math. It returns by value and is __forceinline__,
// so in spite of the implicit `this` the bundle stays in registers: verified
// STACK:0 with zero LDL/STL. That check is not paranoia - this file has a
// documented history (PERFORMANCE_NOTES section 4) of arrays being demoted to
// local memory the moment their address is taken.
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
// smallest instantiation that fits the runtime head_dim). This matters a lot:
// output_accumulator used to be `scalar_t[256]` indexed by a runtime-bounded
// loop, which ptxas cannot place in registers - it became a per-thread "stack
// frame" in LOCAL memory, i.e. physically DRAM. Every accumulator update in
// the innermost loop was then a read-modify-write through the memory
// hierarchy, per neighbor, per dimension. Measured effect: the kernel ran at
// ~1-5% of both peak bandwidth and peak FLOPs (latency-bound on local memory
// traffic), and ptxas reported a 1120-byte stack frame for float / 2144 for
// double. With a compile-time size plus fully-unrolled loops, the array gets
// real registers and the stack frame goes to zero.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int query_idx = total_thread_id % seq_len;

    // Loop-invariant across every key; was recomputed (sqrt + divide) per
    // neighbor before.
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

    // No re-validation here: batch_head_idx and query_idx were bounded by the
    // early-return at kernel entry, and head_dim is TORCH_CHECK'd in the
    // dispatcher. The previous version re-tested all three (plus a null check
    // on a pointer derived from a non-null base) with asm("trap;") in the exit
    // path of every thread.
    scalar_t* output_i = output_ptr + SWA_ROW(row_base, row_stride, query_idx);

    if (l_i == 0.0 || isinf(m_i)) {
        for (int d = 0; d < head_dim; ++d) output_i[d] = 0.0;
        acc_t* l_i_ptr = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
        swa_l_store2(l_i_ptr, (size_t)0, m_i, l_i);
        return;
    }

    // The single narrowing point. Dividing in acc_t and casting once costs one
    // rounding; the old code rounded on every one of seq_len accumulation steps.
    #pragma unroll
    for (int d = 0; d < MAX_HEAD_DIM; ++d) {
        if (d < head_dim)
            output_i[d] = static_cast<scalar_t>(output_accumulator[d] / l_i);
    }

    acc_t* l_i_ptr = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    swa_l_store2(l_i_ptr, (size_t)0, m_i, l_i);
}

// ============================================================================
// ============================================================================
// Forward kernel, GROUP-PER-QUERY
// ============================================================================
//
// The thread-per-query kernel above has each thread walk its own query's
// contiguous head_dim vector, so adjacent lanes of a warp read addresses
// head_dim*sizeof(scalar_t) apart - 128 B at head_dim=32 fp32. One warp-wide
// LDG therefore resolves to 32 separate sector requests where 4 would do.
//
// Note carefully what is and is not wrong with that. It is NOT wasted
// bandwidth: every byte a thread fetches from its own vector does eventually
// get used, over the head_dim iterations of the inner loop. What it costs is
// 8x the L1 tag/sector traffic for the same useful bytes, and that only
// amortizes if L1 still holds the sectors when the later iterations arrive.
// Each warp's k+v working set is 32 threads x 128 B x 2 = 8 KB, and at the
// measured 24 resident warps per SM that is ~192 KB against a 64 KB L1. It
// does not fit, so the reuse is lost and the 8x is paid in full.
// (PERFORMANCE_NOTES.md section 7 framed this as "fetched 1024 B / used 128 B",
// which is the wrong mechanism for the right conclusion.)
//
// Here a GROUP of lanes cooperates on one query, lane l taking the contiguous
// block [l*PER_LANE, (l+1)*PER_LANE) of the head-dim vector. The group's lanes
// then span one contiguous PER_LANE*GROUP*sizeof(scalar_t) run - 128 B at
// head_dim=32 fp32, exactly 4 sectors, the hardware minimum - and the per-warp
// working set drops to ~1 KB, which L1 holds easily.
//
// Two things fall out for free:
//
//   * q can finally be cached in registers. In the thread-per-query kernel
//     that would have added head_dim registers to an already-72-register
//     kernel and halved occupancy (PERFORMANCE_NOTES section 3d); here q and
//     the output accumulator are PER_LANE elements each, so register pressure
//     goes DOWN. This removes a third of the inner loop's global loads: q was
//     re-read from global for every single neighbor.
//   * The score dot product stops being a single serialized chain of head_dim
//     dependent FMAs. Each lane does PER_LANE of them and the group combines
//     with log2(GROUP) shuffles.
//
// The neighbor walk is executed redundantly by every lane of a group. That is
// deliberate - all lanes compute identical indices, so there is no divergence
// and no shuffle broadcast per neighbor - and it is only affordable because
// the walk is now an odometer (section 3f). The old mixed-radix decode would
// have cost ~150 instructions per lane per neighbor.
//
// GROUP is fixed at 8 rather than templated, to keep the instantiation count
// (and an already 18-minute rebuild) under control. head_dim must be
// GROUP*PER_LANE with PER_LANE a power of two; everything else falls back to
// forward_kernel_fused above, which the tests exercise via head_dim=1.
// LANE SLICE POLICY
//
// A group of GROUP lanes cooperates on one query, each lane owning PER_LANE
// contiguous elements of the head-dim vector, with GROUP * PER_LANE ==
// head_dim. GROUP used to be hardcoded to 8, which fixed PER_LANE = head_dim/8
// and therefore let register pressure grow linearly with head_dim. Measured
// consequence (PERFORMANCE_NOTES section 3j): at head_dim 64/128 the kernel ran
// 1.8x and 3.6x off its own linear trend - an occupancy cliff, not real work.
//
// So PER_LANE is the thing held (roughly) constant instead, and GROUP is
// derived from head_dim. That caps register pressure at every head_dim, and it
// makes the tradeoff a single tunable:
//
//   larger GROUP  -> smaller PER_LANE: fewer registers, MORE shuffle steps
//                    (log2 GROUP), and fewer queries per warp, so the
//                    per-neighbor fixed cost is amortized over fewer pairs
//   smaller GROUP -> larger PER_LANE:  more registers, fewer shuffle steps,
//                    more queries per warp
//
// Coalescing does NOT enter this tradeoff: a group always spans exactly
// head_dim * sizeof(scalar_t) contiguous bytes regardless of how the lanes
// divide it, so the sector count per group is fixed.
//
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
// Gated on the DEVICE's capability, not just on compile-time arch: below sm_70
// kernel_mma.cuh compiles its kernel body away entirely, so launching there
// would silently write nothing. The host must never select it in that case.
// ---------------------------------------------------------------------------
// ldmatrix is sm_75; the bf16 mma is sm_80. Same device-capability gate as
// swa_device_supports_mma - a body compiled away by `if constexpr` would write
// nothing at all if it were ever launched.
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

// sm_80 for fp16 too: mma.m16n8k16 does not exist on Turing, which only has the
// smaller m8n8k4/m16n8k8 shapes. See kernel_mma_ptx.cuh.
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

// Integer tuning knob, CLAMPED to [lo, hi] rather than trusted.
//
// These exist so competing kernel shapes can be A/B'd WITHIN ONE BUILD. Doing
// it across two builds already produced a wrong conclusion once in this project
// (BW=2 was blamed for a regression the cooperative rewrite itself caused, and
// the wrong rule briefly shipped) - and the scalar arm drifts 1.5-6% between
// jobs on clock alone, which is the same order as the effects being measured.
//
// An out-of-range or unparseable value falls back to `dflt` silently rather
// than erroring: a typo'd env var in a sweep script should produce the default
// kernel, not a dead job at hour three of a sweep.
static inline int swa_env_int(const char* name, int dflt, int lo, int hi) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return dflt;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || (end && *end != '\0')) return dflt;
    if (parsed < lo || parsed > hi) return dflt;
    return static_cast<int>(parsed);
}

// Both dispatchers used to end with cudaDeviceSynchronize(). That is not needed
// for correctness - every tensor op that follows is ordered on the same stream -
// and it is not free: it stalls the calling thread until the whole DEVICE is
// idle, serialising this op against every other stream.
//
// It showed up as window-INDEPENDENT cost. Fitting the A6000 r=2/r=8 rows at
// fixed token count gives a fixed term of 2.75 ms in the forward and 44.8 ms in
// the backward, identical in the scalar and MMA paths, attributable to no
// kernel. This sync is one of the contributors.
//
// Kept behind an env flag rather than deleted: it turns an asynchronous fault
// into a synchronous one at the launch site, which is worth a great deal while a
// kernel is actually being changed. cudaGetLastError() still runs unconditionally,
// so launch-configuration errors are still caught immediately.
static inline bool swa_sync_after_launch() {
    static const bool on = swa_env_flag("SWA_SYNC_AFTER_LAUNCH");
    return on;
}

// Warps per block for the MMA kernels.
//
// Shared memory in those kernels is carved PER WARP and the warps of a block
// never cooperate, so the block size is a pure packing decision - and the
// obvious heuristic, min(4, 48KB / per_warp), packs it wrong. Maximising warps
// per BLOCK is not the same as maximising warps per SM. At head_dim 64 forward
// (12,672 B/warp, 100 KB of shared per SM on sm_86):
//
//     3 warps/block -> 38,016 B/block -> 2 blocks/SM -> 6 warps/SM   <- old
//     2 warps/block -> 25,344 B/block -> 4 blocks/SM -> 8 warps/SM   <- best
//     1 warp /block -> 12,672 B/block -> 8 blocks/SM -> 8 warps/SM
//
// i.e. the old rule gave up a quarter of the occupancy it was trying to buy.
// Note this is a second-order fix: FlashAttention-2's own hdim-64 forward runs
// at 8 warps/SM on this card too, so occupancy is not what separates us from it.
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
    // is better there. This is the same regime where the work advantage has
    // already collapsed, so little is given up.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    const int query_idx = group_id % seq_len;
    const int off = lane * PER_LANE;   // this lane's slice of the head vector

    // Shuffles are masked to THIS GROUP only, not the whole warp. Groups are
    // contiguous and GROUP divides 32, so a group never straddles a warp; and
    // the early-return above is uniform within a group (group_id is identical
    // for all its lanes) even though it is not uniform across the warp. A
    // 0xffffffff mask would be undefined behaviour on the last, partly-exited
    // warp of the grid.
    // (1u << 32) is undefined behaviour, and GROUP == 32 is reachable now that
    // GROUP scales with head_dim, so the full-warp case is spelled out.
    constexpr unsigned GROUP_BITS = (GROUP >= 32) ? 0xffffffffu : ((1u << GROUP) - 1u);
    const unsigned lane_in_warp = threadIdx.x & 31u;
    const unsigned group_mask = GROUP_BITS << (lane_in_warp - lane_in_warp % GROUP);

    // Reduce in fp32 even for fp16/bf16 inputs: __shfl_xor_sync has no
    // reduced-precision overload, and a head_dim-wide dot product accumulated
    // in half is needlessly lossy.
    using red_t = typename std::conditional<
        std::is_same<scalar_t, double>::value, double, float>::type;
    // Same width as red_t by construction; named separately because it governs
    // the seq_len-long softmax accumulation rather than the head_dim-long dot
    // product. See swa_acc for why that distinction matters.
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
    // takes their address, which makes ptxas demote them to local memory (the
    // regression documented in PERFORMANCE_NOTES section 4).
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
        // Register queries are NOT handled here - they go through the split-KV
        // path (forward_kernel_registers_split + merge). Attending every key
        // from a single group made this branch a seq_len-long SERIAL loop owned
        // by batch*heads*num_registers groups, while the ~seq_len window queries
        // finished in 33 iterations and left the machine idle waiting for it.
        // Measured on a T1000 at 50,176 tokens: forward 92.70 ms with 8
        // registers vs 27.01 ms with none. See SWA_REGISTER_SPLITS.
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
// Register queries: split-KV, then merge. (Flash-Decoding.)
//
// A register query attends every key, so its scan is O(seq_len) - but the
// number of groups doing it is batch*heads*num_registers, which does NOT grow
// with seq_len. At 50k tokens that is a handful of warps running a 50,184-step
// serial loop while the rest of the GPU has already finished. The work is real
// (those key-visits are required); it was simply not spread across the machine.
//
// Fix: cut the key range into `num_splits` chunks and give each chunk its own
// group. Every chunk runs the same online softmax over its slice and writes an
// UNNORMALISED partial accumulator plus its own (m, l). The merge kernel then
// combines them with the standard log-sum-exp identity
//
//     m   = max_s m_s
//     l   = sum_s l_s * exp(m_s - m)
//     out = sum_s acc_s * exp(m_s - m) / l
//
// which is exact, not an approximation - it is the same rescale
// SWA_SOFTMAX_RESCALE already performs inside the loop, applied across blocks
// instead of across iterations.
// ============================================================================

// Chosen so the split path fills a large GPU without shrinking chunks into
// launch-overhead territory. Both bounds matter: at 204 tokens MIN_CHUNK
// forces num_splits back to 1, so short sequences pay nothing for this path.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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

std::vector<torch::Tensor> sliding_window_attention_forward_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {

    const int batch_size = q.size(0);
    const int seq_len = q.size(1);
    const int embed_dim = q.size(2);
    const int head_dim = embed_dim / heads;

    TORCH_CHECK(head_dim <= 256, "head_dim cannot exceed 256");
    TORCH_CHECK(spatial_dims.size() <= 8, "spatial_dims supports at most 8 dimensions");


    // ---- row addressing (see swa_row_base) --------------------------------
    // The caller's NATIVE layout: q/k/v/output/grad_* are [batch, seq, heads,
    // head_dim], i.e. [batch, seq, embed_dim] viewed with the heads split out.
    // head_dim is contiguous, so a row is still head_dim consecutive elements
    // and only the distance between sequence positions changes. This is what
    // removes the seven .transpose(1,2).contiguous() copies that measured 8.4 ms
    // of window- and length-INDEPENDENT GPU time per step (26% of the step at
    // r=8 and 53% at r=2).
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

    // Every real row IS written: the forward's epilogue skips only `qi < 0`,
    // which are tile rows past the end of the grid and correspond to no tensor
    // row at all, and a degenerate row (l_sum == 0) is written as zero.
    // Measured -1.1% to -1.9% on the step; the full suite verified that every
    // path writes every output row, including fallback head dimensions.
    auto output = torch::empty({batch_size, seq_len, heads, head_dim}, q.options());
    // L (max_logit, l_sum) is stored in fp32, NOT in q's dtype.
    //
    // This is what FlashAttention does - torch's own SDPA returns its
    // logsumexp as float32 even for fp16 inputs (verified empirically).
    // The reason is l_sum's RANGE: it counts up to seq_len, which is 50184
    // for a 224x224 patch-1 grid. bf16 has 8 mantissa bits, so near 50184
    // the representable values are 256 apart - storing l_sum there quantises
    // it to ~3 significant figures, and backward divides every probability
    // by it. Widening the in-register accumulators (see swa_acc) would
    // otherwise be undone at the very last step, on the way into this buffer.
    auto acc_dtype = (q.scalar_type() == torch::kDouble) ? torch::kDouble : torch::kFloat;
    auto L = torch::zeros({batch_size, heads, seq_len, 2}, q.options().dtype(acc_dtype));

    // An empty spatial_dims is the documented "plain 1D sequence" convention
    // (see attention.py). Treat it as a single spatial dimension spanning the
    // non-register tokens, otherwise Phase 2 (windowed neighbor attention) in
    // the kernel is skipped entirely and non-register queries only ever see
    // the register tokens.
    std::vector<int> effective_spatial_dims = spatial_dims;
    if (effective_spatial_dims.empty()) {
        effective_spatial_dims.push_back(seq_len - num_registers);
    }

    // Keep spatial_dims_tensor alive for kernel duration
    torch::Tensor spatial_dims_tensor;
    const int* spatial_dims_ptr = nullptr;
    int num_spatial_dims = effective_spatial_dims.size();
    const SwaKernelArm swa_kernel_arm = resolve_kernel_arm(num_spatial_dims);

    if (num_spatial_dims > 0) {
        spatial_dims_tensor = torch::tensor(effective_spatial_dims, torch::dtype(torch::kInt32).device(q.device()));
        spatial_dims_ptr = spatial_dims_tensor.data_ptr<int>();
    }

    // The kernel derives key indices as num_registers + <index within the
    // spatial grid>, and compute_neighbor_ranges clamps each axis to
    // spatial_dims. That is only in-bounds if the caller's token count matches
    // the layout it declared. Nothing used to enforce it, and a real caller got
    // it wrong: VisionTransformer passed 1024 patches + 1 cls token = 1025
    // tokens while declaring num_registers=2 and a 32x32 grid (= 1026), so the
    // kernel formed key index 1025 against a highest valid index of 1024 and
    // read - and in backward, WROTE - one head_dim row past the end. It
    // trained anyway, on corrupted values, with gradient norms around 1e8.
    //
    // Check it here rather than per-neighbour in the inner loop: this is a
    // caller error, it is constant for the whole launch, and a hot-loop branch
    // would only paper over it while still producing wrong results.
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

    // The grouped kernel puts swa_group_for(head_dim) lanes on each query, so
    // it needs that many times the threads. 256 is a multiple of every group
    // size we instantiate (powers of two up to 32), so a group never straddles
    // a warp - the shuffle reduction depends on that. head_dims outside the
    // instantiated set (head_dim < 8, odd sizes, 24, 40, ...) take the
    // thread-per-query kernel below, which the tests exercise via head_dim=1.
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
    // itself, and it is only instantiated for head_dims whose accumulator
    // register count is a compile-time constant. Anything else keeps the wmma
    // kernel, which is also the A/B reference: SWA_DISABLE_MMA_REG=1 forces it.
    const bool use_mma_reg = use_mma
        && swa_mma_reg_head_dim_ok(head_dim)
        && swa_device_supports_mma_reg(q.scalar_type() == at::ScalarType::BFloat16)
        && !swa_env_flag("SWA_DISABLE_MMA_REG");

    int mma_tiles_per_row = 0, mma_tiles_total = 0, mma_warps_per_block = 0;
    int mma_prev_blocks = 1, mma_blocks_per_bh = 0;
    int64_t mma_blocks = 0; size_t mma_smem = 0;
    // Volumetric DL tile (rank 3/4 forward only, see kernel_mma.cuh's
    // forward_kernel_mma_reg_dl). use_mma_dl stays false - and every DL_*
    // variable stays at its degenerate default - unless SWA_MMA_DL>1 AND the
    // shape is rank 3/4 AND the resulting smem still fits the default 48KB
    // dynamic-shared-memory budget with no opt-in.
    bool use_mma_dl = false;
    int mma_dl = 1, mma_depth_blocks = 1, mma_blocks_per_bh_dl = 0;
    int64_t mma_blocks_dl = 0; size_t mma_smem_dl = 0;
    // Cooperative-BW forward extended to axis 0 (rank 4 only, see
    // forward_kernel_mma_reg_bw4). Orthogonal mechanism to DL above - more
    // warps sharing a bigger staged key box, not per-thread duplication -
    // so register count never moves, unlike every DL_* variable.
    bool use_mma_bw4 = false;
    int mma_bw0 = 1, mma_axis0_blocks = 1, mma_blocks_per_bh_bw4 = 0;
    int64_t mma_blocks_bw4 = 0; size_t mma_smem_bw4 = 0;
    // NOTE: there is deliberately NO SWA_MMA_NKT env knob. Keys-per-chunk is a
    // live template parameter on the kernel, but NKT=4 measured uniformly slower
    // and its instantiation was dropped to keep build time down.
    // An env knob that silently resolved to NKT=2 would be a knob that LIES -
    // a sweep would report "NKT=4 makes no difference" having never run it. To
    // re-enable, add the instantiation in SWA_LAUNCH_MMA_REG below.
    // Query tile is TP (second-to-last axis) x 16/TP (last axis). TP=1 is the
    // original 1x16 strip. A square tile issues far fewer q-k pairs for the same
    // output - see the MULTI-AXIS QUERY TILES note in kernel_mma.cuh - but the
    // win depends on BW, which dilates the same axis, so the two are swept
    // together. Only 1 and 4 are instantiated.
    // DEFAULT 4: a 4x4 query patch measured faster than the 1x16 strip at both
    // radii tested - 1.08x at r=8, 1.26x at r=2 - because it issues
    // far fewer q-k pairs for the same output. TP=1 remains reachable for A/B.
    // Retain the measured forward behavior while retiring the A/B switches.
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
            // BW OVERRIDE, so the whole curve can be mapped in ONE build.
            //
            // The formula below caps BW at 4 via a 25% dilation budget, but that
            // budget is a heuristic and has already been wrong once: it picked
            // BW=2 at r=2 and BW=2 measured BETTER, not worse, than BW=1.
            // BW is also the forward's OPERAND REUSE knob -
            // BW warps share one staged key box, so reuse is 16*BW queries per
            // staged key, against FA2's ~128 - and reuse is what the NKT=4
            // refutation pointed at. BW=8 costs 1.20x more issued pairs
            // (waste 2.21 -> 2.66 at r=8) but RAISES warps/SM from 28 to 32,
            // because Ks/Vs are shared per block while only Qs scales with BW.
            //
            // Clamped to [1,8] and to a power of two: the kernel derives BW from
            // blockDim.x/32 and indexes per-warp shared slabs with it.
            if (num_spatial_dims < 2) mma_tp = 1;
            mma_warps_per_block = swa_mma_block_warps(window_size, num_spatial_dims,
                                                      mma_tp);
            // Rank 1 has no second-to-last axis to tile, so BW>1 would leave
            // every extra warp with no queries while still running the barriers.
            // The override must not be able to force that.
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

            // Volumetric DL tile: dilate ONE more axis (last_ax-2, "depth")
            // beyond the TP/TL pair above. Only meaningful at rank 3/4 -
            // rank 2 has no such axis - and only at HD64/TP4, the one
            // instantiated combination (see SWA_LAUNCH_MMA_REG_DL below).
            //
            // DL=3 is RANK3-ONLY. At rank 3 the depth axis is axis 0 - there
            // is no axis left outside the DL tile, unlike rank 4 where axis 0
            // stays untiled regardless of DL - so rank 3 is the one shape
            // where widening DL costs no extra un-exploited axis. Not
            // instantiated for rank 4: the register jump from DL=2 (one more
            // axis away from full coverage there too) already measured
            // 115->201 (forward) and 122->228 (dQ) for +1 slice; costing a
            // SECOND +1 before even knowing the first was safe would be
            // compounding an unverified bet.
            //
            // NOT `static`, unlike SWA_MMA_TP/SWA_MMA_BW above: those are only
            // ever set ONCE per process (a whole sbatch job's env), but the
            // benchmark harness's OursDLArm/OursBW4Arm TOGGLE this exact env
            // var per-call, within ONE long-lived process, specifically so
            // several arms can interleave in one A/B (see OursArm.build's own
            // docstring: "the override has to be in place for THIS call").
            // A `static const int` here would cache whichever value was set
            // on the FIRST call ever to reach this line and freeze it for
            // every arm sharing that process - found via a benchmark's
            // ours_bw4 arm silently reproducing ours_dl2/ours_dl3's timing at
            // rank 3, where it should have been a byte-identical no-op to
            // plain `ours`. getenv+strtol is nanoseconds against a
            // millisecond kernel either way - see swa_env_int's own comment.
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
                // No cudaFuncSetAttribute opt-in exists for this kernel family -
                // silently fall back to the non-DL kernel rather than launch
                // something that would fail at the 48KB static limit.
                if (mma_smem_dl <= 49152) {
                    use_mma_dl = true;
                    mma_blocks_dl = (int64_t)batch_size * heads * mma_blocks_per_bh_dl;
                }
            }

            // Cooperative-BW forward, axis 0 (rank 4 only). Deliberately NOT
            // combined with DL in one kernel - composing both tiling
            // mechanisms at once would confound which one earned any
            // measured effect - so DL wins if a run somehow requests both
            // (SWA_MMA_DL>1 and SWA_MMA_BW0>1 simultaneously at rank 4);
            // set SWA_MMA_DL=1 to isolate BW0's own effect.
            //
            // NOT `static` - same per-call-toggling reason as mma_dl_env
            // above (OursBW4Arm sets this per call within one process).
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
                // Same 48KB static-limit fallback rule as every other DL/BW
                // arm in this file - no cudaFuncSetAttribute opt-in exists.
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

// The grouped forward no longer handles register queries at all; they are
// launched separately over `reg_splits` key-chunks and merged. Both launches
// live in one macro so the switch below cannot dispatch one without the other.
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

// Register QUERIES are unchanged by the tensor-core work: they already have the
// split-KV decomposition that fixed their parallelism, and MMA has nothing to
// add to a handful of full-sequence scans. Both window paths call this.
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
// accumulator is a register array, and an array the compiler cannot index
// statically goes to local memory - which would undo the entire point of it.
// The shared-memory size is computed HERE from the same NKTV the template is
// instantiated with, never from a separately-maintained host variable. A
// mismatch would size the block's staged key box for a chunk width the kernel is
// not running - silent corruption, not a compile error. An earlier version kept
// the two in separate places and they promptly diverged.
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
        /* Validated rank-2 walk at HD64/TP4. HD32 added after a               */ \
        /* cross-arm audit: the RANK2/3/4 template booleans only affect        */ \
        /* last_ax/array-sizing/loop-bound compile-time-ness (kernel_mma.cuh   */ \
        /* ~line 746/802/1075-1077), nothing head_dim-specific - SASS-verified */ \
        /* first (same 110 LDL+STL/STACK:128 at generic HD32 as at generic     */ \
        /* HD64, both eliminated to 0/STACK:0 once specialized). HD16/HD32/    */ \
        /* HD64/HD128 are the A6000-validated arms at this HD/TP4 eligibility  */ \
        /* gate (HD16/HD128 added 10-13, same audit methodology repeated:      */ \
        /* 110 LDL+STL/STACK:128 confirmed identical at generic HD16 and       */ \
        /* HD128 too, before changing anything). HD256 is out of scope - it   */ \
        /* never reaches this code at all, excluded by swa_use_mma's own       */ \
        /* head_dim<=128 check (kernel.cu).                                   */ \
        /* RANK1 added 10-09: rank 1 has no second-to-last axis, so mma_tp is  */ \
        /* always forced to 1 upstream (see "if (num_spatial_dims < 2) mma_tp  */ \
        /* = 1" above) - it can never reach the HD/TP4 gate below, so it needs */ \
        /* its own branch, head_dim-independent for the same reason the       */ \
        /* RANK2/3/4 gate's booleans are: the walk helpers never look at HD.   */ \
        /* RANK5/RANK6 added 10-09: ranks 5/6 have MORE axes than 2/3/4, not   */ \
        /* fewer, so mma_tp is NEVER forced for them (only "num_spatial_dims  */ \
        /* < 2" forces it, which is rank 1 only) - they fit the SAME          */ \
        /* HD64/HD32-at-TP4 gate RANK2/3/4 already use, not a separate branch. */ \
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

// Only (NKT=2, TP=1) and (NKT=2, TP=4) are instantiated. NKT=4 was MEASURED
// SLOWER at rank 2 and, on re-test, showed no measurable effect
// at rank 4 either (every comparison fell inside its own
// measurement spread, sign flipping between passes) - the rank-4 register
// pressure hypothesis for revisiting it did not pan out. Its instantiation
// stays dropped to keep this translation unit's build time down - the code
// path remains in kernel_mma.cuh, so re-enabling it is one line here.
// Instantiating the full cross product would be 4x the kernels for
// combinations known or expected to lose.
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

// Volumetric forward (rank 3/4 only, SWA_MMA_DL=2; rank 3 only also reaches
// DL=3). HD64/TP4/NKT2 is the only instantiated HD/TP combination - matches
// the one SWA_LAUNCH_MMA_REG_NKT gates its RANK2/RANK3/RANK4 arms on.
// use_mma_dl is only ever true under that same HD/TP gate (set above), so no
// runtime fallback to the non-DL kernel is needed here - but DL ITSELF must
// still be runtime-selected (2 vs 3), unlike every other template arg here.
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

// Cooperative-BW forward, axis 0 (rank 4 only, SWA_MMA_BW0=2). BW0 is the
// only instantiated value, same single-value-first approach DL started with.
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
    // per-thread output accumulator lands in registers rather than local
    // memory (see forward_kernel_fused comment).
#define LAUNCH_FORWARD(MAX_HD)                                                       \
    forward_kernel_fused<scalar_t, MAX_HD><<<blocks, threads>>>(                     \
        q_reshaped.data_ptr<scalar_t>(), k_reshaped.data_ptr<scalar_t>(),            \
        v_reshaped.data_ptr<scalar_t>(),                                             \
        output.data_ptr<scalar_t>(), L.data_ptr<acc_ptr_t>(),                         \
        batch_size, heads, seq_len, head_dim, head_stride, row_stride,                                        \
        num_registers, window_size, spatial_dims_ptr, num_spatial_dims)

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "sliding_window_attention_forward_cuda", ([&] {
        using acc_ptr_t = typename swa_acc<scalar_t>::type;
        // Workspace for the register split-KV path. Sized
        // (batch*heads*num_registers) x reg_splits, which is ~3 MB at the ps1
        // benchmark point - negligible next to q/k/v.
        const int64_t reg_base = static_cast<int64_t>(batch_size) * heads * num_registers;
        const int reg_splits = (num_registers > 0) ? swa_register_splits(reg_base, seq_len) : 1;
        torch::Tensor partial_out, partial_ml;
        if (num_registers > 0 && use_grouped) {
            auto acc_opts = q.options().dtype(acc_dtype);
            partial_out = torch::empty({reg_base * reg_splits, head_dim}, acc_opts);
            partial_ml  = torch::empty({reg_base * reg_splits, 2}, acc_opts);
        }
        // `if constexpr`: AT_DISPATCH instantiates this lambda for fp32/fp64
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
            // policy, so this stays six instantiations however SWA_LANE_SLICE
            // is tuned.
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
    }));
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

// D_i = dO_i . O_i, one warp per query row.
//
// Replaces `(grad_output * output).sum(-1)`, which materialised the whole
// elementwise product in DRAM before reducing it. Reads each input once, writes
// only the scalar per row. FlashAttention-2's preprocess pass (dot_do_o) has
// the same shape.
//
// Accumulates in acc_t, never in scalar_t: a head_dim-long dot product in fp16
// is exactly the precision loss the previous `.to(d_dtype)` comment was
// guarding against.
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
    // so recover (batch_head, seq) to address them. Two extra divisions in a
    // bandwidth-bound reduction kernel - 0.46 ms total, measured - are free.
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
// HISTORY - read before restructuring this again. The original backward was a
// single query-parallel kernel that accumulated grad_k/grad_v with global
// atomicAdd, one atomic per (neighbor x head_dim) element, and accumulated
// grad_q with a global read-modify-write (`grad_q_i[d] += ...` on a global
// pointer). In 6D that is ~20k atomics plus ~10k global read-modify-writes per
// query. Measured 2026-09-08: backward cost 9-16x forward, where a healthy
// attention backward is ~2-2.5x and SDPA measures 3.9-4.3x on this machine.
// That made a full training step 5.6x SLOWER than dense SDPA in 6D despite
// doing 50x less work, and it was invisible for months because the benchmark
// was forward-only.
//
// It is now three kernels that use ZERO atomics:
//
//   1. backward_dq_kernel             - query-parallel; grad_q in registers
//   2. backward_dkv_kernel            - KEY-parallel; grad_k/grad_v in registers
//   3. backward_dkv_registers_kernel  - the register keys, which every query
//                                       attends and so genuinely do need a
//                                       cross-query reduction
//
// Kernel 2 is only possible because the window predicate is SYMMETRIC: query
// coord qc attends key coord kc iff |qc_d - kc_d| <= window_size for every d.
// The max(0,.)/min(dim,.) clamps inside compute_neighbor_ranges are
// automatically satisfied for any valid coordinate, so clamping at the grid
// boundary does not break the symmetry. The set of queries that attended key j
// is therefore exactly compute_neighbor_ranges(key_coords, ...) - the same
// helper the forward pass uses, just called with key coordinates instead of
// query coordinates. Do NOT write a separate reverse-enumeration routine: the
// forward and backward neighbor sets must agree exactly or gradients silently
// disagree with the forward pass, and a second implementation is a second
// place for them to drift. tests/core/test_backward_kv_symmetry.py exists to
// catch exactly that, with emphasis on boundary queries.
//
// The per-key work is written as macros rather than inline __device__
// functions on purpose. Passing a register array to a helper takes its
// address, which makes ptxas demote it to LOCAL memory - that is the exact
// regression documented in PERFORMANCE_NOTES.md section 4, where an
// accumulator in local memory cost ~11% of forward runtime. Macros are
// textually inlined, so the accumulators stay in registers.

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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
    const size_t row_base = swa_row_base(batch_head_idx, heads, seq_len,
                                        head_dim, head_stride);
    int query_idx = total_thread_id % seq_len;

    const acc_t* l_i = l_ptr + (batch_head_idx * seq_len + query_idx) * 2;
    // l_sum MUST stay in acc_t. L is stored fp32 precisely because l_sum counts
    // up to seq_len (50184 at patch-1), where bf16's representable values are 256
    // apart - see the dispatcher comment on the L allocation. Reading it into a
    // scalar_t here would undo that widening at the point of use, and every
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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

// Backward for grad_k / grad_v of the REGISTER keys. Every query in the
// sequence attends every register key, so unlike the sequence keys these do
// need a reduction across all seq_len queries. One block per
// (batch, head, register key): threads stride the query range and combine
// their partial sums with atomicAdd.
//
// Atomics ARE used here, deliberately, and this is the only place left that
// uses them. The old fused backward issued one atomic per
// (query x neighbor x head_dim) element - billions of them, with neighbouring
// queries contending for the same keys. Here the count is
// batch*heads*num_registers*threads*head_dim*2, which is ~260k in the
// benchmark config (64 blocks) against ~2.6 BILLION before. A shared-memory
// tree reduction would remove even those, but it needs the accumulator
// indexed by a runtime `d`, which pushes the whole per-thread accumulator out
// of registers and into local memory - the exact regression PERFORMANCE_NOTES
// section 4 documents. Not worth it for 0.01% of the atomics.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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
// Same restructure as forward_kernel_grouped, and for the same measured
// reason: with one thread per query (or per key) a warp's k/v working set is
// ~8 KB against a 64 KB L1 shared by ~24 resident warps, so a warp-wide load
// costs 32 sector requests instead of 4 and the reuse that would amortize
// that never materializes. Putting a GROUP of lanes on each query drops the
// per-warp working set to ~1 KB. Forward gained 5.3-6.6x from exactly this;
// these kernels are the same shape of loop.
//
// Second benefit, specific to backward: backward_dkv_kernel holds FOUR
// head_dim-sized register arrays (k, v, dk, dv). At head_dim=32 that was 128
// registers per thread and ~37% occupancy, and the 64/128/256 instantiations
// spilled badly (PERFORMANCE_NOTES section 3e, "known limitation introduced
// here"). Split across 8 lanes it is 4 * PER_LANE, i.e. 16 registers at
// head_dim=32 - so this also retires that limitation.
//
// Each per-neighbor step needs TWO group reductions, not one: the score
// dot(q, k) and the output-gradient dot(dout, v). Both butterflies run over
// the same group mask.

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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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
        // Handled by backward_dq_registers_split_kernel - same serial-scan
        // problem as the forward, same fix. See SWA_REGISTER_SPLITS.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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

    // SPLIT OVER THE QUERY RANGE. Without this the grid is exactly
    // batch*heads*num_registers blocks - 192 for the benchmark config, on an
    // 84-SM GPU - and each block serially scans ALL seq_len queries. Measured:
    // that kernel computed 36x FEWER pairs than the windowed dKV
    // and still took 74% as long: parallelism starvation, not arithmetic.
    //
    // This is the same Flash-Decoding split that took the forward's register
    // penalty from 3.43x to 1.60x, and here it needs NO merge kernel at all,
    // because the epilogue already accumulates with ATOMIC_ADD_ACC - the
    // partial sums from each split simply add into the same fp32 buffer.
    const int split   = blockIdx.x % q_splits;
    const int slot    = blockIdx.x / q_splits;
    const int batch_head_idx = slot / num_registers;
    // See swa_row_base: q/k/v/output/grad_* are addressed by STRIDE, not by
    // a flattened (batch, head, seq) row index, so the caller's
    // [batch, seq, heads, head_dim] layout needs no transpose. L and D stay
    // row-indexed ([batch, heads, seq]) and keep using batch_head_idx.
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

    // Every query attends every register key. Groups stride the query range;
    // all lanes of a group share group_in_block, so they take the same number
    // of iterations and stay converged for the shuffles.
    // Each split owns a contiguous slice of the query range; groups stride
    // within it, exactly as before.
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
        // Experimental epilogue only: retain the existing query groups/splits.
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
    // The control writes the full [B,S,H,D] fp32 tensors (grad_seq_len=S).
    // The compact arm writes [B,R,H,D] fp32 tensors (grad_seq_len=R); input
    // addressing still uses the original seq_len above.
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
// ---------------------------------------------------------------------------
// Host side of the mma layout probe. See swa_mma_probe_matmul_kernel.
//
// Exposed to Python so a TEST can assert the fragment layouts on the actual
// device instead of trusting the PTX ISA tables and my reading of them. That
// distinction is not academic: an include-order bug once left SWA_ARCH
// undefined, every PTX primitive compiled to a zeroing stub, and the kernel
// produced all-zero output while still building clean.
// ---------------------------------------------------------------------------
torch::Tensor swa_mma_probe_matmul_cuda(torch::Tensor a, torch::Tensor b, int64_t mode) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "probe: tensors must be CUDA");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "probe: tensors must be contiguous");
    TORCH_CHECK(a.numel() == 256, "probe: A must be 16x16");
    TORCH_CHECK(b.numel() == 128, "probe: B must be 8x16 (mode 0) or 16x8 (mode 1)");
    TORCH_CHECK(mode == 0 || mode == 1, "probe: mode must be 0 or 1");
    auto d = torch::zeros({16, 8}, a.options().dtype(torch::kFloat));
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

static std::vector<torch::Tensor> sliding_window_attention_backward_impl(
    torch::Tensor grad_output, torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor output, torch::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {

    const int batch_size = q.size(0);
    const int seq_len = q.size(1);
    const int embed_dim = q.size(2);
    const int head_dim = embed_dim / heads;

    // Parity with the forward dispatcher's checks (kernel.cu ~276) - nothing
    // previously enforced these here, so a head_dim/dim-count that would trip
    // the same fixed-size stack-array assumptions in forward could silently
    // corrupt memory in backward instead of failing loudly.
    TORCH_CHECK(head_dim <= 256, "head_dim cannot exceed 256");
    TORCH_CHECK(spatial_dims.size() <= 8, "spatial_dims supports at most 8 dimensions");



    // ---- row addressing (see swa_row_base) --------------------------------
    // The caller's NATIVE layout: q/k/v/output/grad_* are [batch, seq, heads,
    // head_dim], i.e. [batch, seq, embed_dim] viewed with the heads split out.
    // head_dim is contiguous, so a row is still head_dim consecutive elements
    // and only the distance between sequence positions changes. This is what
    // removes the seven .transpose(1,2).contiguous() copies that measured 8.4 ms
    // of window- and length-INDEPENDENT GPU time per step (26% of the step at
    // r=8 and 53% at r=2).
    const int head_stride = head_dim;
    const int row_stride  = heads * head_dim;

    auto grad_output_cont = grad_output.contiguous();
    auto q_cont = q.contiguous();
    auto k_cont = k.contiguous();
    auto v_cont = v.contiguous();

    // .view() only - see the forward. These four .contiguous() copies were
    // 4 of the 7 that made up the 8.4 ms layout term.
    auto grad_output_reshaped = grad_output_cont.view({batch_size, seq_len, heads, head_dim});
    auto q_reshaped = q_cont.view({batch_size, seq_len, heads, head_dim});
    auto k_reshaped = k_cont.view({batch_size, seq_len, heads, head_dim});
    auto v_reshaped = v_cont.view({batch_size, seq_len, heads, head_dim});

    // Allocated directly in the kernel's [batch, heads, seq, head_dim] layout.
    // The previous version built zeros_like(q) and then round-tripped it
    // through view/transpose/contiguous, which copied a freshly-zeroed tensor
    // for no reason. Zeros (not empty) still matter: the dq kernel returns
    // early for queries that attended nothing, and the dkv kernels are only
    // launched when there is at least one key of that kind.
    auto opts = q.options();
    // See the forward. grad_q is fully written by the dQ kernel for every row
    // with qrows >= 0; rows past the grid edge have no tensor row.
    const bool skip_zero_fill = num_registers == 0;
    auto grad_q_reshaped = skip_zero_fill
                ? torch::empty({batch_size, seq_len, heads, head_dim}, opts)
                : torch::zeros({batch_size, seq_len, heads, head_dim}, opts);
    // fp32 accumulation buffers - see ATOMIC_ADD_ACC. Narrowed back to q's
    // dtype at the end of this function, once every atomic has landed.
    auto gacc_dtype = (q.scalar_type() == torch::kDouble) ? torch::kDouble : torch::kFloat;
    auto gopts = opts.dtype(gacc_dtype);   // still fp32: partial_dq needs it
    // grad_k/grad_v are fp32 ONLY so the register-key kernels can ATOMIC_ADD_ACC
    // into them. With no register keys, every element is stored exactly once by
    // a key-parallel kernel, so the accumulator width buys nothing and costs a
    // full narrowing pass plus a double-width zero-fill - 1.79 ms of the 2.66 ms
    // that was left after the transposes went. See swa_grad_dst.
    const bool compact_register_grads = num_registers > 0
        && swa_use_grouped(head_dim)
        && swa_env_int("SWA_REG_GRAD_COMPACT", 1, 0, 1) != 0;
    const bool narrow_grads = (num_registers == 0) || compact_register_grads;
    auto gbuf_opts = opts.dtype(narrow_grads ? q.scalar_type() : gacc_dtype);
    auto grad_k_reshaped = compact_register_grads
        ? torch::empty({batch_size, seq_len, heads, head_dim}, gbuf_opts)
        : torch::zeros({batch_size, seq_len, heads, head_dim}, gbuf_opts);
    auto grad_v_reshaped = compact_register_grads
        ? torch::empty({batch_size, seq_len, heads, head_dim}, gbuf_opts)
        : torch::zeros({batch_size, seq_len, heads, head_dim}, gbuf_opts);
    // Only register-key rows need atomic accumulation. The compact arm keeps
    // those R rows in fp32 and lets spatial dKV write the full scalar buffers.
    auto register_grad_k = compact_register_grads
        ? torch::zeros({batch_size, num_registers, heads, head_dim}, gopts)
        : grad_k_reshaped;
    auto register_grad_v = compact_register_grads
        ? torch::zeros({batch_size, num_registers, heads, head_dim}, gopts)
        : grad_v_reshaped;
    const int register_grad_seq_len = compact_register_grads ? num_registers : seq_len;

    // Same "empty spatial_dims means plain 1D" convention as forward — must
    // match exactly, otherwise forward and backward disagree on which keys
    // each query attended to.
    std::vector<int> effective_spatial_dims = spatial_dims;
    if (effective_spatial_dims.empty()) {
        effective_spatial_dims.push_back(seq_len - num_registers);
    }

    // Keep spatial_dims_tensor alive for kernel duration
    torch::Tensor spatial_dims_tensor;
    const int* spatial_dims_ptr = nullptr;
    int num_spatial_dims = effective_spatial_dims.size();
    const SwaKernelArm swa_kernel_arm = resolve_kernel_arm(num_spatial_dims);

    if (num_spatial_dims > 0) {
        spatial_dims_tensor = torch::tensor(effective_spatial_dims, torch::dtype(torch::kInt32).device(q.device()));
        spatial_dims_ptr = spatial_dims_tensor.data_ptr<int>();
    }

    // No transpose: the forward now RETURNS this layout, so the old round trip
    // (forward transposes out, backward immediately transposes back) is gone.
    auto output_reshaped = output.view({batch_size, seq_len, heads, head_dim});
    // Unlike `output`, forward() returns L WITHOUT transposing it back to
    // [batch, seq, heads, 2] — it stays in the [batch, heads, seq, 2] layout
    // the kernel wrote it in. Reinterpreting it here via view({batch, seq,
    // heads, 2}) silently scrambled max_logit/l_sum across heads and seq_len
    // whenever heads != seq_len (a real, memory-safe-but-wrong bug: same
    // element count, wrong mapping). L is already in the right layout.
    auto L_reshaped = L.contiguous();

    // D_i = dL/dO_i . O_i, needed by every one of the three kernels. Computing
    // it once here (a cheap elementwise reduce) beats recomputing a head_dim
    // dot product per query in each kernel, and beats recomputing it per
    // (query, key) pair as the old fused kernel effectively did for the
    // key-side gradients.
    // Cast back explicitly: a sum over a reduced-precision dtype is allowed to
    // come back promoted, and data_ptr<scalar_t>() would then throw.
    // Keep D in fp32 rather than narrowing it back. The old code cast to
    // q.scalar_type() precisely BECAUSE the sum came back promoted - i.e.
    // torch had already computed it in higher precision and this discarded that.
    //
    // FUSED, not `(dO * O).sum(-1)`. That expression materialises the full
    // elementwise product - a whole extra [batch, heads, seq, head_dim] tensor -
    // writes it to DRAM, and reads it straight back to reduce it. At the 50k
    // A6000 config the product alone is 154 MB written and 154 MB re-read, for
    // a result of 4.8 MB. The fused kernel below reads the two inputs once and
    // writes only the reduction, which is what FlashAttention-2 does in its own
    // preprocess pass (dot_do_o).
    //
    // Accumulation stays in acc_t: the point of the old `.to(d_dtype)` was that
    // torch's sum came back PROMOTED and narrowing discarded that precision, so
    // the replacement must accumulate wide too, not in scalar_t.
    auto d_dtype = (q.scalar_type() == torch::kDouble) ? torch::kDouble : torch::kFloat;
    auto D = torch::empty({batch_size, heads, seq_len}, opts.dtype(d_dtype));
    {
        const int64_t d_rows = (int64_t)batch_size * heads * seq_len;
        const int d_threads = 128;                       // 4 warps, one row each
        const dim3 d_blocks((unsigned)((d_rows + (d_threads / 32) - 1) / (d_threads / 32)), 1, 1);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
                q.scalar_type(), "sliding_window_attention_backward_dot_do_o", ([&] {
            using acc_ptr_t = typename swa_acc<scalar_t>::type;
            backward_dot_do_o_kernel<scalar_t><<<d_blocks, d_threads>>>(
                grad_output_reshaped.data_ptr<scalar_t>(),
                output_reshaped.data_ptr<scalar_t>(),
                D.data_ptr<acc_ptr_t>(), d_rows, head_dim, heads, seq_len,
                head_stride, row_stride);
        }));
        CUDA_CHECK(cudaGetLastError());
    }


    // Same invariant as the forward dispatcher; see there for the story.
    // The kernel derives key indices as num_registers + <index within the
    // spatial grid>, and compute_neighbor_ranges clamps each axis to
    // spatial_dims. That is only in-bounds if the caller's token count matches
    // the layout it declared. Nothing used to enforce it, and a real caller got
    // it wrong: VisionTransformer passed 1024 patches + 1 cls token = 1025
    // tokens while declaring num_registers=2 and a 32x32 grid (= 1026), so the
    // kernel formed key index 1025 against a highest valid index of 1024 and
    // read - and in backward, WROTE - one head_dim row past the end. It
    // trained anyway, on corrupted values, with gradient norms around 1e8.
    //
    // Check it here rather than per-neighbour in the inner loop: this is a
    // caller error, it is constant for the whole launch, and a hot-loop branch
    // would only paper over it while still producing wrong results.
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

    // Grouped-kernel geometry. Same head_dim admissibility rule as forward -
    // see the forward dispatcher for why, and note both dispatchers MUST agree
    // on which path they take or the two passes would disagree about nothing
    // (they compute the same neighbor sets either way) but would differ in
    // rounding, which the float64 tests would catch.
    const bool use_grouped = swa_use_grouped(head_dim);
    const int bwd_group = use_grouped ? swa_group_for(head_dim) : 1;
    const int64_t dq_g_total =
        static_cast<int64_t>(batch_size) * heads * seq_len * bwd_group;
    const dim3 dq_g_blocks(static_cast<unsigned>((dq_g_total + dq_threads - 1) / dq_threads), 1, 1);
    const int64_t dkv_g_total =
        static_cast<int64_t>(batch_size) * heads * (num_seq_keys > 0 ? num_seq_keys : 1) * bwd_group;
    const dim3 dkv_g_blocks(static_cast<unsigned>((dkv_g_total + dq_threads - 1) / dq_threads), 1, 1);
    // The dkv kernel holds four head_dim-sized register arrays (k, v, dk, dv)
    // versus the dq kernel's three, so it needs ~1.3x the registers per thread.
    // A 128-thread block lets ptxas fit 3 blocks per SM where a 256-thread
    // block would only fit 1 - finer granularity buys back occupancy that the
    // register pressure would otherwise cost.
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
    // Same tiling as the forward. Both dispatchers MUST agree on which path
    // they take, for the same reason the grouped/fused pair must: they compute
    // the same neighbour sets either way, but differ in rounding.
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
    // still gets the register one. The forward's gate is separate again.
    const bool bwd_is_bf16 = (q.scalar_type() == at::ScalarType::BFloat16);
    const bool use_reg_common = use_mma
        && swa_device_supports_mma_reg(bwd_is_bf16)
        && !swa_env_flag("SWA_DISABLE_MMA_REG");
    const bool use_bdq_reg  = use_reg_common && swa_mma_reg_head_dim_ok(head_dim);
    const bool use_bdkv_reg = use_reg_common && swa_mma_reg_dkv_head_dim_ok(head_dim);

    int mma_tiles_per_row = 0, mma_tiles_total = 0;
    // dQ keeps the measured independent-warp tile. dKV is key-parallel and
    // has its own TP geometry below.
    int bdkv_tiles_per_row = 0, bdkv_prev_blocks = 1;
    int64_t bdkv_tiles_total = 0;
    // dQ's own TPxTL tile (rank 2 and rank 4): TP=4 is the
    // validated production default, kept independent from dKV's own TP knob
    // so sweeping one never touches the other's geometry. SWA_MMA_BDQ_TP adds
    // a sweep arm (2 vs 4 vs 8) on top of the fixed-4 default; the underlying template (backward_dq_kernel_mma_reg_tp) is
    // TP-generic, so this only widens the runtime dispatch, not the kernel
    // body. The tile's dilation only ever depends on G_last/G_prev, never on
    // total rank, so the same geometry and knob apply at rank 4 too.
    int bdq_tp_tiles_per_row = 0, bdq_tp_prev_blocks = 1;
    int64_t bdq_tp_tiles_total = 0;
    static const int bdq_tp_env = swa_env_int("SWA_MMA_BDQ_TP", 4, 2, 8);
    int bdq_tp = bdq_tp_env;
    if (bdq_tp != 2 && bdq_tp != 4 && bdq_tp != 8) bdq_tp = 4;
    // dQ's own volumetric DL tile (first validated for the forward only; this
    // extends the SAME SWA_MMA_DL knob to dQ, rank 3/4 only - see
    // backward_dq_kernel_mma_reg_tp_dl in kernel_mma.cuh).
    bool use_bdq_dl = false;
    int bdq_depth_blocks = 1, bdq_tp_tiles_total_dl_perbh = 0, bdq_warps_dl = 0;
    int64_t bdq_blocks_dl = 0; size_t bdq_smem_dl = 0;
    // dKV has its own cooperative-tile control so its TP=4 geometry can be
    // measured without also changing dQ. The dKV TP=4/TP=8 arms must retain
    // the prev-axis mask because their key tile spans more than one row.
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
        // Range widened to 3 so SWA_MMA_DL=3 (forward's rank-3-only DL=3
        // experiment, see above) doesn't fall through swa_env_int's
        // out-of-range default and silently DISABLE dQ's own DL=2 arm -
        // dQ still caps at 2 regardless: DL=2 already measured
        // as weak/inconclusive for dQ (only 1/7 shapes cleared noise), so
        // compounding a further register jump on top of an unproven win is
        // not justified without new evidence.
        //
        // NOT `static` - same per-call-toggling reason as the forward's
        // mma_dl_env (kernel_mma.cuh dispatch above in this file).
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
            // No cudaFuncSetAttribute opt-in for this kernel family either -
            // same 48KB static fallback rule as the forward's SWA_MMA_DL gate.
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
                // head_dim gate widened to match SWA_LAUNCH_BDQ_REG's own
                // `(HDV)==64||(HDV)==32||(HDV)==16||(HDV)==128` dispatch condition
                // (kernel.cu, widened 10-13 alongside that macro) - that macro
                // already routes HD16/32/128 to this same TPxTL kernel for every
                // rank here, so this grid-size formula must cover them too, or
                // bdq_blocks silently falls through to the "else" branch's
                // mma_tiles_total count below, which is NOT guaranteed to
                // provide enough blocks/warps for bdq_tp_tiles_total's actual
                // (bh, tile) space - a latent gap for ranks 2/3/4 as much as
                // 5/6, found while fixing the rank5/6 illegal-memory-access bug
                // below (not independently re-tested for ranks 2/3/4 beyond the
                // existing HD32 suite still passing after this change).
                const int64_t tp_need = (int64_t)batch_size * heads * bdq_tp_tiles_total;
                bdq_blocks = (tp_need + bdq_warps - 1) / bdq_warps;
            } else {
                // Per-warp packing: independent tiles, blocks are a launch detail.
                // 1x16 tiles ONLY - this kernel has no TP - so the grid is the
                // original mma_tiles_total, NOT the TP-sized bdkv_*/bdq_tp_*.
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
// head dimension is compile-time constant so it stays in registers. No RANK4
// arm here: rank-4 dQ routes to the TPxTL kernel below instead.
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

// TPxTL 2-D query tile (ranks 2, 3, and 4). Production default for HD64+rank2:
// 245/245 correctness both arms, dQ bucket -3.0 to -6.9%
// and whole-step -1.2 to -2.1% in all six mirrored comparisons. Ranks 3 and 4
// are routed here too, not to the 1x16 kernel above: the tile's dilation only
// ever touches the last two axes regardless of total rank, so the same
// kernel body covers every rank (RANK3/RANK4 correctness validated on the
// A6000; rank 3 used the plain 1x16 walk in that run
// specifically to avoid confounding the walk and tile validations in
// one pass, and now moves to the tile since the walk itself is proven).
// SWA_MMA_BDQ_TP additionally selects TP=2 or TP=8 for a TP sweep, which
// closed for rank 2 with TP=4 winning all six
// mirrored comparisons); the same knob applies uniformly to ranks 3 and 4
// too, since the tile geometry this sweep measures is rank-independent by
// the same argument that justifies reusing the tile itself. The 1x16 kernel
// remains for other ranks/head_dims. Needs its OWN tile-count grid
// (bdq_tp_*), never mma_tiles_*/bdkv_* - see the "must agree forever" trap
// in the tile-geometry comments.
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

// Volumetric dQ (rank 3/4 only, SWA_MMA_DL=2) - same knob and same
// register-pressure trade as the forward's SWA_LAUNCH_MMA_REG_DL, extended
// to dQ's own TPxTL tile. use_bdq_dl is only ever true under the HD64/TP4
// gate set above, so no runtime fallback is needed here.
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
        /* Validated TPxTL tile for the production HD64 dQ; RANK3/RANK4      */   \
        /* walk validated and TP=4 confirmed optimal. The volumetric DL tile */   \
        /* was validated for the forward first; this extends the same        */   \
        /* SWA_MMA_DL knob to dQ.                                            */   \
        /* Cross-arm audit: widened to also cover HD32 (the most common      */   \
        /* production head_dim) -                                            */   \
        /* the RANK2/3/4 walk/tile machinery below depends only on the rank  */   \
        /* booleans, never on HDV, so the same instantiation path applies.  */   \
        /* Later widened again to HD16/HD128, same reasoning, SASS-verified  */   \
        /* first.                                                            */   \
        /* DL stays HD64-only (use_bdq_dl is only ever set true under a      */   \
        /* strict head_dim==64 runtime check upstream, so HD16/32/128 never  */   \
        /* reach that branch).                                               */   \
        /* RANK1 added 10-09: rank 1 has no second-to-last axis to tile,    */   \
        /* so it always lands in the 1x16 perwarp kernel - checked in BOTH  */   \
        /* branches below (head_dim-independent), mirroring the forward's  */   \
        /* own RANK1 dispatch rather than being confined to the HD64/32     */   \
        /* TPxTL gate above it.                                            */   \
        /* RANK5/RANK6 added 10-09: ranks 5/6 have MORE axes than 2/3/4,   */   \
        /* not fewer like rank 1, so they join the TPxTL tile (which only  */   \
        /* ever dilates the last two axes, regardless of total rank) the   */   \
        /* same way rank 4 already does - confirmed from                  */   \
        /* backward_dq_kernel_mma_reg_tp's own body before assuming it.    */   \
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

// 10-05 cross-arm audit: the RANK2/3/4 walk specialization, plain (no
// INDEX32/STORE2 - those are separate, orthogonal, temporary axes on the
// HD64-only macro below), for any HDV at TP=4/8. PREV_MASK is always true
// here, matching SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2's own reasoning: the
// caller only reaches this at TP=4 or TP=8, where the key tile spans more
// than one row of the prev axis either way.
// RANK5/RANK6 added 10-09: same explicit STORE2=true, RANK1=false before the
// two new trailing booleans, mirroring how RANK1 itself was appended last on
// this template - see backward_dkv_kernel_mma_reg's own banner comment.
#define SWA_LAUNCH_BDKV_REG_RANK(HDV, TPV, R2, R3, R4, R5, R6)                      \
    backward_dkv_kernel_mma_reg<scalar_t, HDV, TPV, true, false, R2, R3, R4, true, false, R5, R6> \
        <<<(unsigned)bdkv_blocks, (unsigned)(32 * bdkv_warps), bdkv_smem>>>(SWA_BDKV_REG_ARGS)

#define SWA_LAUNCH_BDKV_REG_RANK_TP(HDV, R2, R3, R4, R5, R6)                        \
    do {                                                                            \
        if (bdkv_tp == 8) { SWA_LAUNCH_BDKV_REG_RANK(HDV, 8, R2, R3, R4, R5, R6); } \
        else              { SWA_LAUNCH_BDKV_REG_RANK(HDV, 4, R2, R3, R4, R5, R6); } \
    } while (0)

// bdkv_tp selects TP=4 vs TP=8 here (never 1: the caller only reaches this
// macro when bdkv_tp is 4 or 8, see the gate at its call site). Both keep
// PREV_MASK on - their key tile spans more than one row either way.
// RANK5/RANK6 added 10-09: appended after S2, with explicit RANK1=false
// ahead of them (same positional-safety reasoning as SWA_LAUNCH_BDKV_REG_RANK
// above).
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

// TEMPORARY store2 A/B knob (benchmark-only):
// a PLAIN (non-static) read - a `static` env read caches the first value seen
// and silently freezes it - and this IS toggled per call within one benchmark process, so it
// must never be `static`. Rank-2 only (the rank this cycle's change targets);
// rank-3/4 dKV dispatch below is untouched and always gets STORE2=true.
// Remove this whole knob and SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2's S2 axis
// once store2 has a kept/rejected verdict.
// RANK5/RANK6 added later, same reasoning as the dQ TPxTL tile: both have
// MORE axes than ranks 2/3/4 (not fewer like rank 1), so they join this
// same INDEX32/STORE2-specialized dKV path at HD64, not the TP=1 fallback.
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
// RANK1 added 10-09: rank 1 forces bdkv_tp=1 upstream (no second-to-last
// axis for the TPxTL key tile), so it always falls into the TP=1 arm here,
// at every head_dim (this macro is reached by HD16 directly and by HD32/
// default as their own TP==1 fallback - see LAUNCH_BACKWARD_MMA) - same
// head_dim-independence as the forward/dQ RANK1 dispatch. The TP=4/TP=8
// arms are untouched: bdkv_tp is never 4 or 8 at rank 1, and other ranks
// explicitly swept to TP=1 (SWA_MMA_BDKV_TP=1) keep the old unspecialized
// walk, matching this macro's pre-existing behavior for them.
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
                    /* 10-13: route through the RANK2/3/4/5/6 walk          */      \
                    /* specialization at TP=4/8, same pattern as HD32 below, */      \
                    /* same audit methodology (110 LDL+STL/STACK:128 at the  */      \
                    /* generic HD16 walk, SASS-verified before this change). */      \
                    /* HD128 is NOT extended here:                            */      \
                    /* swa_mma_reg_dkv_head_dim_ok (kernel_mma.cuh) excludes  */      \
                    /* it from the register dKV path entirely - two          */      \
                    /* accumulators at head_dim 128 (k_frag+v_frag+acc_dk+   */      \
                    /* acc_dv = 192 registers before addressing) already     */      \
                    /* spills, a pre-existing register-budget decision       */      \
                    /* unrelated to the walk, not attempted here.            */      \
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
                    /* 10-05 cross-arm audit: route through the RANK2/3/4   */      \
                    /* walk specialization at TP=4/8, same as HD64 below -  */      \
                    /* HD32 is this project's own production head_dim.     */      \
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

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, q.scalar_type(), "sliding_window_attention_backward_cuda", ([&] {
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
        // Splits for the register dK/dV kernel. Its grid was only
        // batch*heads*num_registers blocks - 192 for the benchmark config on an
        // 84-SM GPU - so it was parallelism-starved, not arithmetic-bound
        // (measured: 36x fewer pairs than the windowed dKV, 74% of its time).
        // It already accumulates with ATOMIC_ADD_ACC, so splitting the query
        // range needs NO merge pass - the partials just add into the same buffer.
        const int64_t dkv_reg_base = (int64_t)batch_size * heads * num_registers;
        // SWA_DKV_REG_SPLITS=1 forces the old single-split behaviour, so the
        // gain is measurable inside one build rather than across two jobs.
        const int dkv_target = swa_env_int("SWA_DKV_REG_TARGET",
                                           SWA_REGISTER_SPLIT_TARGET_GROUPS,
                                           256, 65536);
        const int dkv_reg_splits =
            (num_registers > 0 && swa_env_int("SWA_DKV_REG_SPLITS", 0, 0, 1) == 0)
                ? swa_register_splits_target(dkv_reg_base, seq_len, dkv_target) : 1;
        torch::Tensor partial_dq;
        if (num_registers > 0 && use_grouped) {
            partial_dq = torch::zeros({reg_base * reg_splits, head_dim}, gopts);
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
    }));
#undef LAUNCH_BACKWARD
#undef LAUNCH_BACKWARD_GROUPED
#undef LAUNCH_BACKWARD_MMA

    CUDA_CHECK(cudaGetLastError());
    if (swa_sync_after_launch()) CUDA_CHECK(cudaDeviceSynchronize());

    // NARROW BEFORE TRANSPOSING, not after. grad_k/grad_v are fp32 accumulation
    // buffers (see ATOMIC_ADD_ACC); the old order ran transpose().contiguous()
    // over the fp32 data and only then cast, so the expensive gather moved 4
    // bytes per element instead of 2. At the 50k-token A6000 config that is
    // 308 MB read + 308 MB written per tensor, twice over, purely to reorder
    // data that was about to be halved anyway.
    //
    // `.to()` on the contiguous fp32 buffer is a dense cast, and the transpose
    // then runs on half the bytes. Same result, ~0.6 GB less traffic.
    auto final_grad_q = grad_q_reshaped.view({batch_size, seq_len, embed_dim});
    auto final_grad_k = (narrow_grads ? grad_k_reshaped
                                      : grad_k_reshaped.to(q.scalar_type()))
                            .view({batch_size, seq_len, embed_dim});
    auto final_grad_v = (narrow_grads ? grad_v_reshaped
                                      : grad_v_reshaped.to(q.scalar_type()))
                            .view({batch_size, seq_len, embed_dim});

    return {final_grad_q, final_grad_k, final_grad_v};
}

std::vector<torch::Tensor> sliding_window_attention_backward_cuda(
    torch::Tensor grad_output, torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor output, torch::Tensor L,
    int heads, int window_size, int num_registers, std::vector<int> spatial_dims) {
    return sliding_window_attention_backward_impl(
        grad_output, q, k, v, output, L, heads, window_size, num_registers,
        spatial_dims);
}
