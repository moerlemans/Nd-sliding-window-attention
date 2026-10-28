// ============================================================================
// Tensor-core windowed attention, N-dimensional.
//
// A query tile is 16 CONSECUTIVE queries along the LAST spatial axis. They share
// their coordinates (and hence window intervals) on every other axis, so:
//   * the union of their key sets is the shared box dilated by 2r on ONE axis,
//     so the tile waste is (16 + 2r) / (2r + 1) at every rank;
//   * the per-(query,key) mask collapses to |q_last - k_last| <= r, a single
//     1-D comparison, so no rank-dependent code appears in the inner loop.
//
// Key enumeration reuses compute_neighbor_ranges / walk_begin / SWA_WALK_NEXT
// with only the last axis's range widened: forward and backward must enumerate
// the same neighbour set, so there is no second implementation of it.
//
// Two families: WMMA kernels (scores round-tripped through shared memory), and
// register-resident kernels on raw mma.m16n8k16 (kernel_mma_ptx.cuh).
//
// Staging (global -> shared): no runtime division by head_dim per element (use
// swa_mma_tile_iter), warp-uniform key indices in shared memory rather than a
// runtime-indexed per-thread array, and 16 bytes per instruction.
// ============================================================================

#pragma once

#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "kernel_mma_ptx.cuh"

// The kernel template must be DECLARED in every pass, but wmma::fragment is
// device-only, and bf16 fragments need sm_80 while fp16 needs sm_70. So the BODY
// is wrapped in `if constexpr (swa_mma_ok<scalar_t>::value)`, which discards it in
// the host pass, on pre-sm_70 devices, and for bf16 below sm_80. The host
// dispatcher gates on the device's real capability, so a discarded body is never
// launched.
// SWA_ARCH is defined (guarded) in kernel_mma_ptx.cuh; it must not depend on
// include order.
#if !defined(SWA_ARCH)
#  error "SWA_ARCH must come from kernel_mma_ptx.cuh - check the include order"
#endif

template <typename T> struct swa_mma_ok {
    static constexpr bool value =
        (std::is_same<T, c10::Half>::value     && SWA_ARCH >= 700) ||
        (std::is_same<T, c10::BFloat16>::value && SWA_ARCH >= 800);
};

#define SWA_MMA_TILE 16   // queries per tile, and keys per chunk (WMMA M=N=K=16)

// Elements moved per staging instruction: 8 x 16 bits = 16 B, the widest load.
// head_dim % 16 == 0 (swa_mma_head_dim_ok), so every staged row starts on a
// 16-byte boundary.
#define SWA_MMA_VEC 8

// ---------------------------------------------------------------------------
// SHARED-MEMORY ROW STRIDES. Deliberately NOT head_dim.
//
// At ld = head_dim the row stride is a multiple of 32 B (128 B at head_dim 64),
// so every row of a tile starts on the same bank and ldmatrix serialises ~8 ways.
// Padding by SWA_MMA_VEC elements (16 B) spreads the rows over 8 banks and keeps
// each row 16-byte aligned, as ldmatrix and wmma::load_matrix_sync require.
// (FlashAttention-2 swizzles its shared layout for the same reason.)
#define SWA_MMA_LDH(hd) ((hd) + SWA_MMA_VEC)

// Same for the 16x16 fp32 score scratch: ld = 16 puts 16 lanes on 2 banks in the
// softmax loop. ld = 20 spreads them over 8 banks and stays a multiple of 4, as
// wmma::store_matrix_sync requires for an fp32 accumulator.
#define SWA_MMA_LDS 20

// c10 scalar type -> the type WMMA wants. The primary template maps to __half so
// a stray instantiation still parses; it is never launched (swa_use_mma() rejects
// every dtype but fp16/bf16).
template <typename scalar_t> struct swa_mma_type { using type = __half; };
template <> struct swa_mma_type<c10::Half>     { using type = __half; };
template <> struct swa_mma_type<c10::BFloat16> { using type = __nv_bfloat16; };

__device__ inline __half     swa_mma_cvt(float x, __half*)     { return __float2half(x); }
__device__ inline __nv_bfloat16 swa_mma_cvt(float x, __nv_bfloat16*) { return __float2bfloat16(x); }

// Host-side twin of the dispatch condition. head_dim must be a multiple of the
// WMMA k-dimension, and the dtype must have a tensor-core path at all.
static inline bool swa_mma_head_dim_ok(int head_dim) {
    return head_dim > 0 && head_dim % SWA_MMA_TILE == 0 && head_dim <= 128;
}

// ---------------------------------------------------------------------------
// Shared-memory budget.
//
// ONE definition each, called from both the kernel (to carve its slab) and the
// launcher (to size the allocation). They must agree exactly, or the kernel
// reads another warp's scratch. head_dim % 16 == 0 keeps every term a multiple
// of 16 bytes, so the per-warp slabs stay aligned for 16-byte staging.
// ---------------------------------------------------------------------------
#define SWA_MMA_ROWIDX_BYTES ((size_t)(3 * SWA_MMA_TILE) * sizeof(int))

// The fp32 ACCUMULATORS (Os, dQs, dKs, dVs) keep an unpadded stride of
// head_dim: they are never read by ldmatrix, and the loops over them stride
// consecutive columns, which is already conflict-free.
__host__ __device__ static inline size_t swa_mma_fwd_smem(int head_dim) {
    return (size_t)(3 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2  // Qs, Ks, Vs
         + (size_t)(SWA_MMA_TILE * SWA_MMA_LDS) * sizeof(float)    // Ss
         + (size_t)(SWA_MMA_TILE * head_dim) * sizeof(float)       // Os
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(float)              // ms, ls, as
         + SWA_MMA_ROWIDX_BYTES;
}

__host__ __device__ static inline size_t swa_mma_bdq_smem(int head_dim) {
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2  // Qs, dOs, Ks, Vs
         + (size_t)(2 * SWA_MMA_TILE * SWA_MMA_LDS) * sizeof(float)   // Ss, Ts
         + (size_t)(SWA_MMA_TILE * head_dim) * sizeof(float)       // dQs
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(float)              // mS, lS, dS_
         + SWA_MMA_ROWIDX_BYTES;
}

__host__ __device__ static inline size_t swa_mma_bdkv_smem(int head_dim) {
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2  // Ks, Vs, Qs, dOs
         + (size_t)(SWA_MMA_TILE * SWA_MMA_TILE) * 2               // PS (dense, ld 16)
         + (size_t)(3 * SWA_MMA_TILE * SWA_MMA_LDS) * sizeof(float)   // Ss, Ts, RS
         + (size_t)(2 * SWA_MMA_TILE * head_dim) * sizeof(float)   // dKs, dVs
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(float)              // mS, lS, dS_
         + SWA_MMA_ROWIDX_BYTES;
}

// ---------------------------------------------------------------------------
// A strength-reduced (row, col) odometer over a [SWA_MMA_TILE x head_dim] tile
// visited SWA_MMA_VEC elements at a time.
//
// Flat slot t maps to row = t / vpr, col = t % vpr with vpr = head_dim / VEC.
// Advancing by a fixed slot count is a CONSTANT (row, col) delta, so the division
// happens once in the constructor and never in the loop.
// ---------------------------------------------------------------------------
struct swa_mma_tile_iter {
    int row, col;
    int vpr, d_row, d_col;

    // `tid`/`nthreads` rather than a hardwired lane/32, so the same walk serves
    // a single warp staging its own tile AND a whole block staging a shared tile.
    int nrows;

    // `nrows` defaults to SWA_MMA_TILE. The register forward passes KC for its
    // KEY box, which is decoupled from the 16-query tile (see SWA_MMA_KEYS).
    __device__ __forceinline__ swa_mma_tile_iter(int tid, int head_dim,
                                                 int nthreads = 32,
                                                 int rows = SWA_MMA_TILE) {
        vpr   = head_dim / SWA_MMA_VEC;
        row   = tid / vpr;
        col   = tid % vpr;
        d_row = nthreads / vpr;
        d_col = nthreads % vpr;
        nrows = rows;
    }
    __device__ __forceinline__ int total() const { return nrows * vpr; }
    __device__ __forceinline__ void next() {
        row += d_row;
        col += d_col;
        if (col >= vpr) { col -= vpr; ++row; }
    }
};

// ---------------------------------------------------------------------------
// Stage one or two [SWA_MMA_TILE x head_dim] tiles from global into shared.
//
// `rows` is the warp's SHARED array of sequence indices, one per tile row; a
// negative entry zero-fills that row (padding of a short chunk, and queries past
// the end of the last axis). Pass b_src == nullptr to stage a single tensor; the
// argument is a literal at every such site, so the second half compiles away.
//
// mma_t and scalar_t are the same 16-bit format, so a bundle is copied, not
// converted.
// ---------------------------------------------------------------------------
template <typename scalar_t, typename mma_t, bool INDEX32 = false>
__device__ __forceinline__ void swa_mma_stage(
    const scalar_t* __restrict__ a_src, mma_t* __restrict__ a_dst,
    const scalar_t* __restrict__ b_src, mma_t* __restrict__ b_dst,
    const int* __restrict__ rows, size_t row_base, int row_stride,
    int head_dim, int smem_ld, int lane, int nthreads = 32,
    int nrows = SWA_MMA_TILE) {

    // The bundle is moved as an OPAQUE 16-byte value (uint4), not as
    // swa_vec<scalar_t,8>: going through a struct of c10::Half makes ptxas pack
    // and unpack the halves byte-wise.
    static_assert(SWA_MMA_VEC * sizeof(scalar_t) == sizeof(uint4),
                  "staging bundle must be exactly 16 bytes");
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);

    swa_mma_tile_iter it(lane, head_dim, nthreads, nrows);
    const int total = it.total();
    for (int t = lane; t < total; t += nthreads) {
        const int seq = rows[it.row];
        const int off = it.row * smem_ld + it.col * SWA_MMA_VEC;
        uint4 av = zero, bv = zero;
        if (seq >= 0) {
            // The INDEX32 dispatch checks the whole tensor's element count on
            // the host, so this signed sum cannot overflow.
            const size_t g = INDEX32
                ? static_cast<size_t>(static_cast<int>(row_base) +
                    seq * row_stride + it.col * SWA_MMA_VEC)
                : SWA_ROW(row_base, row_stride, seq) + it.col * SWA_MMA_VEC;
            av = *reinterpret_cast<const uint4*>(a_src + g);
            if (b_src) bv = *reinterpret_cast<const uint4*>(b_src + g);
        }
        *reinterpret_cast<uint4*>(a_dst + off) = av;
        if (b_src) *reinterpret_cast<uint4*>(b_dst + off) = bv;
        it.next();
    }
}

// ---------------------------------------------------------------------------
// Asynchronous twin of swa_mma_stage: issues cp.async instead of LDG->STS.
// Identical addressing and zero-fill semantics for negative rows. The caller
// must swa_cp_async_commit() after the last issue and wait before reading.
// ---------------------------------------------------------------------------
template <typename scalar_t, typename mma_t>
__device__ __forceinline__ void swa_mma_stage_async(
    const scalar_t* __restrict__ a_src, mma_t* __restrict__ a_dst,
    const scalar_t* __restrict__ b_src, mma_t* __restrict__ b_dst,
    const int* __restrict__ rows, size_t row_base, int row_stride,
    int head_dim, int smem_ld, int lane, int nthreads = 32) {

    static_assert(SWA_MMA_VEC * sizeof(scalar_t) == sizeof(uint4),
                  "cp.async path moves exactly 16 bytes per instruction");
    swa_mma_tile_iter it(lane, head_dim, nthreads);
    const int total = it.total();
    for (int t = lane; t < total; t += nthreads) {
        const int seq = rows[it.row];
        const int off = it.row * smem_ld + it.col * SWA_MMA_VEC;
        // A negative row means "pad": cp.async with src_size 0 zero-fills the
        // destination without reading the source, so no guard or branch is needed.
        const size_t g = SWA_ROW(row_base, row_stride, seq < 0 ? 0 : seq)
                       + it.col * SWA_MMA_VEC;
        swa_cp_async_16(a_dst + off, a_src + g, seq >= 0);
        if (b_src) swa_cp_async_16(b_dst + off, b_src + g, seq >= 0);
        it.next();
    }
}

// Write a [SWA_MMA_TILE x head_dim] fp32 shared accumulator out to a scalar_t
// global tensor, vectorised and with all 32 lanes busy. `rows` selects the
// destination row (negative => skip), `scale_recip` divides each row.
template <typename scalar_t>
__device__ __forceinline__ void swa_mma_writeback(
    const float* __restrict__ src, scalar_t* __restrict__ dst,
    const int* __restrict__ rows, const float* __restrict__ scale_recip,
    size_t row_base, int row_stride, int head_dim, int lane,
    int nthreads = 32) {

    using bundle_t = swa_vec<scalar_t, SWA_MMA_VEC>;
    swa_mma_tile_iter it(lane, head_dim, nthreads);
    const int total = it.total();
    for (int t = lane; t < total; t += nthreads) {
        const int seq = rows[it.row];
        if (seq >= 0) {
            const float s = scale_recip ? scale_recip[it.row] : 1.0f;
            const int off = it.row * head_dim + it.col * SWA_MMA_VEC;
            bundle_t out;
            #pragma unroll
            for (int e = 0; e < SWA_MMA_VEC; ++e)
                out.v[e] = static_cast<scalar_t>(src[off + e] * s);
            *reinterpret_cast<bundle_t*>(
                dst + SWA_ROW(row_base, row_stride, seq) + it.col * SWA_MMA_VEC) = out;
        }
        it.next();
    }
}

// Rescale a [SWA_MMA_TILE x head_dim] fp32 shared accumulator, one factor per
// row, all 32 lanes striding the row. Rows whose factor is exactly 1 (the running
// max did not move, the common case) are skipped.
__device__ __forceinline__ void swa_mma_rescale_rows(
    float* __restrict__ acc, const float* __restrict__ alpha,
    int head_dim, int lane) {
    #pragma unroll 1
    for (int r = 0; r < SWA_MMA_TILE; ++r) {
        const float a = alpha[r];
        if (a == 1.0f) continue;                 // warp-uniform
        float* row = acc + r * head_dim;
        for (int d = lane; d < head_dim; d += 32) row[d] *= a;
    }
}

// ---------------------------------------------------------------------------
// REGISTER-RESIDENT FORWARD (raw mma.m16n8k16).
//
// Same tiling, enumeration and numerics as forward_kernel_mma, but only K/V tiles
// touch shared memory: scores, m/l, P and the output accumulator stay in
// registers (fragment layouts: kernel_mma_ptx.cuh), and Q fragments are loaded
// once per tile. head_dim is a TEMPLATE parameter so the accumulator array has
// static indices; only {16,32,64,128} are instantiated.
// ---------------------------------------------------------------------------
// sm_80 for BOTH dtypes: mma.m16n8k16 does not exist on Turing.
template <typename T> struct swa_mma_reg_ok {
    static constexpr bool value =
        (std::is_same<T, c10::Half>::value ||
         std::is_same<T, c10::BFloat16>::value) && SWA_ARCH >= 800;
};

// ---------------------------------------------------------------------------
// LAYOUT PROBE: one warp, one D = A @ B, through the EXACT addressing the real
// kernels use; a test compares against a torch matmul. Validates:
//   * the ldmatrix.x4 quadrant addressing for the A operand,
//   * the non-transposed B addressing, used where the shared tile is already
//     column-major for the gemm - Ks[key][dim] for Q@K^T, Qs[q][dim] for K@Q^T,
//   * the ldmatrix.x2.trans addressing, used where it is not - V for P@V,
//     K for dS@K, Q/dO for dK/dV,
//   * the C fragment's (row, col) -> register mapping on writeback.
//
// mode 0: B given as Bt[8][16], i.e. (n, k) row-major  -> non-transposed path
// mode 1: B given as B [16][8], i.e. (k, n) row-major  -> .trans path
// Both must reproduce the same D = A @ B.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void swa_mma_probe_matmul_kernel(
    const scalar_t* __restrict__ a_in,   // [16][16] row-major, (m, k)
    const scalar_t* __restrict__ b_in,   // mode 0: [8][16] (n,k);  mode 1: [16][8] (k,n)
    float* __restrict__ d_out,           // [16][8] row-major, (m, n)
    int mode) {
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    const int lane = threadIdx.x & 31;

    constexpr int LDA = 16;   // 32 B rows: ldmatrix needs each row 16-B aligned
    __shared__ mma_t As[16 * LDA];
    __shared__ mma_t Bs[16 * 16];

    for (int i = lane; i < 16 * 16; i += 32) {
        const int r = i / 16, c = i % 16;
        As[r * LDA + c] = *reinterpret_cast<const mma_t*>(&a_in[i]);
    }
    // mode 0 fills 8x16, mode 1 fills 16x8; both are 128 elements, and both are
    // stored row-major with the leading dimension of their own shape.
    const int b_ld = (mode == 0) ? 16 : 8;
    for (int i = lane; i < 128; i += 32) {
        const int r = i / b_ld, c = i % b_ld;
        Bs[r * b_ld + c] = *reinterpret_cast<const mma_t*>(&b_in[i]);
    }
    __syncwarp();

    uint32_t a[4];
    swa_ldmatrix_x4(a, As + (lane & 15) * LDA + ((lane >> 4) & 1) * 8);

    uint32_t b[2];
    if (mode == 0) {
        // Bs is (n, k): exactly the Ks[key][dim] / Qs[q][dim] case.
        swa_ldmatrix_x2(b, Bs + (lane & 7) * 16 + ((lane >> 3) & 1) * 8);
    } else {
        // Bs is (k, n): the V / dO case, transposed in flight.
        swa_ldmatrix_x2_trans(b, Bs + ((lane & 7) + ((lane >> 3) & 1) * 8) * 8);
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    swa_mma_m16n8k16(acc, a, b, acc, (scalar_t*)nullptr);

    // C fragment: register i holds (row = lane>>2 (+8 if i>=2), col = 2*(lane&3) + (i&1))
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        d_out[swa_c_row(lane, i) * 8 + swa_c_col(lane, i)] = acc[i];
  } else {
    (void)a_in; (void)b_in; (void)d_out; (void)mode;
  }
}

// STAGES 1 = synchronous staging. STAGES 2 = cp.async double buffering, so
// chunk i+1's copy overlaps chunk i's mma work. Set to 1: shared memory here is
// per warp, so a second buffer costs too much occupancy and measured slower. The
// pipeline is kept, toggled by this constant.
#define SWA_MMA_STAGES 1

__host__ __device__ static inline size_t swa_mma_fwd_reg_smem(int head_dim) {
    // Qs + STAGES x (Ks, Vs). No Ss, no Os, no ms/ls/as - that is the point.
    return (size_t)(SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + (size_t)(SWA_MMA_STAGES * 2 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + (size_t)SWA_MMA_STAGES * SWA_MMA_ROWIDX_BYTES;
}

static inline bool swa_mma_reg_head_dim_ok(int head_dim) {
    return head_dim == 16 || head_dim == 32 || head_dim == 64 || head_dim == 128;
}

// ---------------------------------------------------------------------------
// BLOCK-COOPERATIVE TILING: a block of BW warps covers a BW x 16 query patch
// (warp w at prev0 + w on the SECOND-TO-LAST axis) and shares ONE staged key box.
//
//     waste = (BW + 2r)(16 + 2r) / (2r + 1)^2      <- still no rank in it
//
// Larger BW stages fewer keys per warp but dilates the box, so BW depends on the
// radius and the query tile shape `tp` (see MULTI-AXIS QUERY TILES):
//   TP=4:  BW = 2 for r >= 4, else 1.
//   TP=1:  the largest BW in {1,2,4} with (BW + 2r) / (1 + 2r) <= 1.25.
// Rank 1 always uses BW=1. SWA_MMA_TP and SWA_MMA_BW override at runtime.
static inline int swa_mma_block_warps(int window_size, int num_spatial_dims,
                                      int tp) {
    if (num_spatial_dims < 2) return 1;   // no second-to-last axis to tile
    if (tp >= 4) return (window_size >= 4) ? 2 : 1;
    // TP=1 rule: largest BW in {1,2,4} whose extra dilation of the
    // second-to-last axis costs at most 25%.
    const int denom = 1 + 2 * window_size;
    int best = 1;
    for (int bw = 2; bw <= 4; bw <<= 1)
        if (4 * (bw + 2 * window_size) <= 5 * denom) best = bw;
    return best;
}

// ---------------------------------------------------------------------------
// KEYS PER CHUNK, decoupled from the 16-query tile.
//
// SWA_MMA_TILE is 16 because nvcuda::wmma fixes M=N=K=16. The register path
// builds the score matrix as a loop over NKT 16x8 n-tiles, so keys per chunk is
// that loop's trip count. NKT=2 (16 keys) is the default; NKT=4 costs occupancy
// (more shared memory) and a larger partial final chunk at small radius, and was
// not faster.
//
// NKT MUST BE EVEN: swa_acc_to_a_frag packs two adjacent 16x8 accumulator tiles
// into one 16x16 A fragment, so P is consumed 16 keys at a time.
// ---------------------------------------------------------------------------
#define SWA_MMA_KEYS(nkt) (8 * (nkt))

// Per BLOCK, not per warp: Qs is per-warp (BW of them) but K/V are shared.
__host__ __device__ static inline size_t swa_mma_fwd_coop_smem(
    int head_dim, int block_warps, int nkt) {
    const int kc = SWA_MMA_KEYS(nkt);
    return (size_t)(block_warps * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2   // Qs per warp
         + (size_t)(2 * kc * SWA_MMA_LDH(head_dim)) * 2                      // Ks, Vs shared
         + (size_t)(block_warps * SWA_MMA_TILE) * sizeof(int)                // qrows per warp
         + (size_t)(3 * kc) * sizeof(int)                                    // krows, k_last, k_prev
         + (size_t)2 * sizeof(int);                                          // chunk prev-coord range
}

// Volumetric variant: DL query slabs share ONE staged key box, so Qs and qrows
// scale by DL but Ks/Vs do not. kcdepth holds each staged key's coordinate on
// the extra dilated axis. See forward_kernel_mma_reg_dl.
__host__ __device__ static inline size_t swa_mma_fwd_coop_smem_dl(
    int head_dim, int block_warps, int nkt, int dl) {
    const int kc = SWA_MMA_KEYS(nkt);
    return (size_t)(block_warps * dl * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2  // Qs per (warp, d)
         + (size_t)(2 * kc * SWA_MMA_LDH(head_dim)) * 2                          // Ks, Vs shared
         + (size_t)(block_warps * dl * SWA_MMA_TILE) * sizeof(int)               // qrows per (warp, d)
         + (size_t)(4 * kc) * sizeof(int)                                        // krows, k_last, k_prev, k_depth
         + (size_t)2 * sizeof(int);                                              // chunk prev-coord range
}

// Cooperative-BW variant extended to a SECOND axis (rank 4 only): block_warps is
// already BW_prev*BW0. Each warp still owns one query tile, so covering the second
// axis costs shared memory and warps, not per-thread registers. kcaxis0 and an
// axis-0 range pair are added. See forward_kernel_mma_reg_bw4.
__host__ __device__ static inline size_t swa_mma_fwd_coop_smem_bw4(
    int head_dim, int block_warps, int nkt) {
    const int kc = SWA_MMA_KEYS(nkt);
    return (size_t)(block_warps * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2   // Qs per warp
         + (size_t)(2 * kc * SWA_MMA_LDH(head_dim)) * 2                      // Ks, Vs shared
         + (size_t)(block_warps * SWA_MMA_TILE) * sizeof(int)                // qrows per warp
         + (size_t)(4 * kc) * sizeof(int)                                    // krows, k_last, k_prev, k_axis0
         + (size_t)4 * sizeof(int);                                          // prev-range + axis0-range pairs
}

// ---------------------------------------------------------------------------
// MULTI-AXIS QUERY TILES (TP x TL, TP*TL = 16). A square tile has a much smaller
// key-box union than a 1x16 strip. With BW warps on the second-to-last axis:
//
//     waste = (BW*TP + 2r)(TL + 2r) / (2r+1)^2      <- still no rank in it
//
// Rank 1 must stay at TP=1 (the dispatcher enforces it). Only the last two axes
// are tiled, so the mask stays two comparisons at every rank.
// ---------------------------------------------------------------------------
// RANK1..RANK6 fix the neighbour-walk bounds for a known rank, so ptxas can keep
// the walk's small arrays in registers. At most one is true for a given dispatch;
// see resolve_kernel_arm in kernel_impl.cuh.
template <typename scalar_t, int HD, int NKT, int TP, bool RANK1 = false, bool RANK2 = false, bool RANK3 = false, bool RANK4 = false, bool RANK5 = false, bool RANK6 = false>
__global__ void forward_kernel_mma_reg(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_last, int prev_blocks, int blocks_per_bh, int allow_skip,
    int walk_all) {
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;

    constexpr int KT  = HD / 16;              // k-steps of the Q@K^T gemm
    constexpr int OT  = HD / 8;               // 16x8 output tiles
    constexpr int LDH = HD + SWA_MMA_VEC;
    constexpr int TILE_ELEMS = SWA_MMA_TILE * LDH;   // one 16-QUERY tile
    // Keys per chunk. NKT 16x8 score tiles, so KC keys, consumed as NKT/2
    // 16-wide A fragments in the O += P@V step. See SWA_MMA_KEYS above.
    // Query tile: TP rows on the second-to-last axis by TL on the last.
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && TP <= SWA_MMA_TILE && SWA_MMA_TILE % TP == 0,
                  "TP must divide the 16-query tile");
    constexpr int KC  = SWA_MMA_KEYS(NKT);
    constexpr int KFR = NKT / 2;              // 16-key A fragments per chunk
    constexpr int KEY_ELEMS = KC * LDH;
    static_assert(NKT >= 2 && NKT % 2 == 0,
                  "NKT must be even: swa_acc_to_a_frag packs two 16x8 tiles "
                  "into one 16x16 A fragment, so P is consumed 16 keys at a time");

    // BLOCK-COOPERATIVE: the BW warps of this block hold BW ADJACENT query
    // slabs on the second-to-last axis and share ONE staged key box.
    const int BW   = blockDim.x / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid  = threadIdx.x;
    const int nthreads = blockDim.x;

    const int last_ax = RANK1 ? 0 : (RANK2 ? 1 : (RANK3 ? 2 : (RANK4 ? 3 : (RANK5 ? 4 : (RANK6 ? 5 : num_spatial_dims - 1)))));
    const int G_last  = spatial_dims[last_ax];
    const int G_prev  = (num_spatial_dims >= 2) ? spatial_dims[last_ax - 1] : 1;

    // blockIdx -> (bh, outer, prev block, last-axis tile).
    const int bh = blockIdx.x / blocks_per_bh;
    if (bh >= batch_size * heads) return;     // uniform across the block
    int rest = blockIdx.x % blocks_per_bh;
    const int tile_last = rest % tiles_last;  rest /= tiles_last;
    const int prev_blk  = rest % prev_blocks; rest /= prev_blocks;
    const int outer_idx = rest;

    const int q_last0 = tile_last * TL;
    // Each warp owns TP consecutive rows of the prev axis, so a block spans
    // BW*TP of them.
    const int prev0   = prev_blk * (BW * TP);  // block's base on the prev axis
    const int wprev0  = prev0 + warp * TP;     // THIS warp's prev base
    const int G_prev_eff = (num_spatial_dims >= 2) ? G_prev : 1;
    // Warps past the end of the prev axis own no queries but must stay resident:
    // returning early would deadlock the block's __syncthreads().
    const bool warp_active = (num_spatial_dims < 2) ? (warp == 0) : (wprev0 < G_prev);

    extern __shared__ char swa_mma_reg_smem[];
    // Qs is PER WARP; Ks/Vs and the key index arrays are shared by the block.
    mma_t* Qs_all = reinterpret_cast<mma_t*>(swa_mma_reg_smem);
    mma_t* Qs     = Qs_all + (size_t)warp * TILE_ELEMS;
    mma_t* Ks     = Qs_all + (size_t)BW * TILE_ELEMS;
    mma_t* Vs     = Ks + KEY_ELEMS;
    int* qrows_all = reinterpret_cast<int*>(Vs + KEY_ELEMS);
    int* qrows     = qrows_all + warp * SWA_MMA_TILE;
    int* kridx     = qrows_all + BW * SWA_MMA_TILE;
    int* kclast    = kridx + KC;              // key coord on the last axis
    int* kcprev    = kclast + KC;             // key coord on the second-to-last
    // [min, max] of this chunk's second-to-last coordinate. See the per-warp
    // skip in compute() below.
    int* kcrange   = kcprev + KC;

    // bh_base is the ROW index base, used only for L and D ([batch, heads, seq]).
    // q/k/v/output/grad_* are addressed by stride (see swa_row_base).
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    // Scale folded into log2 space, with exp2f instead of __expf (saves a multiply
    // per element, as in FlashAttention-2). The running max is held in log2 units
    // and converted back only when L is written.
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;   // scale * log2(e)

    // Coordinates of the BLOCK's base query: outer axes decoded from
    // outer_idx, second-to-last = prev0, last = q_last0. The key box is derived
    // from these, then dilated on BOTH of the last two axes, so it covers every
    // warp's window.
    int block_coords[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
    { int r_ = outer_idx;
      for (int d = last_ax - 2; d >= 0; --d) { block_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      if (last_ax >= 1) block_coords[last_ax - 1] = prev0;
      block_coords[last_ax] = q_last0; }

    // Linear index of this WARP's first query: same outer coords, own prev.
    int q_row_base = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? wprev0 : block_coords[d]);
        acc = acc * spatial_dims[d] + c;
      }
      q_row_base = acc; }

    if (lane < SWA_MMA_TILE) {
        // Row `lane` of the tile is patch cell (lane / TL, lane % TL).
        const int pofs = lane / TL, lofs = lane % TL;
        const int ql = q_last0 + lofs;
        const int qp = wprev0 + pofs;
        // The last axis has stride 1 and the second-to-last has stride G_last,
        // so stepping a patch row is + G_last. No extra enumeration.
        qrows[lane] = (warp_active && ql < G_last && qp < G_prev_eff)
                    ? (num_registers + q_row_base + pofs * G_last + ql) : -1;
    }
    __syncthreads();
    // Each warp stages its OWN query tile (32 threads), but the key box below is
    // staged by the whole block.
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, nullptr, nullptr,
                                   qrows, row_base, row_stride, HD, LDH, lane);
    __syncthreads();

    // Q -> A fragments, once for the whole key loop (x4 lane groups map exactly
    // onto a0..a7).
    uint32_t q_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk)
        swa_ldmatrix_x4(q_frag[kk],
                        Qs + (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16);

    // This lane owns rows g and g+8 of the 16-query tile, columns 2t and 2t+1
    // of every 8-wide tile.
    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};
    // At rank 1 (TP forced to 1) the prev offsets are 0, so the second mask
    // comparison is vacuous without branching on rank.

    float acc_o[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc_o[o][i] = 0.0f;
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};

    // The key box is staged ONCE by the whole block, then consumed by every warp.
    // THREE barriers per chunk, each load-bearing with a single K/V buffer:
    //   (1) thread 0's row indices visible before anyone stages;
    //   (2) staged K/V visible before any warp runs ldmatrix;
    //   (3) every warp done with Ks/Vs/kclast/kcprev before thread 0 overwrites
    //       them for the next chunk (at the end of compute()).
    auto stage_keys = [&]() {
        __syncthreads();     // (1) indices visible
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       kridx, row_base, row_stride, HD, LDH, tid,
                                       nthreads, KC);
        __syncthreads();     // (2) staged K/V visible
    };

    auto compute = [&](int n_keys, bool masked) {
        // ---- PER-WARP CHUNK SKIP -------------------------------------------
        // A chunk can lie entirely outside THIS warp's window (the box covers all
        // BW warps); skipping equals computing an all-masked chunk. `active` is
        // WARP-UNIFORM, so skipping full-warp shuffles is safe. The barriers stay
        // OUTSIDE the branch, or the block deadlocks.
        bool active = true;
        if (allow_skip && masked && BW > 1 && num_spatial_dims >= 2) {
            const int cp_lo = kcrange[0], cp_hi = kcrange[1];
            active = !(cp_hi < wprev0 - window_size ||
                       cp_lo > wprev0 + TP - 1 + window_size);
        }
        if (active) {
        // S = Q @ K^T. Ks[key][dim] is already the column-major B operand.
        float s[NKT][4];
        #pragma unroll
        for (int n = 0; n < NKT; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t b[2];
                swa_ldmatrix_x2(b, Ks + (n * 8 + (lane & 7)) * LDH
                                     + kk * 16 + ((lane >> 3) & 1) * 8);
                swa_mma_m16n8k16(s[n], q_frag[kk], b, s[n], (scalar_t*)nullptr);
            }
        }

        // Mask + online softmax, in registers.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            // BOTH coordinates are now per ROW, not per warp: a TPxTL tile puts
            // row r at patch cell (r / TL, r % TL).
            const int rr = my_row[h];
            const int q_last = q_last0 + (rr % TL);
            const int q_prev_row = wprev0 + (rr / TL);
            // An out-of-range warp contributes nothing but keeps running the
            // barriers.
            const bool q_valid = warp_active && (q_last < G_last)
                              && (q_prev_row < G_prev_eff);
            // This lane holds 2 columns of each of the NKT tiles, so 2*NKT of
            // the chunk's KC columns.
            float v4[2 * NKT];
            #pragma unroll
            for (int n = 0; n < NKT; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = n * 8 + 2 * t + e;
                    // TWO comparisons: the key box is dilated on the last AND the
                    // second-to-last axis, so a key can be out of window on either.
                    // All other axes are in-window by construction. At rank 1 both
                    // kcprev and q_prev are 0 and the second test is vacuous.
                    const int kl = kclast[col];
                    const int kp = kcprev[col];
                    const int dl = q_last - kl;
                    const int dp = q_prev_row - kp;
                    const bool keep = q_valid && col < n_keys &&
                        (!masked || (kl >= 0 &&
                                     (dl < 0 ? -dl : dl) <= window_size &&
                                     (dp < 0 ? -dp : dp) <= window_size));
                    v4[n * 2 + e] = keep ? s[n][h * 2 + e] * scale_log2 : -INFINITY;
                }

            float rmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 2 * NKT; ++j) rmax = fmaxf(rmax, v4[j]);
            // Every n-tile of this row is held by the same quad, so one quad
            // reduction covers the whole KC-wide row.
            rmax = swa_quad_max(rmax);
            const float m_old = m_st[h];
            const float m_new = fmaxf(m_old, rmax);
            // All-masked chunk: leave the state alone rather than scaling the
            // accumulator by exp(-inf - -inf) = NaN.
            //
            // `live` is uniform within a QUAD but not across the warp, and
            // swa_quad_sum is a full-warp __shfl_xor_sync, so the reduction must stay
            // OUT of the branch (undefined behaviour under a divergent predicate).
            const bool live = isfinite(m_new);
            if (live) {
                const float alpha = isfinite(m_old) ? exp2f(m_old - m_new) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) {
                    const float p = isfinite(v4[j]) ? exp2f(v4[j] - m_new) : 0.0f;
                    v4[j] = p;
                }
                m_st[h] = m_new;
                // l_st holds this LANE's partial row sum, NOT the row sum. alpha is
                // quad-uniform, so rescaling commutes with summing and a single
                // swa_quad_sum in the epilogue suffices (as in FlashAttention-2).
                float rsum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) rsum += v4[j];
                l_st[h] = l_st[h] * alpha + rsum;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int o = 0; o < OT; ++o) {
                        acc_o[o][h * 2 + 0] *= alpha;
                        acc_o[o][h * 2 + 1] *= alpha;
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) v4[j] = 0.0f;
            }
            #pragma unroll
            for (int n = 0; n < NKT; ++n) {
                s[n][h * 2 + 0] = v4[n * 2 + 0];
                s[n][h * 2 + 1] = v4[n * 2 + 1];
            }
        }

        // Two score tiles ARE one A fragment: a register pack (KFR = NKT/2 of them).
        #pragma unroll
        for (int f = 0; f < KFR; ++f) {
            uint32_t p_frag[4];
            swa_acc_to_a_frag<scalar_t>(p_frag, s[2 * f], s[2 * f + 1]);

            // O += P @ V; ldmatrix.trans supplies V's transpose.
            #pragma unroll
            for (int o = 0; o < OT; ++o) {
                uint32_t bv[2];
                swa_ldmatrix_x2_trans(bv, Vs + (f * 16 + (lane & 7)
                                                + ((lane >> 3) & 1) * 8) * LDH + o * 8);
                swa_mma_m16n8k16(acc_o[o], p_frag, bv, acc_o[o], (scalar_t*)nullptr);
            }
        }
        }   // if (active)
        __syncthreads();     // (3) see the note on stage_keys above
    };

    // ---- drive the chunk loop --------------------------------------------
    // Every thread runs the loop with a uniform trip count, so every warp reaches
    // the same __syncthreads(). Thread 0 publishes the indices.
    int filled = 0;
    auto submit = [&](int n, bool masked) {
        stage_keys();        // block-wide staging, with the barriers
        compute(n, masked);
        filled = 0;
    };

    for (int b0 = 0; b0 < num_registers; b0 += KC) {
        const int n = min(KC, num_registers - b0);
        if (tid < KC) {
            kridx[tid]  = (tid < n) ? (b0 + tid) : -1;
            kclast[tid] = -1;
            kcprev[tid] = -1;
        }
        // Register keys are attended by every query; submit() is called with
        // masked=false, which disables the per-warp skip entirely.
        submit(n, /*masked=*/false);
    }

    if (num_spatial_dims > 0) {
        constexpr int STATIC_DIMS = RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 0)))));
        int ranges[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))], range_starts[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
        int strides[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))], offsets[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
        compute_neighbor_ranges<STATIC_DIMS>(block_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        // Dilate the last two axes (16-query slab, BW warps); every other axis
        // keeps the helper's window, so the mask is two comparisons at any rank.
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + TL - 1 + window_size + 1);
            range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        }
        if (num_spatial_dims >= 2) {
            const int lo = max(0, prev0 - window_size);
            const int hi = min(G_prev, prev0 + BW * TP - 1 + window_size + 1);
            range_starts[last_ax - 1] = lo; ranges[last_ax - 1] = hi - lo;
        }
        int total = 1;
        for (int d = 0; d < (RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : num_spatial_dims)))))); ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        for (int tt = 0; tt < total; ++tt) {
            if (tid == 0) {
                kridx[filled]  = num_registers + seq_key_idx;
                kclast[filled] = range_starts[last_ax] + off_last;
                // walk_carry maintains offsets[] for every axis except the last.
                const int kp = (num_spatial_dims >= 2)
                             ? range_starts[last_ax - 1] + offsets[last_ax - 1] : 0;
                kcprev[filled] = kp;
                // Running [min, max] over the chunk, for the per-warp skip.
                if (filled == 0) { kcrange[0] = kp; kcrange[1] = kp; }
                else {
                    if (kp < kcrange[0]) kcrange[0] = kp;
                    if (kp > kcrange[1]) kcrange[1] = kp;
                }
            }
            ++filled;
            if (filled == KC) submit(KC, true);
            // The walk runs on thread 0 only: its output is consumed inside
            // `if (tid == 0)` above, and its arrays live in local memory. The trip
            // count and `filled` stay uniform, so every thread still reaches the
            // same submit() calls and barriers. Pays only in a multi-warp block;
            // in a single-warp kernel it would just predicate lanes off.
            // `walk_all` makes every thread run the walk.
            if (walk_all || tid == 0) {
                SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
        if (filled > 0) {
            // Pad entries (kridx = -1) are masked by `col < n_keys` and must not
            // widen kcrange.
            if (tid == 0)
                for (int j = filled; j < KC; ++j) {
                    kridx[j] = -1; kclast[j] = -1; kcprev[j] = -1;
                }
            submit(filled, true);
        }
    }

    // ---- write out ------------------------------------------------------
    // Deferred cross-lane row sum: a full-warp shuffle, so outside any divergent
    // branch.
    float l_row[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) l_row[h] = swa_quad_sum(l_st[h]);

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi < 0) continue;
        const bool degenerate = (l_row[h] == 0.0f) || !isfinite(m_st[h]);
        const float inv_l = degenerate ? 0.0f : 1.0f / l_row[h];
        scalar_t* out = output_ptr + SWA_ROW(row_base, row_stride, qi);
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            // This lane holds two ADJACENT dims, so pack them into one 4-byte
            // store (2*t is even and HD a multiple of 16, so it is aligned).
            // Pack through a union, NOT by reinterpreting `scalar_t pair[2]`:
            // scalar_t only guarantees 2-byte alignment.
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = (scalar_t)(acc_o[o][h * 2 + 0] * inv_l);
            pk.h2[1] = (scalar_t)(acc_o[o][h * 2 + 1] * inv_l);
            *reinterpret_cast<uint32_t*>(out + o * 8 + 2 * t) = pk.u;
        }
        if (t == 0) {   // one writer per (row, stat), as the wmma path had
            // m_st is in LOG2 units; L is stored in natural units (the backward
            // reads it that way).
            acc_t* lp = l_ptr + (bh_base + (size_t)qi) * 2;
            swa_l_store2(lp, (size_t)0, (acc_t)(m_st[h] * 0.6931471805599453f),   // / log2(e)
                         (acc_t)l_row[h]);
        }
    }
  }
}

// ===========================================================================
// VOLUMETRIC FORWARD (rank 3/4 only): a THIRD dilated axis.
//
// forward_kernel_mma_reg dilates the last two axes; each block sits at one fixed
// coordinate on every other axis. This kernel also dilates last_ax-2 ("depth") by
// DL positions: the key box is walked once per chunk and a third per-key
// coordinate (kcdepth) adds a third mask comparison. At rank 4, axis 0 is not
// dilated.
//
// Cost: each of the DL depth slices keeps its OWN softmax state and output
// accumulator for the whole chunk loop, so register use grows with DL.
// Forward only; the backward uses the non-volumetric kernels.
// ===========================================================================
template <typename scalar_t, int HD, int NKT, int TP, int DL,
          bool RANK3 = false, bool RANK4 = false>
__global__ void forward_kernel_mma_reg_dl(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_last, int prev_blocks, int depth_blocks, int blocks_per_bh) {
  static_assert(RANK3 || RANK4, "forward_kernel_mma_reg_dl needs RANK3 or RANK4");
  static_assert(DL >= 2, "DL == 1 degenerates to forward_kernel_mma_reg; use that instead");
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;
    constexpr int TILE_ELEMS = SWA_MMA_TILE * LDH;
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && TP <= SWA_MMA_TILE && SWA_MMA_TILE % TP == 0,
                  "TP must divide the 16-query tile");
    constexpr int KC  = SWA_MMA_KEYS(NKT);
    constexpr int KFR = NKT / 2;
    constexpr int KEY_ELEMS = KC * LDH;
    static_assert(NKT >= 2 && NKT % 2 == 0, "NKT must be even");
    constexpr bool allow_skip = true;   // mma_skip is always 1 in production

    const int BW   = blockDim.x / 32;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int tid  = threadIdx.x;
    const int nthreads = blockDim.x;

    // RANK3/RANK4 guarantee num_spatial_dims >= 3, so "depth" (last_ax-2) and
    // "prev" (last_ax-1) both exist.
    const int last_ax  = RANK3 ? 2 : 3;
    const int depth_ax = last_ax - 2;
    const int G_last  = spatial_dims[last_ax];
    const int G_prev  = spatial_dims[last_ax - 1];
    const int G_depth = spatial_dims[depth_ax];

    // blockIdx -> (bh, outer, depth block, prev block, last-axis tile).
    const int bh = blockIdx.x / blocks_per_bh;
    if (bh >= batch_size * heads) return;
    int rest = blockIdx.x % blocks_per_bh;
    const int tile_last = rest % tiles_last;   rest /= tiles_last;
    const int prev_blk  = rest % prev_blocks;  rest /= prev_blocks;
    const int depth_blk = rest % depth_blocks; rest /= depth_blocks;
    const int outer_idx = rest;   // RANK4 only: axis 0, walked one-at-a-time as before

    const int q_last0 = tile_last * TL;
    const int prev0   = prev_blk * (BW * TP);
    const int wprev0  = prev0 + warp * TP;
    const int depth0  = depth_blk * DL;
    const bool warp_active = (wprev0 < G_prev);

    extern __shared__ char swa_mma_reg_smem[];
    mma_t* Qs_all = reinterpret_cast<mma_t*>(swa_mma_reg_smem);
    // Qs/qrows are per (warp, depth-slice): DL separate 16-query tiles per
    // warp, all sharing the ONE staged key box below.
    mma_t* Qs[DL];
    #pragma unroll
    for (int d = 0; d < DL; ++d) Qs[d] = Qs_all + ((size_t)warp * DL + d) * TILE_ELEMS;
    mma_t* Ks = Qs_all + (size_t)BW * DL * TILE_ELEMS;
    mma_t* Vs = Ks + KEY_ELEMS;
    int* qrows_all = reinterpret_cast<int*>(Vs + KEY_ELEMS);
    int* qrows[DL];
    #pragma unroll
    for (int d = 0; d < DL; ++d) qrows[d] = qrows_all + ((size_t)warp * DL + d) * SWA_MMA_TILE;
    int* kridx    = qrows_all + (size_t)BW * DL * SWA_MMA_TILE;
    int* kclast   = kridx + KC;
    int* kcprev   = kclast + KC;
    int* kcdepth  = kcprev + KC;     // NEW: key coord on the depth axis
    int* kcrange  = kcdepth + KC;

    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;

    // Coordinates of the BLOCK's base query; depth/prev/last are tile origins
    // (depth0/prev0/q_last0).
    int block_coords[RANK3 ? 3 : 4];
    { int r_ = outer_idx;
      for (int d = depth_ax - 1; d >= 0; --d) { block_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      block_coords[depth_ax]     = depth0;
      block_coords[last_ax - 1]  = prev0;
      block_coords[last_ax]      = q_last0; }

    // Linear index of this WARP's first query at depth slice 0; slice d's base is
    // q_row_base0 + d*depth_stride.
    int q_row_base0 = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? wprev0
                    : ((d == depth_ax) ? depth0 : block_coords[d]));
        acc = acc * spatial_dims[d] + c;
      }
      q_row_base0 = acc; }
    const int depth_stride = G_prev * G_last;

    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        const bool d_valid = (depth0 + d) < G_depth;
        if (lane < SWA_MMA_TILE) {
            const int pofs = lane / TL, lofs = lane % TL;
            const int ql = q_last0 + lofs;
            const int qp = wprev0 + pofs;
            qrows[d][lane] = (d_valid && warp_active && ql < G_last && qp < G_prev)
                        ? (num_registers + q_row_base0 + d * depth_stride + pofs * G_last + ql) : -1;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs[d], nullptr, nullptr,
                                       qrows[d], row_base, row_stride, HD, LDH, lane);
    }
    __syncthreads();

    uint32_t q_frag[DL][KT][4];
    #pragma unroll
    for (int d = 0; d < DL; ++d)
        #pragma unroll
        for (int kk = 0; kk < KT; ++kk)
            swa_ldmatrix_x4(q_frag[d][kk],
                            Qs[d] + (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16);

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    float acc_o[DL][OT][4];
    float m_st[DL][2];
    float l_st[DL][2];
    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        #pragma unroll
        for (int o = 0; o < OT; ++o)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc_o[d][o][i] = 0.0f;
        m_st[d][0] = -INFINITY; m_st[d][1] = -INFINITY;
        l_st[d][0] = 0.0f;      l_st[d][1] = 0.0f;
    }

    // Stages the chunk's K/V ONCE, shared by every (warp, depth slice).
    auto stage_keys = [&]() {
        __syncthreads();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       kridx, row_base, row_stride, HD, LDH, tid,
                                       nthreads, KC);
        __syncthreads();
    };

    auto compute = [&](int n_keys, bool masked, int d) {
        bool active = true;
        if (allow_skip && masked && BW > 1) {
            const int cp_lo = kcrange[0], cp_hi = kcrange[1];
            active = !(cp_hi < wprev0 - window_size ||
                       cp_lo > wprev0 + TP - 1 + window_size);
        }
        if (active) {
        float s[NKT][4];
        #pragma unroll
        for (int n = 0; n < NKT; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t b[2];
                swa_ldmatrix_x2(b, Ks + (n * 8 + (lane & 7)) * LDH
                                     + kk * 16 + ((lane >> 3) & 1) * 8);
                swa_mma_m16n8k16(s[n], q_frag[d][kk], b, s[n], (scalar_t*)nullptr);
            }
        }

        const bool d_valid = (depth0 + d) < G_depth;
        const int q_depth = depth0 + d;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = my_row[h];
            const int q_last = q_last0 + (rr % TL);
            const int q_prev_row = wprev0 + (rr / TL);
            const bool q_valid = d_valid && warp_active && (q_last < G_last)
                              && (q_prev_row < G_prev);
            float v4[2 * NKT];
            #pragma unroll
            for (int n = 0; n < NKT; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = n * 8 + 2 * t + e;
                    // THREE comparisons now: the key box is dilated on the
                    // last axis, the second-to-last, AND depth.
                    const int kl = kclast[col];
                    const int kp = kcprev[col];
                    const int kd = kcdepth[col];
                    const int ddl = q_last - kl;
                    const int ddp = q_prev_row - kp;
                    const int ddd = q_depth - kd;
                    const bool keep = q_valid && col < n_keys &&
                        (!masked || (kl >= 0 &&
                                     (ddl < 0 ? -ddl : ddl) <= window_size &&
                                     (ddp < 0 ? -ddp : ddp) <= window_size &&
                                     (ddd < 0 ? -ddd : ddd) <= window_size));
                    v4[n * 2 + e] = keep ? s[n][h * 2 + e] * scale_log2 : -INFINITY;
                }

            float rmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 2 * NKT; ++j) rmax = fmaxf(rmax, v4[j]);
            rmax = swa_quad_max(rmax);
            const float m_old = m_st[d][h];
            const float m_new = fmaxf(m_old, rmax);
            const bool live = isfinite(m_new);
            if (live) {
                const float alpha = isfinite(m_old) ? exp2f(m_old - m_new) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) {
                    const float p = isfinite(v4[j]) ? exp2f(v4[j] - m_new) : 0.0f;
                    v4[j] = p;
                }
                m_st[d][h] = m_new;
                float rsum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) rsum += v4[j];
                l_st[d][h] = l_st[d][h] * alpha + rsum;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int o = 0; o < OT; ++o) {
                        acc_o[d][o][h * 2 + 0] *= alpha;
                        acc_o[d][o][h * 2 + 1] *= alpha;
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) v4[j] = 0.0f;
            }
            #pragma unroll
            for (int n = 0; n < NKT; ++n) {
                s[n][h * 2 + 0] = v4[n * 2 + 0];
                s[n][h * 2 + 1] = v4[n * 2 + 1];
            }
        }

        #pragma unroll
        for (int f = 0; f < KFR; ++f) {
            uint32_t p_frag[4];
            swa_acc_to_a_frag<scalar_t>(p_frag, s[2 * f], s[2 * f + 1]);
            #pragma unroll
            for (int o = 0; o < OT; ++o) {
                uint32_t bv[2];
                swa_ldmatrix_x2_trans(bv, Vs + (f * 16 + (lane & 7)
                                                + ((lane >> 3) & 1) * 8) * LDH + o * 8);
                swa_mma_m16n8k16(acc_o[d][o], p_frag, bv, acc_o[d][o], (scalar_t*)nullptr);
            }
        }
        }   // if (active)
    };

    int filled = 0;
    auto submit = [&](int n, bool masked) {
        stage_keys();
        // compute() only reads block-shared state and writes this thread's own
        // acc_o[d]/m_st[d]/l_st[d], so ONE barrier after the whole d-loop protects
        // the next chunk's stage_keys().
        #pragma unroll
        for (int d = 0; d < DL; ++d) compute(n, masked, d);
        __syncthreads();
        filled = 0;
    };

    for (int b0 = 0; b0 < num_registers; b0 += KC) {
        const int n = min(KC, num_registers - b0);
        if (tid < KC) {
            kridx[tid]   = (tid < n) ? (b0 + tid) : -1;
            kclast[tid]  = -1;
            kcprev[tid]  = -1;
            kcdepth[tid] = -1;
        }
        submit(n, /*masked=*/false);
    }

    {
        constexpr int STATIC_DIMS = RANK3 ? 3 : 4;
        int ranges[STATIC_DIMS], range_starts[STATIC_DIMS];
        int strides[STATIC_DIMS], offsets[STATIC_DIMS];
        compute_neighbor_ranges<STATIC_DIMS>(block_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        // Dilate THREE axes: last (TL), second-to-last (BW*TP), and depth (DL).
        // Every axis before depth keeps the window compute_neighbor_ranges produced.
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + TL - 1 + window_size + 1);
            range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        }
        {
            const int lo = max(0, prev0 - window_size);
            const int hi = min(G_prev, prev0 + BW * TP - 1 + window_size + 1);
            range_starts[last_ax - 1] = lo; ranges[last_ax - 1] = hi - lo;
        }
        {
            const int lo = max(0, depth0 - window_size);
            const int hi = min(G_depth, depth0 + DL - 1 + window_size + 1);
            range_starts[depth_ax] = lo; ranges[depth_ax] = hi - lo;
        }
        int total = 1;
        for (int d = 0; d < STATIC_DIMS; ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        for (int tt = 0; tt < total; ++tt) {
            if (tid == 0) {
                kridx[filled]  = num_registers + seq_key_idx;
                kclast[filled] = range_starts[last_ax] + off_last;
                const int kp = range_starts[last_ax - 1] + offsets[last_ax - 1];
                kcprev[filled] = kp;
                kcdepth[filled] = range_starts[depth_ax] + offsets[depth_ax];
                if (filled == 0) { kcrange[0] = kp; kcrange[1] = kp; }
                else {
                    if (kp < kcrange[0]) kcrange[0] = kp;
                    if (kp > kcrange[1]) kcrange[1] = kp;
                }
            }
            ++filled;
            if (filled == KC) submit(KC, true);
            if (tid == 0) {
                SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
        if (filled > 0) {
            if (tid == 0)
                for (int j = filled; j < KC; ++j) {
                    kridx[j] = -1; kclast[j] = -1; kcprev[j] = -1; kcdepth[j] = -1;
                }
            submit(filled, true);
        }
    }

    // ---- write out, once per depth-slice --------------------------------
    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        float l_row[2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) l_row[h] = swa_quad_sum(l_st[d][h]);

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int qi = qrows[d][my_row[h]];
            if (qi < 0) continue;
            const bool degenerate = (l_row[h] == 0.0f) || !isfinite(m_st[d][h]);
            const float inv_l = degenerate ? 0.0f : 1.0f / l_row[h];
            scalar_t* out = output_ptr + SWA_ROW(row_base, row_stride, qi);
            #pragma unroll
            for (int o = 0; o < OT; ++o) {
                union { scalar_t h2[2]; uint32_t u; } pk;
                pk.h2[0] = (scalar_t)(acc_o[d][o][h * 2 + 0] * inv_l);
                pk.h2[1] = (scalar_t)(acc_o[d][o][h * 2 + 1] * inv_l);
                *reinterpret_cast<uint32_t*>(out + o * 8 + 2 * t) = pk.u;
            }
            if (t == 0) {
                acc_t* lp = l_ptr + (bh_base + (size_t)qi) * 2;
                swa_l_store2(lp, (size_t)0, (acc_t)(m_st[d][h] * 0.6931471805599453f),
                             (acc_t)l_row[h]);
            }
        }
    }
  }
}

// ===========================================================================
// COOPERATIVE-BW FORWARD, SECOND AXIS (rank 4 only).
//
// forward_kernel_mma_reg shares one staged key box across BW warps stacked on the
// prev axis. This kernel extends that to axis 0: the block's BW_prev*BW0 warps form
// a 2-D grid, each still owning one TPxTL query tile (no extra registers), sharing
// one key box dilated on THREE axes (last, prev, axis 0). Axis 1 ("depth") stays a
// single value per block. Not combined with the DL tile.
// ===========================================================================
template <typename scalar_t, int HD, int NKT, int TP, int BW0>
__global__ void forward_kernel_mma_reg_bw4(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_last, int prev_blocks, int axis0_blocks, int blocks_per_bh) {
  static_assert(BW0 >= 2, "BW0 == 1 degenerates to forward_kernel_mma_reg; use that instead");
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;
    constexpr int TILE_ELEMS = SWA_MMA_TILE * LDH;
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && TP <= SWA_MMA_TILE && SWA_MMA_TILE % TP == 0,
                  "TP must divide the 16-query tile");
    constexpr int KC  = SWA_MMA_KEYS(NKT);
    constexpr int KFR = NKT / 2;
    constexpr int KEY_ELEMS = KC * LDH;
    static_assert(NKT >= 2 && NKT % 2 == 0, "NKT must be even");
    constexpr bool allow_skip = true;   // mma_skip is always 1 in production

    // 2-D warp grid: BW0 (axis 0) x BW_prev (prev axis); every warp owns one
    // TPxTL tile.
    const int BW_prev = blockDim.x / 32 / BW0;
    const int warp = threadIdx.x / 32;
    const int warp_prev  = warp % BW_prev;
    const int warp_axis0 = warp / BW_prev;
    const int lane = threadIdx.x % 32;
    const int tid  = threadIdx.x;
    const int nthreads = blockDim.x;

    // Rank 4 only: axis 3 = last, 2 = prev (BW_prev-dilated), 1 = "depth" (exact),
    // 0 = axis0 (BW0-dilated).
    const int last_ax = 3;
    const int G_last  = spatial_dims[3];
    const int G_prev  = spatial_dims[2];
    // Axis 1 is never compared against, only decoded from blockIdx; its extent
    // only matters for the host's grid sizing.
    const int G0      = spatial_dims[0];   // axis0, now BW0-dilated

    // blockIdx -> (bh, axis1 [exact], axis0 block, prev block, last tile).
    const int bh = blockIdx.x / blocks_per_bh;
    if (bh >= batch_size * heads) return;
    int rest = blockIdx.x % blocks_per_bh;
    const int tile_last  = rest % tiles_last;    rest /= tiles_last;
    const int prev_blk   = rest % prev_blocks;   rest /= prev_blocks;
    const int axis0_blk  = rest % axis0_blocks;  rest /= axis0_blocks;
    const int axis1_val  = rest;                 // exact, < G1 by construction

    const int q_last0 = tile_last * TL;
    const int prev0    = prev_blk * (BW_prev * TP);
    const int wprev0   = prev0 + warp_prev * TP;
    const int axis0_0  = axis0_blk * BW0;
    const int waxis0   = axis0_0 + warp_axis0;      // THIS warp's axis-0 position
    const bool warp_active = (wprev0 < G_prev) && (waxis0 < G0);

    extern __shared__ char swa_mma_bw4_smem[];
    mma_t* Qs_all = reinterpret_cast<mma_t*>(swa_mma_bw4_smem);
    mma_t* Qs     = Qs_all + (size_t)warp * TILE_ELEMS;      // per warp, NOT duplicated
    mma_t* Ks     = Qs_all + (size_t)(BW_prev * BW0) * TILE_ELEMS;
    mma_t* Vs     = Ks + KEY_ELEMS;
    int* qrows_all = reinterpret_cast<int*>(Vs + KEY_ELEMS);
    int* qrows     = qrows_all + warp * SWA_MMA_TILE;
    int* kridx     = qrows_all + (size_t)(BW_prev * BW0) * SWA_MMA_TILE;
    int* kclast    = kridx + KC;
    int* kcprev    = kclast + KC;
    int* kcaxis0   = kcprev + KC;     // NEW: key coord on axis 0
    int* kcrange   = kcaxis0 + KC;    // [min,max] prev, for the prev-axis skip
    int* kcaxis0range = kcrange + 2;  // [min,max] axis0, for the axis0 skip

    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;

    // Coordinates of the BLOCK's base query. axis1 is exact (shared by every
    // warp); axis0/prev/last are tile origins.
    int block_coords[4];
    block_coords[0] = axis0_0;
    block_coords[1] = axis1_val;
    block_coords[2] = prev0;
    block_coords[3] = q_last0;

    // Linear index of THIS WARP's first query: axis0 and prev are per-warp,
    // axis1 is the same exact value for the whole block, last starts at 0.
    int q_row_base = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? wprev0
                    : ((d == 0) ? waxis0 : axis1_val));
        acc = acc * spatial_dims[d] + c;
      }
      q_row_base = acc; }

    if (lane < SWA_MMA_TILE) {
        const int pofs = lane / TL, lofs = lane % TL;
        const int ql = q_last0 + lofs;
        const int qp = wprev0 + pofs;
        qrows[lane] = (warp_active && ql < G_last && qp < G_prev)
                    ? (num_registers + q_row_base + pofs * G_last + ql) : -1;
    }
    __syncthreads();
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, nullptr, nullptr,
                                   qrows, row_base, row_stride, HD, LDH, lane);
    __syncthreads();

    uint32_t q_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk)
        swa_ldmatrix_x4(q_frag[kk],
                        Qs + (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16);

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    float acc_o[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc_o[o][i] = 0.0f;
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};

    auto stage_keys = [&]() {
        __syncthreads();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       kridx, row_base, row_stride, HD, LDH, tid,
                                       nthreads, KC);
        __syncthreads();
    };

    auto compute = [&](int n_keys, bool masked) {
        // Per-warp skip on EITHER dilated axis (prev or axis0); same no-op argument
        // as forward_kernel_mma_reg's version.
        bool active = true;
        if (allow_skip && masked) {
            const int cp_lo = kcrange[0], cp_hi = kcrange[1];
            const int a0_lo = kcaxis0range[0], a0_hi = kcaxis0range[1];
            active = !(cp_lo > wprev0 + TP - 1 + window_size ||
                       cp_hi < wprev0 - window_size ||
                       a0_lo > waxis0 + window_size ||
                       a0_hi < waxis0 - window_size);
        }
        if (active) {
        float s[NKT][4];
        #pragma unroll
        for (int n = 0; n < NKT; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[n][i] = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                uint32_t b[2];
                swa_ldmatrix_x2(b, Ks + (n * 8 + (lane & 7)) * LDH
                                     + kk * 16 + ((lane >> 3) & 1) * 8);
                swa_mma_m16n8k16(s[n], q_frag[kk], b, s[n], (scalar_t*)nullptr);
            }
        }

        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = my_row[h];
            const int q_last = q_last0 + (rr % TL);
            const int q_prev_row = wprev0 + (rr / TL);
            const bool q_valid = warp_active && (q_last < G_last) && (q_prev_row < G_prev);
            float v4[2 * NKT];
            #pragma unroll
            for (int n = 0; n < NKT; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int col = n * 8 + 2 * t + e;
                    // THREE comparisons: last, prev, and axis0. Axis 1 needs none:
                    // its window was never widened.
                    const int kl = kclast[col];
                    const int kp = kcprev[col];
                    const int ka = kcaxis0[col];
                    const int dl = q_last - kl;
                    const int dp = q_prev_row - kp;
                    const int da = waxis0 - ka;
                    const bool keep = q_valid && col < n_keys &&
                        (!masked || (kl >= 0 &&
                                     (dl < 0 ? -dl : dl) <= window_size &&
                                     (dp < 0 ? -dp : dp) <= window_size &&
                                     (da < 0 ? -da : da) <= window_size));
                    v4[n * 2 + e] = keep ? s[n][h * 2 + e] * scale_log2 : -INFINITY;
                }

            float rmax = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 2 * NKT; ++j) rmax = fmaxf(rmax, v4[j]);
            rmax = swa_quad_max(rmax);
            const float m_old = m_st[h];
            const float m_new = fmaxf(m_old, rmax);
            const bool live = isfinite(m_new);
            if (live) {
                const float alpha = isfinite(m_old) ? exp2f(m_old - m_new) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) {
                    const float p = isfinite(v4[j]) ? exp2f(v4[j] - m_new) : 0.0f;
                    v4[j] = p;
                }
                m_st[h] = m_new;
                float rsum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) rsum += v4[j];
                l_st[h] = l_st[h] * alpha + rsum;
                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int o = 0; o < OT; ++o) {
                        acc_o[o][h * 2 + 0] *= alpha;
                        acc_o[o][h * 2 + 1] *= alpha;
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) v4[j] = 0.0f;
            }
            #pragma unroll
            for (int n = 0; n < NKT; ++n) {
                s[n][h * 2 + 0] = v4[n * 2 + 0];
                s[n][h * 2 + 1] = v4[n * 2 + 1];
            }
        }

        #pragma unroll
        for (int f = 0; f < KFR; ++f) {
            uint32_t p_frag[4];
            swa_acc_to_a_frag<scalar_t>(p_frag, s[2 * f], s[2 * f + 1]);
            #pragma unroll
            for (int o = 0; o < OT; ++o) {
                uint32_t bv[2];
                swa_ldmatrix_x2_trans(bv, Vs + (f * 16 + (lane & 7)
                                                + ((lane >> 3) & 1) * 8) * LDH + o * 8);
                swa_mma_m16n8k16(acc_o[o], p_frag, bv, acc_o[o], (scalar_t*)nullptr);
            }
        }
        }   // if (active)
        __syncthreads();
    };

    int filled = 0;
    auto submit = [&](int n, bool masked) {
        stage_keys();
        compute(n, masked);
        filled = 0;
    };

    for (int b0 = 0; b0 < num_registers; b0 += KC) {
        const int n = min(KC, num_registers - b0);
        if (tid < KC) {
            kridx[tid]   = (tid < n) ? (b0 + tid) : -1;
            kclast[tid]  = -1;
            kcprev[tid]  = -1;
            kcaxis0[tid] = -1;
        }
        submit(n, /*masked=*/false);
    }

    {
        constexpr int STATIC_DIMS = 4;
        int ranges[4], range_starts[4], strides[4], offsets[4];
        compute_neighbor_ranges<STATIC_DIMS>(block_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        // Dilate THREE axes: last (TL), prev (BW_prev*TP), and axis0 (BW0). Axis 1
        // keeps its exact window, so it needs no mask comparison.
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + TL - 1 + window_size + 1);
            range_starts[3] = lo; ranges[3] = hi - lo;
        }
        {
            const int lo = max(0, prev0 - window_size);
            const int hi = min(G_prev, prev0 + BW_prev * TP - 1 + window_size + 1);
            range_starts[2] = lo; ranges[2] = hi - lo;
        }
        {
            const int lo = max(0, axis0_0 - window_size);
            const int hi = min(G0, axis0_0 + BW0 - 1 + window_size + 1);
            range_starts[0] = lo; ranges[0] = hi - lo;
        }
        int total = ranges[0] * ranges[1] * ranges[2] * ranges[3];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[3];
        for (int tt = 0; tt < total; ++tt) {
            if (tid == 0) {
                kridx[filled]  = num_registers + seq_key_idx;
                kclast[filled] = range_starts[3] + off_last;
                const int kp = range_starts[2] + offsets[2];
                kcprev[filled] = kp;
                const int ka = range_starts[0] + offsets[0];
                kcaxis0[filled] = ka;
                if (filled == 0) {
                    kcrange[0] = kp; kcrange[1] = kp;
                    kcaxis0range[0] = ka; kcaxis0range[1] = ka;
                } else {
                    if (kp < kcrange[0]) kcrange[0] = kp;
                    if (kp > kcrange[1]) kcrange[1] = kp;
                    if (ka < kcaxis0range[0]) kcaxis0range[0] = ka;
                    if (ka > kcaxis0range[1]) kcaxis0range[1] = ka;
                }
            }
            ++filled;
            if (filled == KC) submit(KC, true);
            if (tid == 0) {
                SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
        if (filled > 0) {
            if (tid == 0)
                for (int j = filled; j < KC; ++j) {
                    kridx[j] = -1; kclast[j] = -1; kcprev[j] = -1; kcaxis0[j] = -1;
                }
            submit(filled, true);
        }
    }

    float l_row[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) l_row[h] = swa_quad_sum(l_st[h]);

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi < 0) continue;
        const bool degenerate = (l_row[h] == 0.0f) || !isfinite(m_st[h]);
        const float inv_l = degenerate ? 0.0f : 1.0f / l_row[h];
        scalar_t* out = output_ptr + SWA_ROW(row_base, row_stride, qi);
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = (scalar_t)(acc_o[o][h * 2 + 0] * inv_l);
            pk.h2[1] = (scalar_t)(acc_o[o][h * 2 + 1] * inv_l);
            *reinterpret_cast<uint32_t*>(out + o * 8 + 2 * t) = pk.u;
        }
        if (t == 0) {
            acc_t* lp = l_ptr + (bh_base + (size_t)qi) * 2;
            swa_l_store2(lp, (size_t)0, (acc_t)(m_st[h] * 0.6931471805599453f),
                         (acc_t)l_row[h]);
        }
    }
  }
}

// ===========================================================================
// REGISTER-RESIDENT BACKWARD (raw mma.m16n8k16), no shared-memory round trip:
//
//   dQ pass (rows = queries, cols = keys)
//     S  = Q  @ K^T   A = Q  (ldmatrix)        B = Ks[key][dim]  (col-major already)
//     dP = dO @ V^T   A = dO (ldmatrix)        B = Vs[key][dim]  (col-major already)
//     dQ += dS @ K    A = dS (C->A reg pack)   B = K  (ldmatrix.trans)
//
//   dK/dV pass (rows = keys, cols = queries)
//     S  = K @ Q^T    A = K  (ldmatrix)        B = Qs[q][dim]    (col-major already)
//     dP = V @ dO^T   A = V  (ldmatrix)        B = dOs[q][dim]   (col-major already)
//     dV += P  @ dO   A = P  (C->A reg pack)   B = dO (ldmatrix.trans)
//     dK += dS @ Q    A = dS (C->A reg pack)   B = Q  (ldmatrix.trans)
//
// dK/dV is KEY-parallel (relies on window symmetry), so P comes straight out of
// the score accumulator in A-operand order. Softmax state: per ROW (2 per lane,
// registers) in dQ; per COLUMN in dK/dV, read per chunk from shared arrays.
// ===========================================================================

// Per-WARP slab for the non-cooperative dQ kernel (BW == 1).
__host__ __device__ static inline size_t swa_mma_bdq_reg_smem(int head_dim) {
    // Qs, dOs, Ks, Vs (no Ss/Ts/dQs: all in registers). SWA_MMA_ROWIDX_BYTES
    // covers qrows + krows + kcoord; kcprev is added because a TPxTL tile's key box
    // is dilated on both of the last two axes.
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + SWA_MMA_ROWIDX_BYTES + (size_t)SWA_MMA_TILE * sizeof(int);
}

// Volumetric variant: Qs/dOs/qrows get DL copies (one per depth slice);
// Ks/Vs/krows/kclast/kcprev/kcdepth stay ONE shared stage. Per WARP.
__host__ __device__ static inline size_t swa_mma_bdq_reg_smem_dl(int head_dim, int dl) {
    return (size_t)(2 * dl * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2   // Qs+dOs per slice
         + (size_t)(2 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2        // Ks, Vs shared
         + (size_t)(dl * SWA_MMA_TILE) * sizeof(int)                    // qrows per slice
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(int)                     // krows, kclast, kcprev
         + (size_t)SWA_MMA_TILE * sizeof(int);                          // kcdepth
}


__host__ __device__ static inline size_t swa_mma_bdkv_reg_smem(int head_dim) {
    // Ks, Vs, Qs, dOs + per-column softmax state (m, l, D) for the chunk, plus
    // qcprev: with a 2-D KEY tile, a query's second-to-last coordinate is published
    // alongside its last one (as the forward's kcprev).
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(float)
         + SWA_MMA_ROWIDX_BYTES + (size_t)SWA_MMA_TILE * sizeof(int);
}

// dQ with a 1x16 query strip. RANK1/2/3 let ptxas scalarize the walk; ranks 4+
// use the TPxTL kernel below. Rank 1 (no second-to-last axis) always lands here,
// at every head_dim (see SWA_LAUNCH_BDQ_REG in kernel_impl.cuh).
template <typename scalar_t, int HD, bool RANK1 = false, bool RANK2 = false, bool RANK3 = false>
__global__ void backward_dq_kernel_mma_reg_perwarp(
    const scalar_t* __restrict__ go_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total) {
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdq_reg_smem[];
    char* base = swa_bdq_reg_smem + (size_t)warp_in_block * swa_mma_bdq_reg_smem(HD);
    mma_t* Qs  = reinterpret_cast<mma_t*>(base);
    mma_t* dOs = Qs + SWA_MMA_TILE * LDH;
    mma_t* Ks  = dOs + SWA_MMA_TILE * LDH;
    mma_t* Vs  = Ks + SWA_MMA_TILE * LDH;
    int* qrows  = reinterpret_cast<int*>(Vs + SWA_MMA_TILE * LDH);
    int* krows  = qrows + SWA_MMA_TILE;
    int* kcoord = krows + SWA_MMA_TILE;

    const int last_ax = RANK1 ? 0 : (RANK2 ? 1 : (RANK3 ? 2 : num_spatial_dims - 1));
    const int G_last = spatial_dims[last_ax];
    const int row = tile_id / tiles_per_row;
    const int tile_in_row = tile_id % tiles_per_row;
    const int q_last0 = tile_in_row * SWA_MMA_TILE;
    const size_t bh_base = (size_t)bh * seq_len;   // L and D stay row-indexed
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;
    const float LOG2E      = 1.4426950408889634f;

    int query_coords[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 8))];
    { int r_ = row;
      for (int d = last_ax - 1; d >= 0; --d) { query_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      query_coords[last_ax] = q_last0; }

    if (lane < SWA_MMA_TILE) {
        const int ql = q_last0 + lane;
        qrows[lane] = (ql < G_last) ? (num_registers + row * G_last + ql) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, go_ptr, dOs,
                                   qrows, row_base, row_stride, HD, LDH, lane);
    __syncwarp();

    uint32_t q_frag[KT][4], do_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
        const int off = (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16;
        swa_ldmatrix_x4(q_frag[kk],  Qs  + off);
        swa_ldmatrix_x4(do_frag[kk], dOs + off);
    }

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    // Per-ROW softmax state, straight into registers. m arrives in natural units
    // from L and is converted to log2 once, to match the forward's exp2 form.
    float m2[2], inv_l[2], dsum[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi >= 0) {
            float l_m, l_l;
            swa_l_load2(l_ptr, (size_t)(bh_base + (size_t)qi) * 2, l_m, l_l);
            const float m = (float)l_m;
            const float l = (float)l_l;
            m2[h]    = isfinite(m) ? m * LOG2E : -INFINITY;
            inv_l[h] = (l != 0.0f) ? 1.0f / l : 0.0f;
            dsum[h]  = (float)d_ptr[bh_base + (size_t)qi];
        } else { m2[h] = -INFINITY; inv_l[h] = 0.0f; dsum[h] = 0.0f; }
    }

    float acc_dq[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc_dq[o][i] = 0.0f;

    auto chunk = [&](int n_keys, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       krows, row_base, row_stride, HD, LDH, lane);
        __syncwarp();

        float s[2][4], dp[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s[n][i] = 0.0f; dp[n][i] = 0.0f; }
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const int off = (n * 8 + (lane & 7)) * LDH + kk * 16 + ((lane >> 3) & 1) * 8;
                uint32_t bk[2], bv[2];
                swa_ldmatrix_x2(bk, Ks + off);
                swa_ldmatrix_x2(bv, Vs + off);
                swa_mma_m16n8k16(s[n],  q_frag[kk],  bk, s[n],  (scalar_t*)nullptr);
                swa_mma_m16n8k16(dp[n], do_frag[kk], bv, dp[n], (scalar_t*)nullptr);
            }
        }

        // dS = P * (dP - D) * scale, in registers.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int q_last = q_last0 + my_row[h];
            const bool q_valid = (q_last < G_last) && isfinite(m2[h]);
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = h * 2 + e;
                    const int col = n * 8 + 2 * t + e;
                    const int kl = kcoord[col];
                    const int dl = q_last - kl;
                    const bool keep = q_valid && col < n_keys &&
                        (!masked || (kl >= 0 && (dl < 0 ? -dl : dl) <= window_size));
                    if (!keep) { s[n][i] = 0.0f; continue; }
                    const float p = exp2f(s[n][i] * scale_log2 - m2[h]) * inv_l[h];
                    s[n][i] = p * (dp[n][i] - dsum[h]) * scale;
                }
        }

        uint32_t ds_frag[4];
        swa_acc_to_a_frag<scalar_t>(ds_frag, s[0], s[1]);

        // dQ += dS @ K. B wants (k = key, n = dim) column-major; Ks is
        // [key][dim], so this one DOES need the transposing ldmatrix.
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            uint32_t bk[2];
            swa_ldmatrix_x2_trans(bk, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * LDH + o * 8);
            swa_mma_m16n8k16(acc_dq[o], ds_frag, bk, acc_dq[o], (scalar_t*)nullptr);
        }
    };

    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            krows[lane]  = (lane < n) ? (b0 + lane) : -1;
            kcoord[lane] = -1;
        }
        chunk(n, /*masked=*/false);
    }
    if (num_spatial_dims > 0) {
        constexpr int STATIC_DIMS = RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 0));
        int ranges[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 8))], range_starts[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 8))];
        int strides[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 8))], offsets[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : 8))];
        compute_neighbor_ranges<STATIC_DIMS>(query_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        const int lo = max(0, q_last0 - window_size);
        const int hi = min(G_last, q_last0 + SWA_MMA_TILE - 1 + window_size + 1);
        range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        int total = 1;
        for (int d = 0; d < (RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : num_spatial_dims))); ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int tt = 0; tt < total; ++tt) {
            if (lane == 0) {
                krows[filled]  = num_registers + seq_key_idx;
                kcoord[filled] = range_starts[last_ax] + off_last;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) { krows[j] = -1; kcoord[j] = -1; }
            chunk(filled, true);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi < 0) continue;
        scalar_t* gq = grad_q_ptr + SWA_ROW(row_base, row_stride, qi);
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = (scalar_t)acc_dq[o][h * 2 + 0];
            pk.h2[1] = (scalar_t)acc_dq[o][h * 2 + 1];
            *reinterpret_cast<uint32_t*>(gq + o * 8 + 2 * t) = pk.u;
        }
    }
  }
}

// ---------------------------------------------------------------------------
// dQ, register-resident, 2-D TPxTL query tile (the M-dim tile is QUERIES, the
// walked N-dim is KEYS; dKV has it the other way around).
//
// A TPxTL tile dilates the key box on both of the last two axes, reducing tile
// waste from (16+2r)/(2r+1) to (TL+2r)(TP+2r)/(2r+1)^2. Dispatched when TP > 1
// (see SWA_LAUNCH_BDQ_REG in kernel_impl.cuh); the dilation only touches the last
// two axes, so one kernel body covers ranks 2-6.
// ---------------------------------------------------------------------------
template <typename scalar_t, int HD, int TP, bool PREV_MASK = (TP > 1), bool RANK2 = false, bool RANK3 = false, bool RANK4 = false,
          bool RANK5 = false, bool RANK6 = false>
__global__ void backward_dq_kernel_mma_reg_tp(
    const scalar_t* __restrict__ go_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total, int prev_blocks) {
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;
    // QUERY tile is TP x TL, mirroring the forward's and dKV's TPxTL tile.
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && SWA_MMA_TILE % TP == 0, "TP must divide 16");

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdq_reg_smem[];
    char* base = swa_bdq_reg_smem + (size_t)warp_in_block * swa_mma_bdq_reg_smem(HD);
    mma_t* Qs  = reinterpret_cast<mma_t*>(base);
    mma_t* dOs = Qs + SWA_MMA_TILE * LDH;
    mma_t* Ks  = dOs + SWA_MMA_TILE * LDH;
    mma_t* Vs  = Ks + SWA_MMA_TILE * LDH;
    int* qrows  = reinterpret_cast<int*>(Vs + SWA_MMA_TILE * LDH);
    int* krows  = qrows + SWA_MMA_TILE;
    int* kclast = krows + SWA_MMA_TILE;   // key coord on the last axis
    int* kcprev = kclast + SWA_MMA_TILE;  // key coord on the second-to-last axis

    constexpr int STATIC_DIMS = RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 0))));
    const int last_ax = RANK2 ? 1 : (RANK3 ? 2 : (RANK4 ? 3 : (RANK5 ? 4 : (RANK6 ? 5 : num_spatial_dims - 1))));
    const int G_last = spatial_dims[last_ax];
    const int G_prev = (num_spatial_dims >= 2) ? spatial_dims[last_ax - 1] : 1;

    const int tile_in_row = tile_id % tiles_per_row;
    const int row         = tile_id / tiles_per_row;
    const int prev_blk    = (num_spatial_dims >= 2) ? (row % prev_blocks) : 0;
    const int outer_idx   = (num_spatial_dims >= 2) ? (row / prev_blocks) : row;
    const int q_last0 = tile_in_row * TL;
    const int qprev0  = prev_blk * TP;
    const size_t bh_base = (size_t)bh * seq_len;   // L and D stay row-indexed
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;
    const float LOG2E      = 1.4426950408889634f;

    int query_coords[RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8))))];
    { int r_ = outer_idx;
      for (int d = last_ax - 2; d >= 0; --d) { query_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      if (last_ax >= 1) query_coords[last_ax - 1] = qprev0;
      query_coords[last_ax] = q_last0; }

    // Linear index of the tile's first query (prev = qprev0, last = 0).
    int q_row_base = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? qprev0 : query_coords[d]);
        acc = acc * spatial_dims[d] + c;
      }
      q_row_base = acc; }

    if (lane < SWA_MMA_TILE) {
        // Row `lane` of the tile is patch cell (lane / TL, lane % TL) - same
        // decomposition as the forward's and dKV's TPxTL tile.
        const int pofs = lane / TL, lofs = lane % TL;
        const int ql = q_last0 + lofs;
        const int qp = qprev0 + pofs;
        qrows[lane] = (ql < G_last && qp < G_prev)
                    ? (num_registers + q_row_base + pofs * G_last + ql) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, go_ptr, dOs,
                                   qrows, row_base, row_stride, HD, LDH, lane);
    __syncwarp();

    uint32_t q_frag[KT][4], do_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
        const int off = (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16;
        swa_ldmatrix_x4(q_frag[kk],  Qs  + off);
        swa_ldmatrix_x4(do_frag[kk], dOs + off);
    }

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    // Per-ROW softmax state, straight into registers - unaffected by the
    // tile's row/col split since qrows already holds the final linear index.
    float m2[2], inv_l[2], dsum[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi >= 0) {
            float l_m, l_l;
            swa_l_load2(l_ptr, (size_t)(bh_base + (size_t)qi) * 2, l_m, l_l);
            const float m = (float)l_m;
            const float l = (float)l_l;
            m2[h]    = isfinite(m) ? m * LOG2E : -INFINITY;
            inv_l[h] = (l != 0.0f) ? 1.0f / l : 0.0f;
            dsum[h]  = (float)d_ptr[bh_base + (size_t)qi];
        } else { m2[h] = -INFINITY; inv_l[h] = 0.0f; dsum[h] = 0.0f; }
    }

    float acc_dq[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc_dq[o][i] = 0.0f;

    auto chunk = [&](int n_keys, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       krows, row_base, row_stride, HD, LDH, lane);
        __syncwarp();

        float s[2][4], dp[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s[n][i] = 0.0f; dp[n][i] = 0.0f; }
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const int off = (n * 8 + (lane & 7)) * LDH + kk * 16 + ((lane >> 3) & 1) * 8;
                uint32_t bk[2], bv[2];
                swa_ldmatrix_x2(bk, Ks + off);
                swa_ldmatrix_x2(bv, Vs + off);
                swa_mma_m16n8k16(s[n],  q_frag[kk],  bk, s[n],  (scalar_t*)nullptr);
                swa_mma_m16n8k16(dp[n], do_frag[kk], bv, dp[n], (scalar_t*)nullptr);
            }
        }

        // dS = P * (dP - D) * scale, in registers. TWO mask comparisons: the key
        // box is dilated on the last AND the second-to-last axis (see PREV_MASK).
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = my_row[h];
            const int q_last = q_last0 + (rr % TL);
            const int q_prev_row = qprev0 + (rr / TL);
            const bool q_valid = (q_last < G_last) && (q_prev_row < G_prev) && isfinite(m2[h]);
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = h * 2 + e;
                    const int col = n * 8 + 2 * t + e;
                    const int kl = kclast[col];
                    const int dl = q_last - kl;
                    bool in_win = (kl >= 0) && (dl < 0 ? -dl : dl) <= window_size;
                    if constexpr (PREV_MASK) {
                        const int kp = kcprev[col];
                        const int dprev = q_prev_row - kp;
                        in_win = in_win && (dprev < 0 ? -dprev : dprev) <= window_size;
                    }
                    const bool keep = q_valid && col < n_keys && (!masked || in_win);
                    if (!keep) { s[n][i] = 0.0f; continue; }
                    const float p = exp2f(s[n][i] * scale_log2 - m2[h]) * inv_l[h];
                    s[n][i] = p * (dp[n][i] - dsum[h]) * scale;
                }
        }

        uint32_t ds_frag[4];
        swa_acc_to_a_frag<scalar_t>(ds_frag, s[0], s[1]);

        // dQ += dS @ K. B wants (k = key, n = dim) column-major; Ks is
        // [key][dim], so this one DOES need the transposing ldmatrix.
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            uint32_t bk[2];
            swa_ldmatrix_x2_trans(bk, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * LDH + o * 8);
            swa_mma_m16n8k16(acc_dq[o], ds_frag, bk, acc_dq[o], (scalar_t*)nullptr);
        }
    };

    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            krows[lane]  = (lane < n) ? (b0 + lane) : -1;
            kclast[lane] = -1;
            kcprev[lane] = -1;
        }
        chunk(n, /*masked=*/false);
    }
    if (num_spatial_dims > 0) {
        int ranges[RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8))))], range_starts[RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8))))];
        int strides[RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8))))], offsets[RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8))))];
        compute_neighbor_ranges<STATIC_DIMS>(query_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + TL - 1 + window_size + 1);
            range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        }
        if (num_spatial_dims >= 2) {
            const int lo = max(0, qprev0 - window_size);
            const int hi = min(G_prev, qprev0 + TP - 1 + window_size + 1);
            range_starts[last_ax - 1] = lo; ranges[last_ax - 1] = hi - lo;
        }
        int total = 1;
        const int walk_dims = RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : num_spatial_dims))));
        for (int d = 0; d < walk_dims; ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int tt = 0; tt < total; ++tt) {
            if (lane == 0) {
                krows[filled]  = num_registers + seq_key_idx;
                kclast[filled] = range_starts[last_ax] + off_last;
                kcprev[filled] = (num_spatial_dims >= 2)
                               ? range_starts[last_ax - 1] + offsets[last_ax - 1] : 0;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) {
                    krows[j] = -1; kclast[j] = -1; kcprev[j] = -1;
                }
            chunk(filled, true);
        }
    }

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int qi = qrows[my_row[h]];
        if (qi < 0) continue;
        scalar_t* gq = grad_q_ptr + SWA_ROW(row_base, row_stride, qi);
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = (scalar_t)acc_dq[o][h * 2 + 0];
            pk.h2[1] = (scalar_t)acc_dq[o][h * 2 + 1];
            *reinterpret_cast<uint32_t*>(gq + o * 8 + 2 * t) = pk.u;
        }
    }
  }
}

// ===========================================================================
// VOLUMETRIC dQ (rank 3/4 only): the third-axis dilation of
// forward_kernel_mma_reg_dl applied to dQ's TPxTL tile.
//
// Simpler than the forward: this kernel is per warp, and dQ has no online
// rescaling (L/D come from the forward), so each chunk adds to acc_dq directly.
// Qs/dOs/qrows get DL copies (one per depth slice); Ks/Vs/krows/kclast/kcprev/
// kcdepth stay ONE shared stage per chunk.
// ===========================================================================
template <typename scalar_t, int HD, int TP, int DL, bool PREV_MASK = (TP > 1),
          bool RANK3 = false, bool RANK4 = false>
__global__ void backward_dq_kernel_mma_reg_tp_dl(
    const scalar_t* __restrict__ go_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int prev_blocks, int depth_blocks, int num_tiles_total) {
  static_assert(RANK3 || RANK4, "backward_dq_kernel_mma_reg_tp_dl needs RANK3 or RANK4");
  static_assert(DL >= 2, "DL == 1 degenerates to backward_dq_kernel_mma_reg_tp; use that instead");
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && SWA_MMA_TILE % TP == 0, "TP must divide 16");

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdq_reg_dl_smem[];
    char* base = swa_bdq_reg_dl_smem + (size_t)warp_in_block * swa_mma_bdq_reg_smem_dl(HD, DL);
    // Qs/dOs/qrows: DL copies, one 16-query tile per depth-slice.
    mma_t* Qs[DL];  mma_t* dOs[DL];  int* qrows[DL];
    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        Qs[d]  = reinterpret_cast<mma_t*>(base) + (size_t)d * SWA_MMA_TILE * LDH;
        dOs[d] = reinterpret_cast<mma_t*>(base) + (size_t)(DL + d) * SWA_MMA_TILE * LDH;
    }
    mma_t* Ks  = reinterpret_cast<mma_t*>(base) + (size_t)(2 * DL) * SWA_MMA_TILE * LDH;
    mma_t* Vs  = Ks + SWA_MMA_TILE * LDH;
    int* qrows_all = reinterpret_cast<int*>(Vs + SWA_MMA_TILE * LDH);
    #pragma unroll
    for (int d = 0; d < DL; ++d) qrows[d] = qrows_all + (size_t)d * SWA_MMA_TILE;
    int* krows   = qrows_all + (size_t)DL * SWA_MMA_TILE;
    int* kclast  = krows + SWA_MMA_TILE;
    int* kcprev  = kclast + SWA_MMA_TILE;
    int* kcdepth = kcprev + SWA_MMA_TILE;

    constexpr int STATIC_DIMS = RANK3 ? 3 : 4;
    const int last_ax  = RANK3 ? 2 : 3;
    const int depth_ax = last_ax - 2;
    const int G_last  = spatial_dims[last_ax];
    const int G_prev  = spatial_dims[last_ax - 1];
    const int G_depth = spatial_dims[depth_ax];

    const int tile_in_row = tile_id % tiles_per_row;
    int row = tile_id / tiles_per_row;
    const int prev_blk  = row % prev_blocks; row /= prev_blocks;
    const int depth_blk = row % depth_blocks; row /= depth_blocks;
    const int outer_idx = row;   // RANK4 only: axis 0

    const int q_last0 = tile_in_row * TL;
    const int qprev0  = prev_blk * TP;
    const int depth0  = depth_blk * DL;
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;
    const float LOG2E      = 1.4426950408889634f;

    int query_coords[STATIC_DIMS];
    { int r_ = outer_idx;
      for (int d = depth_ax - 1; d >= 0; --d) { query_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      query_coords[depth_ax]    = depth0;
      query_coords[last_ax - 1] = qprev0;
      query_coords[last_ax]     = q_last0; }

    int q_row_base0 = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? qprev0
                    : ((d == depth_ax) ? depth0 : query_coords[d]));
        acc = acc * spatial_dims[d] + c;
      }
      q_row_base0 = acc; }
    const int depth_stride = G_prev * G_last;

    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        const bool d_valid = (depth0 + d) < G_depth;
        if (lane < SWA_MMA_TILE) {
            const int pofs = lane / TL, lofs = lane % TL;
            const int ql = q_last0 + lofs;
            const int qp = qprev0 + pofs;
            qrows[d][lane] = (d_valid && ql < G_last && qp < G_prev)
                        ? (num_registers + q_row_base0 + d * depth_stride + pofs * G_last + ql) : -1;
        }
    }
    __syncwarp();
    #pragma unroll
    for (int d = 0; d < DL; ++d) {
        swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs[d], go_ptr, dOs[d],
                                       qrows[d], row_base, row_stride, HD, LDH, lane);
    }
    __syncwarp();

    uint32_t q_frag[DL][KT][4], do_frag[DL][KT][4];
    #pragma unroll
    for (int d = 0; d < DL; ++d)
        #pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            const int off = (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16;
            swa_ldmatrix_x4(q_frag[d][kk],  Qs[d]  + off);
            swa_ldmatrix_x4(do_frag[d][kk], dOs[d] + off);
        }

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    float m2[DL][2], inv_l[DL][2], dsum[DL][2];
    #pragma unroll
    for (int d = 0; d < DL; ++d)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int qi = qrows[d][my_row[h]];
            if (qi >= 0) {
                float l_m, l_l;
                swa_l_load2(l_ptr, (size_t)(bh_base + (size_t)qi) * 2, l_m, l_l);
                const float m = (float)l_m;
                const float l = (float)l_l;
                m2[d][h]    = isfinite(m) ? m * LOG2E : -INFINITY;
                inv_l[d][h] = (l != 0.0f) ? 1.0f / l : 0.0f;
                dsum[d][h]  = (float)d_ptr[bh_base + (size_t)qi];
            } else { m2[d][h] = -INFINITY; inv_l[d][h] = 0.0f; dsum[d][h] = 0.0f; }
        }

    float acc_dq[DL][OT][4];
    #pragma unroll
    for (int d = 0; d < DL; ++d)
        #pragma unroll
        for (int o = 0; o < OT; ++o)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc_dq[d][o][i] = 0.0f;

    auto chunk = [&](int n_keys, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       krows, row_base, row_stride, HD, LDH, lane);
        __syncwarp();

        #pragma unroll
        for (int d = 0; d < DL; ++d) {
        float s[2][4], dp[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s[n][i] = 0.0f; dp[n][i] = 0.0f; }
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const int off = (n * 8 + (lane & 7)) * LDH + kk * 16 + ((lane >> 3) & 1) * 8;
                uint32_t bk[2], bv[2];
                swa_ldmatrix_x2(bk, Ks + off);
                swa_ldmatrix_x2(bv, Vs + off);
                swa_mma_m16n8k16(s[n],  q_frag[d][kk],  bk, s[n],  (scalar_t*)nullptr);
                swa_mma_m16n8k16(dp[n], do_frag[d][kk], bv, dp[n], (scalar_t*)nullptr);
            }
        }

        const bool d_valid = (depth0 + d) < G_depth;
        const int q_depth = depth0 + d;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = my_row[h];
            const int q_last = q_last0 + (rr % TL);
            const int q_prev_row = qprev0 + (rr / TL);
            const bool q_valid = d_valid && (q_last < G_last) && (q_prev_row < G_prev)
                              && isfinite(m2[d][h]);
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = h * 2 + e;
                    const int col = n * 8 + 2 * t + e;
                    // THREE comparisons now: last axis, second-to-last, depth.
                    const int kl = kclast[col];
                    const int dl = q_last - kl;
                    bool in_win = (kl >= 0) && (dl < 0 ? -dl : dl) <= window_size;
                    if constexpr (PREV_MASK) {
                        const int kp = kcprev[col];
                        const int dprev = q_prev_row - kp;
                        in_win = in_win && (dprev < 0 ? -dprev : dprev) <= window_size;
                    }
                    const int kd = kcdepth[col];
                    const int ddep = q_depth - kd;
                    in_win = in_win && (ddep < 0 ? -ddep : ddep) <= window_size;
                    const bool keep = q_valid && col < n_keys && (!masked || in_win);
                    if (!keep) { s[n][i] = 0.0f; continue; }
                    const float p = exp2f(s[n][i] * scale_log2 - m2[d][h]) * inv_l[d][h];
                    s[n][i] = p * (dp[n][i] - dsum[d][h]) * scale;
                }
        }

        uint32_t ds_frag[4];
        swa_acc_to_a_frag<scalar_t>(ds_frag, s[0], s[1]);

        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            uint32_t bk[2];
            swa_ldmatrix_x2_trans(bk, Ks + ((lane & 7) + ((lane >> 3) & 1) * 8) * LDH + o * 8);
            swa_mma_m16n8k16(acc_dq[d][o], ds_frag, bk, acc_dq[d][o], (scalar_t*)nullptr);
        }
        }   // for d
    };

    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            krows[lane]   = (lane < n) ? (b0 + lane) : -1;
            kclast[lane]  = -1;
            kcprev[lane]  = -1;
            kcdepth[lane] = -1;
        }
        chunk(n, /*masked=*/false);
    }
    {
        int ranges[STATIC_DIMS], range_starts[STATIC_DIMS];
        int strides[STATIC_DIMS], offsets[STATIC_DIMS];
        compute_neighbor_ranges<STATIC_DIMS>(query_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + TL - 1 + window_size + 1);
            range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        }
        {
            const int lo = max(0, qprev0 - window_size);
            const int hi = min(G_prev, qprev0 + TP - 1 + window_size + 1);
            range_starts[last_ax - 1] = lo; ranges[last_ax - 1] = hi - lo;
        }
        {
            const int lo = max(0, depth0 - window_size);
            const int hi = min(G_depth, depth0 + DL - 1 + window_size + 1);
            range_starts[depth_ax] = lo; ranges[depth_ax] = hi - lo;
        }
        int total = 1;
        for (int d = 0; d < STATIC_DIMS; ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int tt = 0; tt < total; ++tt) {
            if (lane == 0) {
                krows[filled]   = num_registers + seq_key_idx;
                kclast[filled]  = range_starts[last_ax] + off_last;
                kcprev[filled]  = range_starts[last_ax - 1] + offsets[last_ax - 1];
                kcdepth[filled] = range_starts[depth_ax] + offsets[depth_ax];
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) {
                    krows[j] = -1; kclast[j] = -1; kcprev[j] = -1; kcdepth[j] = -1;
                }
            chunk(filled, true);
        }
    }

    #pragma unroll
    for (int d = 0; d < DL; ++d)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int qi = qrows[d][my_row[h]];
            if (qi < 0) continue;
            scalar_t* gq = grad_q_ptr + SWA_ROW(row_base, row_stride, qi);
            #pragma unroll
            for (int o = 0; o < OT; ++o) {
                union { scalar_t h2[2]; uint32_t u; } pk;
                pk.h2[0] = (scalar_t)acc_dq[d][o][h * 2 + 0];
                pk.h2[1] = (scalar_t)acc_dq[d][o][h * 2 + 1];
                *reinterpret_cast<uint32_t*>(gq + o * 8 + 2 * t) = pk.u;
            }
        }
  }
}

// ---------------------------------------------------------------------------
// dK/dV, register-resident. KEY-parallel: rows are keys, columns are queries.
//
// Register budget bounds this one: K and V A-fragments are tile-resident, and with
// two accumulators head_dim 128 needs ~192 registers before addressing and
// spills. So it is instantiated for head_dim <= 64; 128 keeps the WMMA path.
// ---------------------------------------------------------------------------
static inline bool swa_mma_reg_dkv_head_dim_ok(int head_dim) {
    return head_dim == 16 || head_dim == 32 || head_dim == 64;
}

// PREV_MASK: does the second-to-last-axis window test have to run per element?
// Only when the KEY tile spans more than one row of that axis. At TP == 1 the
// query box is exactly [kprev0 - r, kprev0 + r], so the test is vacuous and
// `if constexpr` removes it. At TP > 1 it is load-bearing.
// STORE2: write grad_k/grad_v pairs with swa_grad_dst::store2 (default) or two
// scalar stores.
// RANK1 comes LAST (unlike the other kernels) because existing call sites pass
// the earlier booleans positionally; inserting it earlier would shift them.
template <typename scalar_t, int HD, int TP, bool PREV_MASK = (TP > 1),
          bool INDEX32 = false, bool RANK2 = false, bool RANK3 = false, bool RANK4 = false,
          bool STORE2 = true, bool RANK1 = false, bool RANK5 = false, bool RANK6 = false>
__global__ void backward_dkv_kernel_mma_reg(
    const scalar_t* __restrict__ go_ptr,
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
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total, int prev_blocks) {
  if constexpr (swa_mma_reg_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;

    constexpr int KT  = HD / 16;
    constexpr int OT  = HD / 8;
    constexpr int LDH = HD + SWA_MMA_VEC;
    // KEY tile is TP x TL. Mirrors the forward's query tile; see MULTI-AXIS
    // QUERY TILES. TP=1 reproduces the original 1x16 key strip exactly.
    constexpr int TL = SWA_MMA_TILE / TP;
    static_assert(TP >= 1 && SWA_MMA_TILE % TP == 0, "TP must divide 16");

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdkv_reg_smem[];
    char* base = swa_bdkv_reg_smem + (size_t)warp_in_block * swa_mma_bdkv_reg_smem(HD);
    mma_t* Ks  = reinterpret_cast<mma_t*>(base);
    mma_t* Vs  = Ks + SWA_MMA_TILE * LDH;
    mma_t* Qs  = Vs + SWA_MMA_TILE * LDH;
    mma_t* dOs = Qs + SWA_MMA_TILE * LDH;
    // Per-COLUMN softmax state (columns are queries, changing every chunk), held
    // in small shared arrays.
    float* qm = reinterpret_cast<float*>(dOs + SWA_MMA_TILE * LDH);
    float* qil = qm + SWA_MMA_TILE;
    float* qd  = qil + SWA_MMA_TILE;
    int* krows  = reinterpret_cast<int*>(qd + SWA_MMA_TILE);
    int* qrows  = krows + SWA_MMA_TILE;
    int* qcoord = qrows + SWA_MMA_TILE;   // query coord on the last axis
    int* qcprev = qcoord + SWA_MMA_TILE;  // query coord on the second-to-last

    // A known rank gives the neighbour helpers constant loop bounds and array
    // sizes, so ptxas can keep the walk in registers.
    constexpr int STATIC_DIMS = RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 0)))));
    const int last_ax = RANK1 ? 0 : (RANK2 ? 1 : (RANK3 ? 2 : (RANK4 ? 3 : (RANK5 ? 4 : (RANK6 ? 5 : num_spatial_dims - 1)))));
    const int G_last = spatial_dims[last_ax];
    const int G_prev = (num_spatial_dims >= 2) ? spatial_dims[last_ax - 1] : 1;
    // KEY tile is TPxTL, mirroring the forward's query tile with roles swapped:
    // a 4x4 key patch needs a (4+2r)x(4+2r) QUERY box.
    const int tile_in_row = tile_id % tiles_per_row;
    const int row         = tile_id / tiles_per_row;
    const int prev_blk    = (num_spatial_dims >= 2) ? (row % prev_blocks) : 0;
    const int outer_idx   = (num_spatial_dims >= 2) ? (row / prev_blocks) : row;
    const int k_last0 = tile_in_row * TL;
    const int kprev0  = prev_blk * TP;
    // bh_base is the ROW index base, used only for L and D ([batch, heads, seq]).
    // q/k/v/output/grad_* are addressed by stride (see swa_row_base).
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    const float scale      = 1.0f / sqrtf((float)HD);
    const float scale_log2 = scale * 1.4426950408889634f;
    const float LOG2E      = 1.4426950408889634f;

    int key_coords[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
    { int r_ = outer_idx;
      for (int d = last_ax - 2; d >= 0; --d) { key_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      if (last_ax >= 1) key_coords[last_ax - 1] = kprev0;
      key_coords[last_ax] = k_last0; }

    // Linear index of the tile's first key (prev = kprev0, last = 0).
    int k_row_base = 0;
    { int acc = 0;
      for (int d = 0; d <= last_ax; ++d) {
        const int c = (d == last_ax) ? 0
                    : ((d == last_ax - 1) ? kprev0 : key_coords[d]);
        acc = acc * spatial_dims[d] + c;
      }
      k_row_base = acc; }

    if (lane < SWA_MMA_TILE) {
        const int pofs = lane / TL, lofs = lane % TL;
        const int kl = k_last0 + lofs;
        const int kp = kprev0 + pofs;
        krows[lane] = (kl < G_last && kp < G_prev)
                    ? (num_registers + k_row_base + pofs * G_last + kl) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t, INDEX32>(k_ptr, Ks, v_ptr, Vs,
                                   krows, row_base, row_stride, HD, LDH, lane);
    __syncwarp();

    // Tile-resident A fragments: staged once, reused by every query chunk.
    uint32_t k_frag[KT][4], v_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk) {
        const int off = (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16;
        swa_ldmatrix_x4(k_frag[kk], Ks + off);
        swa_ldmatrix_x4(v_frag[kk], Vs + off);
    }

    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};

    float acc_dk[OT][4], acc_dv[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) { acc_dk[o][i] = 0.0f; acc_dv[o][i] = 0.0f; }

    auto chunk = [&](int n_q, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t, INDEX32>(q_ptr, Qs, go_ptr, dOs,
                                       qrows, row_base, row_stride, HD, LDH, lane);
        if (lane < SWA_MMA_TILE) {
            const int qi = qrows[lane];
            if (qi >= 0) {
                acc_t l_m, l_l;
                swa_l_load2(l_ptr, (size_t)(bh_base + (size_t)qi) * 2, l_m, l_l);
                const float m = (float)l_m;
                const float l = (float)l_l;
                qm[lane]  = isfinite(m) ? m * LOG2E : -INFINITY;
                qil[lane] = (l != 0.0f) ? 1.0f / l : 0.0f;
                qd[lane]  = (float)d_ptr[bh_base + (size_t)qi];
            } else { qm[lane] = -INFINITY; qil[lane] = 0.0f; qd[lane] = 0.0f; }
        }
        __syncwarp();

        // S = K @ Q^T and dP = V @ dO^T; both B operands are already col-major.
        float s[2][4], dp[2][4];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) { s[n][i] = 0.0f; dp[n][i] = 0.0f; }
            #pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                const int off = (n * 8 + (lane & 7)) * LDH + kk * 16 + ((lane >> 3) & 1) * 8;
                uint32_t bq[2], bo[2];
                swa_ldmatrix_x2(bq, Qs  + off);
                swa_ldmatrix_x2(bo, dOs + off);
                swa_mma_m16n8k16(s[n],  k_frag[kk], bq, s[n],  (scalar_t*)nullptr);
                swa_mma_m16n8k16(dp[n], v_frag[kk], bo, dp[n], (scalar_t*)nullptr);
            }
        }

        // P and dS, in registers. The state is per COLUMN (query), not per row.
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            // Row r of the key tile is patch cell (r / TL, r % TL).
            const int rr = my_row[h];
            const int kl = k_last0 + (rr % TL);
            const int kp = kprev0 + (rr / TL);
            const bool k_valid = (kl < G_last) && (kp < G_prev);
            #pragma unroll
            for (int n = 0; n < 2; ++n)
                #pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = h * 2 + e;
                    const int col = n * 8 + 2 * t + e;
                    // The query box is dilated on the last axis always, and on
                    // the second-to-last only when PREV_MASK. (`dprev`, not `dp`:
                    // dp is the dP accumulator here.)
                    const int ql = qcoord[col];
                    const int dl = ql - kl;
                    bool in_win = (ql >= 0) && (dl < 0 ? -dl : dl) <= window_size;
                    if constexpr (PREV_MASK) {
                        const int qp = qcprev[col];
                        const int dprev = qp - kp;
                        in_win = in_win && (dprev < 0 ? -dprev : dprev) <= window_size;
                    }
                    const bool keep = k_valid && col < n_q && isfinite(qm[col]) &&
                        (!masked || in_win);
                    if (!keep) { s[n][i] = 0.0f; dp[n][i] = 0.0f; continue; }
                    const float p = exp2f(s[n][i] * scale_log2 - qm[col]) * qil[col];
                    s[n][i]  = p;                                       // P
                    dp[n][i] = p * (dp[n][i] - qd[col]) * scale;         // dS
                }
        }

        // dV += P @ dO and dK += dS @ Q. Both A operands come straight out of
        // the score accumulators as a register pack, no shared round trip.
        uint32_t p_frag[4], ds_frag[4];
        swa_acc_to_a_frag<scalar_t>(p_frag,  s[0],  s[1]);
        swa_acc_to_a_frag<scalar_t>(ds_frag, dp[0], dp[1]);

        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            const int boff = ((lane & 7) + ((lane >> 3) & 1) * 8) * LDH + o * 8;
            uint32_t bo[2], bq[2];
            swa_ldmatrix_x2_trans(bo, dOs + boff);
            swa_ldmatrix_x2_trans(bq, Qs  + boff);
            swa_mma_m16n8k16(acc_dv[o], p_frag,  bo, acc_dv[o], (scalar_t*)nullptr);
            swa_mma_m16n8k16(acc_dk[o], ds_frag, bq, acc_dk[o], (scalar_t*)nullptr);
        }
    };

    // Phase 1: register QUERIES attend every key, so they feed every window
    // key's gradient - the same thing the scalar dkv kernel does.
    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            qrows[lane]  = (lane < n) ? (b0 + lane) : -1;
            qcoord[lane] = -1;
        }
        chunk(n, /*masked=*/false);
    }
    if (num_spatial_dims > 0) {
        int ranges[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))], range_starts[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
        int strides[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))], offsets[RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 8)))))];
        compute_neighbor_ranges<STATIC_DIMS>(key_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        {
            const int lo = max(0, k_last0 - window_size);
            const int hi = min(G_last, k_last0 + TL - 1 + window_size + 1);
            range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        }
        if (num_spatial_dims >= 2) {
            const int lo = max(0, kprev0 - window_size);
            const int hi = min(G_prev, kprev0 + TP - 1 + window_size + 1);
            range_starts[last_ax - 1] = lo; ranges[last_ax - 1] = hi - lo;
        }
        int total = 1;
        const int walk_dims = RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : num_spatial_dims)))));
        for (int d = 0; d < walk_dims; ++d) total *= ranges[d];
        compute_strides<STATIC_DIMS>(spatial_dims, num_spatial_dims, strides);
        int seq_q_idx = walk_begin<STATIC_DIMS>(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int tt = 0; tt < total; ++tt) {
            if (lane == 0) {
                qrows[filled]  = num_registers + seq_q_idx;
                qcoord[filled] = range_starts[last_ax] + off_last;
                // walk_carry maintains offsets[] for every axis except the last.
                qcprev[filled] = (num_spatial_dims >= 2)
                               ? range_starts[last_ax - 1] + offsets[last_ax - 1] : 0;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_q_idx, off_last, range_last,
                               ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) {
                    qrows[j] = -1; qcoord[j] = -1; qcprev[j] = -1;
                }
            chunk(filled, true);
        }
    }

    // grad_k/grad_v: 2 consecutive values per lane, written with store2() as one
    // aligned transaction. Every key belongs to exactly one tile, so these are
    // plain writes, no atomics (deterministic).
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int ki = krows[my_row[h]];
        if (ki < 0) continue;
        const size_t krow = SWA_ROW(row_base, row_stride, ki);
        #pragma unroll
        for (int o = 0; o < OT; ++o) {
            const int d0 = o * 8 + 2 * t;
            if constexpr (STORE2) {
                grad_k_dst.store2(krow + d0, acc_dk[o][h * 2 + 0], acc_dk[o][h * 2 + 1]);
                grad_v_dst.store2(krow + d0, acc_dv[o][h * 2 + 0], acc_dv[o][h * 2 + 1]);
            } else {
                // Two scalar stores (STORE2 == false).
                grad_k_dst.store(krow + d0,     acc_dk[o][h * 2 + 0]);
                grad_k_dst.store(krow + d0 + 1, acc_dk[o][h * 2 + 1]);
                grad_v_dst.store(krow + d0,     acc_dv[o][h * 2 + 0]);
                grad_v_dst.store(krow + d0 + 1, acc_dv[o][h * 2 + 1]);
            }
        }
    }
  }
}

// ---------------------------------------------------------------------------
// Forward (WMMA), the fallback for head_dims the register kernel is not
// instantiated for. One WARP per query tile; blockDim.x == 32 * warps_per_block.
// Shared memory per warp (see swa_mma_fwd_smem): Qs/Ks/Vs half tiles, Ss scores,
// Os output accumulator, ms/ls/as softmax state, and the chunk's key indices.
// The accumulator lives in shared because WMMA's fragment layout is opaque and
// the online softmax rescales per ROW between chunks.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void forward_kernel_mma(
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    scalar_t* __restrict__ output_ptr,
    typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total) {
  if constexpr (swa_mma_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;
    namespace wm = nvcuda::wmma;

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;

    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    // Shared memory is carved per warp, by the same function the launcher sizes
    // the allocation with.
    extern __shared__ char swa_mma_smem[];
    const int ldh = SWA_MMA_LDH(head_dim);   // padded stride of the half tiles
    char* base = swa_mma_smem + (size_t)warp_in_block * swa_mma_fwd_smem(head_dim);
    mma_t* Qs = reinterpret_cast<mma_t*>(base);
    mma_t* Ks = Qs + SWA_MMA_TILE * ldh;
    mma_t* Vs = Ks + SWA_MMA_TILE * ldh;
    float* Ss = reinterpret_cast<float*>(Vs + SWA_MMA_TILE * ldh);
    float* Os = Ss + SWA_MMA_TILE * SWA_MMA_LDS;
    float* ms = Os + SWA_MMA_TILE * head_dim;
    float* ls = ms + SWA_MMA_TILE;
    float* as = ls + SWA_MMA_TILE;   // per-row softmax rescale factor
    // [qrows 16][krows 16][kcoord 16]. All three are warp-uniform and indexed by
    // a runtime row, so they live in shared (a per-thread int[16] would go to
    // local memory).
    int* qrows  = reinterpret_cast<int*>(as + SWA_MMA_TILE);
    int* krows  = qrows + SWA_MMA_TILE;
    int* kcoord = krows + SWA_MMA_TILE;

    // ---- decode the tile: tile_id -> (row over all axes but the last,
    // 16-query slab on the last axis) ----
    const int last_ax = num_spatial_dims - 1;
    const int G_last = spatial_dims[last_ax];
    const int row = tile_id / tiles_per_row;
    const int tile_in_row = tile_id % tiles_per_row;
    const int q_last0 = tile_in_row * SWA_MMA_TILE;
    // bh_base is the ROW index base, used only for L and D ([batch, heads, seq]).
    // q/k/v/output/grad_* are addressed by stride (see swa_row_base).
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);

    int query_coords[8];
    {
        // Coordinates of the tile's first query: `row` decoded over the outer
        // axes, last axis = q_last0.
        int r_ = row;
        for (int d = last_ax - 1; d >= 0; --d) {
            query_coords[d] = r_ % spatial_dims[d];
            r_ /= spatial_dims[d];
        }
        query_coords[last_ax] = q_last0;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);

    // ---- load Q, init accumulators --------------------------------------
    if (lane < SWA_MMA_TILE) {
        const int q_last = q_last0 + lane;
        qrows[lane] = (q_last < G_last) ? (num_registers + row * G_last + q_last) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, nullptr, nullptr,
                                   qrows, row_base, row_stride, head_dim, ldh, lane);
    for (int i = lane; i < SWA_MMA_TILE * head_dim; i += 32) Os[i] = 0.0f;
    if (lane < SWA_MMA_TILE) { ms[lane] = -INFINITY; ls[lane] = 0.0f; }
    __syncwarp();

    wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> a_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::col_major> b_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::row_major> v_frag;
    wm::fragment<wm::accumulator, 16, 16, 16, float> c_frag;

    // One chunk of up to 16 keys. krows[] holds their sequence indices (-1 =>
    // padding row, zero-filled and masked everywhere), kcoord[] their last-axis
    // coordinates. Both are SHARED and warp-uniform (see the staging rules above).
    auto process_chunk = [&](int n_keys, bool masked) {
        __syncwarp();   // krows/kcoord were written by lane 0 in the walk
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       krows, row_base, row_stride, head_dim, ldh, lane);
        __syncwarp();

        // S = Q @ K^T. K is stored row-major as [key][d] with ld = ldh, which is
        // exactly K^T in column-major with the same ld.
        wm::fill_fragment(c_frag, 0.0f);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::load_matrix_sync(a_frag, Qs + d0, ldh);
            wm::load_matrix_sync(b_frag, Ks + d0, ldh);
            wm::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wm::store_matrix_sync(Ss, c_frag, SWA_MMA_LDS, wm::mem_row_major);
        __syncwarp();

        // Mask + online softmax, one row per lane (16 rows, 32 lanes).
        if (lane < SWA_MMA_TILE) {
            const int q_last = q_last0 + lane;
            const bool q_valid = (q_last < G_last);
            float rowmax = -INFINITY;
            for (int j = 0; j < SWA_MMA_TILE; ++j) {
                float s = Ss[lane * SWA_MMA_LDS + j];
                const int kl = kcoord[j];
                const int dlast = q_last - kl;
                const bool keep = q_valid && j < n_keys &&
                    (!masked || (kl >= 0 &&
                                 (dlast < 0 ? -dlast : dlast) <= window_size));
                s = keep ? s * scale : -INFINITY;
                Ss[lane * SWA_MMA_LDS + j] = s;
                rowmax = fmaxf(rowmax, s);
            }
            const float m_old = ms[lane];
            const float m_new = fmaxf(m_old, rowmax);
            // All-masked chunk: leave the state untouched rather than
            // multiplying the accumulator by exp(-inf - -inf) = NaN.
            float alpha = 1.0f, rowsum = 0.0f;
            if (isfinite(m_new)) {
                alpha = isfinite(m_old) ? __expf(m_old - m_new) : 0.0f;
                for (int j = 0; j < SWA_MMA_TILE; ++j) {
                    const float s = Ss[lane * SWA_MMA_LDS + j];
                    const float p = isfinite(s) ? __expf(s - m_new) : 0.0f;
                    Ss[lane * SWA_MMA_LDS + j] = p;
                    rowsum += p;
                }
                ms[lane] = m_new;
                ls[lane] = ls[lane] * alpha + rowsum;
            } else {
                for (int j = 0; j < SWA_MMA_TILE; ++j) Ss[lane * SWA_MMA_LDS + j] = 0.0f;
            }
            as[lane] = alpha;
        }
        __syncwarp();
        // Rescale with ALL 32 lanes striding the row, not inside the `lane < 16`
        // branch above.
        swa_mma_rescale_rows(Os, as, head_dim, lane);
        __syncwarp();

        // P is now in Ss as fp32 probabilities; narrow it for the second GEMM.
        // Reuse Ks as scratch (its contents are dead once S is computed).
        // Ps is DENSE (ld 16): it is only read by load_matrix_sync.
        mma_t* Ps = Ks;
        for (int i = lane; i < SWA_MMA_TILE * SWA_MMA_TILE; i += 32)
            Ps[i] = swa_mma_cvt(Ss[(i / SWA_MMA_TILE) * SWA_MMA_LDS + (i % SWA_MMA_TILE)],
                                (mma_t*)nullptr);
        __syncwarp();

        // O += P @ V, one 16-wide column tile of V at a time.
        wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> p_frag;
        wm::load_matrix_sync(p_frag, Ps, SWA_MMA_TILE);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::fill_fragment(c_frag, 0.0f);
            wm::load_matrix_sync(v_frag, Vs + d0, ldh);
            wm::mma_sync(c_frag, p_frag, v_frag, c_frag);
            wm::store_matrix_sync(Ss, c_frag, SWA_MMA_LDS, wm::mem_row_major);
            __syncwarp();
            for (int i = lane; i < SWA_MMA_TILE * 16; i += 32)
                Os[(i / 16) * head_dim + d0 + (i % 16)] += Ss[(i / 16) * SWA_MMA_LDS + (i % 16)];
            __syncwarp();
        }
    };

    // ---- phase 1: register keys (every query attends every register) -----
    for (int base_r = 0; base_r < num_registers; base_r += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - base_r);
        if (lane < SWA_MMA_TILE) {
            krows[lane]  = (lane < n) ? (base_r + lane) : -1;
            kcoord[lane] = -1;
        }
        process_chunk(n, /*masked=*/false);
    }

    // ---- phase 2: the window union box -----------------------------------
    if (num_spatial_dims > 0) {
        int ranges[8], range_starts[8], strides[8], offsets[8];
        compute_neighbor_ranges(query_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        // Widen only the LAST axis to cover the tile; that is what makes the
        // mask 1-D.
        {
            const int lo = max(0, q_last0 - window_size);
            const int hi = min(G_last, q_last0 + SWA_MMA_TILE - 1 + window_size + 1);
            range_starts[last_ax] = lo;
            ranges[last_ax] = hi - lo;
        }
        int total = 1;
        for (int d = 0; d < num_spatial_dims; ++d) total *= ranges[d];

        compute_strides(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0;
        const int range_last = ranges[last_ax];

        int filled = 0;
        for (int t = 0; t < total; ++t) {
            // Every lane runs the walk (uniform, no divergence); one lane
            // publishes to shared so the staging loop needs no local array.
            if (lane == 0) {
                krows[filled]  = num_registers + seq_key_idx;
                kcoord[filled] = range_starts[last_ax] + off_last;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) {
                process_chunk(filled, /*masked=*/true);
                filled = 0;
            }
            SWA_WALK_NEXT(seq_key_idx, off_last, range_last,
                          ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) { krows[j] = -1; kcoord[j] = -1; }
            process_chunk(filled, /*masked=*/true);
        }
    }

    // ---- write out --------------------------------------------------------
    // Zero denominator or non-finite max -> zeros, not NaN (folded into the
    // per-row reciprocal so the writeback stays branch-free).
    if (lane < SWA_MMA_TILE) {
        const float l_i = ls[lane];
        const bool degenerate = (l_i == 0.0f) || !isfinite(ms[lane]);
        as[lane] = degenerate ? 0.0f : 1.0f / l_i;
    }
    __syncwarp();
    swa_mma_writeback<scalar_t>(Os, output_ptr, qrows, as, row_base, row_stride, head_dim, lane);
    if (lane < SWA_MMA_TILE && qrows[lane] >= 0) {
        acc_t* lp = l_ptr + (bh_base + (size_t)qrows[lane]) * 2;
        swa_l_store2(lp, (size_t)0, (acc_t)ms[lane], (acc_t)ls[lane]);
    }
  }
}

// ---------------------------------------------------------------------------
// Backward, dQ (WMMA). Same tiling as the forward. Per key chunk:
//     S  = Q  @ K^T        -> P = exp(S*scale - m) / l
//     dP = dO @ V^T
//     dQ += dS @ K         where dS = P * (dP - D) * scale
// P is recomputed from L rather than stored.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void backward_dq_kernel_mma(
    const scalar_t* __restrict__ go_ptr,
    const scalar_t* __restrict__ q_ptr, const scalar_t* __restrict__ k_ptr,
    const scalar_t* __restrict__ v_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ l_ptr,
    const typename swa_acc<scalar_t>::type* __restrict__ d_ptr,
    scalar_t* __restrict__ grad_q_ptr,
    int batch_size, int heads, int seq_len, int head_dim,
    int head_stride, int row_stride,
    int num_registers, int window_size,
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total) {
  if constexpr (swa_mma_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    namespace wm = nvcuda::wmma;

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdq_smem[];
    const int ldh = SWA_MMA_LDH(head_dim);
    char* base = swa_bdq_smem + (size_t)warp_in_block * swa_mma_bdq_smem(head_dim);
    mma_t* Qs  = reinterpret_cast<mma_t*>(base);
    mma_t* dOs = Qs + SWA_MMA_TILE * ldh;
    mma_t* Ks  = dOs + SWA_MMA_TILE * ldh;
    mma_t* Vs  = Ks + SWA_MMA_TILE * ldh;
    float* Ss  = reinterpret_cast<float*>(Vs + SWA_MMA_TILE * ldh);
    float* Ts  = Ss + SWA_MMA_TILE * SWA_MMA_LDS;
    float* dQs = Ts + SWA_MMA_TILE * SWA_MMA_LDS;
    float* mS  = dQs + SWA_MMA_TILE * head_dim;
    float* lS  = mS + SWA_MMA_TILE;
    float* dS_ = lS + SWA_MMA_TILE;
    int* qrows  = reinterpret_cast<int*>(dS_ + SWA_MMA_TILE);
    int* krows  = qrows + SWA_MMA_TILE;
    int* kcoord = krows + SWA_MMA_TILE;

    const int last_ax = num_spatial_dims - 1;
    const int G_last = spatial_dims[last_ax];
    const int row = tile_id / tiles_per_row;
    const int tile_in_row = tile_id % tiles_per_row;
    const int q_last0 = tile_in_row * SWA_MMA_TILE;
    const float scale = 1.0f / sqrtf((float)head_dim);
    // bh_base is the ROW index base, used only for L and D ([batch, heads, seq]).
    // q/k/v/output/grad_* are addressed by stride (see swa_row_base).
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);

    int query_coords[8];
    { int r_ = row;
      for (int d = last_ax - 1; d >= 0; --d) { query_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      query_coords[last_ax] = q_last0; }

    if (lane < SWA_MMA_TILE) {
        const int q_last = q_last0 + lane;
        qrows[lane] = (q_last < G_last) ? (num_registers + row * G_last + q_last) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, go_ptr, dOs,
                                   qrows, row_base, row_stride, head_dim, ldh, lane);
    for (int i = lane; i < SWA_MMA_TILE * head_dim; i += 32) dQs[i] = 0.0f;
    if (lane < SWA_MMA_TILE) {
        const int qi = qrows[lane];
        if (qi >= 0) {
            typename swa_acc<scalar_t>::type l_m, l_l;
            swa_l_load2(l_ptr, (size_t)(bh_base + (size_t)qi) * 2, l_m, l_l);
            mS[lane] = (float)l_m;
            lS[lane] = (float)l_l;
            dS_[lane] = (float)d_ptr[bh_base + (size_t)qi];
        } else { mS[lane] = -INFINITY; lS[lane] = 1.0f; dS_[lane] = 0.0f; }
    }
    __syncwarp();

    wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> a_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::col_major> bt_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::row_major> b_frag;
    wm::fragment<wm::accumulator, 16, 16, 16, float> c_frag;

    auto chunk = [&](int n_keys, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       krows, row_base, row_stride, head_dim, ldh, lane);
        __syncwarp();

        wm::fill_fragment(c_frag, 0.0f);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::load_matrix_sync(a_frag, Qs + d0, ldh);
            wm::load_matrix_sync(bt_frag, Ks + d0, ldh);
            wm::mma_sync(c_frag, a_frag, bt_frag, c_frag);
        }
        wm::store_matrix_sync(Ss, c_frag, SWA_MMA_LDS, wm::mem_row_major);
        wm::fill_fragment(c_frag, 0.0f);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::load_matrix_sync(a_frag, dOs + d0, ldh);
            wm::load_matrix_sync(bt_frag, Vs + d0, ldh);
            wm::mma_sync(c_frag, a_frag, bt_frag, c_frag);
        }
        wm::store_matrix_sync(Ts, c_frag, SWA_MMA_LDS, wm::mem_row_major);
        __syncwarp();

        if (lane < SWA_MMA_TILE) {
            const int q_last = q_last0 + lane;
            const bool q_valid = (q_last < G_last) && isfinite(mS[lane]);
            const float inv_l = (lS[lane] != 0.0f) ? 1.0f / lS[lane] : 0.0f;
            for (int j = 0; j < SWA_MMA_TILE; ++j) {
                const int kl = kcoord[j];
                const int dl = q_last - kl;
                const bool keep = q_valid && j < n_keys &&
                    (!masked || (kl >= 0 && (dl < 0 ? -dl : dl) <= window_size));
                if (!keep) { Ss[lane * SWA_MMA_LDS + j] = 0.0f; continue; }
                const float p = __expf(Ss[lane * SWA_MMA_LDS + j] * scale - mS[lane]) * inv_l;
                Ss[lane * SWA_MMA_LDS + j] = p * (Ts[lane * SWA_MMA_LDS + j] - dS_[lane]) * scale;
            }
        }
        __syncwarp();

        // dQ += dS @ K. Reuse Ts's storage for the narrowed dS.
        mma_t* dSs = reinterpret_cast<mma_t*>(Ts);   // dense ld 16, as in the forward
        for (int i = lane; i < SWA_MMA_TILE * SWA_MMA_TILE; i += 32)
            dSs[i] = swa_mma_cvt(Ss[(i / SWA_MMA_TILE) * SWA_MMA_LDS + (i % SWA_MMA_TILE)],
                                 (mma_t*)nullptr);
        __syncwarp();
        wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> ds_frag;
        wm::load_matrix_sync(ds_frag, dSs, SWA_MMA_TILE);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::fill_fragment(c_frag, 0.0f);
            wm::load_matrix_sync(b_frag, Ks + d0, ldh);
            wm::mma_sync(c_frag, ds_frag, b_frag, c_frag);
            wm::store_matrix_sync(Ss, c_frag, SWA_MMA_LDS, wm::mem_row_major);
            __syncwarp();
            for (int i = lane; i < SWA_MMA_TILE * 16; i += 32)
                dQs[(i / 16) * head_dim + d0 + (i % 16)] += Ss[(i / 16) * SWA_MMA_LDS + (i % 16)];
            __syncwarp();
        }
    };

    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            krows[lane]  = (lane < n) ? (b0 + lane) : -1;
            kcoord[lane] = -1;
        }
        chunk(n, false);
    }
    if (num_spatial_dims > 0) {
        int ranges[8], range_starts[8], strides[8], offsets[8];
        compute_neighbor_ranges(query_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        const int lo = max(0, q_last0 - window_size);
        const int hi = min(G_last, q_last0 + SWA_MMA_TILE - 1 + window_size + 1);
        range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        int total = 1; for (int d = 0; d < num_spatial_dims; ++d) total *= ranges[d];
        compute_strides(spatial_dims, num_spatial_dims, strides);
        int seq_key_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int t = 0; t < total; ++t) {
            if (lane == 0) {
                krows[filled]  = num_registers + seq_key_idx;
                kcoord[filled] = range_starts[last_ax] + off_last;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT(seq_key_idx, off_last, range_last, ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) { krows[j] = -1; kcoord[j] = -1; }
            chunk(filled, true);
        }
    }

    swa_mma_writeback<scalar_t>(dQs, grad_q_ptr, qrows, nullptr, row_base, row_stride, head_dim, lane);
  }
}

// ---------------------------------------------------------------------------
// Backward, dK/dV (WMMA). KEY-parallel via the window symmetry; 16 keys along the
// last axis, so the mask is again |q_last - k_last| <= r. Per query chunk:
//     S  = K @ Q^T   -> P = exp(S*scale - m[q]) / l[q]
//     dV += P  @ dO
//     dP = V @ dO^T
//     dK += dS @ Q   where dS = P * (dP - D[q]) * scale
// Every key is owned by exactly one tile: plain stores, no atomics.
// ---------------------------------------------------------------------------
template <typename scalar_t>
__global__ void backward_dkv_kernel_mma(
    const scalar_t* __restrict__ go_ptr,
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
    const int* __restrict__ spatial_dims, int num_spatial_dims,
    int tiles_per_row, int num_tiles_total) {
  if constexpr (swa_mma_ok<scalar_t>::value) {
    using mma_t = typename swa_mma_type<scalar_t>::type;
    using acc_t = typename swa_acc<scalar_t>::type;
    namespace wm = nvcuda::wmma;

    const int warp_in_block = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int warps_per_block = blockDim.x / 32;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int bh = global_warp / num_tiles_total;
    const int tile_id = global_warp % num_tiles_total;
    if (bh >= batch_size * heads) return;

    extern __shared__ char swa_bdkv_smem[];
    // Ss (P) and Ts (dS) both stay live across the two GEMMs, so each gets its
    // own scratch.
    const int ldh = SWA_MMA_LDH(head_dim);
    char* base = swa_bdkv_smem + (size_t)warp_in_block * swa_mma_bdkv_smem(head_dim);
    mma_t* Ks  = reinterpret_cast<mma_t*>(base);
    mma_t* Vs  = Ks + SWA_MMA_TILE * ldh;
    mma_t* Qs  = Vs + SWA_MMA_TILE * ldh;
    mma_t* dOs = Qs + SWA_MMA_TILE * ldh;
    mma_t* PS  = dOs + SWA_MMA_TILE * ldh;                       // dense, ld 16
    float* Ss  = reinterpret_cast<float*>(PS + SWA_MMA_TILE * SWA_MMA_TILE);
    float* Ts  = Ss + SWA_MMA_TILE * SWA_MMA_LDS;
    float* RS  = Ts + SWA_MMA_TILE * SWA_MMA_LDS;
    float* dKs = RS + SWA_MMA_TILE * SWA_MMA_LDS;
    float* dVs = dKs + SWA_MMA_TILE * head_dim;
    float* mS  = dVs + SWA_MMA_TILE * head_dim;
    float* lS  = mS + SWA_MMA_TILE;
    float* dS_ = lS + SWA_MMA_TILE;
    int* krows  = reinterpret_cast<int*>(dS_ + SWA_MMA_TILE);
    int* qrows  = krows + SWA_MMA_TILE;
    int* qcoord = qrows + SWA_MMA_TILE;

    const int last_ax = num_spatial_dims - 1;
    const int G_last = spatial_dims[last_ax];
    const int row = tile_id / tiles_per_row;
    const int tile_in_row = tile_id % tiles_per_row;
    const int k_last0 = tile_in_row * SWA_MMA_TILE;
    const float scale = 1.0f / sqrtf((float)head_dim);
    // bh_base is the ROW index base, used only for L and D ([batch, heads, seq]).
    // q/k/v/output/grad_* are addressed by stride (see swa_row_base).
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);

    int key_coords[8];
    { int r_ = row;
      for (int d = last_ax - 1; d >= 0; --d) { key_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      key_coords[last_ax] = k_last0; }

    if (lane < SWA_MMA_TILE) {
        const int kl = k_last0 + lane;
        krows[lane] = (kl < G_last) ? (num_registers + row * G_last + kl) : -1;
    }
    __syncwarp();
    swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                   krows, row_base, row_stride, head_dim, ldh, lane);
    for (int i = lane; i < SWA_MMA_TILE * head_dim; i += 32) { dKs[i] = 0.0f; dVs[i] = 0.0f; }
    __syncwarp();

    wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> a_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::col_major> bt_frag;
    wm::fragment<wm::matrix_b, 16, 16, 16, mma_t, wm::row_major> b_frag;
    wm::fragment<wm::accumulator, 16, 16, 16, float> c_frag;

    auto chunk = [&](int n_q, bool masked) {
        __syncwarp();
        swa_mma_stage<scalar_t, mma_t>(q_ptr, Qs, go_ptr, dOs,
                                       qrows, row_base, row_stride, head_dim, ldh, lane);
        if (lane < SWA_MMA_TILE) {
            const int qi = qrows[lane];
            if (qi >= 0) {
                const size_t b = bh_base + (size_t)qi;
                acc_t l_m, l_l;
                swa_l_load2(l_ptr, b * 2, l_m, l_l);
                mS[lane] = (float)l_m;
                lS[lane] = (float)l_l;
                dS_[lane] = (float)d_ptr[b];
            } else { mS[lane] = -INFINITY; lS[lane] = 1.0f; dS_[lane] = 0.0f; }
        }
        __syncwarp();

        wm::fill_fragment(c_frag, 0.0f);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::load_matrix_sync(a_frag, Ks + d0, ldh);
            wm::load_matrix_sync(bt_frag, Qs + d0, ldh);
            wm::mma_sync(c_frag, a_frag, bt_frag, c_frag);
        }
        wm::store_matrix_sync(Ss, c_frag, SWA_MMA_LDS, wm::mem_row_major);
        wm::fill_fragment(c_frag, 0.0f);
        for (int d0 = 0; d0 < head_dim; d0 += 16) {
            wm::load_matrix_sync(a_frag, Vs + d0, ldh);
            wm::load_matrix_sync(bt_frag, dOs + d0, ldh);
            wm::mma_sync(c_frag, a_frag, bt_frag, c_frag);
        }
        wm::store_matrix_sync(Ts, c_frag, SWA_MMA_LDS, wm::mem_row_major);
        __syncwarp();

        // Rows are KEYS here, columns are QUERIES: the softmax state is indexed
        // by the column, not the row.
        if (lane < SWA_MMA_TILE) {
            const int kl = k_last0 + lane;
            const bool k_valid = (kl < G_last);
            for (int j = 0; j < SWA_MMA_TILE; ++j) {
                const int ql = qcoord[j];
                const int dl = ql - kl;
                const bool keep = k_valid && j < n_q && isfinite(mS[j]) &&
                    (!masked || (ql >= 0 && (dl < 0 ? -dl : dl) <= window_size));
                if (!keep) { Ss[lane * SWA_MMA_LDS + j] = 0.0f; Ts[lane * SWA_MMA_LDS + j] = 0.0f; continue; }
                const float inv_l = (lS[j] != 0.0f) ? 1.0f / lS[j] : 0.0f;
                const float p = __expf(Ss[lane * SWA_MMA_LDS + j] * scale - mS[j]) * inv_l;
                Ss[lane * SWA_MMA_LDS + j] = p;                                  // P
                Ts[lane * SWA_MMA_LDS + j] = p * (Ts[lane * SWA_MMA_LDS + j] - dS_[j]) * scale;  // dS
            }
        }
        __syncwarp();

        // dV += P @ dO, then dK += dS @ Q. Narrow both into the halves of a
        // scratch that is not otherwise live.
        for (int pass = 0; pass < 2; ++pass) {
            const float* src = (pass == 0) ? Ss : Ts;   // P, then dS
            float* dst       = (pass == 0) ? dVs : dKs;
            const mma_t* rhs = (pass == 0) ? dOs : Qs;
            for (int i = lane; i < SWA_MMA_TILE * SWA_MMA_TILE; i += 32)
                PS[i] = swa_mma_cvt(src[(i / SWA_MMA_TILE) * SWA_MMA_LDS + (i % SWA_MMA_TILE)],
                                    (mma_t*)nullptr);
            __syncwarp();
            wm::fragment<wm::matrix_a, 16, 16, 16, mma_t, wm::row_major> m_frag;
            wm::load_matrix_sync(m_frag, PS, SWA_MMA_TILE);
            for (int d0 = 0; d0 < head_dim; d0 += 16) {
                wm::fill_fragment(c_frag, 0.0f);
                wm::load_matrix_sync(b_frag, rhs + d0, ldh);
                wm::mma_sync(c_frag, m_frag, b_frag, c_frag);
                wm::store_matrix_sync(RS, c_frag, SWA_MMA_LDS, wm::mem_row_major);
                __syncwarp();
                for (int i = lane; i < SWA_MMA_TILE * 16; i += 32)
                    dst[(i / 16) * head_dim + d0 + (i % 16)] += RS[(i / 16) * SWA_MMA_LDS + (i % 16)];
                __syncwarp();
            }
        }
    };

    // Phase 1: register QUERIES attend every key, so they contribute to every
    // window key's gradient. The scalar dkv kernel does the same.
    for (int b0 = 0; b0 < num_registers; b0 += SWA_MMA_TILE) {
        const int n = min(SWA_MMA_TILE, num_registers - b0);
        if (lane < SWA_MMA_TILE) {
            qrows[lane]  = (lane < n) ? (b0 + lane) : -1;
            qcoord[lane] = -1;
        }
        chunk(n, false);
    }
    // Phase 2: spatial queries whose window contains this key tile.
    if (num_spatial_dims > 0) {
        int ranges[8], range_starts[8], strides[8], offsets[8];
        compute_neighbor_ranges(key_coords, spatial_dims, num_spatial_dims,
                                window_size, ranges, range_starts);
        const int lo = max(0, k_last0 - window_size);
        const int hi = min(G_last, k_last0 + SWA_MMA_TILE - 1 + window_size + 1);
        range_starts[last_ax] = lo; ranges[last_ax] = hi - lo;
        int total = 1; for (int d = 0; d < num_spatial_dims; ++d) total *= ranges[d];
        compute_strides(spatial_dims, num_spatial_dims, strides);
        int seq_q_idx = walk_begin(range_starts, strides, num_spatial_dims, offsets);
        int off_last = 0; const int range_last = ranges[last_ax];
        int filled = 0;
        for (int t = 0; t < total; ++t) {
            if (lane == 0) {
                qrows[filled]  = num_registers + seq_q_idx;
                qcoord[filled] = range_starts[last_ax] + off_last;
            }
            ++filled;
            if (filled == SWA_MMA_TILE) { chunk(filled, true); filled = 0; }
            SWA_WALK_NEXT(seq_q_idx, off_last, range_last, ranges, strides, offsets, num_spatial_dims);
        }
        if (filled > 0) {
            if (lane == 0)
                for (int j = filled; j < SWA_MMA_TILE; ++j) { qrows[j] = -1; qcoord[j] = -1; }
            chunk(filled, true);
        }
    }

    // grad_k/grad_v are acc_t (fp32), so this is a plain coalesced 4-byte store
    // per lane rather than the vectorised half path swa_mma_writeback uses.
    #pragma unroll 1
    for (int r = 0; r < SWA_MMA_TILE; ++r) {
        const int ki = krows[r];
        if (ki < 0) continue;
        const size_t krow = SWA_ROW(row_base, row_stride, ki);
        for (int d = lane; d < head_dim; d += 32) {
            grad_k_dst.store(krow + d, dKs[r * head_dim + d]);
            grad_v_dst.store(krow + d, dVs[r * head_dim + d]);
        }
    }
  }
}
