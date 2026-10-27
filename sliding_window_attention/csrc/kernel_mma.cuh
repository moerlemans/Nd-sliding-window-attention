// ============================================================================
// Tensor-core (WMMA) windowed attention — N-dimensional.
//
// The one idea that makes this rank-agnostic:
//
//   A query tile is 16 CONSECUTIVE queries along the LAST spatial axis.
//
// Those 16 queries share their coordinates on every other axis, so their
// windows on those axes are identical intervals. Only the last axis differs.
// Two consequences, both independent of rank:
//
//   * the union of their key sets is the shared box dilated by 2r on ONE axis,
//     so the tile waste is (16 + 2r) / (2r + 1) at every rank;
//   * the per-(query,key) mask collapses to |q_last - k_last| <= r, a single
//     1-D comparison, so no rank-dependent code appears in the inner loop.
//
// Key enumeration reuses compute_neighbor_ranges / walk_begin / SWA_WALK_NEXT
// unchanged, with only the last axis's range widened. kernel.cu warns that a
// second neighbour-set implementation is a second place for forward and
// backward to disagree; this deliberately does not create one.
//
// WMMA rather than raw mma.sync PTX: the fragment layouts are then the
// compiler's problem, not ours. The cost is a little flexibility we do not yet
// need. NOTE: that cost is now known to be large - see "What still costs" at
// the bottom of this header.
//
// ---------------------------------------------------------------------------
// STAGING DISCIPLINE (added after the fa10c45 A6000 regression)
//
// The first version of these kernels moved global -> shared with
//
//     for (int i = lane; i < 16 * head_dim; i += 32) {
//         const int row = i / head_dim, d = i % head_dim;   // <-- runtime div
//         Ks[i] = cvt(k_ptr[(bh * seq_len + k_idx[row]) * head_dim + d]);
//     }
//
// which measured ~45 SASS instructions per lane to move FOUR BYTES. Three
// separate mistakes, all of them fixed below and all of them worth naming so
// they are not reintroduced:
//
//   1. `head_dim` is a runtime kernel argument, so `i / head_dim` and
//      `i % head_dim` each compiled to a magic-number reciprocal sequence
//      (I2F.RP / MUFU.RCP / IMAD.HI.U32 / fixups) - ~17 instructions per
//      iteration, executed 32 times per chunk per lane. swa_mma_tile_iter
//      below walks (row, col) as a strength-reduced odometer instead: one
//      division at setup, three integer ops per step, any head_dim.
//
//   2. `k_idx` was a per-thread `int[16]` indexed by a runtime row, so ptxas
//      put it in LOCAL memory (measured: STACK:288 vs the scalar kernel's 128)
//      and every staged element paid an LDL *in the dependency chain ahead of
//      its LDG*. The chunk's key indices are warp-uniform, so they now live in
//      a 64-byte shared array per warp.
//
//   3. Elements were moved one at a time: LDG.E.U16 / STS.U16, i.e. 2 bytes per
//      instruction, where the scalar kernel has always used SWA_VEC_LD. Staging
//      now moves SWA_MMA_VEC elements (16 bytes) per instruction.
//
// Together those turn the staging loop from ~45 instructions per 4 bytes into
// ~10 per 16 bytes.
// ---------------------------------------------------------------------------

#pragma once

#include <mma.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "kernel_mma_ptx.cuh"

// The kernel template must be DECLARED in every pass, or the launch site fails
// to compile - but wmma::fragment is a device-only type, and bf16 fragments
// additionally need sm_80 while fp16 needs only sm_70. So the BODY is wrapped in
// `if constexpr (swa_mma_ok<scalar_t>::value)`, which discards it (rather than
// merely making it unreachable) in the host pass, on pre-sm_70 devices, and for
// bf16 on sm_70-sm_75. The host dispatcher gates on the device's real
// capability, so a discarded body is never launched.
// Defined (guarded) in kernel_mma_ptx.cuh, which this file includes above, so
// that the PTX primitives cannot silently see SWA_ARCH == 0 through an include
// ordering accident. Re-stated here only for readers; the guard is what matters.
#if !defined(SWA_ARCH)
#  error "SWA_ARCH must come from kernel_mma_ptx.cuh - check the include order"
#endif

template <typename T> struct swa_mma_ok {
    static constexpr bool value =
        (std::is_same<T, c10::Half>::value     && SWA_ARCH >= 700) ||
        (std::is_same<T, c10::BFloat16>::value && SWA_ARCH >= 800);
};

#define SWA_MMA_TILE 16   // queries per tile, and keys per chunk (WMMA M=N=K=16)

// Elements moved per staging instruction. 8 x 16 bits = 16 B, the widest load
// the hardware has. head_dim % 16 == 0 is enforced by swa_mma_head_dim_ok, so
// head_dim is always a multiple of SWA_MMA_VEC and every row of a staged tile
// starts on a 16-byte boundary.
#define SWA_MMA_VEC 8

// ---------------------------------------------------------------------------
// SHARED-MEMORY ROW STRIDES. Deliberately NOT head_dim / 16.
//
// A [16 x head_dim] half tile stored at ld = head_dim has a row stride of
// head_dim * 2 bytes, which for every head_dim we accept (a multiple of 16) is
// a multiple of 32 bytes - and at head_dim = 64 it is exactly 128 B, the full
// width of shared memory. So EVERY row of the tile starts on bank 0. ldmatrix
// takes one row address per lane, so each load_matrix_sync below serialised
// ~8 ways against the banks.
//
// Padding the stride by SWA_MMA_VEC elements (16 B) spreads the 16 rows over 8
// banks instead of 1, and keeps each row 16-byte aligned - which ldmatrix
// requires, and which wmma::load_matrix_sync separately requires by demanding
// ldm be a multiple of 16 B / sizeof(element) = 8 for 16-bit types.
//
// FlashAttention-2 solves the identical problem by composing Swizzle<3,3,3>
// onto its shared layout atom (the CUTLASS comment there names the same
// failure: "thread 0-7 write to the first page and thread 8-15 to the second
// page, to the same banks"). Padding is the cheaper equivalent when the layout
// is a plain array we index ourselves rather than a cute::Layout.
#define SWA_MMA_LDH(hd) ((hd) + SWA_MMA_VEC)

// Same story one size down, for the 16x16 fp32 score scratch. At ld = 16 the
// row stride is 64 B, so the softmax loop's Ss[lane * ld + j] puts 16 lanes on
// 2 banks - an 8-way conflict on the hottest serial loop in the kernel. ld = 20
// spreads them over 8 banks (2-way) and stays a multiple of 4, which
// wmma::store_matrix_sync requires for an fp32 accumulator.
#define SWA_MMA_LDS 20

// c10 scalar type -> the type WMMA wants.
// Primary template maps to __half so that a stray instantiation still PARSES.
// It is never launched: swa_use_mma() rejects every dtype but fp16/bf16, and
// the dispatcher guards the launch with `if constexpr` besides.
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
// launcher (to size the allocation). These used to be two hand-kept copies of
// the same arithmetic in two files; they must agree exactly or the kernel reads
// another warp's scratch, which is a silent wrong-answer bug rather than a
// crash. head_dim % 16 == 0 keeps every term a multiple of 16 bytes, so the
// per-warp slabs stay aligned for the 16-byte staging bundles.
// ---------------------------------------------------------------------------
// Three int[16] per warp: the tile's own row indices, the chunk's row indices,
// and the chunk's last-axis coordinates.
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
// visited SWA_MMA_VEC elements at a time by a whole warp.
//
// Flat slot t maps to row = t / vpr, col = t % vpr with vpr = head_dim / VEC.
// Advancing by 32 slots is a CONSTANT (row, col) delta, so the division happens
// once in the constructor and never in the loop. See mistake (1) above.
// ---------------------------------------------------------------------------
struct swa_mma_tile_iter {
    int row, col;
    int vpr, d_row, d_col;

    // `tid`/`nthreads` rather than a hardwired lane/32, so the same walk serves
    // a single warp staging its own tile AND a whole block cooperating on one
    // shared tile. The advance is a constant (row, col) delta either way.
    int nrows;

    // `nrows` defaults to SWA_MMA_TILE so every existing caller is unchanged.
    // The register forward passes KC for its KEY box, which is decoupled from
    // the 16-query tile - see SWA_MMA_KEYS.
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
// negative entry zero-fills that row (padding lanes of a short chunk, and
// queries past the end of the last axis). Pass b_src == nullptr to stage a
// single tensor - the call is __forceinline__ and the argument is a literal at
// every such site, so the second half compiles away.
//
// mma_t and scalar_t are the same 16-bit format (c10::Half/__half,
// c10::BFloat16/__nv_bfloat16), so moving a bundle across is a reinterpretation
// and not a conversion. The old code round-tripped every element through float.
// ---------------------------------------------------------------------------
// `head_dim` is the GLOBAL row stride (the real tensor layout); `smem_ld` is the
// padded shared one - see SWA_MMA_LDH. They are different numbers and mixing
// them up is silent corruption, so both are named explicitly.
template <typename scalar_t, typename mma_t, bool INDEX32 = false>
__device__ __forceinline__ void swa_mma_stage(
    const scalar_t* __restrict__ a_src, mma_t* __restrict__ a_dst,
    const scalar_t* __restrict__ b_src, mma_t* __restrict__ b_dst,
    const int* __restrict__ rows, size_t row_base, int row_stride,
    int head_dim, int smem_ld, int lane, int nthreads = 32,
    int nrows = SWA_MMA_TILE) {

    // The bundle is moved as an OPAQUE 16-byte value, not as swa_vec<scalar_t,8>.
    // Staging is a pure copy - no element ever needs interpreting - and going
    // through a struct of eight c10::Half made ptxas pack and unpack the halves
    // byte-wise: 24 PRMT per iteration, measured, which was ~40% of the loop.
    // uint4 is the same 16 bytes with no element type at all.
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
// Asynchronous twin of swa_mma_stage: issues cp.async instead of LDG->STS, so
// the copy overlaps whatever the warp does next. Identical addressing and
// identical zero-fill semantics for negative rows, so a caller can swap one for
// the other without any other change.
//
// The caller is responsible for swa_cp_async_commit() after the last issue and
// for waiting before the data is read - that split is the entire point.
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
        // destination without touching the source address at all, so there is no
        // out-of-range read to guard and no branch to diverge on.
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
//
// The previous version did this under `if (lane < SWA_MMA_TILE)` with a serial
// head_dim-long loop of 2-byte STG.E.U16 - 16 idle lanes and head_dim stores
// where head_dim/8 would do.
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
// row, with all 32 lanes striding the row. Rows whose factor is exactly 1 are
// skipped: alpha == 1 whenever the running max did not move, which after the
// first couple of chunks is the common case.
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
// Same tiling, same enumeration, same numerics as forward_kernel_mma below -
// but nothing except the K/V tiles ever touches shared memory. See
// kernel_mma_ptx.cuh for the fragment layouts this depends on.
//
// What moved out of shared, and why it could:
//
//   S  (scores)        -> 8 floats/lane. Each lane's 4 accumulator registers
//                         cover 2 rows x 2 cols, so its row is known.
//   m, l               -> 2 floats/lane each. A row lives in one quad, so the
//                         row-wise max/sum is swa_quad_max/sum: two shuffles.
//   alpha rescale      -> a register multiply on 2 of every 4 accumulator regs,
//                         where the wmma version rewrote 16 x head_dim shared
//                         floats per chunk.
//   P (probabilities)  -> swa_acc_to_a_frag: two score tiles ARE one A
//                         fragment, so it is a register pack.
//   O (accumulator)    -> OT x 4 floats/lane, accumulated by the mma's own C
//                         operand. The wmma version could not use C at all: it
//                         zeroed the fragment, stored to shared, read back and
//                         added, once per 16-column slice per chunk.
//   Q fragments        -> loaded ONCE (FA2's Is_Q_in_regs). The wmma version
//                         re-ran load_matrix_sync over the whole Q tile on
//                         every key chunk.
//
// head_dim is a TEMPLATE parameter here, unlike the wmma kernel: the output
// accumulator is an array of registers, and an array indexed by anything the
// compiler cannot see would land in local memory - which is the whole point of
// moving it out of shared. Only {16,32,64,128} are instantiated; other legal
// head_dims keep the wmma path.
// ---------------------------------------------------------------------------
// sm_80 for BOTH dtypes: mma.m16n8k16 does not exist on Turing (see the arch
// notes in kernel_mma_ptx.cuh). So unlike the wmma kernel, this one is not
// testable on an sm_75 GPU in either precision.
template <typename T> struct swa_mma_reg_ok {
    static constexpr bool value =
        (std::is_same<T, c10::Half>::value ||
         std::is_same<T, c10::BFloat16>::value) && SWA_ARCH >= 800;
};

// ---------------------------------------------------------------------------
// LAYOUT PROBE: one warp, one D = A @ B, through the EXACT addressing the real
// kernels use. A test then compares against a torch matmul.
//
// This is the difference between "the ISA table says" and "this card, this
// ptxas, this addressing actually does". It validates, in one shot:
//   * the ldmatrix.x4 quadrant addressing for the A operand,
//   * the non-transposed B addressing, used wherever the shared tile is already
//     column-major for the gemm - Ks[key][dim] for Q@K^T, Qs[q][dim] for K@Q^T,
//   * the ldmatrix.x2.trans addressing, used wherever it is not - V for P@V,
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
// chunk i+1's copy overlaps chunk i's mma work.
//
// SET TO 1 BECAUSE DOUBLE BUFFERING MEASURED SLOWER. On the A6000 it cost
// 11-28% on the MMA forward at every size, and switching cp.async from .cg to
// .ca to recover L1 reuse did not help, which
// rules out cache policy and leaves occupancy:
//
//   second buffer -> 7,104 -> 11,904 B/warp  ->  14 -> 8 warps/SM
//
// i.e. it gave up 43% of residency to hide a latency that was evidently not the
// bottleneck. FA2 can afford the same trade because its shared memory is per
// BLOCK and amortised over 4-8 cooperating warps; ours is per WARP, so a second
// buffer costs 4-8x more residency than it does there.
//
// Worth revisiting AFTER block-cooperative tiling (below)
// makes K/V block-shared - that frees the memory this needs. The pipeline is
// left intact and toggled by this one constant rather than deleted.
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
// BLOCK-COOPERATIVE TILING.
//
// A block of BW warps covers a BW x 16 query patch: warp w takes coordinate
// prev0 + w on the SECOND-TO-LAST axis, and all BW warps share ONE staged key
// box. That is the difference that matters against FA2, whose shared memory is
// per block amortised over 4-8 cooperating warps while ours was per warp.
//
//     waste = (BW + 2r)(16 + 2r) / (2r + 1)^2      <- still no rank in it
//
// At r=8: BW=1 -> 1.88 waste / 544 staged keys per warp
//         BW=4 -> 2.21 waste / 160 staged keys per warp  (3.4x less staging)
// At r=2 the trade is bad (4.00 -> 6.40), which is why BW is chosen from the
// radius rather than fixed.
//
// BW IS CHOSEN FROM MEASUREMENT, not from the waste formula.
//
// The obvious rule - take the largest BW whose extra dilation costs under some
// fixed percentage - picks BW=2 at r=2, and that MEASURED SLOWER (+1.8% to
// +9.4% on the forward, against the single-warp kernel). The waste ratios do not separate the
// cases well either: r=2/BW=2 is 1.20 and r=8/BW=4 is 1.18, nearly identical,
// yet one loses and the other wins.
//
// What actually differs is amortisation. The saving is in staging, and it is
// spread over the CHUNKS PER TILE: ~7 at r=2 against ~34 at r=8. At r=2 the
// three __syncthreads per chunk and the per-block setup outweigh a small
// absolute staging saving; at r=8 they do not. And after the register-resident
// rewrite, staging simply is not the dominant cost any more, which is why the
// win at r=8 is ~5% rather than the ~1.5x this looked worth beforehand.
//
// ATTRIBUTION NOTE, because the first reading of the data was wrong. Comparing
// BW=2 against the pre-cooperative single-warp kernel made BW=2 look like a
// 2-9% LOSS at r=2. That comparison conflates two changes. Measured WITHIN the
// cooperative kernel (BW=1 vs BW=2, r=2, forward):
//
//     seq      196     784    3136   50176
//     BW=1    5.33    5.83    5.95    6.03
//     BW=2    5.36    5.80    5.65    5.79
//
// BW=2 is equal or better everywhere. What actually costs 5-9% at r=2 is the
// cooperative rewrite ITSELF - three __syncthreads per chunk where the
// single-warp kernel needed only __syncwarp - and BW>1 partially pays that back
// rather than causing it. Never A/B across two builds when one build can do it.
//
// So the original formula stands: take the largest BW in {1,2,4} whose extra
// dilation of the second-to-last axis costs at most 25%,
// (BW + 2r) / (1 + 2r) <= 1.25, giving r>=8 -> 4, r=2..4 -> 2, r=1 -> 1.
// Rank 1 has no second-to-last axis and always degenerates to BW=1.
// MEASURED, every arm in ONE build. `tp` is the query tile's extent
// on the second-to-last axis (see MULTI-AXIS QUERY TILES); BW dilates the SAME
// axis, so the two interact and were swept together:
//
//   forward ms      BW=1   BW=2   BW=4
//   r=8 50k  1x16   9.70   7.39   6.76   <- previous default
//            4x4    7.38   6.24   6.87
//   r=2 50k  1x16   2.35   2.01   2.06   <- previous default
//            4x4    1.64   1.71   2.13
//
// TP=4 wins at both radii: 1.08x at r=8 (BW=2) and 1.26x at r=2 (BW=1). The
// optimal BW MOVES with the radius because BW trades staging amortisation
// against key-box dilation, and with TP=4 the tile is already square so extra
// dilation costs relatively more.
//
// HONEST LIMIT OF THIS RULE: only r=2 and r=8 were measured. The r>=4 threshold
// is interpolated between them, not fitted. If a radius between 3 and 7 matters,
// measure it - SWA_MMA_TP and SWA_MMA_BW override both knobs at runtime for
// exactly that purpose.
static inline int swa_mma_block_warps(int window_size, int num_spatial_dims,
                                      int tp) {
    if (num_spatial_dims < 2) return 1;   // no second-to-last axis to tile
    if (tp >= 4) return (window_size >= 4) ? 2 : 1;
    // The old 1x16 rule, kept for TP=1: largest BW in {1,2,4} whose extra
    // dilation of the second-to-last axis costs at most 25%.
    const int denom = 1 + 2 * window_size;
    int best = 1;
    for (int bw = 2; bw <= 4; bw <<= 1)
        if (4 * (bw + 2 * window_size) <= 5 * denom) best = bw;
    return best;
}

// ---------------------------------------------------------------------------
// KEYS PER CHUNK, decoupled from the 16-query tile.
//
// SWA_MMA_TILE is 16 because nvcuda::wmma fixes M=N=K=16. The REGISTER path does
// not use wmma: it issues raw mma.m16n8k16 and builds the score matrix as a LOOP
// over 16x8 n-tiles, so "keys per chunk" is just that loop's trip count and has
// nothing to do with the query tile height. The two were only ever equal by
// inheritance.
//
// ⛔ MEASURED AND REFUTED AT r=2 (~13%, both arms in ONE build).
// The r=8 arm measured +2.3%, which is INSIDE the noise band for a single
// unreplicated pass (bench cv is 1.1-1.9% and the SM clock decays ~10% across a
// job), so that number supports nothing and an earlier version of this comment
// over-claimed it as "uniformly slower". Default stays 2 on the r=2 evidence
// plus the mechanism below. Do NOT re-propose without a new reason.
//
// The argument for it was: per chunk the kernel pays three __syncthreads, one
// staging pass, the quad_max shuffles and a full acc_o alpha rescale (OT*2 FMA
// per row) against only NKT*KT + OT mma - and a profile showed fwd/dQ/dKV
// issuing 16/24/32 mma per chunk while taking 6.65 : 7.27 : 9.77 ms, i.e. the
// kernels with more mma per chunk being MORE efficient per mma.
//
// That observation was real but MISATTRIBUTED. dKV's advantage is operand
// REUSE - it stages K and V once and reuses them across every query chunk - not
// overhead amortisation. Widening the forward's chunk buys reuse it cannot use,
// and pays for it twice: occupancy (28 -> 20 warps/SM) and, unforeseen, a much
// larger partial final chunk at small radius, where a query tile's key box is
// only (2+2r)(16+2r) = 120 keys at r=2 - 3.75 chunks of 32 against 7.5 of 16.
//
// NKT MUST BE EVEN: swa_acc_to_a_frag packs two adjacent 16x8 accumulator tiles
// into one 16x16 A fragment, so P is consumed 16 keys at a time.
//
// THE COST IS SHARED MEMORY, and it is the same trade that killed cp.async, so
// it is measured rather than assumed. At head_dim 64, BW=4:
//     NKT=2 (16 keys): Qs 9216 + Ks/Vs 4608 + idx 448 = 14,272 B -> 28 warps/SM
//     NKT=4 (32 keys): Qs 9216 + Ks/Vs 9216 + idx 640 = 19,072 B -> 20 warps/SM
// cp.async went 14 -> 8 warps/SM (-43%); this is 28 -> 20 (-29%), and it buys a
// reduction in real work rather than hiding a latency that was not the
// bottleneck. That is an argument for measuring it, not for believing it.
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

// Volumetric variant of the above: DL query-slabs share ONE staged key box,
// so Qs and qrows scale by DL (one 16-query tile per (warp, depth-slice)) but
// Ks/Vs do not - that shared staging is the entire point. One more int array
// (kcdepth) publishes each staged key's coordinate on the newly-dilated axis,
// alongside the existing kclast/kcprev. See forward_kernel_mma_reg_dl.
__host__ __device__ static inline size_t swa_mma_fwd_coop_smem_dl(
    int head_dim, int block_warps, int nkt, int dl) {
    const int kc = SWA_MMA_KEYS(nkt);
    return (size_t)(block_warps * dl * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2  // Qs per (warp, d)
         + (size_t)(2 * kc * SWA_MMA_LDH(head_dim)) * 2                          // Ks, Vs shared
         + (size_t)(block_warps * dl * SWA_MMA_TILE) * sizeof(int)               // qrows per (warp, d)
         + (size_t)(4 * kc) * sizeof(int)                                        // krows, k_last, k_prev, k_depth
         + (size_t)2 * sizeof(int);                                              // chunk prev-coord range
}

// Cooperative-BW variant extended to a SECOND axis (rank 4 only): block_warps
// is already BW_prev*BW0 warps (the caller's problem, not this formula's -
// same as how BW already folds arbitrary warp counts into the existing
// swa_mma_fwd_coop_smem above). Qs/qrows are NOT duplicated - every warp
// still owns exactly one TILE_ELEMS tile, same as swa_mma_fwd_coop_smem -
// this is the whole point versus the DL formula above: covering a second
// axis costs smem and warp count, never per-thread registers. One more int
// array (kcaxis0) and one more range pair (axis0), alongside kclast/kcprev
// and the existing prev-axis range. See forward_kernel_mma_reg_bw4.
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
// MULTI-AXIS QUERY TILES (TP x TL, TP*TL = 16). The tile-waste lever.
//
// A warp's 16 queries had to be SOME set of 16; they were a 1x16 strip along the
// last axis purely by inheritance. But the key box a tile needs is the union of
// its queries' windows, and a long thin tile has a much larger union than a
// square one. With BW warps stacked on the second-to-last axis:
//
//     waste = (BW*TP + 2r)(TL + 2r) / (2r+1)^2      <- still no rank in it
//
// At r=8 (289 useful keys per query):
//
//     tile   BW   block patch   key box   waste   vs today
//     1x16    4        4x16       20x32    2.21     1.00x   <- today
//     2x8     1         2x8       18x24    1.49     1.48x
//     4x4     1         4x4       20x20    1.38     1.60x
//
// So a square tile issues 1.6x FEWER q-k pairs for the same output. That is the
// only lever that reduces pairs ISSUED rather than making each one cheaper -
// every other change so far (cp.async, cooperative tiling, chunk width) tried
// the latter and two of the three lost.
//
// Note the interaction with BW: the win needs BW SMALL, because BW dilates the
// same second-to-last axis TP does. 4x4 at BW=4 is 2.21 - exactly today. So TP
// and BW must be swept together, which is why both are runtime knobs.
//
// Rank 1 has no second-to-last axis and must stay at TP=1; the dispatcher
// enforces it. Everything else is rank-independent: only the last two axes are
// tiled and all other axes keep the window ranges compute_neighbor_ranges
// produced, so the mask stays two comparisons at every rank and there is still
// exactly ONE neighbour enumeration.
// ---------------------------------------------------------------------------
// RANK1..RANK6 fix the neighbour-walk bounds for a known rank. The same
// helpers remain in use; ptxas can keep their small arrays in registers.
// At most one of RANK1..RANK6 is ever true for a given dispatch; see
// resolve_kernel_arm in kernel.cu. RANK1 (added 10-09) mirrors the RANK2
// pattern - rank 1 has no second-to-last axis, so it is if anything simpler:
// no prev-axis distinction needed at all. dQ/dKV got their own RANK1
// specializations the same day (see backward_dq_kernel_mma_reg_perwarp and
// backward_dkv_kernel_mma_reg below), not deferred.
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
    // Warps past the end of the prev axis stay resident and keep hitting the
    // barriers - they simply own no queries. Returning early would deadlock the
    // __syncthreads() the staging depends on.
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

    // bh_base is the ROW index base and is used only for L and D, which stay
    // in [batch, heads, seq]. q/k/v/output/grad_* are addressed by stride so
    // the caller's [batch, seq, heads, head_dim] needs no transpose - see
    // swa_row_base in kernel.cu.
    const size_t bh_base = (size_t)bh * seq_len;
    const size_t row_base = swa_row_base(bh, heads, seq_len, head_dim, head_stride);
    // SCALE FOLDED INTO LOG2 SPACE, and exp2f used instead of __expf below.
    // __expf(x) is exp2f(x * log2e), so the library form pays a multiply per
    // element that folding log2(e) into the constant pays once. FA2 does the
    // same (softmax_scale_log2 in softmax.h). The running max is therefore held
    // in log2 units and converted back only when L is written.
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
        // Row `lane` of the tile is patch cell (lane / TL, lane % TL). TL is a
        // compile-time power of two, so both fold to shifts; at TP=1 this is
        // exactly the original 1x16 strip.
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

    // Q -> A fragments, once for the whole key loop.
    // x4 takes rows 0-7 / 8-15 of the low and high 8-column halves from lane
    // groups 0-7 / 8-15 / 16-23 / 24-31, which is exactly a0..a7's mapping.
    uint32_t q_frag[KT][4];
    #pragma unroll
    for (int kk = 0; kk < KT; ++kk)
        swa_ldmatrix_x4(q_frag[kk],
                        Qs + (lane & 15) * LDH + ((lane >> 4) & 1) * 8 + kk * 16);

    // This lane owns rows g and g+8 of the 16-query tile, columns 2t and 2t+1
    // of every 8-wide tile.
    const int g = lane >> 2, t = lane & 3;
    const int my_row[2] = {g, g + 8};
    // At rank 1 there is no second-to-last axis; TP is forced to 1 there, so
    // every row's prev offset is 0 and wprev0 is 0, which makes the second mask
    // comparison vacuous without branching on rank in the inner loop.

    float acc_o[OT][4];
    #pragma unroll
    for (int o = 0; o < OT; ++o)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc_o[o][i] = 0.0f;
    float m_st[2] = {-INFINITY, -INFINITY};
    float l_st[2] = {0.0f, 0.0f};

    // ---- the software pipeline -------------------------------------------
    // `issue(b)` starts chunk b's cp.async; `compute(b, ...)` consumes it. The
    // walk below issues chunk i+1 BEFORE computing chunk i, so the global load
    // overlaps the mma work instead of preceding it.
    // The key box is staged ONCE by the whole block (nthreads, not 32) and then
    // consumed by every warp. That is the entire point of the cooperative
    // layout: at r=8, BW=4 this is 3.4x less staging traffic per warp.
    //
    // THREE barriers per chunk, and each one is load-bearing with a single
    // K/V buffer:
    //   (1) the chunk's row indices were just written by thread 0 - they must be
    //       visible before any other thread reads them to stage;
    //   (2) the staged K/V must be visible before any warp runs ldmatrix on it;
    //   (3) every warp must be DONE reading this chunk's Ks/Vs/kclast/kcprev
    //       before thread 0 starts overwriting them for the next chunk. Without
    //       (3) a fast thread 0 races ahead and rewrites the key coordinates
    //       while a slow warp is still masking against them - a wrong-answer bug
    //       that would only appear under load.
    // (3) lives at the end of compute() so it also covers the walk that follows.
    auto stage_keys = [&]() {
        __syncthreads();     // (1) indices visible
        swa_mma_stage<scalar_t, mma_t>(k_ptr, Ks, v_ptr, Vs,
                                       kridx, row_base, row_stride, HD, LDH, tid,
                                       nthreads, KC);
        __syncthreads();     // (2) staged K/V visible
    };

    auto compute = [&](int n_keys, bool masked) {
        // ---- PER-WARP CHUNK SKIP -------------------------------------------
        // The block's key box is dilated on the second-to-last axis to cover ALL
        // BW warps, so a chunk can lie entirely outside THIS warp's window while
        // being needed by a sibling. Computing it anyway is pure waste, and it is
        // exactly the difference between the block's waste and a single warp's:
        // at r=8 that is 2.21 (BW=4) or 1.66 (BW=2) against 1.38.
        //
        // Skipping is mathematically identical to computing an all-masked chunk:
        // every v4 would be -INFINITY, so rmax = -inf, m_new = m_old, alpha = 1,
        // the row sum gains 0 and acc_o is scaled by 1. The kernel's existing
        // `live` guard already produces exactly that. So this changes no result.
        //
        // `active` is WARP-UNIFORM - it depends only on wprev0 - which is what
        // makes it safe to skip a region containing full-warp __shfl_xor_sync
        // (swa_quad_max / swa_quad_sum). A per-LANE predicate here would be
        // undefined behaviour, the same trap documented for isfinite(m_new).
        //
        // The barriers are OUTSIDE the branch: a skipping warp must still reach
        // barrier (3) or the block deadlocks.
        bool active = true;
        if (allow_skip && masked && BW > 1 && num_spatial_dims >= 2) {
            const int cp_lo = kcrange[0], cp_hi = kcrange[1];
            active = !(cp_hi < wprev0 - window_size ||
                       cp_lo > wprev0 + TP - 1 + window_size);
        }
        if (active) {
        // S = Q @ K^T as two 16x8 tiles over the chunk's 16 keys.
        // B wants (k = dim, n = key) column-major with ld = LDH, which IS
        // Ks[key][dim] - so a plain ldmatrix, no transpose needed here.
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
            // warp_active folds in "this warp's prev base is off the grid", so an
            // out-of-range warp contributes nothing while still running the
            // barriers in lockstep with its block.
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
                    // TWO comparisons now, not one: the block's key box is
                    // dilated on the last axis AND the second-to-last, so a key
                    // can be out of window on either. Still exactly two at every
                    // rank - all other axes are in-window by construction - so
                    // the inner loop stays rank-independent. At rank 1 kcprev is
                    // 0 and q_prev is 0, and the second test is vacuous.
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
            // The quad spans the 4 lanes holding this row's columns WITHIN one
            // tile; every tile is held by the same quad, so one quad reduction
            // still covers the whole KC-wide row once the per-lane max above has
            // folded the tiles together.
            rmax = swa_quad_max(rmax);
            const float m_old = m_st[h];
            const float m_new = fmaxf(m_old, rmax);
            // All-masked chunk: leave the state alone rather than scaling the
            // accumulator by exp(-inf - -inf) = NaN. Same guard as the scalar path.
            //
            // `live` is uniform within a QUAD but not across the warp, and
            // swa_quad_sum is a full-warp __shfl_xor_sync. So the reduction is
            // hoisted OUT of the branch: running it under a warp-divergent
            // predicate would be undefined behaviour, and the bug it produces
            // (one quad's row sum silently picking up another's garbage) would
            // only show up on chunks that are entirely outside the window.
            const bool live = isfinite(m_new);
            if (live) {
                const float alpha = isfinite(m_old) ? exp2f(m_old - m_new) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 2 * NKT; ++j) {
                    const float p = isfinite(v4[j]) ? exp2f(v4[j] - m_new) : 0.0f;
                    v4[j] = p;
                }
                m_st[h] = m_new;
                // l_st holds this LANE's partial row sum, NOT the row sum.
                // The cross-lane reduction is deferred to the epilogue: alpha is
                // quad-uniform (it derives from the quad-reduced max), so
                // rescaling commutes with summing and one swa_quad_sum at the end
                // is equivalent to one per chunk. FA2 does the same - the
                // Is_first path in softmax.h skips the allreduce for this reason.
                // Saves 2 shuffles per row per chunk.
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

        // Two score tiles ARE one A fragment: a register pack. With KC keys
        // there are KFR = NKT/2 such fragments, each a k=16 slice of the same
        // accumulation - so the O accumulator is untouched by the widening.
        #pragma unroll
        for (int f = 0; f < KFR; ++f) {
            uint32_t p_frag[4];
            swa_acc_to_a_frag<scalar_t>(p_frag, s[2 * f], s[2 * f + 1]);

            // O += P @ V. Vs is [key][dim]; the gemm wants (k=key, n=dim)
            // column-major, so ldmatrix.trans supplies the transpose in flight
            // instead of us keeping a transposed copy in shared.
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
    // Every thread of the block runs the walk. It is uniform, so there is no
    // divergence, and every warp needs the same loop trip count to reach the
    // same __syncthreads(). Thread 0 publishes the indices.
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
        // Dilate BOTH of the last two axes: the last to cover the 16-query slab,
        // the second-to-last to cover the block's BW warps. Every other axis
        // keeps the shared window the helper produced, which is what keeps the
        // mask two comparisons at any rank.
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
                // walk_carry maintains offsets[] for every axis EXCEPT the last
                // (which lives in the off_last register), so the second-to-last
                // coordinate is available with no extra bookkeeping.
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
            // THE WALK RUNS ON THREAD 0 ONLY. Its entire output - seq_key_idx,
            // off_last, offsets[] - is consumed inside `if (tid == 0)` above, so
            // the other 127-255 threads of the block were stepping an odometer
            // whose result they discard, once per KEY, in the innermost loop.
            // The loop trip count and `filled` stay uniform, so every thread
            // still reaches the same submit() calls and the same barriers.
            //
            // The arrays live in local memory (they are indexed by a runtime
            // `d`), so this removes real load/store traffic, not just ALU.
            //
            // NOTE this pays ONLY in a multi-warp block, where warps 1..BW-1
            // branch around the walk entirely - a saving of (BW-1)/BW. Do NOT
            // copy it into the single-warp dQ/dKV kernels: there the guard would
            // be `lane == 0`, which merely predicates 31 lanes off within one
            // warp and frees no issue slots at all.
            // `walk_all` exists only so this can be A/B'd in one build; the
            // comparison it adds is block-uniform and costs nothing measurable.
            if (walk_all || tid == 0) {
                SWA_WALK_NEXT_RANK(STATIC_DIMS, seq_key_idx, off_last, range_last,
                              ranges, strides, offsets, num_spatial_dims);
            }
        }
        if (filled > 0) {
            // The pad entries are kridx = -1 and are masked out by `col < n_keys`,
            // so they must NOT widen kcrange - it is already correct for the
            // `filled` real keys written above.
            if (tid == 0)
                for (int j = filled; j < KC; ++j) {
                    kridx[j] = -1; kclast[j] = -1; kcprev[j] = -1;
                }
            submit(filled, true);
        }
    }

    // ---- write out ------------------------------------------------------
    // The deferred cross-lane row-sum reduction. Must be OUTSIDE any divergent
    // branch (swa_quad_sum is a full-warp shuffle), hence its own loop before
    // the `qi < 0` early-continue below.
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
            // store. 2*t is even and HD is a multiple of 16, so the destination
            // is 4-byte aligned.
            //
            // The pack goes through a union, NOT through `scalar_t pair[2]`
            // reinterpreted as uint32_t: scalar_t only guarantees 2-byte
            // alignment, so that reinterpret was undefined behaviour that
            // happens to work until it doesn't.
            union { scalar_t h2[2]; uint32_t u; } pk;
            pk.h2[0] = (scalar_t)(acc_o[o][h * 2 + 0] * inv_l);
            pk.h2[1] = (scalar_t)(acc_o[o][h * 2 + 1] * inv_l);
            *reinterpret_cast<uint32_t*>(out + o * 8 + 2 * t) = pk.u;
        }
        if (t == 0) {   // one writer per (row, stat), as the wmma path had
            // m_st is in LOG2 units (the scale was folded into scale_log2), but
            // the backward and test_register_split_kv read L in natural units.
            // Convert back rather than changing the saved-tensor contract.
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
// forward_kernel_mma_reg above dilates exactly two axes - last (TL-wide) and
// second-to-last (BW*TP-wide) - and stages one key box per CHUNK, shared by
// every warp in the block. Every axis before those two gets no such sharing:
// each block sits at ONE fixed coordinate there (see block_coords's decode
// loop above, `for d = last_ax-2 downto 0`), so neighbouring blocks along
// that axis independently re-stage overlapping keys. At rank 2 there is no
// such axis - this is genuinely new territory, not a mirror of the rank-2
// win, and only exists for RANK3/RANK4.
//
// This kernel dilates ONE MORE axis - last_ax-2, call it "depth" - by DL
// positions, reusing the TPxTL dilation machinery's own pattern: widen that
// axis's window range the same way TL/BW*TP widen the other two, walk the
// resulting (now 3-axis-dilated) box ONCE per chunk, and publish a third
// per-key coordinate (kcdepth) alongside kclast/kcprev so the mask gains a
// third comparison. At rank 4, axis 0 (one further out) is NOT also dilated
// - extending this to two new axes compounds the register cost below
// multiplicatively for an axis no benchmark yet justifies;
// flagged as follow-up, not forced.
//
// THE COST, same trade as every tile-widening lever in this file (NKT=4,
// cp.async, BW): each of the DL depth-slices needs its OWN running softmax
// state (m, l) and output accumulator held SIMULTANEOUSLY for the whole
// chunk loop, because the shared key stage is read once but consumed DL
// times. acc_o alone is OT*4 floats per slice (32 at HD=64) - DL=2 roughly
// doubles live accumulator registers on top of the q_frag/Qs path already
// has. This is NOT assumed to be a win: the project's own profiling found
// this kernel stall-limited, not memory-bound, which is exactly the kind of
// fact that could
// make "stage less, reuse more" the wrong lever here. It is implemented and
// measured, same as NKT=4 and cp.async both were before being rejected.
//
// Register/dQ/dKV are NOT extended here.
// This kernel covers forward only; backward keeps the existing RANK3/RANK4
// (non-volumetric) kernel unconditionally, so a whole-step benchmark against
// FA2 reflects this kernel's win (if any) plus an UNCHANGED backward, not a
// fully-volumetric step.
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

    // RANK3/RANK4 guarantee num_spatial_dims >= 3, so last_ax-2 ("depth") and
    // last_ax-1 ("prev") both always exist - no rank-1/rank-2 fallback here.
    const int last_ax  = RANK3 ? 2 : 3;
    const int depth_ax = last_ax - 2;
    const int G_last  = spatial_dims[last_ax];
    const int G_prev  = spatial_dims[last_ax - 1];
    const int G_depth = spatial_dims[depth_ax];

    // blockIdx -> (bh, outer, depth block, prev block, last-axis tile). One
    // more decode stage than forward_kernel_mma_reg, for the new depth tile.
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

    // Coordinates of the BLOCK's base query. depth/prev/last are TILE
    // origins now (depth0/prev0/q_last0), refined per-key during the walk
    // exactly like prev0/q_last0 already are for forward_kernel_mma_reg.
    int block_coords[RANK3 ? 3 : 4];
    { int r_ = outer_idx;
      for (int d = depth_ax - 1; d >= 0; --d) { block_coords[d] = r_ % spatial_dims[d]; r_ /= spatial_dims[d]; }
      block_coords[depth_ax]     = depth0;
      block_coords[last_ax - 1]  = prev0;
      block_coords[last_ax]      = q_last0; }

    // Linear index of this WARP's first query at depth-slice 0, plus the
    // flat stride of the depth axis - slice d's base is q_row_base0 +
    // d*depth_stride, since every axis after "depth" (prev, last) is fixed
    // row-major stride for a +1 step on depth.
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

    // Stages the chunk's K/V ONCE, shared by every (warp, depth-slice) - the
    // whole point of this kernel. Identical to forward_kernel_mma_reg's.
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
        // compute() reads Ks/Vs/kclast/kcprev/kcdepth/kcrange (block-shared,
        // read-only, unchanged across d) and writes only to this thread's
        // OWN acc_o[d]/m_st[d]/l_st[d] (register-private) - no hazard between
        // d-iterations, so ONE barrier after the whole d-loop (not one per
        // compute() call) is enough to protect the NEXT chunk's stage_keys()
        // from overwriting Ks/Vs while a slow warp is still reading them.
        // Fewer barriers matters more here than in forward_kernel_mma_reg:
        // this project's own profiling found the kernel stall-limited, not
        // memory-bound, and a barrier is exactly
        // the kind of thing that stalls a warp.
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
        // Dilate THREE axes now: last (TL), second-to-last (BW*TP), and
        // depth (DL) - the volumetric tile's new axis. Every axis before
        // depth keeps the shared window compute_neighbor_ranges produced.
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
// COOPERATIVE-BW FORWARD, SECOND AXIS (rank 4 only): forward_kernel_mma_reg
// already shares one staged key box across BW warps that each own their own
// TPxTL query tile on the last two axes - that sharing is WARPS, not
// per-thread register duplication, which is why BW has never shown up as a
// register-budget problem the way DL does.
//
// Rank 4 has an axis forward_kernel_mma_reg_dl's DL tile can never reach:
// DL only ever dilates last_ax-2, so at rank 4 axis 0 (two axes before
// "prev") stays fixed per block no matter how large DL gets - see
// forward_kernel_mma_reg_dl's own banner. This kernel reaches it with the
// SAME mechanism BW already uses for the prev axis, extended to a second,
// independent axis: the block's BW_prev*BW0 warps are a 2-D grid, each still
// owning exactly one TPxTL tile (zero extra registers), sharing ONE staged
// key box now dilated on THREE axes (last, prev, axis0) instead of two.
// Axis 1 ("depth", last_ax-2) stays a single exact value per block, same as
// forward_kernel_mma_reg already treats it today - this kernel does not
// combine with DL's depth-duplication, by design: composing both tiling
// mechanisms in one kernel at once would confound which one earned any
// measured effect.
//
// THE COST is smem and warp count, not registers - at BW0=2 with the
// existing BW_prev=2 (radius>=4, TP=4), block_warps=4 is the SAME total this
// file already validated as `swa_mma_fwd_coop_smem`'s BW=4 case (~14.3KB,
// see the MULTI-AXIS QUERY TILES note) - just reached via a 2x2 warp grid
// instead of 1x4. Register count per thread is therefore expected to match
// forward_kernel_mma_reg's own baseline (~115-117) exactly - confirmed via
// cuobjdump before any GPU benchmarking.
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

    // 2-D warp grid: BW0 (axis 0) x BW_prev (prev axis). Every warp still
    // owns exactly one TPxTL tile - BW0 is compile-time, BW_prev derives
    // from blockDim.x the same way plain BW already does.
    const int BW_prev = blockDim.x / 32 / BW0;
    const int warp = threadIdx.x / 32;
    const int warp_prev  = warp % BW_prev;
    const int warp_axis0 = warp / BW_prev;
    const int lane = threadIdx.x % 32;
    const int tid  = threadIdx.x;
    const int nthreads = blockDim.x;

    // Rank 4 only: last_ax=3 (last), last_ax-1=2 (prev, BW_prev-dilated),
    // last_ax-2=1 ("depth", left exact - NOT dilated by this kernel),
    // 0 (axis0, NEWLY BW0-dilated). num_spatial_dims is always 4 here.
    const int last_ax = 3;
    const int G_last  = spatial_dims[3];
    const int G_prev  = spatial_dims[2];
    // axis 1 ("depth") needs no G1 here: it is never compared against,
    // only decoded (exact) from blockIdx and placed in block_coords/
    // q_row_base - its extent only matters for the HOST's grid sizing.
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
    // warp); axis0/prev/last are TILE origins, refined per-warp/per-lane
    // exactly like forward_kernel_mma_reg_dl's depth0/prev0/q_last0.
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
        // Per-warp skip on EITHER dilated axis: a chunk can be entirely out
        // of this warp's window on the prev axis, on axis0, or both - any
        // one of them is enough to skip, same mathematical-no-op argument
        // as forward_kernel_mma_reg's single-axis version.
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
                    // THREE comparisons: last, prev, and NOW axis0. Axis1
                    // needs none - every walked key already sits in
                    // [axis1_val-r, axis1_val+r] by construction, since the
                    // walk's own window on that axis was never widened.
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
        // Dilate THREE axes now: last (TL), prev (BW_prev*TP), and axis0
        // (BW0) - the new one. Axis1 keeps the single-point window
        // compute_neighbor_ranges produced, which is exactly why it needs
        // no mask comparison above.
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
// REGISTER-RESIDENT BACKWARD (raw mma.m16n8k16).
//
// Why this matters more than the forward: fitting the A6000 measurements
// as `fixed + marginal * keys_per_query` at constant token count
// gives a MARGINAL cost of 0.349 ms/key for the MMA backward against 0.113 for
// the MMA forward. The backward is 3x the forward's per-pair cost, so the same
// restructure is worth about 5x more wall clock here.
//
// Both kernels map onto exactly the primitives the forward already uses, and
// NEITHER needs a shared-memory round trip:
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
// FlashAttention-2 DOES need shared scratch here (sP/sPt, flash_bwd_kernel.h)
// because it computes dV as P^T @ dO and there is no register transpose. We
// avoid it by keeping the dK/dV pass KEY-parallel with keys as the M dimension,
// so P comes straight out of the score accumulator in A-operand order. That is
// the one place this kernel is structurally better off than FA2, and it is a
// consequence of the window symmetry the scalar backward already relies on.
//
// The softmax state is indexed differently in the two passes, which is the main
// thing to keep straight:
//   dQ   - rows are queries, so (m, l, D) are per ROW: 2 per lane, in registers.
//   dK/dV- rows are KEYS and columns are queries, so (m, l, D) are per COLUMN.
//          A lane touches 4 columns, and the chunk's query set changes every
//          chunk, so they are read per chunk from small shared arrays.
// ===========================================================================

// Per-WARP slab for the non-cooperative dQ kernel (BW == 1).
__host__ __device__ static inline size_t swa_mma_bdq_reg_smem(int head_dim) {
    // Qs, dOs, Ks, Vs. No Ss/Ts/dQs: all in registers.
    // SWA_MMA_ROWIDX_BYTES covers qrows + krows + kcoord; the 2-D query tile
    // adds kcprev, the key coordinate on the second-to-last axis, because a
    // TPxTL tile's key box is dilated on BOTH of the last two axes and a key can
    // fall outside the window on either.
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + SWA_MMA_ROWIDX_BYTES + (size_t)SWA_MMA_TILE * sizeof(int);
}

// Volumetric variant: Qs/dOs/qrows get DL copies (one depth-slice each);
// Ks/Vs/krows/kclast/kcprev/kcdepth stay ONE shared stage, same reuse
// argument as swa_mma_fwd_coop_smem_dl. Per WARP, same as the function above.
__host__ __device__ static inline size_t swa_mma_bdq_reg_smem_dl(int head_dim, int dl) {
    return (size_t)(2 * dl * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2   // Qs+dOs per slice
         + (size_t)(2 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2        // Ks, Vs shared
         + (size_t)(dl * SWA_MMA_TILE) * sizeof(int)                    // qrows per slice
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(int)                     // krows, kclast, kcprev
         + (size_t)SWA_MMA_TILE * sizeof(int);                          // kcdepth
}


__host__ __device__ static inline size_t swa_mma_bdkv_reg_smem(int head_dim) {
    // Ks, Vs, Qs, dOs + per-column softmax state (m, l, D) for the chunk.
    // The last term is qcprev: with a 2-D KEY tile the query box is dilated on
    // both of the last two axes, so a query's second-to-last coordinate has to
    // be published alongside its last one - same as the forward's kcprev.
    return (size_t)(4 * SWA_MMA_TILE * SWA_MMA_LDH(head_dim)) * 2
         + (size_t)(3 * SWA_MMA_TILE) * sizeof(float)
         + SWA_MMA_ROWIDX_BYTES + (size_t)SWA_MMA_TILE * sizeof(int);
}

// Keep the general dQ walk for other ranks; rank 1/2/3 let ptxas scalarize it.
// No RANK4 here: rank-4 dQ routes to the TPxTL kernel below instead (its
// dilation logic is rank-independent, so there is no need for a 1x16 arm).
// RANK1 added 10-09 (rank-1 dQ/dKV walk specialization, mirroring
// forward_kernel_mma_reg's RANK1): rank 1 has no second-to-last axis, so it
// always lands in this 1x16 kernel rather than the TPxTL tile, regardless of
// head_dim - see SWA_LAUNCH_BDQ_REG in kernel.cu. Placed first, ahead of
// RANK2/RANK3, matching the forward kernel's parameter ordering - this
// kernel has only two call sites (both literal booleans), so reordering was
// cheap to thread through safely.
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
// dQ, register-resident, 2-D TPxTL query tile. Mirrors backward_dkv_kernel_mma_reg's
// TPxTL tiling (see PREV_MASK below), applied back to dQ's role: here the M-dim
// tile is QUERIES, and the walked/summed N-dim is KEYS (dKV has it the other
// way around).
//
// The plain _perwarp kernel above tiles a 1x16 query STRIP: all 16 queries share
// one row, so the key box is dilated on the last axis only, giving a
// (16+2r)/(2r+1) tile-waste ratio. A TPxTL square tile dilates the key box on
// BOTH of the last two axes instead, shrinking that to
// (TL+2r)(TP+2r)/(2r+1)^2 - the same win the forward's SWA_MMA_TP already
// banked (fwd -11.9%) and dKV's own TP banked.
// Additive: the 1x16 kernel above is untouched, and this is dispatched only
// when TP > 1 and one of RANK2/RANK4 is selected at the call site - see
// SWA_LAUNCH_BDQ_REG in kernel.cu. Rank 4 is routed here too, not to the 1x16
// kernel: the tile's dilation only ever touches the last two axes regardless
// of total rank, so the same kernel body covers it. RANK3 exists on this
// template for forward-compatibility but is not currently dispatched here -
// rank-3 dQ still uses the plain 1x16 walk (see backward_dq_kernel_mma_reg_perwarp).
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

        // dS = P * (dP - D) * scale, in registers. TWO comparisons now, not
        // one: the key box is dilated on the last axis AND the second-to-last,
        // so a key can be out of window on either - same reasoning as
        // backward_dkv_kernel_mma_reg's PREV_MASK.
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
// VOLUMETRIC dQ (rank 3/4 only): the SAME third-axis dilation as
// forward_kernel_mma_reg_dl above, applied to dQ's own TPxTL tile.
//
// Structurally simpler to extend than the forward: this kernel is already
// PER-WARP (no cooperative block-wide staging to preserve), and dQ has no
// online-softmax rescaling to carry across chunks - L/D are precomputed from
// the forward's saved stats, so each chunk's contribution is added to
// acc_dq directly. The only thing DL changes is that Qs/dOs/qrows become
// DL copies (one 16-query tile per depth-slice, each warp's own) while
// Ks/Vs/krows/kclast/kcprev/kcdepth stay ONE shared stage per chunk, read
// by all DL slices - same reuse argument as the forward kernel.
//
// Same cost, measured the same way before any GPU benchmarking: see
// forward_kernel_mma_reg_dl's banner for the register-pressure numbers and
// the forward-only result this extends.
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
// REGISTER BUDGET is what bounds this one. K and V are TILE-resident (staged
// once, reused by every query chunk), so hoisting their A fragments is worth a
// lot - but with two accumulators, at head_dim 128 that is
// k_frag 32 + v_frag 32 + acc_dk 64 + acc_dv 64 = 192 registers before any
// addressing, which spills. So this kernel is instantiated for head_dim <= 64
// and 128 keeps the WMMA path. head_dim 64 is what the benchmarks use.
// ---------------------------------------------------------------------------
static inline bool swa_mma_reg_dkv_head_dim_ok(int head_dim) {
    return head_dim == 16 || head_dim == 32 || head_dim == 64;
}

// PREV_MASK: does the second-to-last-axis window test have to run per element?
//
// Only when the KEY tile spans more than one row of that axis. At TP == 1 every
// row of the tile shares kprev0, and the query box below is opened to exactly
// [kprev0 - r, kprev0 + r] - the (2r+1) width compute_neighbor_ranges already
// returns - so every staged query is in-window on that axis and the test is
// VACUOUS. At TP == 4 the tile spans 4 rows against a (4 + 2r)-wide box and the
// test is load-bearing. PREV_MASK defaults to (TP > 1), so `if constexpr`
// removes the comparison and shared read at TP == 1.
// STORE2: TEMPORARY template axis for job-measurement A/B of the store2()
// writeback change (10-02 performance cycle). Defaults true (production);
// every existing call site omits it and gets store2(). Remove this parameter
// and the STORE2==false branch below once store2 has a kept/rejected
// verdict - it exists only so the old two-scalar-store path stays
// reachable, in the SAME binary, for an interleaved same-binary A/B.
// RANK1 added 10-09 (rank-1 dQ/dKV walk specialization), appended LAST
// (after STORE2) rather than placed first like the forward/perwarp-dQ
// kernels' RANK1: this template has three positional call sites
// (SWA_LAUNCH_BDKV_REG_RANK, SWA_LAUNCH_BDKV_REG_INDEX32_RANK_S2, and the
// plain TP=1 macro) that already pass INDEX32/RANK2/RANK3/RANK4/STORE2
// positionally - inserting RANK1 anywhere earlier would silently shift
// every one of those. Appending last means every existing call site (none
// of which ever reaches rank 1, since bdkv_tp is forced to 1 upstream for
// rank 1 and those three call sites are only reached at bdkv_tp==4||8)
// keeps compiling unchanged via the new default. Only the new rank-1
// dispatch branch in kernel.cu names RANK1 explicitly.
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
    // Per-COLUMN softmax state: rows are keys here, so (m, l, D) are indexed by
    // the query column and change every chunk. A lane touches 4 columns, so they
    // go through small shared arrays rather than registers.
    float* qm = reinterpret_cast<float*>(dOs + SWA_MMA_TILE * LDH);
    float* qil = qm + SWA_MMA_TILE;
    float* qd  = qil + SWA_MMA_TILE;
    int* krows  = reinterpret_cast<int*>(qd + SWA_MMA_TILE);
    int* qrows  = krows + SWA_MMA_TILE;
    int* qcoord = qrows + SWA_MMA_TILE;   // query coord on the last axis
    int* qcprev = qcoord + SWA_MMA_TILE;  // query coord on the second-to-last

    // Rank two keeps the same neighbour helpers but gives their loop bounds
    // and stack arrays a constant size, so ptxas can retain the walk in registers.
    constexpr int STATIC_DIMS = RANK1 ? 1 : (RANK2 ? 2 : (RANK3 ? 3 : (RANK4 ? 4 : (RANK5 ? 5 : (RANK6 ? 6 : 0)))));
    const int last_ax = RANK1 ? 0 : (RANK2 ? 1 : (RANK3 ? 2 : (RANK4 ? 3 : (RANK5 ? 4 : (RANK6 ? 5 : num_spatial_dims - 1)))));
    const int G_last = spatial_dims[last_ax];
    const int G_prev = (num_spatial_dims >= 2) ? spatial_dims[last_ax - 1] : 1;
    // KEY tile is TPxTL, mirroring the forward's query tile. This kernel is
    // KEY-parallel - rows are keys, columns are queries - so the same waste
    // arithmetic applies with the roles swapped: a 4x4 key patch needs a
    // (4+2r)x(4+2r) QUERY box instead of a (16+2r)x(2r+1) one.
    const int tile_in_row = tile_id % tiles_per_row;
    const int row         = tile_id / tiles_per_row;
    const int prev_blk    = (num_spatial_dims >= 2) ? (row % prev_blocks) : 0;
    const int outer_idx   = (num_spatial_dims >= 2) ? (row / prev_blocks) : row;
    const int k_last0 = tile_in_row * TL;
    const int kprev0  = prev_blk * TP;
    // bh_base is the ROW index base and is used only for L and D, which stay
    // in [batch, heads, seq]. q/k/v/output/grad_* are addressed by stride so
    // the caller's [batch, seq, heads, head_dim] needs no transpose - see
    // swa_row_base in kernel.cu.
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

        // S = K @ Q^T and dP = V @ dO^T. Both B operands are [row][dim] in
        // shared, which is already the column-major (k=dim, n=row) the gemm
        // wants, so neither needs the transposing ldmatrix.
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
                    // the second-to-last only when the key tile spans more than
                    // one of its rows - see PREV_MASK on the template. `dprev`,
                    // not `dp` - dp is the dP accumulator here.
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
        // the score accumulators as a register pack - no shared round trip,
        // which is what FA2 needs sP/sPt for.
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

    // grad_k/grad_v are acc_t (fp32): 2 consecutive floats per lane, written
    // with store2() as one aligned transaction - nvcc does NOT merge two
    // adjacent store() calls into one wider store by itself (confirmed with
    // cuobjdump -sass; see store2's comment in kernel.cu). Every key belongs
    // to exactly one tile, so these are plain writes - no atomics, which is
    // what lets the scalar backward stay deterministic and is a genuine
    // advantage over FA2's atomicAdd-into-fp32-scratch dQ path.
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
                // Pre-store2 path, kept only for the A/B above.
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
// Forward (WMMA). Kept as the fallback for head_dims the register kernel is not
// instantiated for, and as the A/B reference for it.
//
// One WARP per query tile. blockDim.x == 32 * warps_per_block.
//
// Shared memory, all dynamic (sizes depend on head_dim) - see swa_mma_fwd_smem:
//   Qs [16 x hd]  half     the query tile
//   Ks [16 x hd]  half     current key chunk
//   Vs [16 x hd]  half     current value chunk
//   Ss [16 x 16]  float    scores, staged so the row-wise softmax is plain code
//   Os [16 x hd]  float    output accumulator, rescaled in place per chunk
//   ms/ls/as [16] float    online-softmax state + per-row rescale factor
//   krows/klast [16] int   the chunk's key sequence indices and last-axis coords
//
// The accumulator lives in SHARED rather than in a WMMA fragment because the
// fragment's element->row mapping is opaque under nvcuda::wmma, and the online
// softmax has to rescale per ROW between chunks. That is the remaining
// structural cost of this kernel - see "What still costs" at the bottom.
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
    // a runtime row, so they live in shared; a per-thread int[16] would be put
    // in local memory the moment its address is taken (PERFORMANCE_NOTES 4).
    int* qrows  = reinterpret_cast<int*>(as + SWA_MMA_TILE);
    int* krows  = qrows + SWA_MMA_TILE;
    int* kcoord = krows + SWA_MMA_TILE;

    // ---- decode the tile -------------------------------------------------
    // tile_id -> (row, tile_in_row); `row` indexes the product of all axes but
    // the last, `tile_in_row` the 16-query slab along the last axis.
    const int last_ax = num_spatial_dims - 1;
    const int G_last = spatial_dims[last_ax];
    const int row = tile_id / tiles_per_row;
    const int tile_in_row = tile_id % tiles_per_row;
    const int q_last0 = tile_in_row * SWA_MMA_TILE;
    // bh_base is the ROW index base and is used only for L and D, which stay
    // in [batch, heads, seq]. q/k/v/output/grad_* are addressed by stride so
    // the caller's [batch, seq, heads, head_dim] needs no transpose - see
    // swa_row_base in kernel.cu.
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
    // coordinates. Both are SHARED and warp-uniform: see mistake (2) above.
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
        // Rescale with ALL 32 lanes striding the row. Doing this inside the
        // `lane < 16` branch above left half the warp idle running a
        // head_dim-long serial loop, which measured 6-10x slower than the
        // scalar kernel it was meant to beat.
        swa_mma_rescale_rows(Os, as, head_dim, lane);
        __syncwarp();

        // P is now in Ss as fp32 probabilities; narrow it for the second GEMM.
        // Reuse Ks as scratch (its contents are dead once S is computed).
        // Ps is DENSE (ld 16): it feeds load_matrix_sync as an A-operand and is
        // never touched by the row-wise softmax, so it gains nothing from the
        // SWA_MMA_LDS padding and a dense 16x16 costs one fewer multiply here.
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
        // Widen the LAST axis to cover all 16 queries of the tile. Every other
        // axis keeps the shared window the helper produced - that is exactly
        // what makes the mask 1-D.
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
    // Rows whose softmax denominator is zero (or whose max never became finite)
    // must emit zeros, not NaN; fold that into the per-row reciprocal so the
    // vectorised writeback stays branch-free.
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
// Backward, dQ. Same tiling as the forward: 16 queries along the last axis, so
// the mask is again |q_last - k_last| <= r and nothing depends on rank.
//
// Three GEMMs per key chunk, all MMA:
//     S  = Q  @ K^T        -> P = exp(S*scale - m) / l
//     dP = dO @ V^T
//     dQ += dS @ K         where dS = P * (dP - D) * scale
//
// P is recomputed from L rather than stored, exactly as the scalar backward
// does - storing it would cost O(seq_len * window) memory.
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
    // bh_base is the ROW index base and is used only for L and D, which stay
    // in [batch, heads, seq]. q/k/v/output/grad_* are addressed by stride so
    // the caller's [batch, seq, heads, head_dim] needs no transpose - see
    // swa_row_base in kernel.cu.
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
// Backward, dK/dV. KEY-parallel, using the same symmetry the scalar backward
// relies on: the set of queries attending key j is compute_neighbor_ranges
// called with KEY coordinates. Tiling 16 keys along the last axis makes the
// attending-query union a box dilated by 2r on that axis only - the mirror of
// the forward - so the mask is again |q_last - k_last| <= r.
//
// Per query chunk, four MMA GEMMs:
//     S  = K @ Q^T   -> P = exp(S*scale - m[q]) / l[q]
//     dV += P  @ dO
//     dP = V @ dO^T
//     dK += dS @ Q   where dS = P * (dP - D[q]) * scale
//
// Every key is owned by exactly one tile, so the stores are plain writes: no
// atomics, matching the scalar backward's guarantee.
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
    // Ss (P) and Ts (dS) must BOTH stay live across the two GEMMs below, so the
    // narrowed operand and the GEMM result each get their own scratch rather
    // than aliasing one onto the other.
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
    // bh_base is the ROW index base and is used only for L and D, which stay
    // in [batch, heads, seq]. q/k/v/output/grad_* are addressed by stride so
    // the caller's [batch, seq, heads, head_dim] needs no transpose - see
    // swa_row_base in kernel.cu.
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

// ---------------------------------------------------------------------------
// WHAT STILL COSTS (measured on an A6000, and not yet
// addressed by the staging work above).
//
// Normalising the measured forward time by q-k pairs ACTUALLY ISSUED (not just
// the useful ones) gives 145-151 us per million pairs for this kernel against
// 156-173 for forward_kernel_grouped. Per pair processed, the tensor-core path
// and the scalar path cost the SAME. The whole ~4x forward loss at r=2 is the
// 4.4x tile waste; the tensor cores buy nothing, because ~1% of the issued
// instructions are HMMA.
//
// The structural reason is this file's choice of nvcuda::wmma. Because the
// accumulator fragment's element->row mapping is opaque under wmma, every chunk
// round-trips S, P and O through shared memory:
//
//     store_matrix_sync(Ss) -> row softmax in shared -> narrow to Ps in shared
//     -> mma -> store_matrix_sync -> read back -> accumulate into Os in shared
//
// FlashAttention-2 does none of that. Its accumulator, row max, row sum and P
// all live in REGISTERS for the whole K loop; shared memory holds only the K/V
// tiles. It can do that because mma.m16n8k16's f32 accumulator layout IS
// specified by the PTX ISA (each lane holds 2 rows x 2 cols; the four lanes of
// a quad span a row), so the row-wise max/sum is __shfl_xor_sync at offsets 2
// and 1 - FA2 spells this Allreduce<4> - and the alpha rescale is a plain
// register multiply.
//
// Moving to raw mma.m16n8k16 is therefore the change that would make this
// kernel worth its tile waste. It is an architecture change, not a cleanup, and
// is deliberately NOT bundled with the staging fixes above so the two can be
// measured apart.
// ---------------------------------------------------------------------------
