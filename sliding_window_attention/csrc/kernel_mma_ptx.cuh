// ============================================================================
// Raw mma.m16n8k16 / ldmatrix primitives.
//
// WHY THIS EXISTS, given kernel_mma.cuh already had a working WMMA kernel.
//
// nvcuda::wmma hides the fragment layouts, and that is exactly the wrong
// trade for an online-softmax attention kernel. Because the accumulator's
// element->row mapping is opaque under wmma, the score matrix, the probability
// matrix and the output accumulator all had to be round-tripped through shared
// memory once per key chunk so that a per-ROW softmax rescale could be written
// as plain code. Measured on an A6000, that scaffolding was ~98%
// of the issued instructions: ~16 HMMA out of ~690 warp issues per 16x16 chunk.
//
// With the raw instruction the layout is SPECIFIED by the PTX ISA, so the row a
// register belongs to is known at compile time and the whole softmax collapses
// into registers plus two shuffles. That is what FlashAttention-2 does; its
// Allreduce<4> (utils.h) is precisely the quad reduction below.
//
// ---------------------------------------------------------------------------
// FRAGMENT LAYOUTS (PTX ISA, mma.m16n8k16, .f16/.bf16 inputs, .f32 accumulator)
//
//   groupID = laneid >> 2          (0..7)
//   tig     = laneid & 3           (thread-in-group, 0..3)
//
// A, 16x16, row-major, 4 x b32 per lane (8 halves a0..a7):
//   a0,a1 -> row = groupID,     col = 2*tig
//   a2,a3 -> row = groupID + 8, col = 2*tig
//   a4,a5 -> row = groupID,     col = 2*tig + 8
//   a6,a7 -> row = groupID + 8, col = 2*tig + 8
//
// B, 16x8, col-major, 2 x b32 per lane (4 halves b0..b3):
//   b0,b1 -> row(k) = 2*tig,     col(n) = groupID
//   b2,b3 -> row(k) = 2*tig + 8, col(n) = groupID
//
// C/D, 16x8, 4 x f32 per lane (c0..c3):
//   c0,c1 -> row = groupID,     col = 2*tig
//   c2,c3 -> row = groupID + 8, col = 2*tig
//
// TWO CONSEQUENCES THE WHOLE RESTRUCTURE RESTS ON:
//
//   1. Every lane's four accumulator registers cover exactly TWO rows
//      (groupID and groupID+8), two columns each. So the online-softmax state
//      is 2 floats per lane, in registers - not 16 floats in shared.
//
//   2. The four lanes of a quad (same groupID, tig = 0..3) between them hold
//      all 8 columns of a row. So a row-wise max or sum is a reduction over 4
//      lanes: __shfl_xor_sync at offset 2 then 1. No memory traffic at all.
//
//   3. (falls out) Two adjacent C tiles, columns 0-7 and 8-15, have exactly the
//      register->(row,col) mapping of one A fragment. So converting scores to
//      the next GEMM's A operand is a register pack, never a shared round-trip.
//      FA2 spells this convert_layout_acc_Aregs.
//
// The layout above was cross-checked against the PTX ISA fragment tables, the
// CUTLASS warp-level MMA docs, and FA2's own Allreduce<4>/convert_layout_acc_*;
// swa_mma_probe_layout() below lets a test assert it on the actual device rather
// than trusting any of them.
// ============================================================================

#pragma once

#include <cstdint>

// SWA_ARCH is defined HERE, in the lowest-level header, and guarded - not left
// to whoever includes this.
//
// It was originally defined only in kernel_mma.cuh, below this #include. An
// undefined identifier in #if evaluates to 0 SILENTLY, so every
// `SWA_ARCH >= 750` below was false, every primitive compiled to its fallback
// stub, and the kernel produced all zeros while still compiling clean and
// reporting plausible register usage. Nothing warned. Hence the guard and the
// #error: this must never again depend on include order.
#if !defined(SWA_ARCH)
#  if defined(__CUDA_ARCH__)
#    define SWA_ARCH __CUDA_ARCH__
#  else
#    define SWA_ARCH 0
#  endif
#endif

// ARCH REQUIREMENTS - measured against ptxas, not assumed.
//
// `mma.m16n8k16` is **sm_80 or higher, for fp16 as well as bf16**. Turing
// (sm_75) has tensor cores and ldmatrix, but only the smaller fp16 shapes
// (m8n8k4, m16n8k8); asking it for m16n8k16 fails at assembly time with
//   "Feature '.m16n8k16' requires .target sm_80 or higher".
//
// Consequence worth stating plainly: an sm_75 GPU cannot compile OR run
// this kernel, so it cannot be correctness-tested locally at all. Its tests
// have to run on the A6000 (sm_86). Supporting Turing would mean a second
// fragment layout for m16n8k8 - deliberately not done.
#define SWA_PTX_LDMATRIX_OK (SWA_ARCH >= 750)
#define SWA_PTX_MMA_F16_OK  (SWA_ARCH >= 800)
#define SWA_PTX_MMA_BF16_OK (SWA_ARCH >= 800)

// ---------------------------------------------------------------------------
// ldmatrix. Each of lanes [0, 8*n) supplies the address of one ROW of one 8x8
// b16 matrix; the instruction returns it already permuted into mma fragment
// order. `.trans` returns the transpose, which is how a row-major [key][dim]
// tile is fed to a GEMM that wants it column-major - the operation that would
// otherwise need a separate transposed copy in shared memory.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t swa_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void swa_ldmatrix_x4(uint32_t (&r)[4], const void* p) {
#if SWA_PTX_LDMATRIX_OK
    const uint32_t a = swa_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void)p;
#endif
}

__device__ __forceinline__ void swa_ldmatrix_x2(uint32_t (&r)[2], const void* p) {
#if SWA_PTX_LDMATRIX_OK
    const uint32_t a = swa_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#else
    r[0] = r[1] = 0u; (void)p;
#endif
}

__device__ __forceinline__ void swa_ldmatrix_x2_trans(uint32_t (&r)[2], const void* p) {
#if SWA_PTX_LDMATRIX_OK
    const uint32_t a = swa_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
#else
    r[0] = r[1] = 0u; (void)p;
#endif
}

// ---------------------------------------------------------------------------
// mma.m16n8k16. D = A(16x16) * B(16x8) + C, fp32 accumulate.
//
// Overloaded on the c10 scalar type rather than on the storage type, so a call
// site never has to spell the .f16/.bf16 suffix. Both bodies compile away below
// their minimum arch (the host dispatcher never launches them there).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void swa_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
    const float (&c)[4], c10::Half*) {
#if SWA_PTX_MMA_F16_OK
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void swa_mma_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
    const float (&c)[4], c10::BFloat16*) {
#if SWA_PTX_MMA_BF16_OK
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    d[0] = d[1] = d[2] = d[3] = 0.0f; (void)a; (void)b; (void)c;
#endif
}

// ---------------------------------------------------------------------------
// cp.async: global -> shared WITHOUT a register round trip, and asynchronously,
// so the next key chunk's load overlaps this chunk's mma work.
//
// The synchronous staging path is LDG -> register -> STS, which puts the global
// latency squarely on the critical path: every chunk is
//     LDG | STS | barrier | ldmatrix | mma
// with nothing to hide the first step behind. FA2 avoids that with exactly this
// instruction (SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, kernel_traits.h) plus
// double buffering, and it is the last structural difference in the staging path.
//
// PREDICATION VIA SRC-SIZE, not a branch. cp.async takes a source size that may
// be smaller than the destination size; the remainder is zero-filled. So
// `src_size = pred ? 16 : 0` gives a zero-filled destination without reading
// out-of-range global memory and without diverging - which is what the padding
// rows of a short key chunk need. CUTLASS predicates its copies the same way.
//
// .ca (cache-all) rather than FA2's .cg, and the reason is a real difference
// between the two kernels rather than a preference.
//
// FA2 chooses .cg with the comment that "threadblocks won't read from the same
// address", so keeping the line in L1 buys nothing. That is true for dense
// attention, where each block owns a disjoint slice of K/V. It is FALSE here:
// the whole point of a sliding window is that ADJACENT QUERY TILES SHARE KEYS.
// At radius r, a key is in the union box of ~(2r+1) neighbouring tiles, so the
// L1 hit rate on K/V is high and bypassing L1 throws away reuse that FA2 does
// not have in the first place.
//
// Measured: with .cg the double-buffered forward ran 11-28% SLOWER than the
// synchronous single-buffered version at every size.
#define SWA_PTX_CP_ASYNC_OK (SWA_ARCH >= 800)

__device__ __forceinline__ void swa_cp_async_16(void* smem, const void* gmem, bool pred) {
#if SWA_PTX_CP_ASYNC_OK
    const uint32_t s = swa_smem_addr(smem);
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(s), "l"(gmem), "r"(src_size));
#else
    // Synchronous fallback so a caller does not need two code paths. Still
    // zero-fills on !pred, so the semantics match exactly.
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (pred) v = *reinterpret_cast<const uint4*>(gmem);
    *reinterpret_cast<uint4*>(smem) = v;
#endif
}

// Close the current batch of cp.async copies, and wait until all but the most
// recent `N` committed groups have landed. N=0 waits for everything; N=1 leaves
// one group in flight, which is what double buffering wants.
__device__ __forceinline__ void swa_cp_async_commit() {
#if SWA_PTX_CP_ASYNC_OK
    asm volatile("cp.async.commit_group;");
#endif
}

template <int N>
__device__ __forceinline__ void swa_cp_async_wait() {
#if SWA_PTX_CP_ASYNC_OK
    asm volatile("cp.async.wait_group %0;" :: "n"(N));
#endif
}

// ---------------------------------------------------------------------------
// Row reductions over the accumulator.
//
// A row of a C tile is spread across the 4 lanes of a quad, so a row-wise max
// or sum is __shfl_xor_sync at offsets 2 and 1 - nothing else. This is the
// single mechanism that lets the online softmax live in registers, and it is
// FA2's Allreduce<4>.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float swa_quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 2));
    x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1));
    return x;
}

__device__ __forceinline__ float swa_quad_sum(float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 2);
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x;
}

// Which (row, col) of a 16x8 C tile does accumulator register `i` hold?
// Spelled as functions so the kernel reads like the ISA table above and the
// probe below can check the same expressions the kernel uses.
__device__ __forceinline__ int swa_c_row(int lane, int i) { return (lane >> 2) + ((i < 2) ? 0 : 8); }
__device__ __forceinline__ int swa_c_col(int lane, int i) { return ((lane & 3) << 1) + (i & 1); }

// Pack two fp32 accumulator values into the b32 an A fragment wants.
__device__ __forceinline__ uint32_t swa_pack2(float x, float y, c10::Half*) {
    const __half2 h = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t swa_pack2(float x, float y, c10::BFloat16*) {
#if SWA_ARCH >= 800
    const __nv_bfloat162 b = __floats2bfloat162_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&b);
#else
    (void)x; (void)y; return 0u;
#endif
}

// Two adjacent C tiles (cols 0-7 and 8-15) ARE one A fragment - see consequence
// (3) at the top. Register pack only; this is the shared-memory round trip that
// the WMMA version could not avoid.
template <typename scalar_t>
__device__ __forceinline__ void swa_acc_to_a_frag(
    uint32_t (&a)[4], const float (&lo)[4], const float (&hi)[4]) {
    a[0] = swa_pack2(lo[0], lo[1], (scalar_t*)nullptr);   // row g,   col 2t, 2t+1
    a[1] = swa_pack2(lo[2], lo[3], (scalar_t*)nullptr);   // row g+8, col 2t, 2t+1
    a[2] = swa_pack2(hi[0], hi[1], (scalar_t*)nullptr);   // row g,   col 2t+8, +9
    a[3] = swa_pack2(hi[2], hi[3], (scalar_t*)nullptr);   // row g+8, col 2t+8, +9
}

// The layout PROBE kernel lives in kernel_mma.cuh, not here: it needs
// swa_mma_reg_ok / swa_mma_type, which are defined there. Keeping it here and
// reaching forward would be the same include-order trap the SWA_ARCH guard
// above exists to prevent -- and it bit once already.
