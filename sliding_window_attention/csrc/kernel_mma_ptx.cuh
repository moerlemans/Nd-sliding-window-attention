// Raw mma.m16n8k16 / ldmatrix / cp.async primitives.
//
// Unlike nvcuda::wmma, the raw instruction has a fragment layout fixed by the PTX
// ISA, so the row each accumulator register belongs to is known at compile time
// and the online softmax can stay in registers (as in FlashAttention-2).
//
// Fragment layouts (mma.m16n8k16, .f16/.bf16 inputs, .f32 accumulator),
// groupID = lane >> 2 (0..7), tig = lane & 3 (0..3):
//
// A, 16x16, row-major, 4 x b32 per lane (8 halves a0..a7):
//   a0,a1 -> row = groupID,     col = 2*tig
//   a2,a3 -> row = groupID + 8, col = 2*tig
//   a4,a5 -> row = groupID,     col = 2*tig + 8
//   a6,a7 -> row = groupID + 8, col = 2*tig + 8
// B, 16x8, col-major, 2 x b32 per lane (4 halves b0..b3):
//   b0,b1 -> row(k) = 2*tig,     col(n) = groupID
//   b2,b3 -> row(k) = 2*tig + 8, col(n) = groupID
// C/D, 16x8, 4 x f32 per lane (c0..c3):
//   c0,c1 -> row = groupID,     col = 2*tig
//   c2,c3 -> row = groupID + 8, col = 2*tig
//
// Consequences:
//   1. Each lane's accumulators cover two rows (groupID, groupID+8): the softmax
//      state is 2 floats per lane.
//   2. A quad (same groupID) holds all 8 columns of a row, so a row max/sum is a
//      4-lane __shfl_xor_sync reduction.
//   3. Two adjacent C tiles (cols 0-7, 8-15) have exactly the layout of one A
//      fragment, so scores become the next GEMM's A operand by a register pack.
// swa_mma_probe_layout() (kernel_mma.cuh) asserts these layouts on-device.

#pragma once

#include <cstdint>

// SWA_ARCH is defined here, in the lowest-level header. It must not depend on
// include order: an undefined SWA_ARCH in #if silently evaluates to 0, which
// compiles every primitive below to its zeroing fallback stub.
#if !defined(SWA_ARCH)
#  if defined(__CUDA_ARCH__)
#    define SWA_ARCH __CUDA_ARCH__
#  else
#    define SWA_ARCH 0
#  endif
#endif

// mma.m16n8k16 needs sm_80+ for fp16 as well as bf16; sm_75 only has the smaller
// m8n8k4/m16n8k8 shapes. ldmatrix is sm_75+.
#define SWA_PTX_LDMATRIX_OK (SWA_ARCH >= 750)
#define SWA_PTX_MMA_F16_OK  (SWA_ARCH >= 800)
#define SWA_PTX_MMA_BF16_OK (SWA_ARCH >= 800)

// ldmatrix: each of lanes [0, 8*n) supplies the address of one row of one 8x8
// b16 matrix; the result is already in mma fragment order. `.trans` returns the
// transpose, feeding a row-major [key][dim] tile to a GEMM that wants it col-major.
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

__device__ __forceinline__ void swa_ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
#if SWA_PTX_LDMATRIX_OK
    const uint32_t a = swa_smem_addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void)p;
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

// mma.m16n8k16: D = A(16x16) * B(16x8) + C, fp32 accumulate. Overloaded on the
// c10 scalar type so call sites never spell .f16/.bf16. Both bodies compile away
// below their minimum arch (the host dispatcher never launches them there).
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

// cp.async: global -> shared without a register round trip, asynchronously, so the
// next key chunk's load overlaps this chunk's mma work (with double buffering).
//
// Predicated via src-size, not a branch: `src_size = pred ? 16 : 0` zero-fills the
// destination without reading out-of-range global memory.
//
// .ca (cache in L1), not FlashAttention's .cg: adjacent query tiles of a sliding
// window share keys, so K/V lines are reused from L1. .cg was measurably slower.
#define SWA_PTX_CP_ASYNC_OK (SWA_ARCH >= 800)

__device__ __forceinline__ void swa_cp_async_16(void* smem, const void* gmem, bool pred) {
#if SWA_PTX_CP_ASYNC_OK
    const uint32_t s = swa_smem_addr(smem);
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(s), "l"(gmem), "r"(src_size));
#else
    // Synchronous fallback with the same zero-fill semantics.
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

// Row reductions over the accumulator: a row of a C tile is spread across the 4
// lanes of a quad, so a row max/sum is __shfl_xor_sync at offsets 2 and 1.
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

// Which (row, col) of a 16x8 C tile accumulator register `i` holds; shared by the
// kernels and the layout probe.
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

// Two adjacent C tiles (cols 0-7 and 8-15) are one A fragment (consequence 3 above).
template <typename scalar_t>
__device__ __forceinline__ void swa_acc_to_a_frag(
    uint32_t (&a)[4], const float (&lo)[4], const float (&hi)[4]) {
    a[0] = swa_pack2(lo[0], lo[1], (scalar_t*)nullptr);   // row g,   col 2t, 2t+1
    a[1] = swa_pack2(lo[2], lo[3], (scalar_t*)nullptr);   // row g+8, col 2t, 2t+1
    a[2] = swa_pack2(hi[0], hi[1], (scalar_t*)nullptr);   // row g,   col 2t+8, +9
    a[3] = swa_pack2(hi[2], hi[3], (scalar_t*)nullptr);   // row g+8, col 2t+8, +9
}

// The layout probe kernel lives in kernel_mma.cuh: it needs swa_mma_reg_ok /
// swa_mma_type, defined there.
