// native/tblk.cu — see tblk.h.
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <vector>

#include <cuda_fp16.h>

#include "native/tblk.h"

namespace ajinative {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define TBLK_OK 0
#else
#define TBLK_OK 1
#endif

struct BlkP {
    const half *a1;
    int sa1;
    const uint4 *w1;
    const float *b1;
    half *x;
    int sx, M;
    const float *lg, *lb;
    float eps;
    int C;
    const uint4 *w2;
    const float *b2;
    int np16;  // w2's Npad / 16
    half *out;
    int so;
    const float *og, *ob;
    float oeps;
    int oc0;
    const half *asub, *add1;
    int s1;
    half *xo;  // where the pre-GEMM's z goes (x, or another map)
    int uw;    // the unpack-and-shift A's map width (UNZ)
    int pf;    // > 0: prefetch into L2 the token rows of block blockIdx.x + pf (a wave ahead)
    // GT: a1 times sigmoid(LN_0(x) W0 + b0) before the pre-GEMM (w0: 128 columns, np0 its matrix's Npad / 16)
    const uint4 *w0;
    const float *b0, *lg0, *lb0;
    float eps0;
    int np0;
    int rev;  // blocks in reverse order (the prefetch looks back)
    // EX 1 (FlashRelay v2's bounded Q/K norm): heads, and each head's q run's 1 / scale^2 (q is stored pre-scaled)
    int qkh;
    float qkf[6];
};

__device__ __forceinline__ void cp16(void *dst, const void *src)
{
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack2(float a, float b)
{
    const half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&h);
}
__device__ __forceinline__ float2 unpack2(uint32_t u)
{
    return __half22float2(*reinterpret_cast<const half2 *>(&u));
}
__device__ __forceinline__ uint4 ld128(const half *p, bool ok) { return ok ? *reinterpret_cast<const uint4 *>(p) : make_uint4(0u, 0u, 0u, 0u); }
__device__ __forceinline__ void st128(half *p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) { *reinterpret_cast<uint4 *>(p) = make_uint4(a, b, c, d); }
__device__ __forceinline__ uint32_t h2sub(uint32_t a, uint32_t b)
{
    const half2 d = __hsub2(*reinterpret_cast<const half2 *>(&a), *reinterpret_cast<const half2 *>(&b));
    return *reinterpret_cast<const uint32_t *>(&d);
}
__device__ __forceinline__ uint32_t comp(const uint4 &u, int q) { return q == 0 ? u.x : q == 1 ? u.y : q == 2 ? u.z : u.w; }
// 16-byte I/O: in every 32 columns, the fragments' logical column 8q + 2t + e (n8 tile q, lane t of a quad)
// is the physical column 8t + 2q + e, so a lane's values of 4 tiles are 16 contiguous bytes. tblk_mat
// permutes the weights' rows and columns the same way, so the products are the model's.
__device__ __forceinline__ uint32_t ld32(const half *p, bool ok) { return ok ? *reinterpret_cast<const uint32_t *>(p) : 0u; }
// exact GELU within 1e-7 (absolute) with one exp2 and no erff: x+ - (a/2) 2^(-a p(a)), a = min(|x|, 8)
__device__ __forceinline__ float gelu(float x)
{
    const float a = fminf(fabsf(x), 8.f);
    const float p = fmaf(a, fmaf(a, fmaf(a, fmaf(a, fmaf(a, -0.000029923910915f, 0.00073987222277f), -0.0079774577171f), 0.053238179535f), 0.45891568065f),
                         1.1511471272f);
    // (a / 2) 2^(-a p) as a 2^(-a p - 1), the exponent in one FMA; ex2's FTZ form (|a p| < 13: no denormal range check)
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(fmaf(-a, p, -1.f)));
    return fmaf(-a, e, fmaxf(x, 0.f));
}
__device__ __forceinline__ float quad_sum(float v)
{
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

// LayerNorm of rows g (a[.][0], a[.][2]) and g + 8 (a[.][1], a[.][3]) over the first C of KT * 16 channels,
// in place in the fragments.
template <int KT>
__device__ __forceinline__ void ln_frag(uint32_t (&a)[KT][4], int C, const float *lg, const float *lb, float eps, int t)  // lg, lb: shared, KT * 16 (zero past C)
{
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < KT; k++) {
        const float2 p = unpack2(a[k][0]), q = unpack2(a[k][2]), r = unpack2(a[k][1]), u = unpack2(a[k][3]);
        s0 += p.x + p.y + q.x + q.y;
        s1 += r.x + r.y + u.x + u.y;
    }
    const float inv = 1.f / (float)C;
    const float m0 = quad_sum(s0) * inv, m1 = quad_sum(s1) * inv;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int k = 0; k < KT; k++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int c = 32 * (k >> 1) + 8 * t + 2 * ((k & 1) * 2 + h);  // the physical column (see pcol)
            const float2 p = unpack2(a[k][h * 2]), r = unpack2(a[k][h * 2 + 1]);
            const float e0 = c < C ? 1.f : 0.f, e1 = c + 1 < C ? 1.f : 0.f;
            v0 += e0 * (p.x - m0) * (p.x - m0) + e1 * (p.y - m0) * (p.y - m0);
            v1 += e0 * (r.x - m1) * (r.x - m1) + e1 * (r.y - m1) * (r.y - m1);
        }
    const float i0 = rsqrtf(quad_sum(v0) * inv + eps), i1 = rsqrtf(quad_sum(v1) * inv + eps);
#pragma unroll
    for (int k = 0; k < KT; k++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int c = 32 * (k >> 1) + 8 * t + 2 * ((k & 1) * 2 + h);
            const float2 gg = *reinterpret_cast<const float2 *>(lg + c), bb = *reinterpret_cast<const float2 *>(lb + c);
            const float2 p = unpack2(a[k][h * 2]), r = unpack2(a[k][h * 2 + 1]);
            a[k][h * 2] = pack2((p.x - m0) * i0 * gg.x + bb.x, (p.y - m0) * i0 * gg.y + bb.y);
            a[k][h * 2 + 1] = pack2((r.x - m1) * i1 * gg.x + bb.x, (r.y - m1) * i1 * gg.y + bb.y);
        }
}

// FlashRelay v2's Q/K norm (k_blk EX 1): the first piece (8 columns) of piece pi's 24-column q or k run, or -1 (per head h
// [q 24 | k 24 | v 32] at 80 h, heads of them)
__device__ __forceinline__ int qk_run(int pi, int heads)
{
    const int hh = pi / 10, wv = pi % 10;
    return hh < heads && wv < 6 ? hh * 10 + (wv / 3) * 3 : -1;
}
// FlashRelay v2's RMS conditioning x / sqrt(1 + mean(x^2)) over C channels (fp32), rows g and g + 8, in place
template <int KT>
__device__ __forceinline__ void rms_frag(uint32_t (&a)[KT][4], int C)
{
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int k = 0; k < KT; k++) {
        const float2 p = unpack2(a[k][0]), q = unpack2(a[k][2]), r = unpack2(a[k][1]), u = unpack2(a[k][3]);
        s0 += p.x * p.x + p.y * p.y + q.x * q.x + q.y * q.y;
        s1 += r.x * r.x + r.y * r.y + u.x * u.x + u.y * u.y;
    }
    const float inv = 1.f / (float)C, i0 = rsqrtf(1.f + quad_sum(s0) * inv), i1 = rsqrtf(1.f + quad_sum(s1) * inv);
#pragma unroll
    for (int k = 0; k < KT; k++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float2 p = unpack2(a[k][h * 2]), r = unpack2(a[k][h * 2 + 1]);
            a[k][h * 2] = pack2(p.x * i0, p.y * i0);
            a[k][h * 2 + 1] = pack2(r.x * i1, r.y * i1);
        }
}

__device__ __forceinline__ void mma16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One n8 tile's accumulators: fp32 {row g: c0, c1; row g + 8: c2, c3}, or fp16 pairs {row g, row g + 8}.
template <bool A16>
struct Acc;
template <>
struct Acc<false> {
    float c[4];
    __device__ __forceinline__ void zero() { c[0] = c[1] = c[2] = c[3] = 0.f; }
    __device__ __forceinline__ void mma(const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { ajinative::mma(c, a, b0, b1); }
    __device__ __forceinline__ void get(float (&e)[4]) const { e[0] = c[0], e[1] = c[1], e[2] = c[2], e[3] = c[3]; }
};
template <>
struct Acc<true> {
    uint32_t c[2];
    __device__ __forceinline__ void zero() { c[0] = c[1] = 0u; }
    __device__ __forceinline__ void mma(const uint32_t (&a)[4], uint32_t b0, uint32_t b1) { mma16(c, a, b0, b1); }
    __device__ __forceinline__ void get(float (&e)[4]) const
    {
        const float2 p = unpack2(c[0]), q = unpack2(c[1]);
        e[0] = p.x, e[1] = p.y, e[2] = q.x, e[3] = q.y;
    }
};

// KT: the stream's padded width / 16. PRE: the pre-GEMM. NC2: w2's 64-column chunks; NH of them (the
// last) LayerNormed. A16: fp16 accumulation (full tensor rate on GeForce; fp32 sums run at half).
// 8 warps, 16 tokens each. EX 1: FlashRelay v2's Q/K norm on the stored output (qkvg: per head h [q 24 | k 24 | v 32]
// at 80 h, each 24-column run scaled by sqrt(2) / sqrt(1 + mean(run^2)); a run across two chunks is held over).
// EX 2: a plain GEMM's A RMS-conditioned first (rms_frag).
template <int KT, bool PRE, int NC2, int NH, int ACT, bool A16, bool UNZ = false, bool GT = false, int EX = 0>
__global__ void __launch_bounds__(256, KT <= 8 && (A16 || (!PRE && NC2 <= 2)) ? 2 : 1) k_blk(BlkP p)
{
#if TBLK_OK
    constexpr int CH = KT * 128, NG = GT ? KT / 4 : 0, N1 = NG + (PRE ? KT / 4 : 0), NCH = N1 + NC2;  // uint4 per chunk; chunks
    constexpr int NB2 = NC2 * 64, NB1 = PRE ? KT * 16 : 0, NOL = NH * 64, NBG = GT ? KT * 16 : 0;
    extern __shared__ __align__(16) uint4 smb[];
    float *sb2 = reinterpret_cast<float *>(smb + 2 * CH), *sb1 = sb2 + NB2, *sog = sb1 + NB1, *sob = sog + NOL, *slg = sob + NOL, *slb = slg + KT * 16;
    float *sgb = slb + KT * 16, *sg0 = sgb + NBG, *sb0 = sg0 + NBG;  // GT: the gate's bias, its LayerNorm's
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int bid = p.rev ? (int)(gridDim.x - 1 - blockIdx.x) : (int)blockIdx.x;
    const int r0 = bid * 128 + warp * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < p.M, v1 = r1 < p.M;
    auto load = [&](int c, int buf) {
        const uint4 *src = c < NG ? p.w0 : c < N1 ? p.w1 : p.w2;
        const int np16 = c < NG ? p.np0 : c < N1 ? KT : p.np16, j = c < NG ? c : c < N1 ? c - NG : c - N1;
        uint4 *dst = smb + buf * CH;
        for (int i = tid; i < CH; i += 256) cp16(dst + i, src + ((size_t)((i >> 7) * np16 + j * 4) * 32 + (i & 127)));
        cp_commit();
    };
    load(0, 0);
    if (!UNZ && p.pf && (int)blockIdx.x + p.pf < (int)gridDim.x) {
        // the block a wave from now finds its A rows in L2 (each block's start waits on them from DRAM)
        const int rr = (p.rev ? bid - p.pf : bid + p.pf) * 128 + (tid >> 1);
        if (rr < p.M) {
            const half *q = (PRE ? p.a1 : p.x) + (size_t)rr * (PRE ? p.sa1 : p.sx) + (tid & 1) * 64;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(q));
        }
    }
    for (int i = tid; i < NB2; i += 256) sb2[i] = p.b2 ? p.b2[i] : 0.f;
    if (PRE)
        for (int i = tid; i < NB1; i += 256) sb1[i] = p.b1[i];
    if (GT)
        for (int i = tid; i < NBG; i += 256) sgb[i] = p.b0[i], sg0[i] = p.lg0[i], sb0[i] = p.lb0[i];
    if (NH)
        for (int i = tid; i < NOL; i += 256) sog[i] = p.og[i], sob[i] = p.ob[i];
    if (p.lg)
        for (int i = tid; i < KT * 16; i += 256) slg[i] = i < p.C ? p.lg[i] : 0.f, slb[i] = i < p.C ? p.lb[i] : 0.f;
    uint32_t a[KT][4];
    {
        const half *src = PRE ? p.a1 : p.x;
        const int ss = PRE ? p.sa1 : p.sx;
        const half *q0 = src + (size_t)(v0 ? r0 : 0) * ss + 8 * t, *q1 = src + (size_t)(v1 ? r1 : 0) * ss + 8 * t;
        // UNZ: element 4 c + p of a token from token (i + sy - 1, k + sx - 1)'s element 4 c + 3 - p (p = 2 sy + sx)
        auto unz = [&](int r, bool ok, int col) -> uint4 {
            const int ti = r / p.uw, tk = r % p.uw;
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int ph = 0; ph < 4; ph++) {
                const int sy = ph >> 1, sx = ph & 1, yi = ti + sy - 1, xk = tk + sx - 1;
                const bool in = ok && yi >= 0 && xk >= 0;
                const uint4 u = ld128(src + (size_t)(in ? yi * p.uw + xk : 0) * ss + col, in);
                const half *e = reinterpret_cast<const half *>(&u);
                // elements ph and 4 + ph of the chunk: e[3 - ph], e[7 - ph]
                half *oh = reinterpret_cast<half *>(o);
                oh[ph] = e[3 - ph];
                oh[4 + ph] = e[7 - ph];
            }
            return make_uint4(o[0], o[1], o[2], o[3]);
        };
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = UNZ ? unz(r0, v0, 32 * m + 8 * t) : ld128(q0 + 32 * m, v0), u1 = UNZ ? unz(r1, v1, 32 * m + 8 * t) : ld128(q1 + 32 * m, v1);
            a[2 * m][0] = u0.x, a[2 * m][2] = u0.y, a[2 * m + 1][0] = u0.z, a[2 * m + 1][2] = u0.w;
            a[2 * m][1] = u1.x, a[2 * m][3] = u1.y, a[2 * m + 1][1] = u1.z, a[2 * m + 1][3] = u1.w;
        }
        if (!PRE && p.asub) {
#pragma unroll
            for (int m = 0; m < KT / 2; m++) {
                const uint4 u0 = ld128(p.asub + (size_t)(v0 ? r0 : 0) * p.sx + 8 * t + 32 * m, v0), u1 = ld128(p.asub + (size_t)(v1 ? r1 : 0) * p.sx + 8 * t + 32 * m, v1);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    uint32_t &d0 = a[2 * m + (q >> 1)][(q & 1) * 2], &d1 = a[2 * m + (q >> 1)][(q & 1) * 2 + 1];
                    d0 = h2sub(d0, comp(u0, q));
                    d1 = h2sub(d1, comp(u1, q));
                }
            }
        }
    }
    uint32_t xr[PRE ? KT * 2 : 1][2];  // the residual, read early (GT: after the gate GEMM, ga holding it before)
    uint32_t ga[GT ? KT : 1][4];  // GT: the gate GEMM's A
    auto load_xr = [&]() {
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = ld128(p.x + (size_t)(v0 ? r0 : 0) * p.sx + 32 * m + 8 * t, v0), u1 = ld128(p.x + (size_t)(v1 ? r1 : 0) * p.sx + 32 * m + 8 * t, v1);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                xr[(4 * m + q) % (PRE ? KT * 2 : 1)][0] = comp(u0, q);
                xr[(4 * m + q) % (PRE ? KT * 2 : 1)][1] = comp(u1, q);
            }
        }
    };
    if constexpr (GT) {
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = ld128(p.x + (size_t)(v0 ? r0 : 0) * p.sx + 32 * m + 8 * t, v0), u1 = ld128(p.x + (size_t)(v1 ? r1 : 0) * p.sx + 32 * m + 8 * t, v1);
            ga[(2 * m) % (GT ? KT : 1)][0] = u0.x, ga[(2 * m) % (GT ? KT : 1)][2] = u0.y, ga[(2 * m + 1) % (GT ? KT : 1)][0] = u0.z, ga[(2 * m + 1) % (GT ? KT : 1)][2] = u0.w;
            ga[(2 * m) % (GT ? KT : 1)][1] = u1.x, ga[(2 * m) % (GT ? KT : 1)][3] = u1.y, ga[(2 * m + 1) % (GT ? KT : 1)][1] = u1.z, ga[(2 * m + 1) % (GT ? KT : 1)][3] = u1.w;
        }
    } else if (PRE) {
        load_xr();
    }
    if (false)
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = ld128(p.x + (size_t)(v0 ? r0 : 0) * p.sx + 32 * m + 8 * t, v0), u1 = ld128(p.x + (size_t)(v1 ? r1 : 0) * p.sx + 32 * m + 8 * t, v1);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                xr[(4 * m + q) % (PRE ? KT * 2 : 1)][0] = comp(u0, q);
                xr[(4 * m + q) % (PRE ? KT * 2 : 1)][1] = comp(u1, q);
            }
        }
    if (!PRE && p.lg) {
        __syncthreads();  // slg, slb
        ln_frag<KT>(a, p.C, slg, slb, p.eps, t);
    }
    if constexpr (EX == 2) rms_frag<KT>(a, p.C);
    [[maybe_unused]] float qcr0 = 0.f, qcr1 = 0.f;  // EX 1: a run's sum of squares carried from the last chunk (rows g, g + 8)
    [[maybe_unused]] uint32_t hq[2][4];              // EX 1: the lane's piece of that run in the last chunk (rows g, g + 8)
    Acc<A16> z[PRE ? KT * 2 : 1];  // the pre-GEMM's output, n8 tile by n8 tile
    uint32_t h[NH ? NH * 8 : 1][2];  // the held output chunks (fp16 pairs, rows g and g + 8)
#pragma unroll
    for (int c = 0; c < NCH; c++) {
        cp_wait0();
        __syncthreads();
        if (c + 1 < NCH) load(c + 1, (c + 1) & 1);
        if (GT && c < NG) {
            if constexpr (GT) if (c == 0) {
                // the gate's A: LN_0 of the residual
                ln_frag<GT ? KT : 1>(ga, KT * 16, sg0, sb0, p.eps0, t);
            }
            Acc<A16> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
            const uint4 *B = smb + (c & 1) * CH;
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = B[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(ga[k % (GT ? KT : 1)], b.x, b.y);
                    acc[2 * n + 1].mma(ga[k % (GT ? KT : 1)], b.z, b.w);
                }
            if (c == NG - 1) load_xr();  // the residual again (an L2 hit), for the pre-GEMM's epilogue
            // n8 tile n: logical columns 64 c + 8 n + 2 t, a1's fragment element of the same columns
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const int col = 64 * c + 8 * n + 2 * t, k2 = 4 * c + (n >> 1);
                float e[4];
                acc[n].get(e);
                // the logits rounded to fp16 (as stored before), the sigmoid and the product in fp32
                const float2 l0 = unpack2(pack2(e[0] + sgb[col], e[1] + sgb[col + 1])), l1 = unpack2(pack2(e[2] + sgb[col], e[3] + sgb[col + 1]));
                const float2 o0 = unpack2(a[k2][(n & 1) * 2]), o1 = unpack2(a[k2][(n & 1) * 2 + 1]);
                a[k2][(n & 1) * 2] = pack2(o0.x / (1.f + __expf(-l0.x)), o0.y / (1.f + __expf(-l0.y)));
                a[k2][(n & 1) * 2 + 1] = pack2(o1.x / (1.f + __expf(-l1.x)), o1.y / (1.f + __expf(-l1.y)));
            }
            continue;
        }
        if (PRE && c == N1) {
            // z = fp16(acc + b1 + x), stored over x; then its LayerNorm as the A fragments
#pragma unroll
            for (int n = 0; n < KT * 2; n++) {
                const int col = n * 8 + 2 * t;
                const float bb0 = sb1[col], bb1 = sb1[col + 1];
                float e[4];
                z[n % (PRE ? KT * 2 : 1)].get(e);
                const float2 x0 = unpack2(xr[n % (PRE ? KT * 2 : 1)][0]), x1 = unpack2(xr[n % (PRE ? KT * 2 : 1)][1]);
                const uint32_t u0 = pack2(e[0] + bb0 + x0.x, e[1] + bb1 + x0.y), u1 = pack2(e[2] + bb0 + x1.x, e[3] + bb1 + x1.y);
                a[n >> 1][(n & 1) * 2] = u0;
                a[n >> 1][(n & 1) * 2 + 1] = u1;
            }
#pragma unroll
            for (int m = 0; m < KT / 2; m++) {
                if (v0) st128(p.xo + (size_t)r0 * p.sx + 32 * m + 8 * t, a[2 * m][0], a[2 * m][2], a[2 * m + 1][0], a[2 * m + 1][2]);
                if (v1) st128(p.xo + (size_t)r1 * p.sx + 32 * m + 8 * t, a[2 * m][1], a[2 * m][3], a[2 * m + 1][1], a[2 * m + 1][3]);
            }
            ln_frag<KT>(a, p.C, slg, slb, p.eps, t);
        }
        // BI: the fp16 sums start from the bias (as TensorRT's), so a plain output needs no epilogue arithmetic
        constexpr bool BI = A16 && !PRE && ACT == 0 && NH == 0;
        Acc<A16> acc[8];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            if constexpr (BI) {
                const int col = (c - N1) * 64 + n * 8 + 2 * t;
                const uint32_t bh = pack2(sb2[col], sb2[col + 1]);
                reinterpret_cast<uint32_t *>(&acc[n])[0] = reinterpret_cast<uint32_t *>(&acc[n])[1] = bh;
            } else {
                acc[n].zero();
            }
        }
        const uint4 *B = smb + (c & 1) * CH;
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = B[(k * 4 + n) * 32 + lane];
                acc[2 * n].mma(a[k], b.x, b.y);
                acc[2 * n + 1].mma(a[k], b.z, b.w);
            }
        if (PRE && c < N1) {
#pragma unroll
            for (int n = 0; n < 8; n++) z[((c - NG) * 8 + n) % (PRE ? KT * 2 : 1)] = acc[n];
            continue;
        }
        const int j = c - N1;
        uint32_t st[8][2];
        uint4 ad[2][2];  // the fp16 residual's 16-byte chunks (rows g, g + 8) in this chunk's two 32-column halves
        if (!PRE && p.add1)
#pragma unroll
            for (int m = 0; m < 2; m++) {
                ad[m][0] = ld128(p.add1 + (size_t)(v0 ? r0 : 0) * p.s1 + j * 64 + 32 * m + 8 * t, v0);
                ad[m][1] = ld128(p.add1 + (size_t)(v1 ? r1 : 0) * p.s1 + j * 64 + 32 * m + 8 * t, v1);
            }
#pragma unroll
        for (int n = 0; n < 8; n++) {
            if constexpr (BI) {
                if (!p.add1) {
                    st[n][0] = reinterpret_cast<const uint32_t *>(&acc[n])[0];
                    st[n][1] = reinterpret_cast<const uint32_t *>(&acc[n])[1];
                    continue;
                }
            }
            const int col = j * 64 + n * 8 + 2 * t;
            const float bb0 = BI ? 0.f : sb2[col], bb1 = BI ? 0.f : sb2[col + 1];
            float e[4];
            acc[n].get(e);
            e[0] += bb0, e[1] += bb1, e[2] += bb0, e[3] += bb1;
            if (!PRE && p.add1) {
                const float2 q0 = unpack2(comp(ad[n >> 2][0], n & 3)), q1 = unpack2(comp(ad[n >> 2][1], n & 3));
                e[0] += q0.x, e[1] += q0.y, e[2] += q1.x, e[3] += q1.y;
            }
            if (ACT == 1)
#pragma unroll
                for (int q = 0; q < 4; q++) e[q] = gelu(e[q]);
            const uint32_t u0 = pack2(e[0], e[1]), u1 = pack2(e[2], e[3]);
            if (NH && j >= NC2 - NH) {
                h[((j - (NC2 - NH)) * 8 + n) % (NH ? NH * 8 : 1)][0] = u0;
                h[((j - (NC2 - NH)) * 8 + n) % (NH ? NH * 8 : 1)][1] = u1;
            } else {
                st[n][0] = u0;
                st[n][1] = u1;
            }
        }
        if constexpr (EX == 1) {
            // the chunk's 8 pieces of 8 columns: this lane's are 4 m + t; a run's sum of squares by quad sums of the
            // lanes' shares. A run that goes on into the next chunk is stored as it is, and normalised there (its
            // pieces in this chunk read back: the lane's own stores)
            float ps[2][2];
#pragma unroll
            for (int m = 0; m < 2; m++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    float sq = 0.f;
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const float2 f = unpack2(st[4 * m + q][r]);
                        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
                    }
                    ps[m][r] = sq;
                }
            const int pb = j * 8;
            float sc[2] = {0.f, 0.f};  // the lane's pieces' scales (0: none)
            float nc0 = 0.f, nc1 = 0.f;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int rs = qk_run(pb + k, p.qkh);
                if (rs < 0 || (k && qk_run(pb + k - 1, p.qkh) == rs)) continue;  // (warp-uniform)
                bool mine[2];
                float c0 = 0.f, c1 = 0.f;
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    const int pi = pb + 4 * m + t;
                    mine[m] = pi >= rs && pi < rs + 3;
                    if (mine[m]) c0 += ps[m][0], c1 += ps[m][1];
                }
                c0 = quad_sum(c0), c1 = quad_sum(c1);
                if (rs + 3 > pb + 8) {
                    nc0 = c0, nc1 = c1;
                    continue;
                }
                const float qf = rs % 10 == 0 ? p.qkf[rs / 10] : 1.f;  // a q run (head rs / 10)
                if (rs < pb) {
                    c0 += qcr0, c1 += qcr1;
                    const int pp = pb - 4 + t;  // the lane's piece of the last chunk, held
                    if (pp >= rs) {
#pragma unroll
                        for (int r = 0; r < 2; r++) {
                            const float f = 1.41421356f * rsqrtf(1.f + (r ? c1 : c0) * qf * (1.f / 24.f));
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float2 v = unpack2(hq[r][q]);
                                hq[r][q] = pack2(v.x * f, v.y * f);
                            }
                        }
                        if (v0) st128(p.out + (size_t)r0 * p.so + pp * 8, hq[0][0], hq[0][1], hq[0][2], hq[0][3]);
                        if (v1) st128(p.out + (size_t)r1 * p.so + pp * 8, hq[1][0], hq[1][1], hq[1][2], hq[1][3]);
                    }
                }
#pragma unroll
                for (int m = 0; m < 2; m++)
                    if (mine[m]) sc[m] = qf;
                // the scales of rows g and g + 8 differ: keep the sums, the factor applied below
                if (mine[0]) ps[0][0] = c0, ps[0][1] = c1;
                if (mine[1]) ps[1][0] = c0, ps[1][1] = c1;
            }
#pragma unroll
            for (int m = 0; m < 2; m++) {
                const int pi = pb + 4 * m + t;
                uint32_t e0[4] = {st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]};
                uint32_t e1[4] = {st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]};
                if (sc[m] != 0.f) {  // (the scale in fp16: one rounding more than the model's, well under its own)
                    const half2 f0 = __float2half2_rn(1.41421356f * rsqrtf(1.f + ps[m][0] * sc[m] * (1.f / 24.f))),
                                f1 = __float2half2_rn(1.41421356f * rsqrtf(1.f + ps[m][1] * sc[m] * (1.f / 24.f)));
#pragma unroll
                    for (int q = 0; q < 4; q++) {
                        const half2 a0 = __hmul2(*reinterpret_cast<const half2 *>(&e0[q]), f0), a1 = __hmul2(*reinterpret_cast<const half2 *>(&e1[q]), f1);
                        e0[q] = *reinterpret_cast<const uint32_t *>(&a0);
                        e1[q] = *reinterpret_cast<const uint32_t *>(&a1);
                    }
                }
                if (m == 1) {
                    const int rs = qk_run(pi, p.qkh);
                    if (rs >= 0 && rs + 3 > pb + 8) {  // its run goes on: held for the next chunk
#pragma unroll
                        for (int q = 0; q < 4; q++) hq[0][q] = e0[q], hq[1][q] = e1[q];
                        continue;
                    }
                }
                if (v0) st128(p.out + (size_t)r0 * p.so + pi * 8, e0[0], e0[1], e0[2], e0[3]);
                if (v1) st128(p.out + (size_t)r1 * p.so + pi * 8, e1[0], e1[1], e1[2], e1[3]);
            }
            qcr0 = nc0, qcr1 = nc1;
        } else if (!(NH && j >= NC2 - NH)) {
#pragma unroll
            for (int m = 0; m < 2; m++) {
                if (v0) st128(p.out + (size_t)r0 * p.so + j * 64 + 32 * m + 8 * t, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
                if (v1) st128(p.out + (size_t)r1 * p.so + j * 64 + 32 * m + 8 * t, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
            }
        }
    }
    if (NH) {
        constexpr int HN = NH ? NH * 8 : 1;
        float s0 = 0.f, s1 = 0.f;
#pragma unroll
        for (int n = 0; n < HN; n++) {
            const float2 p0 = unpack2(h[n][0]), p1 = unpack2(h[n][1]);
            s0 += p0.x + p0.y;
            s1 += p1.x + p1.y;
        }
        const float inv = 1.f / (float)(NH ? NH * 64 : 1);
        const float m0 = quad_sum(s0) * inv, m1 = quad_sum(s1) * inv;
        float q0 = 0.f, q1 = 0.f;
#pragma unroll
        for (int n = 0; n < HN; n++) {
            const float2 p0 = unpack2(h[n][0]), p1 = unpack2(h[n][1]);
            q0 += (p0.x - m0) * (p0.x - m0) + (p0.y - m0) * (p0.y - m0);
            q1 += (p1.x - m1) * (p1.x - m1) + (p1.y - m1) * (p1.y - m1);
        }
        const float i0 = rsqrtf(quad_sum(q0) * inv + p.oeps), i1 = rsqrtf(quad_sum(q1) * inv + p.oeps);
#pragma unroll
        for (int n = 0; n < HN; n++) {
            const int lc = 32 * (n >> 2) + 8 * t + 2 * (n & 3);  // physical, from the held region's start
            const float g0 = sog[lc], g1 = sog[lc + 1], b0 = sob[lc], b1 = sob[lc + 1];
            const float2 p0 = unpack2(h[n][0]), p1 = unpack2(h[n][1]);
            h[n][0] = pack2((p0.x - m0) * i0 * g0 + b0, (p0.y - m0) * i0 * g1 + b1);
            h[n][1] = pack2((p1.x - m1) * i1 * g0 + b0, (p1.y - m1) * i1 * g1 + b1);
        }
#pragma unroll
        for (int m = 0; m < HN / 4; m++) {
            if (v0) st128(p.out + (size_t)r0 * p.so + p.oc0 + 32 * m + 8 * t, h[4 * m][0], h[4 * m + 1][0], h[4 * m + 2][0], h[4 * m + 3][0]);
            if (v1) st128(p.out + (size_t)r1 * p.so + p.oc0 + 32 * m + 8 * t, h[4 * m][1], h[4 * m + 1][1], h[4 * m + 2][1], h[4 * m + 3][1]);
        }
    }
#endif
}

__device__ __forceinline__ void cpz(void *dst, const void *src, int n)  // 16 bytes, zero past the first n
{
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }

struct Ffn2P {
    const half *z, *g;
    half *out;
    int H, W;
    const float *lg, *lb;
    float eps;
    int C;
    const uint4 *w1, *w2;
    const float *b1, *b2, *dw, *dwb;  // dw: [128][9], then [8][9][16]
    int rev;  // tiles in reverse order
};
// tffn2: persistent, 8 warps, tiles of 8 rows x 16 tokens (a warp a row: one m16 tile). Per tile: the g' halo
// (10 x 18 tokens, 16-byte chunks swizzled by the token's parity) and four weight chunks stream in by cp.async
// (fc1's a half in two 64-column chunks, fc2's two 64-column output halves), the next tile's halo and z rows during
// this tile's fc2. The a half's sums (fp16, as tblk's) become fc2's A fragments in registers, times the depthwise
// conv (fp32) of the tokens' g'; fc2 sums in fp32, as k_dwmm_fr's. (12 warps, 32-column chunks, the residual read
// again at the store: 5% slower; the tensor and FMA phases of all warps coincide either way.)
__global__ void __launch_bounds__(256, 1) k_ffn2(Ffn2P p, int ntx, int ntiles)
{
#if TBLK_OK
    constexpr int KT = 8, HW = 18, HP = 10 * HW;  // halo width, positions
    extern __shared__ __align__(16) uint4 smb[];
    uint4 *sw = smb, *sh = smb + 2 * 1024;
    float *sdw = reinterpret_cast<float *>(sh + HP * 16), *sdwb = sdw + 9 * 128, *slg = sdwb + 128, *slb = slg + 128, *sb1 = slb + 128, *sb2 = sb1 + 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    auto loadw = [&](int c, int buf) {  // 0, 1: fc1's a-half chunks; 2, 3: fc2's
        const uint4 *src = c < 2 ? p.w1 : p.w2;
        const int np16 = c < 2 ? 16 : 8, j = c & 1;
        uint4 *dst = sw + buf * 1024;
        for (int i = tid; i < 1024; i += 256) cp16(dst + i, src + ((size_t)((i >> 7) * np16 + j * 4) * 32 + (i & 127)));
        cp_commit();
    };
    auto rt = [&](int i) { return p.rev ? ntiles - 1 - i : i; };  // launch order -> tile
    auto loadh = [&](int i) {
        if (i < ntiles) {
            const int tile = rt(i), y0 = tile / ntx * 8 - 1, x0 = tile % ntx * 16 - 1;
            for (int i = tid; i < HP * 16; i += 256) {
                const int pos = i >> 4, ch = i & 15, y = y0 + pos / HW, x = x0 + pos % HW;
                const bool ok = y >= 0 && y < p.H && x >= 0 && x < p.W;
                cpz(sh + pos * 16 + (ch ^ ((pos & 1) << 2)), ok ? p.g + ((size_t)y * p.W + x) * 128 + ch * 8 : p.g, ok ? 16 : 0);
            }
        }
        cp_commit();
    };
    uint4 zn[2][KT / 2];
    auto loadz = [&](int i) {
        const int tile = rt(i < ntiles ? i : 0), y = tile / ntx * 8 + warp, x = tile % ntx * 16 + g;
        const bool in = i < ntiles && y < p.H, ok = in && x < p.W, ok1 = in && x + 8 < p.W;
        const half *q = p.z + ((size_t)(ok ? y : 0) * p.W + (ok ? x : 0)) * 128 + 8 * t;
#pragma unroll
        for (int m = 0; m < KT / 2; m++) zn[0][m] = ld128(q + 32 * m, ok), zn[1][m] = ld128(q + 8 * 128 + 32 * m, ok1);
    };
    for (int i = tid; i < 9 * 128; i += 256) sdw[i] = p.dw[(i & 127) * 9 + (i >> 7)];  // [tap][channel]
    for (int i = tid; i < 128; i += 256) {
        sdwb[i] = p.dwb[i], sb1[i] = p.b1[i], sb2[i] = p.b2 ? p.b2[i] : 0.f;
        slg[i] = p.lg[i], slb[i] = p.lb[i];
    }
    __syncthreads();  // the parameters (LN reads them before the first chunk's barrier)
    int tile = (int)blockIdx.x;
    loadh(tile);
    loadw(0, 0);
    loadz(tile);
    for (; tile < ntiles; tile += (int)gridDim.x) {
        const int yr = rt(tile) / ntx * 8 + warp, xr = rt(tile) % ntx * 16 + g;
        const bool vr = yr < p.H && xr < p.W, vr1 = vr && xr + 8 < p.W, more = tile + (int)gridDim.x < ntiles;
        uint32_t z[KT][4], a1[KT][4], a2[KT][4];
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = zn[0][m], u1 = zn[1][m];
            z[2 * m][0] = u0.x, z[2 * m][2] = u0.y, z[2 * m + 1][0] = u0.z, z[2 * m + 1][2] = u0.w;
            z[2 * m][1] = u1.x, z[2 * m][3] = u1.y, z[2 * m + 1][1] = u1.z, z[2 * m + 1][3] = u1.w;
        }
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int e = 0; e < 4; e++) a1[k][e] = z[k][e];
        ln_frag<KT>(a1, 128, slg, slb, p.eps, t);
#pragma unroll
        for (int j = 0; j < 2; j++) {  // fc1's a half, 64 columns at a time, and the conv of their channels
            cp_wait0();
            __syncthreads();
            loadw(j + 1, (j + 1) & 1);
            Acc<true> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
            const uint4 *B = sw + (j & 1) * 1024;
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = B[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(a1[k], b.x, b.y);
                    acc[2 * n + 1].mma(a1[k], b.z, b.w);
                }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                // n8 tiles 4 hk + q hold logical columns 64 j + 8 (4 hk + q) + 2 t: physical 32 kk + 8 t + 2 q
                const int kk = 2 * j + hk, c0 = 32 * kk + 8 * t;
                float d[2][8];
#pragma unroll
                for (int e = 0; e < 8; e++) d[0][e] = d[1][e] = sdwb[c0 + e];
#pragma unroll
                for (int dy = 0; dy < 3; dy++)
#pragma unroll
                    for (int dx = 0; dx < 3; dx++) {
                        const float4 w0 = *reinterpret_cast<const float4 *>(sdw + (dy * 3 + dx) * 128 + c0), w1 = *reinterpret_cast<const float4 *>(sdw + (dy * 3 + dx) * 128 + c0 + 4);
                        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int rh = 0; rh < 2; rh++) {
                            const int pos = (warp + dy) * HW + g + 8 * rh + dx;
                            const uint4 v = sh[pos * 16 + ((4 * kk + t) ^ ((pos & 1) << 2))];
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float2 f = unpack2(comp(v, q));
                                d[rh][2 * q] = fmaf(f.x, wv[2 * q], d[rh][2 * q]);
                                d[rh][2 * q + 1] = fmaf(f.y, wv[2 * q + 1], d[rh][2 * q + 1]);
                            }
                        }
                    }
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int n = 4 * hk + q, col = 64 * j + 8 * n + 2 * t, k2 = 4 * j + (n >> 1);
                    float e[4];
                    acc[n].get(e);
                    // the a half rounded to fp16 (as stored by tblk before), then times the conv in fp32
                    const float2 m0 = unpack2(pack2(gelu(e[0] + sb1[col]), gelu(e[1] + sb1[col + 1])));
                    const float2 m1 = unpack2(pack2(gelu(e[2] + sb1[col]), gelu(e[3] + sb1[col + 1])));
                    a2[k2][(n & 1) * 2] = pack2(d[0][2 * q] * m0.x, d[0][2 * q + 1] * m0.y);
                    a2[k2][(n & 1) * 2 + 1] = pack2(d[1][2 * q] * m1.x, d[1][2 * q + 1] * m1.y);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {  // fc2's output halves
            if (c == 0) {
                cp_wait0();
                __syncthreads();  // every warp is done with this tile's halo
                loadw(3, 1);
                loadh(tile + (int)gridDim.x);
                if (more) loadz(tile + (int)gridDim.x);
            } else {
                cp_wait1();  // fc2's second half (the next halo may still come)
                __syncthreads();
                if (more) loadw(0, 0);
            }
            Acc<false> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
            const uint4 *B = sw + (c & 1) * 1024;
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = B[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(a2[k], b.x, b.y);
                    acc[2 * n + 1].mma(a2[k], b.z, b.w);
                }
            uint32_t st[8][2];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const int col = 64 * c + 8 * n + 2 * t, k = 4 * c + (n >> 1);
                float e[4];
                acc[n].get(e);
                const float2 r0 = unpack2(z[k][(n & 1) * 2]), r1 = unpack2(z[k][(n & 1) * 2 + 1]);
                st[n][0] = pack2(e[0] + sb2[col] + r0.x, e[1] + sb2[col + 1] + r0.y);
                st[n][1] = pack2(e[2] + sb2[col] + r1.x, e[3] + sb2[col + 1] + r1.y);
            }
            if (vr) {
                half *o = p.out + ((size_t)yr * p.W + xr) * 128 + 64 * c + 8 * t;
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    st128(o + 32 * m, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
                    if (vr1) st128(o + 8 * 128 + 32 * m, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
                }
            }
        }
    }
    cp_wait0();
#endif
}

// tffn2 at 192 channels (FlashRelayFull): as k_ffn2, but the whole halo beside the weights wouldn't fit in shared memory, so
// it streams 64 channels at a time with the fc1 chunk of the same channels; the depthwise weights read through L1.
constexpr int FW_KT = 12, FW_W = FW_KT * 128, FW_HP = 10 * 18, FW_STAGE = FW_W + FW_HP * 8, FW_SMEM = 2 * FW_STAGE * 16 + 5 * FW_KT * 16 * 4;
__global__ void __launch_bounds__(256, 1) k_ffn2w(Ffn2P p, int ntx, int ntiles)
{
#if TBLK_OK
    constexpr int KT = FW_KT, NC = KT / 4, C = KT * 16, HW = 18;  // halo width
    extern __shared__ __align__(16) uint4 smb[];
    float *sdwb = reinterpret_cast<float *>(smb + 2 * FW_STAGE), *slg = sdwb + C, *slb = slg + C, *sb1 = slb + C, *sb2 = sb1 + C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    auto rt = [&](int i) { return p.rev ? ntiles - 1 - i : i; };  // launch order -> tile
    // step c of launch tile i into buffer buf: 0 .. NC - 1 fc1's a-half chunks, each with its channels of the halo; then fc2's
    auto stage = [&](int c, int i, int buf) {
        if (i < ntiles) {
            uint4 *dst = smb + buf * FW_STAGE;
            const uint4 *src = c < NC ? p.w1 : p.w2;
            const int np16 = c < NC ? 2 * KT : KT, j = c < NC ? c : c - NC;
            for (int e = tid; e < FW_W; e += 256) cp16(dst + e, src + ((size_t)((e >> 7) * np16 + j * 4) * 32 + (e & 127)));
            if (c < NC) {
                const int tile = rt(i), y0 = tile / ntx * 8 - 1, x0 = tile % ntx * 16 - 1;
                for (int e = tid; e < FW_HP * 8; e += 256) {
                    const int pos = e >> 3, ch = e & 7, y = y0 + pos / HW, x = x0 + pos % HW;
                    const bool ok = y >= 0 && y < p.H && x >= 0 && x < p.W;
                    cpz(dst + FW_W + pos * 8 + (ch ^ ((pos & 1) << 2)), ok ? p.g + ((size_t)y * p.W + x) * C + j * 64 + ch * 8 : p.g, ok ? 16 : 0);
                }
            }
        }
        cp_commit();
    };
    uint4 zn[2][KT / 2];
    auto loadz = [&](int i) {
        const int tile = rt(i < ntiles ? i : 0), y = tile / ntx * 8 + warp, x = tile % ntx * 16 + g;
        const bool in = i < ntiles && y < p.H, ok = in && x < p.W, ok1 = in && x + 8 < p.W;
        const half *q = p.z + ((size_t)(ok ? y : 0) * p.W + (ok ? x : 0)) * C + 8 * t;
#pragma unroll
        for (int m = 0; m < KT / 2; m++) zn[0][m] = ld128(q + 32 * m, ok), zn[1][m] = ld128(q + 8 * C + 32 * m, ok1);
    };
    const float *dwt = p.dw + C * 9;  // [c / 16][tap][16]
    for (int i = tid; i < C; i += 256) {
        sdwb[i] = p.dwb[i], sb1[i] = p.b1[i], sb2[i] = p.b2 ? p.b2[i] : 0.f;
        slg[i] = p.lg[i], slb[i] = p.lb[i];
    }
    __syncthreads();  // the parameters (LN reads them before the first chunk's barrier)
    int tile = (int)blockIdx.x;
    stage(0, tile, 0);
    loadz(tile);
    for (; tile < ntiles; tile += (int)gridDim.x) {
        const int yr = rt(tile) / ntx * 8 + warp, xr = rt(tile) % ntx * 16 + g;
        const bool vr = yr < p.H && xr < p.W, vr1 = vr && xr + 8 < p.W, more = tile + (int)gridDim.x < ntiles;
        uint32_t z[KT][4], a1[KT][4], a2[KT][4];
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = zn[0][m], u1 = zn[1][m];
            z[2 * m][0] = u0.x, z[2 * m][2] = u0.y, z[2 * m + 1][0] = u0.z, z[2 * m + 1][2] = u0.w;
            z[2 * m][1] = u1.x, z[2 * m][3] = u1.y, z[2 * m + 1][1] = u1.z, z[2 * m + 1][3] = u1.w;
        }
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int e = 0; e < 4; e++) a1[k][e] = z[k][e];
        ln_frag<KT>(a1, C, slg, slb, p.eps, t);
#pragma unroll
        for (int j = 0; j < NC; j++) {  // fc1's a half, 64 columns at a time, and the conv of their channels
            cp_wait0();
            __syncthreads();
            stage(j + 1, tile, (j + 1) & 1);
            Acc<true> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
            const uint4 *B = smb + (j & 1) * FW_STAGE, *sh = B + FW_W;
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = B[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(a1[k], b.x, b.y);
                    acc[2 * n + 1].mma(a1[k], b.z, b.w);
                }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                // n8 tiles 4 hk + q hold logical columns 64 j + 8 (4 hk + q) + 2 t: physical 32 kk + 8 t + 2 q
                const int kk = 2 * j + hk, c0 = 32 * kk + 8 * t;
                float d[2][8];
#pragma unroll
                for (int e = 0; e < 8; e++) d[0][e] = d[1][e] = sdwb[c0 + e];
#pragma unroll
                for (int dy = 0; dy < 3; dy++)
#pragma unroll
                    for (int dx = 0; dx < 3; dx++) {
                        const float *wp = dwt + (c0 >> 4) * 144 + (dy * 3 + dx) * 16 + (c0 & 15);
                        const float4 w0 = __ldg(reinterpret_cast<const float4 *>(wp)), w1 = __ldg(reinterpret_cast<const float4 *>(wp + 4));
                        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int rh = 0; rh < 2; rh++) {
                            const int pos = (warp + dy) * HW + g + 8 * rh + dx;
                            const uint4 v = sh[pos * 8 + ((4 * hk + t) ^ ((pos & 1) << 2))];
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float2 f = unpack2(comp(v, q));
                                d[rh][2 * q] = fmaf(f.x, wv[2 * q], d[rh][2 * q]);
                                d[rh][2 * q + 1] = fmaf(f.y, wv[2 * q + 1], d[rh][2 * q + 1]);
                            }
                        }
                    }
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int n = 4 * hk + q, col = 64 * j + 8 * n + 2 * t, k2 = 4 * j + (n >> 1);
                    float e[4];
                    acc[n].get(e);
                    // the a half rounded to fp16 (as stored by tblk before), then times the conv in fp32
                    const float2 m0 = unpack2(pack2(gelu(e[0] + sb1[col]), gelu(e[1] + sb1[col + 1])));
                    const float2 m1 = unpack2(pack2(gelu(e[2] + sb1[col]), gelu(e[3] + sb1[col + 1])));
                    a2[k2][(n & 1) * 2] = pack2(d[0][2 * q] * m0.x, d[0][2 * q + 1] * m0.y);
                    a2[k2][(n & 1) * 2 + 1] = pack2(d[1][2 * q] * m1.x, d[1][2 * q + 1] * m1.y);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++) {  // fc2's output chunks
            cp_wait0();
            __syncthreads();
            if (c + 1 < NC) stage(NC + c + 1, tile, (NC + c + 1) & 1);
            else if (more) stage(0, tile + (int)gridDim.x, 0);  // (2 NC steps a tile: the next one starts in buffer 0)
            if (c == NC - 2 && more) loadz(tile + (int)gridDim.x);
            Acc<false> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
            const uint4 *B = smb + ((NC + c) & 1) * FW_STAGE;
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = B[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(a2[k], b.x, b.y);
                    acc[2 * n + 1].mma(a2[k], b.z, b.w);
                }
            uint32_t st[8][2];
#pragma unroll
            for (int n = 0; n < 8; n++) {
                const int col = 64 * c + 8 * n + 2 * t, k = 4 * c + (n >> 1);
                float e[4];
                acc[n].get(e);
                const float2 r0 = unpack2(z[k][(n & 1) * 2]), r1 = unpack2(z[k][(n & 1) * 2 + 1]);
                st[n][0] = pack2(e[0] + sb2[col] + r0.x, e[1] + sb2[col + 1] + r0.y);
                st[n][1] = pack2(e[2] + sb2[col] + r1.x, e[3] + sb2[col + 1] + r1.y);
            }
            if (vr) {
                half *o = p.out + ((size_t)yr * p.W + xr) * C + 64 * c + 8 * t;
#pragma unroll
                for (int m = 0; m < 2; m++) {
                    st128(o + 32 * m, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
                    if (vr1) st128(o + 8 * C + 32 * m, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
                }
            }
        }
    }
    cp_wait0();
#endif
}

// tffn2 at 64 channels (FlashRelay tiny, FFN 64): fc1's a half and fc2 (one 64-column chunk each) stay in shared
// memory for the CTA's life; tiles of 8 rows x 16 tokens as k_ffn2's, the last of a row masked past W. Per tile the
// next tile's g' halo streams in by cp.async (and its z rows into registers) during this tile's fc2.
constexpr int FS_C = 64, FS_HP = 10 * 18, FS_SMEM = (2 * 4 * 128 + FS_HP * 8) * 16 + (9 * FS_C + 5 * FS_C) * 4;
__global__ void __launch_bounds__(256, 2) k_ffn2s(Ffn2P p, int ntx, int ntiles)
{
#if TBLK_OK
    constexpr int KT = 4, C = FS_C, HW = 18, HP = FS_HP, CPT = C / 8, CH = KT * 128;
    extern __shared__ __align__(16) uint4 smb[];
    uint4 *sw = smb, *sh = smb + 2 * CH;
    float *sdw = reinterpret_cast<float *>(sh + HP * CPT), *sdwb = sdw + 9 * C, *slg = sdwb + C, *slb = slg + C, *sb1 = slb + C, *sb2 = sb1 + C;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < CH; i += 256) {
        cp16(sw + i, p.w1 + ((size_t)((i >> 7) * 8) * 32 + (i & 127)));       // fc1 (Npad 128), its a half's 64 columns
        cp16(sw + CH + i, p.w2 + ((size_t)((i >> 7) * 4) * 32 + (i & 127)));  // fc2 (Npad 64)
    }
    auto rt = [&](int i) { return p.rev ? ntiles - 1 - i : i; };
    auto loadh = [&](int i) {
        if (i < ntiles) {
            const int tile = rt(i), y0 = tile / ntx * 8 - 1, x0 = tile % ntx * 16 - 1;
            for (int k = tid; k < HP * CPT; k += 256) {
                const int pos = k >> 3, ch = k & 7, y = y0 + pos / HW, x = x0 + pos % HW;
                const bool ok = y >= 0 && y < p.H && x >= 0 && x < p.W;
                cpz(sh + pos * CPT + (ch ^ ((pos & 1) << 2)), ok ? p.g + ((size_t)y * p.W + x) * C + ch * 8 : p.g, ok ? 16 : 0);
            }
        }
        cp_commit();
    };
    uint4 zn[2][KT / 2];
    auto loadz = [&](int i) {
        const int tile = rt(i < ntiles ? i : 0), y = tile / ntx * 8 + warp, x = tile % ntx * 16 + g;
        const bool ok0 = i < ntiles && y < p.H && x < p.W, ok1 = i < ntiles && y < p.H && x + 8 < p.W;
        const half *q0 = p.z + ((size_t)(ok0 ? y : 0) * p.W + (ok0 ? x : 0)) * C + 8 * t;
        const half *q1 = p.z + ((size_t)(ok1 ? y : 0) * p.W + (ok1 ? x + 8 : 0)) * C + 8 * t;
#pragma unroll
        for (int m = 0; m < KT / 2; m++) zn[0][m] = ld128(q0 + 32 * m, ok0), zn[1][m] = ld128(q1 + 32 * m, ok1);
    };
    for (int i = tid; i < 9 * C; i += 256) sdw[i] = p.dw[(i % C) * 9 + i / C];  // [tap][channel]
    for (int i = tid; i < C; i += 256) {
        sdwb[i] = p.dwb[i], sb1[i] = p.b1[i], sb2[i] = p.b2 ? p.b2[i] : 0.f;
        slg[i] = p.lg[i], slb[i] = p.lb[i];
    }
    __syncthreads();  // the parameters
    int tile = (int)blockIdx.x;
    loadh(tile);  // (one group with the weights)
    loadz(tile);
    for (; tile < ntiles; tile += (int)gridDim.x) {
        const int yr = rt(tile) / ntx * 8 + warp, xr = rt(tile) % ntx * 16 + g;
        const bool vr0 = yr < p.H && xr < p.W, vr1 = yr < p.H && xr + 8 < p.W;
        uint32_t z[KT][4], a1[KT][4], a2[KT][4];
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = zn[0][m], u1 = zn[1][m];
            z[2 * m][0] = u0.x, z[2 * m][2] = u0.y, z[2 * m + 1][0] = u0.z, z[2 * m + 1][2] = u0.w;
            z[2 * m][1] = u1.x, z[2 * m][3] = u1.y, z[2 * m + 1][1] = u1.z, z[2 * m + 1][3] = u1.w;
        }
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int e = 0; e < 4; e++) a1[k][e] = z[k][e];
        ln_frag<KT>(a1, C, slg, slb, p.eps, t);
        cp_wait0();
        __syncthreads();  // this tile's halo (the first: and the weights)
        {
            Acc<true> acc[8];
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
#pragma unroll
            for (int k = 0; k < KT; k++)
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const uint4 b = sw[(k * 4 + n) * 32 + lane];
                    acc[2 * n].mma(a1[k], b.x, b.y);
                    acc[2 * n + 1].mma(a1[k], b.z, b.w);
                }
#pragma unroll
            for (int hk = 0; hk < 2; hk++) {
                const int c0 = 32 * hk + 8 * t;
                float d[2][8];
#pragma unroll
                for (int e = 0; e < 8; e++) d[0][e] = d[1][e] = sdwb[c0 + e];
#pragma unroll
                for (int dy = 0; dy < 3; dy++)
#pragma unroll
                    for (int dx = 0; dx < 3; dx++) {
                        const float4 w0 = *reinterpret_cast<const float4 *>(sdw + (dy * 3 + dx) * C + c0), w1 = *reinterpret_cast<const float4 *>(sdw + (dy * 3 + dx) * C + c0 + 4);
                        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
                        for (int rh = 0; rh < 2; rh++) {
                            const int pos = (warp + dy) * HW + g + 8 * rh + dx;
                            const uint4 v = sh[pos * CPT + ((4 * hk + t) ^ ((pos & 1) << 2))];
#pragma unroll
                            for (int q = 0; q < 4; q++) {
                                const float2 f = unpack2(comp(v, q));
                                d[rh][2 * q] = fmaf(f.x, wv[2 * q], d[rh][2 * q]);
                                d[rh][2 * q + 1] = fmaf(f.y, wv[2 * q + 1], d[rh][2 * q + 1]);
                            }
                        }
                    }
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int n = 4 * hk + q, col = 8 * n + 2 * t, k2 = n >> 1;
                    float e[4];
                    acc[n].get(e);
                    const float2 m0 = unpack2(pack2(gelu(e[0] + sb1[col]), gelu(e[1] + sb1[col + 1])));
                    const float2 m1 = unpack2(pack2(gelu(e[2] + sb1[col]), gelu(e[3] + sb1[col + 1])));
                    a2[k2][(n & 1) * 2] = pack2(d[0][2 * q] * m0.x, d[0][2 * q + 1] * m0.y);
                    a2[k2][(n & 1) * 2 + 1] = pack2(d[1][2 * q] * m1.x, d[1][2 * q + 1] * m1.y);
                }
            }
        }
        __syncthreads();  // every warp is done with this tile's halo
        loadh(tile + (int)gridDim.x);
        if (tile + (int)gridDim.x < ntiles) loadz(tile + (int)gridDim.x);
        Acc<false> acc[8];
#pragma unroll
        for (int n = 0; n < 8; n++) acc[n].zero();
        const uint4 *B = sw + CH;
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = B[(k * 4 + n) * 32 + lane];
                acc[2 * n].mma(a2[k], b.x, b.y);
                acc[2 * n + 1].mma(a2[k], b.z, b.w);
            }
        uint32_t st[8][2];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const int col = 8 * n + 2 * t, k = n >> 1;
            float e[4];
            acc[n].get(e);
            const float2 r0 = unpack2(z[k][(n & 1) * 2]), r1 = unpack2(z[k][(n & 1) * 2 + 1]);
            st[n][0] = pack2(e[0] + sb2[col] + r0.x, e[1] + sb2[col + 1] + r0.y);
            st[n][1] = pack2(e[2] + sb2[col] + r1.x, e[3] + sb2[col + 1] + r1.y);
        }
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (vr0) st128(p.out + ((size_t)yr * p.W + xr) * C + 8 * t + 32 * m, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
            if (vr1) st128(p.out + ((size_t)yr * p.W + xr + 8) * C + 8 * t + 32 * m, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
        }
    }
    cp_wait0();
#endif
}

// out = (a0 - s0) W0 + (a1 - s1) W1 (+ add): two 128 -> 128 GEMMs (FlashRelay's synthesis readout, its taps two at a
// time; its chart). Chunks alternate the sources over each 64-column half, so one set of accumulators; both sources'
// A rows stay in registers. Source i: stride sa[i], its first ka[i] columns (a multiple of 8; zeros past it), s[i] null
// or at the same stride.
struct TapP {
    const half *a[2], *sb[2];
    const uint4 *w[2];
    int sa[2], ka[2];
    const half *add;
    half *out;
    int M;
};
template <bool A16, int KT = 8>
__global__ void __launch_bounds__(256, KT <= 8 ? 2 : 1) k_tap2(TapP p)
{
#if TBLK_OK
    constexpr int CH = KT * 128, C = KT * 16;
    extern __shared__ __align__(16) uint4 smb[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int r0 = (int)blockIdx.x * 128 + warp * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < p.M, v1 = r1 < p.M;
    auto load = [&](int c, int buf) {
        const uint4 *src = p.w[c & 1];
        const int j = c >> 1;
        uint4 *dst = smb + buf * CH;
        for (int i = tid; i < CH; i += 256) cp16(dst + i, src + ((size_t)((i >> 7) * KT + j * 4) * 32 + (i & 127)));
        cp_commit();
    };
    load(0, 0);
    uint32_t a[2][KT][4];
#pragma unroll
    for (int sidx = 0; sidx < 2; sidx++) {
        const int sa = p.sa[sidx];
        const half *q0 = p.a[sidx] + (size_t)(v0 ? r0 : 0) * sa + 8 * t, *q1 = p.a[sidx] + (size_t)(v1 ? r1 : 0) * sa + 8 * t;
        const half *sb = p.sb[sidx];
        const half *w0 = sb + (size_t)(v0 ? r0 : 0) * sa + 8 * t, *w1 = sb + (size_t)(v1 ? r1 : 0) * sa + 8 * t;
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const bool kin = 32 * m + 8 * t < p.ka[sidx];
            uint4 u0 = ld128(q0 + 32 * m, v0 && kin), u1 = ld128(q1 + 32 * m, v1 && kin);
            if (sb) {
                const uint4 d0 = ld128(w0 + 32 * m, v0 && kin), d1 = ld128(w1 + 32 * m, v1 && kin);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    reinterpret_cast<uint32_t *>(&u0)[q] = h2sub(comp(u0, q), comp(d0, q));
                    reinterpret_cast<uint32_t *>(&u1)[q] = h2sub(comp(u1, q), comp(d1, q));
                }
            }
#pragma unroll
            for (int q = 0; q < 4; q++) {
                a[sidx][2 * m + (q >> 1)][(q & 1) * 2] = comp(u0, q);
                a[sidx][2 * m + (q >> 1)][(q & 1) * 2 + 1] = comp(u1, q);
            }
        }
    }
    Acc<A16> acc[8];
#pragma unroll
    for (int c = 0; c < KT / 2; c++) {
        cp_wait0();
        __syncthreads();
        if (c + 1 < KT / 2) load(c + 1, (c + 1) & 1);
        if (!(c & 1))
#pragma unroll
            for (int n = 0; n < 8; n++) acc[n].zero();
        const uint4 *B = smb + (c & 1) * CH;
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = B[(k * 4 + n) * 32 + lane];
                acc[2 * n].mma(a[c & 1][k], b.x, b.y);
                acc[2 * n + 1].mma(a[c & 1][k], b.z, b.w);
            }
        if (!(c & 1)) continue;
        const int j = c >> 1;
        uint4 ad[2][2];
#pragma unroll
        for (int m = 0; m < 2; m++) {
            ad[m][0] = ld128(p.add + (size_t)(v0 ? r0 : 0) * C + j * 64 + 32 * m + 8 * t, v0 && p.add);
            ad[m][1] = ld128(p.add + (size_t)(v1 ? r1 : 0) * C + j * 64 + 32 * m + 8 * t, v1 && p.add);
        }
        uint32_t st[8][2];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            float e[4];
            acc[n].get(e);
            const float2 q0 = unpack2(comp(ad[n >> 2][0], n & 3)), q1 = unpack2(comp(ad[n >> 2][1], n & 3));
            st[n][0] = pack2(e[0] + q0.x, e[1] + q0.y);
            st[n][1] = pack2(e[2] + q1.x, e[3] + q1.y);
        }
#pragma unroll
        for (int m = 0; m < 2; m++) {
            if (v0) st128(p.out + (size_t)r0 * C + j * 64 + 32 * m + 8 * t, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
            if (v1) st128(p.out + (size_t)r1 * C + j * 64 + 32 * m + 8 * t, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
        }
    }
#endif
}

// The PhaseCrossing's update in one kernel: J = LN(x) W + b on a 17 x 9 token tile (a 16 x 8 tile of the result
// and the column and row after it) into shared memory, then ss += pack11(d2s(J)) and g16 = gelu(ss) on the
// 16 x 8 tile, fr_cross_add's map: channel 4c + 2dy + dx of token (i, k) adds J's channel 4c + 2(Y & 1) + (X & 1)
// of the LR pixel (Y, X) = (2i + dy + 1, 2k + dx + 1), past the end reflected to 2h - 2 (2w - 2). 10 warps, one
// for 16 J tokens; the weights' fragments read through L1 (two CTAs an SM).
// KT: the stream's width / 16 (8: FlashRelay, 4: FlashRelay tiny's 64 channels)
template <int KT>
constexpr int xc_smem() { return 160 * (KT * 16 + 8) * 2 + 3 * 128 * 4; }
template <int KT, bool A16, bool RMS = false>
__global__ void __launch_bounds__(320, 2) k_cross(BlkP p, const half *ss, half *sso, half *g16, int w, int h)
{
#if TBLK_OK
    constexpr int CW = KT * 16, XJ_S = CW + 8, NCK = CW / 8;  // channels, J tile row stride (halfs), 16-byte chunks a token
    extern __shared__ __align__(16) uint4 smb[];
    half *sJ = reinterpret_cast<half *>(smb);  // [160][XJ_S]
    float *sb2 = reinterpret_cast<float *>(sJ + 160 * XJ_S), *slg = sb2 + 128, *slb = slg + 128;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int ntx = (w + 15) / 16, ty0 = (int)blockIdx.x / ntx * 8, tx0 = (int)blockIdx.x % ntx * 16;
    for (int i = tid; i < CW; i += 320) {
        sb2[i] = p.b2 ? p.b2[i] : 0.f;
        slg[i] = i < p.C ? p.lg[i] : 0.f;
        slb[i] = i < p.C ? p.lb[i] : 0.f;
    }
    auto jtok = [&](int jt) { return min(ty0 + min(jt / 17, 8), h - 1) * w + min(tx0 + jt % 17, w - 1); };
    const int j0 = warp * 16 + g, j1 = j0 + 8, r0 = jtok(j0), r1 = jtok(j1);
    uint32_t a[KT][4];
    {
        const half *q0 = p.x + (size_t)r0 * p.sx + 8 * t, *q1 = p.x + (size_t)r1 * p.sx + 8 * t;
#pragma unroll
        for (int m = 0; m < KT / 2; m++) {
            const uint4 u0 = *reinterpret_cast<const uint4 *>(q0 + 32 * m), u1 = *reinterpret_cast<const uint4 *>(q1 + 32 * m);
            a[2 * m][0] = u0.x, a[2 * m][2] = u0.y, a[2 * m + 1][0] = u0.z, a[2 * m + 1][2] = u0.w;
            a[2 * m][1] = u1.x, a[2 * m][3] = u1.y, a[2 * m + 1][1] = u1.z, a[2 * m + 1][3] = u1.w;
        }
    }
    __syncthreads();  // slg, slb, sb2
    ln_frag<KT>(a, p.C, slg, slb, p.eps, t);
#pragma unroll
    for (int j = 0; j < KT / 4; j++) {
        Acc<A16> acc[8];
#pragma unroll
        for (int n = 0; n < 8; n++) acc[n].zero();
#pragma unroll
        for (int k = 0; k < KT; k++)
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const uint4 b = __ldg(p.w2 + ((size_t)(k * p.np16 + j * 4 + n) * 32 + lane));
                acc[2 * n].mma(a[k], b.x, b.y);
                acc[2 * n + 1].mma(a[k], b.z, b.w);
            }
        uint32_t st[8][2];
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const int col = j * 64 + n * 8 + 2 * t;
            float e[4];
            acc[n].get(e);
            st[n][0] = pack2(e[0] + sb2[col], e[1] + sb2[col + 1]);
            st[n][1] = pack2(e[2] + sb2[col], e[3] + sb2[col + 1]);
        }
#pragma unroll
        for (int m = 0; m < 2; m++) {
            st128(sJ + j0 * XJ_S + j * 64 + 32 * m + 8 * t, st[4 * m][0], st[4 * m + 1][0], st[4 * m + 2][0], st[4 * m + 3][0]);
            st128(sJ + j1 * XJ_S + j * 64 + 32 * m + 8 * t, st[4 * m][1], st[4 * m + 1][1], st[4 * m + 2][1], st[4 * m + 3][1]);
        }
    }
    __syncthreads();
    // (a token's NCK lanes are consecutive and the passes warp-uniform: RMS reduces over the lanes, so none returns early)
    for (int i = tid; i < 128 * NCK; i += 320) {
        const int tk = i / NCK, ch = (i % NCK) * 8, ti0 = ty0 + (tk >> 4), tx0b = tx0 + (tk & 15);
        const bool inside = ti0 < h && tx0b < w;
        if (!RMS && !inside) continue;
        const int ti = min(ti0, h - 1), tx = min(tx0b, w - 1);  // (inside the J tile's rows and columns)
        half o[8];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            int Y = 2 * ti + (q >> 1) + 1, X = 2 * tx + (q & 1) + 1;
            if (Y >= 2 * h) Y = 2 * h - 2;
            if (X >= 2 * w) X = 2 * w - 2;
            const half *src = sJ + (((Y >> 1) - ty0) * 17 + (X >> 1) - tx0) * XJ_S + ch;
            const int ph = (Y & 1) * 2 + (X & 1);
            o[q] = src[ph];
            o[4 + q] = src[4 + ph];
        }
        const size_t off = ((size_t)ti * w + tx) * CW + ch;
        const uint4 sv = *reinterpret_cast<const uint4 *>(ss + off);
        const half *sh = reinterpret_cast<const half *>(&sv);
        uint32_t so[4], go[4];
        float gs[8], sq = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float v0 = __half2float(sh[2 * q]) + __half2float(o[2 * q]), v1 = __half2float(sh[2 * q + 1]) + __half2float(o[2 * q + 1]);
            so[q] = pack2(v0, v1);
            if (RMS) {
                // R(gelu(b_s)) of the fp16 b_s and gelu, as the model's (fp32 R of fp16 values)
                const float2 b = unpack2(so[q]), gq = unpack2(pack2(gelu(b.x), gelu(b.y)));
                gs[2 * q] = gq.x, gs[2 * q + 1] = gq.y;
                sq = fmaf(gq.x, gq.x, fmaf(gq.y, gq.y, sq));
            } else if (g16) {
                go[q] = pack2(gelu(v0), gelu(v1));
            }
        }
        if (RMS) {
#pragma unroll
            for (int o2 = NCK / 2; o2; o2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o2);
            const float r = rsqrtf(1.f + sq * (1.f / (float)CW));
#pragma unroll
            for (int q = 0; q < 4; q++) go[q] = pack2(gs[2 * q] * r, gs[2 * q + 1] * r);
            if (!inside) continue;
        }
        st128(sso + off, so[0], so[1], so[2], so[3]);
        if (g16) st128(g16 + off, go[0], go[1], go[2], go[3]);
    }
#endif
}

template <int KT, bool PRE, int NC2, int NH, int ACT, bool A16, bool UNZ = false, bool GT = false, int EX = 0>
cudaError_t launch(const BlkP &p, cudaStream_t s)
{
    constexpr int sm = 2 * KT * 128 * 16 + (NC2 * 64 + (PRE ? KT * 16 : 0) + 2 * NH * 64 + 2 * KT * 16 + (GT ? 3 * KT * 16 : 0)) * 4;
    static const cudaError_t attr = cudaFuncSetAttribute(k_blk<KT, PRE, NC2, NH, ACT, A16, UNZ, GT, EX>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (attr != cudaSuccess) return attr;
    k_blk<KT, PRE, NC2, NH, ACT, A16, UNZ, GT, EX><<<(unsigned)((p.M + 127) / 128), 256, sm, s>>>(p);
    return cudaGetLastError();
}
template <int KT, bool PRE, int NC2, int NH, int ACT, int EX = 0>
cudaError_t launch(const BlkP &p, bool a16, cudaStream_t s)
{
    return a16 ? launch<KT, PRE, NC2, NH, ACT, true, false, false, EX>(p, s) : launch<KT, PRE, NC2, NH, ACT, false, false, false, EX>(p, s);
}

}  // namespace

static int pcol(int l) { return (l & ~31) + 8 * ((l & 7) >> 1) + 2 * ((l & 31) >> 3) + (l & 1); }

bool tblk_permute(float *w, float *bias, int K, int N)
{
    if (K % 32 || N % 32) return false;
    std::vector<float> wp((size_t)K * N), bp(bias ? N : 0);
    for (int k = 0; k < K; k++)
        for (int n = 0; n < N; n++) wp[(size_t)k * N + n] = w[(size_t)pcol(k) * N + pcol(n)];
    for (int n = 0; n < (int)bp.size(); n++) bp[n] = bias[pcol(n)];
    std::copy(wp.begin(), wp.end(), w);
    std::copy(bp.begin(), bp.end(), bias ? bias : bp.data());
    return true;
}

cudaError_t tblk(const TBlk &b, cudaStream_t s)
{
    const bool plain = !b.w1 && !b.ln_g;  // a plain GEMM (asub, add1)
    if (!b.w2 || !b.x || !b.out || (!plain && !b.ln_b) || b.M < 1) return cudaErrorInvalidValue;
    if (b.xo && (!b.w1 || (uintptr_t)b.xo % 16)) return cudaErrorNotSupported;
    if ((b.asub || b.add1) && (!plain || b.oln_g || ((uintptr_t)b.asub | (uintptr_t)b.add1) % 16 || (b.add1 && (b.s1 % 8 || b.s1 < b.w2->Npad))))
        return cudaErrorNotSupported;
    const TMat &w2 = *b.w2;
    const int ncols = b.w2_n ? b.w2_n : w2.Npad;
    if (b.w2_c0 % 64 || ncols % 64 || b.w2_c0 + ncols > w2.Npad || ((b.w2_c0 || b.w2_n) && (b.unz_w || b.asub || b.add1))) return cudaErrorNotSupported;
    const int kt = w2.Kpad / 16, nc2 = ncols / 64;
    if (w2.Npad % 64 || w2.K != w2.Kpad || b.sx % 8 || b.so % 8 || ((uintptr_t)b.x | (uintptr_t)b.out | (uintptr_t)b.a1) % 16 || b.sx < w2.Kpad || b.so < ncols || b.C > w2.Kpad || b.C < 1) return cudaErrorNotSupported;
    if ((b.w1 && b.sa1 % 8) || (b.w1 && (b.w1->Kpad != w2.Kpad || b.w1->Npad != w2.Kpad || !b.w1->bias || !b.a1 || b.sa1 % 2 || b.sa1 < w2.Kpad)))
        return cudaErrorNotSupported;
    int nh = 0;
    if (b.oln_g) {
        if (!b.oln_b || b.oln_c0 % 64 || w2.N != w2.Npad) return cudaErrorNotSupported;
        nh = (ncols - b.oln_c0) / 64;
    }
    const int act = b.act == TAct::Gelu ? 1 : b.act == TAct::None ? 0 : -1;
    BlkP p{(const half *)b.a1, b.sa1, b.w1 ? (const uint4 *)b.w1->frag : nullptr, b.w1 ? (const float *)b.w1->bias : nullptr, (half *)b.x, b.sx, b.M,
           b.ln_g, b.ln_b, b.ln_eps, b.C, (const uint4 *)w2.frag, (const float *)w2.bias, w2.Npad / 16, (half *)b.out, b.so, b.oln_g, b.oln_b,
           b.oln_eps, b.oln_c0, (const half *)b.asub, (const half *)b.add1, b.s1, (half *)(b.xo ? b.xo : b.x), b.unz_w, 0,
           nullptr, nullptr, nullptr, nullptr, 0.f, 0};
    if (b.gw) {
        // the gate (FlashRelay: qkvg's last 128 columns) recomputed here instead of read from the attention's store
        if (!b.w1 || !b.gw->bias || b.gw->Kpad != w2.Kpad || b.gw->K != b.gw->Kpad || b.gw_c0 % 64 || b.gw_c0 + w2.Kpad > b.gw->Npad || !b.g_ln_g || !b.g_ln_b || b.C != w2.Kpad)
            return cudaErrorNotSupported;
        p.w0 = (const uint4 *)b.gw->frag + (size_t)(b.gw_c0 / 16) * 32;
        p.b0 = (const float *)b.gw->bias + b.gw_c0;
        p.lg0 = b.g_ln_g, p.lb0 = b.g_ln_b, p.eps0 = b.g_ln_eps, p.np0 = b.gw->Npad / 16;
    }
    p.w2 += (size_t)(b.w2_c0 / 16) * 32;
    if (p.b2) p.b2 += b.w2_c0;
    static const int waves_ahead = [] {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return std::getenv("AJI_FR_PF0") ? 0 : 2 * n;
    }();
    p.pf = waves_ahead;
    p.rev = b.rev;
    const bool pre = b.w1 != nullptr;
    if (b.qk_heads || b.rms_in) {
        // FlashRelay v2: the Q/K norm on qkvg's store (448, 320 without the gates; tiny: 192), or an RMS-conditioned A (128 -> 128)
        if (b.qk_heads && b.rms_in) return cudaErrorNotSupported;
        if (pre || nh || act || b.unz_w || b.gw || b.w2_c0) return cudaErrorNotSupported;
        if (b.qk_heads) {
            if (b.asub || b.add1 || b.qk_heads < 1 || b.qk_heads > 6 || 80 * (b.qk_heads - 1) + 48 > ncols) return cudaErrorNotSupported;
            p.qkh = b.qk_heads;
            for (int h = 0; h < 6; h++) p.qkf[h] = b.qk_qf[h];
            if (kt == 12 && nc2 == 8) return launch<12, false, 8, 0, 0, 1>(p, b.acc16, s);  // FlashRelayFull (6 heads, 480 columns padded)
            if (kt == 8 && nc2 == 7) return launch<8, false, 7, 0, 0, 1>(p, b.acc16, s);
            if (kt == 8 && nc2 == 5) return launch<8, false, 5, 0, 0, 1>(p, b.acc16, s);
            if (kt == 4 && nc2 == 3) return launch<4, false, 3, 0, 0, 1>(p, b.acc16, s);
            return cudaErrorNotSupported;
        }
        if (!plain || b.asub) return cudaErrorNotSupported;
        if (kt == 8 && nc2 == 2) return launch<8, false, 2, 0, 0, 2>(p, b.acc16, s);
        if (kt == 4 && nc2 == 2) return launch<4, false, 2, 0, 0, 2>(p, b.acc16, s);
        return cudaErrorNotSupported;
    }
    if (b.unz_w) {
        if (!plain || b.asub || nh || act || b.unz_w < 1 || b.M % b.unz_w) return cudaErrorNotSupported;
        if (kt == 4 && nc2 == 1) return b.acc16 ? launch<4, false, 1, 0, 0, true, true>(p, s) : launch<4, false, 1, 0, 0, false, true>(p, s);
        if (kt != 8 || nc2 != 2) return cudaErrorNotSupported;
        return b.acc16 ? launch<8, false, 2, 0, 0, true, true>(p, s) : launch<8, false, 2, 0, 0, false, true>(p, s);
    }
    // FlashRelay tiny (64 channels): qkvg (192 or 256), the 64 -> 64 / 128 linears, projection + gate + FFN gate half,
    // the FFN up alone (the side FFN's gate half, or both halves)
    if (kt == 4) {
        if (!pre && nh == 0 && act == 0 && !b.gw) {
            if (nc2 == 1) return launch<4, false, 1, 0, 0>(p, b.acc16, s);
            if (nc2 == 2) return launch<4, false, 2, 0, 0>(p, b.acc16, s);
            if (nc2 == 3) return launch<4, false, 3, 0, 0>(p, b.acc16, s);
            if (nc2 == 4) return launch<4, false, 4, 0, 0>(p, b.acc16, s);
        }
        if (pre && nc2 == 1 && nh == 1 && act == 1 && b.gw)
            return b.acc16 ? launch<4, true, 1, 1, 1, true, false, true>(p, s) : launch<4, true, 1, 1, 1, false, false, true>(p, s);
        if (b.gw) return cudaErrorNotSupported;
        if (pre && nc2 == 1 && nh == 1 && act == 1) return launch<4, true, 1, 1, 1>(p, b.acc16, s);
        if (pre && nc2 == 2 && nh == 1 && act == 1) return launch<4, true, 2, 1, 1>(p, b.acc16, s);
        if (!pre && nc2 == 1 && nh == 1 && act == 1) return launch<4, false, 1, 1, 1>(p, b.acc16, s);
        if (!pre && nc2 == 2 && nh == 1 && act == 1) return launch<4, false, 2, 1, 1>(p, b.acc16, s);
        return cudaErrorNotSupported;
    }
    // FlashRelayFull at 192 channels: its linears, the half-size path's projection, projection + gate + FFN gate half
    if (kt == 12) {
        if (!pre && nh == 0 && act == 0 && !b.gw) {
            if (nc2 == 1) return launch<12, false, 1, 0, 0>(p, b.acc16, s);
            if (nc2 == 3) return launch<12, false, 3, 0, 0>(p, b.acc16, s);
        }
        if (pre && nc2 == 3 && nh == 3 && act == 1 && b.gw)
            return b.acc16 ? launch<12, true, 3, 3, 1, true, false, true>(p, s) : launch<12, true, 3, 3, 1, false, false, true>(p, s);
        return cudaErrorNotSupported;
    }
    // FlashRelay's (128 channels): qkvg (448), the crossing's projection (128), projection + FFN up (256, gate half normalised)
    if (kt == 8 && !pre && nc2 == 7 && nh == 0 && act == 0) return launch<8, false, 7, 0, 0>(p, b.acc16, s);
    if (kt == 8 && !pre && nc2 == 2 && nh == 0 && act == 0) return launch<8, false, 2, 0, 0>(p, b.acc16, s);
    if (kt == 8 && pre && nc2 == 4 && nh == 2 && act == 1) return launch<8, true, 4, 2, 1>(p, b.acc16, s);
    if (kt == 8 && pre && nc2 == 2 && nh == 2 && act == 1 && b.gw)  // ... and the attention's gate
        return b.acc16 ? launch<8, true, 2, 2, 1, true, false, true>(p, s) : launch<8, true, 2, 2, 1, false, false, true>(p, s);
    if (b.gw) return cudaErrorNotSupported;
    if (kt == 8 && !pre && nc2 == 1 && nh == 0 && act == 0) return launch<8, false, 1, 0, 0>(p, b.acc16, s);  // FlashRelayFull's half-size path
    if (kt == 8 && pre && nc2 == 2 && nh == 2 && act == 1) return launch<8, true, 2, 2, 1>(p, b.acc16, s);  // ... the gate half alone (tffn2)
    if (kt == 8 && !pre && nc2 == 5 && nh == 0 && act == 0) return launch<8, false, 5, 0, 0>(p, b.acc16, s);  // qkvg without the gate
    if (kt == 8 && !pre && nc2 == 4 && nh == 2 && act == 1) return launch<8, false, 4, 2, 1>(p, b.acc16, s);  // FFN up alone
    return cudaErrorNotSupported;
}

cudaError_t tffn2(const TFfn2 &f, cudaStream_t s)
{
    static int nsm = 0;
    if (!nsm) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    }
    if (f.C == 192) {
        if (!f.z || !f.g || !f.out || !f.fc1 || !f.fc2 || !f.dw || !f.dwb || !f.ln_g || !f.ln_b || f.H < 1 || f.W < 1 || f.fc1->Kpad != 192 || f.fc1->K != 192 ||
            f.fc1->Npad != 384 || !f.fc1->bias || f.fc2->Kpad != 192 || f.fc2->K != 192 || f.fc2->Npad != 192 ||
            ((uintptr_t)f.z | (uintptr_t)f.g | (uintptr_t)f.out | (uintptr_t)f.dw) % 16)
            return cudaErrorNotSupported;
        Ffn2P p{(const half *)f.z, (const half *)f.g, (half *)f.out, f.H, f.W, f.ln_g, f.ln_b, f.ln_eps, f.C, (const uint4 *)f.fc1->frag, (const uint4 *)f.fc2->frag,
                (const float *)f.fc1->bias, (const float *)f.fc2->bias, f.dw, f.dwb, f.rev ? 1 : 0};
        static const cudaError_t attr = cudaFuncSetAttribute(k_ffn2w, cudaFuncAttributeMaxDynamicSharedMemorySize, FW_SMEM);
        if (attr != cudaSuccess) return attr;
        const int ntx = (f.W + 15) / 16, ntiles = ntx * ((f.H + 7) / 8);
        k_ffn2w<<<(unsigned)std::min(ntiles, nsm), 256, FW_SMEM, s>>>(p, ntx, ntiles);
        return cudaGetLastError();
    }
    if (f.C == 64) {  // FlashRelay tiny: any width
        if (!f.z || !f.g || !f.out || !f.fc1 || !f.fc2 || !f.dw || !f.dwb || !f.ln_g || !f.ln_b || f.H < 1 || f.W < 1 || f.fc1->Kpad != 64 || f.fc1->K != 64 ||
            f.fc1->Npad != 128 || !f.fc1->bias || f.fc2->Kpad != 64 || f.fc2->K != 64 || f.fc2->Npad != 64 || ((uintptr_t)f.z | (uintptr_t)f.g | (uintptr_t)f.out) % 16)
            return cudaErrorNotSupported;
        Ffn2P p{(const half *)f.z, (const half *)f.g, (half *)f.out, f.H, f.W, f.ln_g, f.ln_b, f.ln_eps, f.C, (const uint4 *)f.fc1->frag, (const uint4 *)f.fc2->frag,
                (const float *)f.fc1->bias, (const float *)f.fc2->bias, f.dw, f.dwb, f.rev ? 1 : 0};
        static const cudaError_t attr = cudaFuncSetAttribute(k_ffn2s, cudaFuncAttributeMaxDynamicSharedMemorySize, FS_SMEM);
        if (attr != cudaSuccess) return attr;
        const int ntx = (f.W + 15) / 16, ntiles = ntx * ((f.H + 7) / 8);
        k_ffn2s<<<(unsigned)std::min(ntiles, 2 * nsm), 256, FS_SMEM, s>>>(p, ntx, ntiles);
        return cudaGetLastError();
    }
    if (!f.z || !f.g || !f.out || !f.fc1 || !f.fc2 || !f.dw || !f.dwb || !f.ln_g || !f.ln_b || f.H < 1 || f.W < 1 || f.C != 128)
        return cudaErrorNotSupported;
    if (f.fc1->Kpad != 128 || f.fc1->K != 128 || f.fc1->Npad != 256 || !f.fc1->bias || f.fc2->Kpad != 128 || f.fc2->K != 128 || f.fc2->Npad != 128 ||
        ((uintptr_t)f.z | (uintptr_t)f.g | (uintptr_t)f.out) % 16)
        return cudaErrorNotSupported;
    Ffn2P p{(const half *)f.z, (const half *)f.g, (half *)f.out, f.H, f.W, f.ln_g, f.ln_b, f.ln_eps, f.C, (const uint4 *)f.fc1->frag, (const uint4 *)f.fc2->frag,
            (const float *)f.fc1->bias, (const float *)f.fc2->bias, f.dw, f.dwb, f.rev ? 1 : 0};
    constexpr int sm = (2 * 1024 + 10 * 18 * 16) * 16 + (9 * 128 + 5 * 128) * 4;
    static const cudaError_t attr = cudaFuncSetAttribute(k_ffn2, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (attr != cudaSuccess) return attr;
    const int ntx = (f.W + 15) / 16, ntiles = ntx * ((f.H + 7) / 8);
    k_ffn2<<<(unsigned)std::min(ntiles, nsm), 256, sm, s>>>(p, ntx, ntiles);
    return cudaGetLastError();
}

cudaError_t tblk_tap2(const TapSrc &x0, const TapSrc &x1, const void *add, void *out, int M, bool acc16, cudaStream_t s)
{
    const int C = x0.w ? x0.w->K : 0;
    if (C != 128 && C != 192) return cudaErrorNotSupported;
    for (const TapSrc *x : {&x0, &x1})
        if (!x->w || x->w->K != C || x->w->Kpad != C || x->w->Npad != C || x->w->bias || x->sa % 8 || x->ka % 8 || x->ka > C || x->ka > x->sa ||
            ((uintptr_t)x->a | (uintptr_t)x->sub) % 16 || !x->a)
            return cudaErrorNotSupported;
    if (!out || M < 1 || ((uintptr_t)add | (uintptr_t)out) % 16) return cudaErrorInvalidValue;
    TapP p{{(const half *)x0.a, (const half *)x1.a}, {(const half *)x0.sub, (const half *)x1.sub}, {(const uint4 *)x0.w->frag, (const uint4 *)x1.w->frag},
           {x0.sa, x1.sa}, {x0.ka, x1.ka}, (const half *)add, (half *)out, M};
    const unsigned grid = (unsigned)((M + 127) / 128);
    if (C == 192) {
        constexpr int sm = 2 * 12 * 128 * 16;
        static const cudaError_t attr = [&] {
            const cudaError_t e = cudaFuncSetAttribute(k_tap2<true, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
            return e != cudaSuccess ? e : cudaFuncSetAttribute(k_tap2<false, 12>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        }();
        if (attr != cudaSuccess) return attr;
        (acc16 ? k_tap2<true, 12> : k_tap2<false, 12>)<<<grid, 256, sm, s>>>(p);
        return cudaGetLastError();
    }
    if (acc16)
        k_tap2<true><<<grid, 256, 2 * 8 * 128 * 16, s>>>(p);
    else
        k_tap2<false><<<grid, 256, 2 * 8 * 128 * 16, s>>>(p);
    return cudaGetLastError();
}

cudaError_t tblk_cross(const TBlk &b, const void *ss, void *sso, void *g16, int w, int h, cudaStream_t s)
{
    const int cw = b.w2 ? b.w2->Kpad : 0;  // 128, or 64 (FlashRelay tiny)
    if (b.rms_in && !g16) return cudaErrorNotSupported;
    if (!b.w2 || !b.x || !b.ln_g || !b.ln_b || b.w1 || b.oln_g || b.asub || b.add1 || b.unz_w || b.act != TAct::None || (cw != 128 && cw != 64) ||
        b.w2->Npad != cw || b.w2->K != cw || b.sx != cw || b.C > cw || b.M != w * h || ((uintptr_t)b.x | (uintptr_t)ss | (uintptr_t)sso | (uintptr_t)g16) % 16)
        return cudaErrorNotSupported;
    const TMat &w2 = *b.w2;
    BlkP p{nullptr, 0, nullptr, nullptr, (half *)b.x, b.sx, b.M, b.ln_g, b.ln_b, b.ln_eps, b.C, (const uint4 *)w2.frag, (const float *)w2.bias, w2.Npad / 16,
           nullptr, 0, nullptr, nullptr, 0.f, 0, nullptr, nullptr, 0, nullptr, 0};
    const unsigned grid = (unsigned)(((w + 15) / 16) * ((h + 7) / 8));
    static const cudaError_t attr = [] {
        cudaError_t e = cudaSuccess;
        for (auto k : {k_cross<8, true>, k_cross<8, false>, k_cross<8, true, true>, k_cross<8, false, true>})
            if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, xc_smem<8>());
        for (auto k : {k_cross<4, true>, k_cross<4, false>, k_cross<4, true, true>, k_cross<4, false, true>})
            if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, xc_smem<4>());
        return e;
    }();
    if (attr != cudaSuccess) return attr;
    if (cw == 64) {
        auto k = b.rms_in ? (b.acc16 ? k_cross<4, true, true> : k_cross<4, false, true>) : b.acc16 ? k_cross<4, true> : k_cross<4, false>;
        k<<<grid, 320, xc_smem<4>(), s>>>(p, (const half *)ss, (half *)sso, (half *)g16, w, h);
    } else {
        auto k = b.rms_in ? (b.acc16 ? k_cross<8, true, true> : k_cross<8, false, true>) : b.acc16 ? k_cross<8, true> : k_cross<8, false>;
        k<<<grid, 320, xc_smem<8>(), s>>>(p, (const half *)ss, (half *)sso, (half *)g16, w, h);
    }
    return cudaGetLastError();
}

}  // namespace ajinative
