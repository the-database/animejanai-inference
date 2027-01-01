// native/fr_kernels.cu — see fr_kernels.h.
#include "native/fr_kernels.h"

#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>

namespace ajinative {
namespace {

// exact GELU within 1e-7 (absolute) with one exp2 and no erff: x+ - (a/2) 2^(-a p(a)), a = min(|x|, 8)
__device__ __forceinline__ float gelu(float x)
{
    const float a = fminf(fabsf(x), 8.f);
    const float p = fmaf(a, fmaf(a, fmaf(a, fmaf(a, fmaf(a, -0.000029923910915f, 0.00073987222277f), -0.0079774577171f), 0.053238179535f), 0.45891568065f),
                         1.1511471272f);
    return fmaf(-0.5f * a, exp2f(-a * p), fmaxf(x, 0.f));
}
__device__ __forceinline__ float ldv(const float *p, size_t i) { return p[i]; }
__device__ __forceinline__ float ldv(const half *p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ void stv(float *p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void stv(half *p, size_t i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ int mref(int i, int n) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; }
__device__ __forceinline__ float ldin(const void *in, bool f32, size_t i) { return f32 ? ((const float *)in)[i] : __half2float(((const half *)in)[i]); }

unsigned blocks(long long n, int b) { return (unsigned)((n + b - 1) / b); }

// the stem at pixel (Y, X) of the padded map: channels 0..2 the mean-subtracted input, 3..15 zero, 16..31
// gelu(conv3x3); four 16-byte chunks. The weights are a kernel parameter: constant-bank operands of the FMAs.
__device__ __forceinline__ void stem_px(const void *in, bool f32, int w, int h, int Wp, int Hp, const StemW &sw, int Y, int X, uint4 *d)
{
    const size_t plane = (size_t)w * h;
    float f[3][3][3];
#pragma unroll
    for (int ky = 0; ky < 3; ky++)
#pragma unroll
        for (int kx = 0; kx < 3; kx++) {
            const int y = Y + ky - 1, x = X + kx - 1;
            const bool ok = y >= 0 && y < Hp && x >= 0 && x < Wp;
            const size_t px = ok ? (size_t)mref(y, h) * w + mref(x, w) : 0;
#pragma unroll
            for (int c = 0; c < 3; c++) f[c][ky][kx] = ok ? ldin(in, f32, c * plane + px) - sw.m[c] : 0.f;
        }
    __align__(16) half o[32];
#pragma unroll
    for (int c = 0; c < 32; c++) o[c] = __float2half(0.f);
#pragma unroll
    for (int c = 0; c < 3; c++) o[c] = __float2half(f[c][1][1]);
#pragma unroll
    for (int oc = 0; oc < 16; oc++) {
        float a = sw.b[oc];
#pragma unroll
        for (int c = 0; c < 3; c++)
#pragma unroll
            for (int k = 0; k < 9; k++) a += sw.w[(oc * 3 + c) * 9 + k] * f[c][k / 3][k % 3];
        o[16 + oc] = __float2half(gelu(a));
    }
#pragma unroll
    for (int q = 0; q < 4; q++) d[q] = reinterpret_cast<const uint4 *>(o)[q];
}

// The stem and the two packed streams in one pass: a block's 8 x 16 LR tokens are a 16 x 32 pixel tile of the stem,
// computed with one more row and column (p11's) into shared memory; xf is written for the tile's own pixels, and
// p00 / p11 are packed from shared memory. Token (ti, tk)'s out channel c * 4 + q (q = dy * 2 + dx) of p00 is xf
// channel sc(c) at (2ti + dy, 2tk + dx), of p11 one more down and right (clamped back by 2 past the end); sc: 0..2
// then 16..31.
constexpr int SP_TY = 8, SP_TX = 16, SP_PY = 2 * SP_TY + 1, SP_PX = 2 * SP_TX + 1;
__global__ void __launch_bounds__(128) k_stem_pack(const void *in, bool f32, int w, int h, int Wp, int Hp, const __grid_constant__ StemW sw, half *xf,
                                                   half *p00, half *p11)
{
    __shared__ uint2 st[SP_PY * SP_PX * 5];  // per pixel the 19 used channels (0..2, 16..31) and a zero
    const int ty0 = blockIdx.y * SP_TY, tx0 = blockIdx.x * SP_TX, Y0 = 2 * ty0, X0 = 2 * tx0;
    for (int pi = threadIdx.x; pi < SP_PY * SP_PX; pi += 128) {
        const int ly = pi / SP_PX, lx = pi % SP_PX, Y = Y0 + ly, X = X0 + lx;
        if (Y >= Hp || X >= Wp) continue;
        uint4 d[4];
        stem_px(in, f32, w, h, Wp, Hp, sw, Y, X, d);
        st[pi * 5] = make_uint2(d[0].x, (d[0].y & 0xffffu) | (d[2].x << 16));
        st[pi * 5 + 1] = make_uint2(__funnelshift_r(d[2].x, d[2].y, 16), __funnelshift_r(d[2].y, d[2].z, 16));
        st[pi * 5 + 2] = make_uint2(__funnelshift_r(d[2].z, d[2].w, 16), __funnelshift_r(d[2].w, d[3].x, 16));
        st[pi * 5 + 3] = make_uint2(__funnelshift_r(d[3].x, d[3].y, 16), __funnelshift_r(d[3].y, d[3].z, 16));
        st[pi * 5 + 4] = make_uint2(__funnelshift_r(d[3].z, d[3].w, 16), d[3].w >> 16);
        if (ly < 2 * SP_TY && lx < 2 * SP_TX) {
            uint4 *g = reinterpret_cast<uint4 *>(xf + ((size_t)Y * Wp + X) * 32);
#pragma unroll
            for (int q = 0; q < 4; q++) g[q] = d[q];
        }
    }
    __syncthreads();
    // the outputs a 16-byte chunk at a time (consecutive threads, consecutive chunks of a token's row): chunk k of a
    // token is out channels 8k..8k+7, channel o = c * 4 + q from stem channel sc(c) at the token's pixel q (p11:
    // one down and right, clamped)
    const int lw = Wp / 2, lh = Hp / 2;
    const half *sh = reinterpret_cast<const half *>(st);
    for (int idx = threadIdx.x; idx < (p11 ? 2 : 1) * SP_TY * SP_TX * 10; idx += 128) {
        const int b11 = idx >= SP_TY * SP_TX * 10, r = idx - b11 * SP_TY * SP_TX * 10, tok = r / 10, k = r % 10;
        const int ti = ty0 + tok / SP_TX, tk = tx0 + tok % SP_TX;
        if (ti >= lh || tk >= lw) continue;
        __align__(16) half o[8];
#pragma unroll
        for (int e = 0; e < 8; e++) {
            const int oc = k * 8 + e, c = oc >> 2, q = oc & 3;
            if (c >= 19) {
                o[e] = __float2half(0.f);
                continue;
            }
            int Y = 2 * ti + (q >> 1) + b11, X = 2 * tk + (q & 1) + b11;
            if (Y >= Hp) Y = Hp - 2;
            if (X >= Wp) X = Wp - 2;
            o[e] = sh[((Y - Y0) * SP_PX + (X - X0)) * 20 + c];
        }
        *reinterpret_cast<uint4 *>((b11 ? p11 : p00) + ((size_t)ti * lw + tk) * 80 + k * 8) = *reinterpret_cast<const uint4 *>(o);
    }
}

// channel c' = c*4 + dy*2 + dx of the origin-(1,1) grid reads LR pixel (2i+dy+1, 2k+dx+1), reflected past the end
template <typename T>
__global__ void k_cross_add(const half *j, int sj, T *ss, half *g16, int w, int h)
{
    const long long n = (long long)w * h * 128, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int cp = (int)(i & 127), t = (int)(i >> 7), ti = t / w, tk = t % w;
    const int c = cp >> 2, dy = (cp >> 1) & 1, dx = cp & 1;
    int Y = 2 * ti + dy + 1, X = 2 * tk + dx + 1;
    if (Y >= 2 * h) Y = 2 * h - 2;
    if (X >= 2 * w) X = 2 * w - 2;
    const float v = ldv(ss, i) + __half2float(j[((size_t)(Y >> 1) * w + (X >> 1)) * sj + c * 4 + (Y & 1) * 2 + (X & 1)]);
    stv(ss, i, v);
    g16[i] = __float2half(gelu(v));
}

__global__ void k_unpack_fill(const half *src, int ss, int C, const half *base, int sb, bool pk, half *dst, int sd, bool avg, int w, int h)
{
    const int Wp = 2 * w;
    const long long n = (long long)Wp * 2 * h * C, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C);
    const long long px = i / C;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    // base packed (pk): depth-to-space of a [h*w][sb] map (4C channels) read in place
    const float b = __half2float(pk ? base[((size_t)(Y >> 1) * w + (X >> 1)) * sb + c * 4 + (Y & 1) * 2 + (X & 1)] : base[px * sb + c]);
    float v = b;
    if (Y >= 1 && X >= 1) {
        const int y = Y - 1, x = X - 1;
        v = __half2float(src[((size_t)(y >> 1) * w + (x >> 1)) * ss + c * 4 + (y & 1) * 2 + (x & 1)]);
    }
    dst[px * sd + c] = __float2half(avg ? 0.5f * (b + v) : v);
}

__device__ __forceinline__ float wsum(float v)
{
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a warp per token, 4 Haar channels a lane; g and src: CPL channels a lane (C = 32 CPL: 128, or 64 in FlashRelay tiny)
template <typename T, int CPL>
__global__ void __launch_bounds__(128) k_src(const T *g, const half *tact, int st, const half *pb, int sp, const half *xf, int sx, const int *perm,
                                             const float *sgn, T *src, int w, int h)
{
    constexpr int C = 32 * CPL;
    __shared__ float snh[4][128];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = blockIdx.x * 4 + warp;
    if (t >= w * h) return;
    const int ti = t / w, tk = t % w, Wp = 2 * w;
    float ng[CPL], hl[4];
    {
        float sm = 0.f;
#pragma unroll
        for (int e = 0; e < CPL; e++) ng[e] = ldv(g, (size_t)t * C + lane * CPL + e), sm += ng[e];
        const float m = wsum(sm) * (1.f / C);
        float q = 0.f;
#pragma unroll
        for (int e = 0; e < CPL; e++) q += (ng[e] - m) * (ng[e] - m);
        const float r = rsqrtf(wsum(q) * (1.f / C) + 1e-5f);
#pragma unroll
        for (int e = 0; e < CPL; e++) ng[e] = (ng[e] - m) * r;
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int cp = lane * 4 + e, gi = cp >> 5, j = cp & 31;
        float k[4];
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const size_t px = (size_t)(2 * ti + (q >> 1)) * Wp + 2 * tk + (q & 1);
            k[q] = __half2float(j < 16 ? tact[px * st + j] : j < 24 ? pb[px * sp + j - 16] : xf[px * sx + 16 + j - 24]);
        }
        // k00 k01 k10 k11 = k[0..3]
        const float v = gi == 0 ? k[0] + k[1] + k[2] + k[3] : gi == 1 ? k[0] - k[1] + k[2] - k[3] : gi == 2 ? k[0] + k[1] - k[2] - k[3] : k[0] - k[1] - k[2] + k[3];
        hl[e] = 0.5f * v;
    }
    {
        const float m = wsum(hl[0] + hl[1] + hl[2] + hl[3]) * (1.f / 128);
        float q = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) q += (hl[e] - m) * (hl[e] - m);
        const float r = rsqrtf(wsum(q) * (1.f / 128) + 1e-5f);
#pragma unroll
        for (int e = 0; e < 4; e++) snh[warp][lane * 4 + e] = (hl[e] - m) * r;
    }
    __syncwarp();
    float o[CPL];
#pragma unroll
    for (int e = 0; e < CPL; e++) {
        const int c = lane * CPL + e;
        o[e] = 0.93541434669348535f * ng[e] + 0.35355339059327376f * snh[warp][__ldg(perm + c)] * __ldg(sgn + c);
    }
#pragma unroll
    for (int e = 0; e < CPL; e++) stv(src, (size_t)t * C + lane * CPL + e, o[e]);
}

template <typename T>
__global__ void k_sub(const T *a, const T *b, half *d, long long n)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = __float2half(ldv(a, i) - ldv(b, i));
}

__global__ void k_gate(const half *ab, int sab, const half *bln, int sb, const float *dw, const float *dwb, half *v, int sv, int Wp, int Hp, int C)
{
    const long long n = (long long)Wp * Hp * C, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c = (int)(i % C);
    const long long px = i / C;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    float a = __ldg(dwb + c);
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int y = Y + k / 3 - 1, x = X + k % 3 - 1;
        if (y >= 0 && y < Hp && x >= 0 && x < Wp) a += __ldg(dw + c * 9 + k) * __half2float(bln[((size_t)y * Wp + x) * sb + c]);
    }
    const float g = 1.f / (1.f + __expf(-a));
    v[px * sv + c] = __float2half(gelu(__half2float(ab[px * sab + c])) * g);
}

// k_gate with a thread per pixel and 8 channels (16-byte loads); C a multiple of 8 and at most 64, strides multiples of 8
__global__ void __launch_bounds__(256) k_gate8(const half *ab, int sab, const half *bln, int sb, const float *dw, const float *dwb, half *v, int sv, int Wp,
                                               int Hp, int C)
{
    __shared__ float sw[64 * 10];  // [k][c]: taps 0-8, then the bias
    for (int i = threadIdx.x; i < C * 10; i += 256) {
        const int k = i / C, c = i % C;
        sw[i] = k < 9 ? dw[c * 9 + k] : dwb[c];
    }
    __syncthreads();
    const int nc = C / 8;
    const long long n = (long long)Wp * Hp * nc, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int c0 = (int)(i % nc) * 8;
    const long long px = i / nc;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = sw[9 * C + c0 + j];
#pragma unroll
    for (int k = 0; k < 9; k++) {
        const int y = Y + k / 3 - 1, x = X + k % 3 - 1;
        if (y < 0 || y >= Hp || x < 0 || x >= Wp) continue;
        const uint4 q = __ldg(reinterpret_cast<const uint4 *>(bln + ((size_t)y * Wp + x) * sb + c0));
        const half2 *h = reinterpret_cast<const half2 *>(&q);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __half22float2(h[j]);
            a[2 * j] = fmaf(sw[k * C + c0 + 2 * j], f.x, a[2 * j]);
            a[2 * j + 1] = fmaf(sw[k * C + c0 + 2 * j + 1], f.y, a[2 * j + 1]);
        }
    }
    const uint4 q = __ldg(reinterpret_cast<const uint4 *>(ab + px * sab + c0));
    const half2 *h = reinterpret_cast<const half2 *>(&q);
    uint4 o;
    half2 *oh = reinterpret_cast<half2 *>(&o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 f = __half22float2(h[j]);
        oh[j] = __floats2half2_rn(gelu(f.x) / (1.f + __expf(-a[2 * j])), gelu(f.y) / (1.f + __expf(-a[2 * j + 1])));
    }
    *reinterpret_cast<uint4 *>(v + px * sv + c0) = o;
}

// ---- Flash-ATD
constexpr int AT = 64, AC = 128, PT = 256, PCH = 32;  // atoms, channels, tokens per pool CTA, per chunk

// A quarter of a 32 x 32 tile (reflected past the edge) per CTA: cosines to the atom keys, the pooling
// weights, their weighted token sums into num / den (atomics over the quarters), the cosines of the tile's
// real tokens into cs [h*w][64] for the read.
__global__ void __launch_bounds__(256) k_atd_pool(const half *x, int sx, int w, int h, int tw, const float *dkhat, float spool, float *num, float *den,
                                                  float *cs)
{
    extern __shared__ float sm[];
    float *sdk = sm, *sxs = sdk + AC * AT, *sw = sxs + PCH * AC, *sinv = sw + PCH * AT;  // sdk [c][a] (transposed)
    const int tile = blockIdx.x >> 2, part = blockIdx.x & 3, ty = tile / tw, tx = tile % tw, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < AT * AC; i += 256) sdk[(i % AC) * AT + i / AC] = dkhat[i];
    const int a = tid >> 2, cq = (tid & 3) * 32;
    float acc[32], dsum = 0.f;
#pragma unroll
    for (int c = 0; c < 32; c++) acc[c] = 0.f;
    for (int base = part * PT; base < part * PT + PT; base += PCH) {
        __syncthreads();
        for (int i = tid; i < PCH * AC / 8; i += 256) {
            const int r = i / (AC / 8), c8 = (i % (AC / 8)) * 8, t = base + r;
            const int y = mref(ty * 32 + t / 32, h), xx = mref(tx * 32 + t % 32, w);
            const uint4 u = *reinterpret_cast<const uint4 *>(x + ((size_t)y * w + xx) * sx + c8);
            const half2 *hp = reinterpret_cast<const half2 *>(&u);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(hp[j]);
                sxs[r * AC + c8 + 2 * j] = f.x;
                sxs[r * AC + c8 + 2 * j + 1] = f.y;
            }
        }
        __syncthreads();
        for (int r = warp; r < PCH; r += 8) {
            float q = 0.f;
            for (int c = lane; c < AC; c += 32) q += sxs[r * AC + c] * sxs[r * AC + c];
            q = wsum(q);
            if (lane == 0) sinv[r] = 1.f / fmaxf(sqrtf(q), 1e-6f);
        }
        __syncthreads();
        // 8 (token, atom) cosines a thread: atom = tid & 63, tokens (tid >> 6) + 4 j
        {
            const int at = tid & 63, r0 = tid >> 6;
            float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int c = 0; c < AC; c++) {
                const float k = sdk[c * AT + at];
#pragma unroll
                for (int j = 0; j < 8; j++) d[j] += sxs[(r0 + 4 * j) * AC + c] * k;
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int r = r0 + 4 * j, t = base + r, y = ty * 32 + t / 32, xx = tx * 32 + t % 32;
                const float c = d[j] * sinv[r];
                sw[r * AT + at] = __expf(spool * (c - 1.f));
                if (y < h && xx < w) cs[((size_t)y * w + xx) * AT + at] = c;
            }
        }
        __syncthreads();
        for (int r = 0; r < PCH; r++) {
            const float wv = sw[r * AT + a];
#pragma unroll
            for (int c = 0; c < 32; c++) acc[c] += wv * sxs[r * AC + cq + c];
            if (tid < AT) dsum += sw[r * AT + tid];
        }
    }
#pragma unroll
    for (int c = 0; c < 32; c++) atomicAdd(num + ((size_t)tile * AT + a) * AC + cq + c, acc[c]);
    if (tid < AT) atomicAdd(den + (size_t)tile * AT + tid, dsum);
}

// The pool on tensor cores: per CTA 256 tokens of a tile in chunks of 64; cos = X dk^T (fp32 sums), w = exp(spool (cos - 1))
// in fp16, num += w^T X (fp32 sums) kept in registers (8 warps: 16 atoms x 64 channels each), den += sum of w.
constexpr int QP = AC + 8, WP = AT + 8;  // smem pitches (halves)
__device__ __forceinline__ void q_ldsm4(uint32_t (&r)[4], const void *p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void q_ldsm4t(uint32_t (&r)[4], const void *p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void q_mma32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int AC>
__global__ void __launch_bounds__(AC * 2) k_atd_pool16(const half *x, int sx, int w, int h, int tw, const float *dkhat, float spool, float *num,
                                                    float *den, float *cs)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = AC * 2, QP = AC + 8;  // a warp per 16 atoms and 64 channels of num
    extern __shared__ __align__(16) unsigned char smraw[];
    half *sdk = reinterpret_cast<half *>(smraw);  // [AT][QP]
    half *sx_ = sdk + AT * QP;                    // [64][QP]
    half *sw = sx_ + 64 * QP;                     // [64 tokens][WP]
    float *sinv = reinterpret_cast<float *>(sw + 64 * WP), *sden = sinv + 64;
    const int tile = blockIdx.x >> 2, part = blockIdx.x & 3, ty = tile / tw, tx = tile % tw, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    for (int i = tid; i < AT * AC / 2; i += NT) {
        const int a = i / (AC / 2), c = (i % (AC / 2)) * 2;
        *reinterpret_cast<half2 *>(sdk + a * QP + c) = __floats2half2_rn(dkhat[a * AC + c], dkhat[a * AC + c + 1]);
    }
    if (tid < AT) sden[tid] = 0.f;
    float acc[8][4] = {};
    const int am = (warp & 3) * 16, cn = (warp >> 2) * 64;  // num: this warp's atoms and channels
    const int tm = (warp & 3) * 16, an = (warp >> 2) * 32;  // cos: this warp's tokens and atoms
    for (int base = part * PT; base < part * PT + PT; base += 64) {
        __syncthreads();  // sx_, sw free
        for (int i = tid; i < 64 * AC / 8; i += NT) {
            const int r = i / (AC / 8), c8 = (i % (AC / 8)) * 8, t = base + r;
            const int y = mref(ty * 32 + t / 32, h), xx = mref(tx * 32 + t % 32, w);
            *reinterpret_cast<uint4 *>(sx_ + r * QP + c8) = *reinterpret_cast<const uint4 *>(x + ((size_t)y * w + xx) * sx + c8);
        }
        __syncthreads();
        for (int r = warp; r < 64; r += NT / 32) {
            float q = 0.f;
#pragma unroll
            for (int e = 0; e < AC / 64; e++) {
                const float2 a = __half22float2(*reinterpret_cast<const half2 *>(sx_ + r * QP + lane * (AC / 32) + 2 * e));
                q += a.x * a.x + a.y * a.y;
            }
#pragma unroll
            for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
            if (lane == 0) sinv[r] = 1.f / fmaxf(sqrtf(q), 1e-6f);
        }
        __syncthreads();
        if (warp < 8) {  // (8 warps cover the tokens and atoms)
            float c[4][4] = {};
#pragma unroll
            for (int k = 0; k < AC / 16; k++) {
                uint32_t a[4];
                q_ldsm4(a, sx_ + (tm + (lane & 15)) * QP + k * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int np = 0; np < 2; np++) {
                    uint32_t b[4];
                    q_ldsm4(b, sdk + (an + np * 16 + (lane & 7) + (lane >> 4) * 8) * QP + k * 16 + ((lane >> 3) & 1) * 8);
                    q_mma32(c[2 * np], a, b[0], b[1]);
                    q_mma32(c[2 * np + 1], a, b[2], b[3]);
                }
            }
            float ds[4][2] = {};
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int r = tm + g + hh * 8, t = base + r, y = ty * 32 + t / 32, xx = tx * 32 + t % 32;
                const float iv = sinv[r];
                const bool in = y < h && xx < w;
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const int at = an + n * 8 + tq * 2;
                    const float c0 = c[n][2 * hh] * iv, c1 = c[n][2 * hh + 1] * iv;
                    if (in) *reinterpret_cast<float2 *>(cs + ((size_t)y * w + xx) * AT + at) = make_float2(c0, c1);
                    const half2 wv = __floats2half2_rn(__expf(spool * (c0 - 1.f)), __expf(spool * (c1 - 1.f)));
                    *reinterpret_cast<half2 *>(sw + r * WP + at) = wv;
                    const float2 wf = __half22float2(wv);
                    ds[n][0] += wf.x;
                    ds[n][1] += wf.y;
                }
            }
#pragma unroll
            for (int n = 0; n < 4; n++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    float v = ds[n][e];
                    v += __shfl_xor_sync(0xffffffffu, v, 4);
                    v += __shfl_xor_sync(0xffffffffu, v, 8);
                    v += __shfl_xor_sync(0xffffffffu, v, 16);
                    if (g == 0) atomicAdd(&sden[an + n * 8 + tq * 2 + e], v);
                }
        }
        __syncthreads();
        // num[am.., cn..] += w^T X: A = w^T from sw [token][atom] (transposed loads), B = X [token][channel]
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t a[4];
            {
                const int q = lane >> 3, i = lane & 7;
                q_ldsm4t(a, sw + (k * 16 + (q >> 1) * 8 + i) * WP + am + (q & 1) * 8);
            }
#pragma unroll
            for (int dp = 0; dp < 4; dp++) {
                uint32_t b[4];
                q_ldsm4t(b, sx_ + (k * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * QP + cn + dp * 16 + (lane >> 4) * 8);
                q_mma32(acc[2 * dp], a, b[0], b[1]);
                q_mma32(acc[2 * dp + 1], a, b[2], b[3]);
            }
        }
    }
    float *nt = num + (size_t)tile * AT * AC;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int c = cn + n * 8 + tq * 2;
        atomicAdd(nt + (am + g) * AC + c, acc[n][0]);
        atomicAdd(nt + (am + g) * AC + c + 1, acc[n][1]);
        atomicAdd(nt + (am + g + 8) * AC + c, acc[n][2]);
        atomicAdd(nt + (am + g + 8) * AC + c + 1, acc[n][3]);
    }
    __syncthreads();
    if (tid < AT) atomicAdd(den + (size_t)tile * AT + tid, sden[tid]);
#else
    __trap();
#endif
}

template <int AC>
__global__ void k_atd_atoms(const float *num, const float *den, int th, int tw, const float *dv, float *atoms)
{
    const int tile = blockIdx.x, ty = tile / tw, tx = tile % tw;
    for (int i = threadIdx.x; i < AT * AC; i += blockDim.x) {
        const int a = i / AC;
        float n = 0.f, d = 0.f;
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++) {
                const int y = ty + dy, x = tx + dx;
                if (y < 0 || y >= th || x < 0 || x >= tw) continue;
                const int t2 = y * tw + x;
                n += num[(size_t)t2 * AT * AC + i];
                d += den[(size_t)t2 * AT + a];
            }
        atoms[(size_t)tile * AT * AC + i] = n / fmaxf(d, 1e-6f) + dv[i];
    }
}

// 4 rows of a tile per CTA, a warp per 16 tokens, 4 at a time: x += gate * (normalised read weights) . atoms
__global__ void __launch_bounds__(256) k_atd_read(half *x, int sx, int w, int h, int tw, const float *cs, const float *atoms, float sread,
                                                  const float *gate)
{
    extern __shared__ float sm[];
    float *sat = sm, *swr = sat + AT * AC;  // swr [8 warps][4][64]
    const int tile = blockIdx.x >> 3, rows = (blockIdx.x & 7) * 4, ty = tile / tw, tx = tile % tw, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < AT * AC / 4; i += 256)
        reinterpret_cast<float4 *>(sat)[i] = reinterpret_cast<const float4 *>(atoms + (size_t)tile * AT * AC)[i];
    __syncthreads();
    const float4 gv = *reinterpret_cast<const float4 *>(gate + lane * 4);
    float *wr = swr + warp * 4 * AT;
    for (int g4 = 0; g4 < 4; g4++) {
        int px[4];
        bool ok[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int t = (rows + warp / 2) * 32 + (warp & 1) * 16 + g4 * 4 + j, y = ty * 32 + t / 32, xx = tx * 32 + t % 32;
            ok[j] = y < h && xx < w;
            px[j] = ok[j] ? y * w + xx : 0;
            const float2 c = ok[j] ? *reinterpret_cast<const float2 *>(cs + (size_t)px[j] * AT + 2 * lane) : make_float2(1.f, 1.f);
            const float e0 = __expf(sread * (c.x - 1.f)), e1 = __expf(sread * (c.y - 1.f));
            const float inv = 1.f / fmaxf(wsum(e0 + e1), 1e-6f);
            wr[j * AT + 2 * lane] = e0 * inv;
            wr[j * AT + 2 * lane + 1] = e1 * inv;
        }
        __syncwarp();
        float o[4][4] = {};
        for (int a = 0; a < AT; a++) {
            const float4 at = *reinterpret_cast<const float4 *>(sat + a * AC + lane * 4);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float v = wr[j * AT + a];
                o[j][0] += v * at.x;
                o[j][1] += v * at.y;
                o[j][2] += v * at.z;
                o[j][3] += v * at.w;
            }
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 4; j++) {
            if (!ok[j]) continue;
            half2 *p = reinterpret_cast<half2 *>(x + (size_t)px[j] * sx + lane * 4);
            const float2 a0 = __half22float2(p[0]), a1 = __half22float2(p[1]);
            p[0] = __floats2half2_rn(a0.x + o[j][0] * gv.x, a0.y + o[j][1] * gv.y);
            p[1] = __floats2half2_rn(a1.x + o[j][2] * gv.z, a1.y + o[j][3] * gv.w);
        }
    }
}

// k_atd_read on the tensor cores: per warp 16 tokens, A = their read weights (fp16, 16 x 64 atoms) built in the
// fragments, B = the tile's atoms (fp16, [channel][atom] in shared memory), fp32 sums, 64 channels at a time
constexpr int RQ = AT + 8;  // the atoms' row stride (halfs): conflict-free ldmatrix
template <int AC>
__global__ void __launch_bounds__(256) k_atd_read16(half *x, int sx, int w, int h, int tw, const float *cs, const float *atoms, float sread,
                                                    const float *gate)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) half sat[AC * RQ];
    const int tile = blockIdx.x >> 3, rows = (blockIdx.x & 7) * 4, ty = tile / tw, tx = tile % tw, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tq = lane & 3;
    const float *at = atoms + (size_t)tile * AT * AC;
    for (int i = tid; i < AT * AC / 4; i += 256) {
        const int a = i / (AC / 4), c = (i % (AC / 4)) * 4;
        const float4 v = *reinterpret_cast<const float4 *>(at + a * AC + c);
        sat[(c + 0) * RQ + a] = __float2half(v.x);
        sat[(c + 1) * RQ + a] = __float2half(v.y);
        sat[(c + 2) * RQ + a] = __float2half(v.z);
        sat[(c + 3) * RQ + a] = __float2half(v.w);
    }
    // the warp's tokens: tile row rows + warp / 2, columns (warp & 1) * 16 + g (+ 8)
    int px[2];
    bool ok[2];
    uint32_t af[AT / 16][4];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int y = ty * 32 + rows + warp / 2, xx = tx * 32 + (warp & 1) * 16 + g + hh * 8;
        ok[hh] = y < h && xx < w;
        px[hh] = ok[hh] ? y * w + xx : 0;
        float e[AT / 16][4];
        float sm = 0.f;
#pragma unroll
        for (int k = 0; k < AT / 16; k++) {
            const float2 c0 = ok[hh] ? *reinterpret_cast<const float2 *>(cs + (size_t)px[hh] * AT + 16 * k + 2 * tq) : make_float2(1.f, 1.f);
            const float2 c1 = ok[hh] ? *reinterpret_cast<const float2 *>(cs + (size_t)px[hh] * AT + 16 * k + 8 + 2 * tq) : make_float2(1.f, 1.f);
            e[k][0] = __expf(sread * (c0.x - 1.f)), e[k][1] = __expf(sread * (c0.y - 1.f));
            e[k][2] = __expf(sread * (c1.x - 1.f)), e[k][3] = __expf(sread * (c1.y - 1.f));
            sm += e[k][0] + e[k][1] + e[k][2] + e[k][3];
        }
        sm += __shfl_xor_sync(0xffffffffu, sm, 1);
        sm += __shfl_xor_sync(0xffffffffu, sm, 2);
        const float inv = 1.f / fmaxf(sm, 1e-6f);
#pragma unroll
        for (int k = 0; k < AT / 16; k++) {
            const half2 lo = __floats2half2_rn(e[k][0] * inv, e[k][1] * inv), hi = __floats2half2_rn(e[k][2] * inv, e[k][3] * inv);
            af[k][hh] = *reinterpret_cast<const uint32_t *>(&lo);
            af[k][2 + hh] = *reinterpret_cast<const uint32_t *>(&hi);
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int nh = 0; nh < AC / 64; nh++) {
        float acc[8][4] = {};
#pragma unroll
        for (int k = 0; k < AT / 16; k++)
#pragma unroll
            for (int np = 0; np < 4; np++) {
                uint32_t b[4];
                q_ldsm4(b, sat + (nh * 64 + np * 16 + (lane & 7) + (lane >> 4) * 8) * RQ + k * 16 + ((lane >> 3) & 1) * 8);
                q_mma32(acc[2 * np], af[k], b[0], b[1]);
                q_mma32(acc[2 * np + 1], af[k], b[2], b[3]);
            }
#pragma unroll
        for (int n = 0; n < 8; n++) {
            const int ch = nh * 64 + n * 8 + 2 * tq;
            const float2 gv = *reinterpret_cast<const float2 *>(gate + ch);
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                if (!ok[hh]) continue;
                half2 *p = reinterpret_cast<half2 *>(x + (size_t)px[hh] * sx + ch);
                const float2 a = __half22float2(*p);
                *p = __floats2half2_rn(a.x + acc[n][2 * hh] * gv.x, a.y + acc[n][2 * hh + 1] * gv.y);
            }
        }
    }
#endif
}

// ---- output: depth-to-space + bicubic 2x (PyTorch's: A = -0.75, align_corners false, taps clamped)
__device__ __forceinline__ void cubic_w(float t, float (&wt)[4])
{
    const float A = -0.75f;
    auto c1 = [&](float x) { return ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f; };
    auto c2 = [&](float x) { return ((A * x - 5.f * A) * x + 8.f * A) * x - 4.f * A; };
    wt[0] = c2(t + 1.f);
    wt[1] = c1(t);
    wt[2] = c1(1.f - t);
    wt[3] = c2(2.f - t);
}

__global__ void k_out(const half *to, int st, int Wp, const void *in, bool in_f32, int w, int h, void *out, bool out_f32)
{
    const int W2 = 2 * w, H2 = 2 * h;
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= W2 || oy >= H2) return;
    const int bx = (ox & 1) ? ox >> 1 : (ox >> 1) - 1, by = (oy & 1) ? oy >> 1 : (oy >> 1) - 1;
    float wx[4], wy[4];
    cubic_w((ox & 1) ? 0.25f : 0.75f, wx);
    cubic_w((oy & 1) ? 0.25f : 0.75f, wy);
    int xs[4], ys[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        xs[k] = min(max(bx - 1 + k, 0), w - 1);
        ys[k] = min(max(by - 1 + k, 0), h - 1);
    }
    const size_t plane = (size_t)w * h, oplane = (size_t)W2 * H2, opx = (size_t)oy * W2 + ox;
    const half *tp = to + ((size_t)(oy >> 1) * Wp + (ox >> 1)) * st + (oy & 1) * 2 + (ox & 1);
#pragma unroll
    for (int c = 0; c < 3; c++) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float r = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++) r += wx[k] * ldin(in, in_f32, c * plane + (size_t)ys[j] * w + xs[k]);
            v += wy[j] * r;
        }
        v += __half2float(tp[c * 4]);
        if (out_f32) ((float *)out)[c * oplane + opx] = v;
        else ((half *)out)[c * oplane + opx] = __float2half(v);
    }
}


// ---- 3x3 conv, 128 -> 128 channels, zero padding, fp16 sums (fr_conv128): implicit GEMM. A CTA computes a 16 x 16
// pixel tile's 128 output channels; its 8 warps 4 rows x 16 pixels x 64 channels each. The input streams in 16-channel
// slices: an 18 x 18 halo (32 bytes a pixel, its two 16-byte chunks swapped every 4 pixels: conflict-free ldmatrix)
// and the slice's weights for the 9 taps as B fragments ([tap][n16 pair][lane] uint4), double-buffered (94.5 KB).
// out = conv + bias (+ r1), the bias and residual added as gconv's (fp16, in that order).
constexpr int C128_HP = 18 * 18, C128_HALO = C128_HP * 32, C128_W = 9 * 8 * 32 * 16, C128_STAGE = C128_HALO + C128_W;
__host__ __device__ constexpr int c_stage(int np) { return C128_HALO + 9 * 2 * np * 32 * 16; }
constexpr int C128_SMEM = 2 * C128_STAGE, C128_SP = 136;  // output staging: 256 pixels x 136 halfs (69.6 KB)

__device__ __forceinline__ void c_cp16(uint32_t dst, const void *src, int bytes)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void c_mma16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
        : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t c_hadd2(uint32_t a, uint32_t b)
{
    const half2 r = __hadd2(*reinterpret_cast<const half2 *>(&a), *reinterpret_cast<const half2 *>(&b));
    return *reinterpret_cast<const uint32_t *>(&r);
}

// GELU: the input is gelu(in), applied as each thread's halo chunks land
template <int NT>
__device__ __forceinline__ void c_gelu_halo(unsigned char *hb, int tid)
{
    for (int i = tid; i < C128_HP * 2; i += NT) {
        uint4 *q = reinterpret_cast<uint4 *>(hb + (i >> 1) * 32 + (((i & 1) ^ (((i >> 1) >> 2) & 1)) << 4));
        uint4 v = *q;
        half2 *h = reinterpret_cast<half2 *>(&v);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(h[k]);
            h[k] = __floats2half2_rn(gelu(f.x), gelu(f.y));
        }
        *q = v;
    }
}

// RS: the input times rs[pixel] (FlashRelay v2's RMS conditioning, fr_rms's scales), as each thread's halo chunks land
template <int NT, bool GELU, bool RS>
__device__ __forceinline__ void c_prep_halo(unsigned char *hb, int tid, const float *sr)
{
    for (int i = tid; i < C128_HP * 2; i += NT) {
        uint4 *q = reinterpret_cast<uint4 *>(hb + (i >> 1) * 32 + (((i & 1) ^ (((i >> 1) >> 2) & 1)) << 4));
        uint4 v = *q;
        half2 *h = reinterpret_cast<half2 *>(&v);
        const float r = RS ? sr[i >> 1] : 1.f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 f = __half22float2(h[k]);
            if (GELU) f.x = gelu(f.x), f.y = gelu(f.y);
            h[k] = __floats2half2_rn(f.x * r, f.y * r);
        }
        *q = v;
    }
}
// the halo's scales (zero outside the map)
template <int NT>
__device__ __forceinline__ void c_load_rs(float *sr, const float *rs, int tx0, int ty0, int W, int H, int tid, bool rep)
{
    for (int i = tid; i < C128_HP; i += NT) {
        int gy = ty0 - 1 + i / 18, gx = tx0 - 1 + i % 18;
        if (rep) gy = min(max(gy, 0), H - 1), gx = min(max(gx, 0), W - 1);
        sr[i] = gy >= 0 && gy < H && gx >= 0 && gx < W ? __ldg(rs + (size_t)gy * W + gx) : 0.f;
    }
}

template <bool GELU, int KS = 8, bool RS = false, int NP = 4>
__global__ void __launch_bounds__(256, 1) k_conv128(const uint4 *wf, const half2 *bias, const half *in, int sin, half *out, int so, const half *r1,
                                                    int s1, int W, int H, const float *rs, bool rep)
{
    constexpr int C128_STAGE = c_stage(NP), C128_SP = 32 * NP + 8;
    extern __shared__ __align__(128) unsigned char csm[];
    __shared__ float sr[RS ? C128_HP : 1];
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(csm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = warp >> 1, ch = warp & 1;
    const int tx0 = (int)blockIdx.x * 16, ty0 = (int)blockIdx.y * 16;
    auto stage = [&](int ks, int buf) {
        const uint32_t hb = sbase + buf * C128_STAGE, wb = hb + C128_HALO;
        for (int i = tid; i < C128_HP * 2; i += 256) {
            const int px = i >> 1, c = i & 1;
            int gy = ty0 - 1 + px / 18, gx = tx0 - 1 + px % 18;
            if (rep) gy = min(max(gy, 0), H - 1), gx = min(max(gx, 0), W - 1);
            const bool ok = gy >= 0 && gy < H && gx >= 0 && gx < W;
            c_cp16(hb + px * 32 + ((c ^ ((px >> 2) & 1)) << 4), ok ? in + ((size_t)gy * W + gx) * sin + ks * 16 + c * 8 : in, ok ? 16 : 0);
        }
        const uint4 *src = wf + (size_t)ks * (9 * 2 * NP * 32);
        for (int j = tid; j < 9 * 2 * NP * 32; j += 256) c_cp16(wb + j * 16, src + j, 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    uint32_t acc[4][2 * NP][2];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int n = 0; n < 2 * NP; n++) acc[r][n][0] = acc[r][n][1] = 0u;
    if (RS) {
        c_load_rs<256>(sr, rs, tx0, ty0, W, H, tid, rep);
        __syncthreads();
    }
    stage(0, 0);
    // this lane's ldmatrix row: pixel lane & 15 of the A tile, channel chunk lane >> 4
    const int apx = lane & 15, ach = lane >> 4;
#pragma unroll 1
    for (int ks = 0; ks < KS; ks++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (GELU || RS) c_prep_halo<256, GELU, RS>(csm + (ks & 1) * C128_STAGE, tid, sr);
        __syncthreads();
        if (ks + 1 < KS) stage(ks + 1, (ks + 1) & 1);
        const uint32_t hb = sbase + (ks & 1) * C128_STAGE, wb = hb + C128_HALO;
#pragma unroll
        for (int tap = 0; tap < 9; tap++) {
            const int dy = tap / 3, dx = tap % 3;
            uint4 b[4];
#pragma unroll
            for (int np = 0; np < NP; np++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[np].x), "=r"(b[np].y), "=r"(b[np].z), "=r"(b[np].w) : "r"(wb + ((tap * 2 * NP + ch * NP + np) * 32 + lane) * 16));
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int px = (rg * 4 + r + dy) * 18 + apx + dx;
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(hb + px * 32 + ((ach ^ ((px >> 2) & 1)) << 4)));
#pragma unroll
                for (int np = 0; np < NP; np++) {
                    c_mma16(acc[r][2 * np], a, b[np].x, b[np].y);
                    c_mma16(acc[r][2 * np + 1], a, b[np].z, b[np].w);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    // + bias into the staging tile, then 16-byte stores (+ r1)
    half *st = reinterpret_cast<half *>(csm);
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < 2 * NP; n++) {
        const int col = ch * 16 * NP + n * 8 + 2 * t;
        const uint32_t bb = *reinterpret_cast<const uint32_t *>(bias + col / 2);
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
                *reinterpret_cast<uint32_t *>(st + ((rg * 4 + r) * 16 + g + hh * 8) * C128_SP + col) = c_hadd2(acc[r][n][hh], bb);
    }
    __syncthreads();
#pragma unroll 4
    for (int i = tid; i < 256 * 4 * NP; i += 256) {
        const int px = i / (4 * NP), c = i % (4 * NP), gy = ty0 + (px >> 4), gx = tx0 + (px & 15);
        if (gy >= H || gx >= W) continue;
        uint4 v = *reinterpret_cast<const uint4 *>(st + px * C128_SP + c * 8);
        const size_t pix = (size_t)gy * W + gx;
        if (r1) {
            const uint4 q = *reinterpret_cast<const uint4 *>(r1 + pix * s1 + c * 8);
            v.x = c_hadd2(v.x, q.x), v.y = c_hadd2(v.y, q.y), v.z = c_hadd2(v.z, q.z), v.w = c_hadd2(v.w, q.w);
        }
        *reinterpret_cast<uint4 *>(out + pix * so + c * 8) = v;
    }
}


// 8 channels (group g < 4) of depth-to-space(src) at LR pixel (Y, X): src [h*w][ss], 32 x 4 channels
__device__ __forceinline__ void d2s8(const half *src, int ss, int w, int Y, int X, int g, float (&v)[8])
{
    const uint4 *q = reinterpret_cast<const uint4 *>(src + ((size_t)(Y >> 1) * w + (X >> 1)) * ss + 32 * g);
    const int ph = (Y & 1) * 2 + (X & 1);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint4 u = __ldg(q + k);  // halves 8k .. 8k + 7: channels 2k (4 phases), 2k + 1
        const uint32_t w0 = (ph >> 1) ? u.y : u.x, w1 = (ph >> 1) ? u.w : u.z;
        v[2 * k] = __half2float(__ushort_as_half((unsigned short)((ph & 1) ? w0 >> 16 : w0 & 0xffffu)));
        v[2 * k + 1] = __half2float(__ushort_as_half((unsigned short)((ph & 1) ? w1 >> 16 : w1 & 0xffffu)));
    }
}
__device__ __forceinline__ uint4 pack8(const float (&v)[8])
{
    uint4 o;
    half2 *h = reinterpret_cast<half2 *>(&o);
#pragma unroll
    for (int k = 0; k < 4; k++) h[k] = __floats2half2_rn(v[2 * k], v[2 * k + 1]);
    return o;
}

// k_gate8 with the LayerNorm of its conv input made on the fly: a block's 16 x 16 pixels and their one-pixel halo
// are LayerNormed (48 channels, k_ln8x's maths: 8 lanes a pixel) into shared memory, then gated as k_gate8.
// b: the LayerNorm's input (the conv's), [Wp*Hp][sbn], channels 0..47.
constexpr int GL_T = 16, GL_H = GL_T + 2, GL_C = 48;
__global__ void __launch_bounds__(256) k_gate_ln(const half *ab, int sab, const half *bin, int sbn, const float *lg, const float *lb, float eps,
                                                 const float *dw, const float *dwb, half *v, int sv, int Wp, int Hp)
{
    __shared__ uint4 sl[GL_H * GL_H * (GL_C / 8)];
    __shared__ float sw[GL_C * 10];
    for (int i = threadIdx.x; i < GL_C * 10; i += 256) {
        const int k = i / GL_C, c = i % GL_C;
        sw[i] = k < 9 ? dw[c * 9 + k] : dwb[c];
    }
    const int X0 = blockIdx.x * GL_T - 1, Y0 = blockIdx.y * GL_T - 1, sub = threadIdx.x & 7, c = sub * 8;
    for (int base = 0; base < GL_H * GL_H; base += 32) {
        const int pi = base + (int)threadIdx.x / 8, ly = pi / GL_H, lx = pi % GL_H, Y = Y0 + ly, X = X0 + lx;
        const bool in = pi < GL_H * GL_H && Y >= 0 && Y < Hp && X >= 0 && X < Wp, live = in && c < GL_C;
        float x[8] = {};
        if (live) {
            const uint4 q = __ldg(reinterpret_cast<const uint4 *>(bin + ((size_t)Y * Wp + X) * sbn + c));
            const half2 *h = reinterpret_cast<const half2 *>(&q);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(h[j]);
                x[2 * j] = f.x, x[2 * j + 1] = f.y;
            }
        }
        float sm = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++) sm += x[j];
#pragma unroll
        for (int o = 4; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        const float mean = sm / GL_C;
        float q = 0.f;
        if (c < GL_C)
#pragma unroll
            for (int j = 0; j < 8; j++) q += (x[j] - mean) * (x[j] - mean);
#pragma unroll
        for (int o = 4; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        const float rs = rsqrtf(q / GL_C + eps);
        if (pi >= GL_H * GL_H || c >= GL_C) continue;
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; j++) y[j] = in ? (x[j] - mean) * rs * lg[c + j] + lb[c + j] : 0.f;  // zero padding outside
        sl[pi * (GL_C / 8) + sub] = pack8(y);
    }
    __syncthreads();
    for (int it = threadIdx.x; it < GL_T * GL_T * (GL_C / 8); it += 256) {
        const int g = it % (GL_C / 8), p = it / (GL_C / 8), ty = p / GL_T, tx = p % GL_T, Y = Y0 + 1 + ty, X = X0 + 1 + tx, c0 = g * 8;
        if (Y >= Hp || X >= Wp) continue;
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; j++) a[j] = sw[9 * GL_C + c0 + j];
#pragma unroll
        for (int k = 0; k < 9; k++) {
            const int y = Y + k / 3 - 1, x = X + k % 3 - 1;
            if (y < 0 || y >= Hp || x < 0 || x >= Wp) continue;
            const uint4 q = sl[((ty + k / 3) * GL_H + tx + k % 3) * (GL_C / 8) + g];
            const half2 *h = reinterpret_cast<const half2 *>(&q);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(h[j]);
                a[2 * j] = fmaf(sw[k * GL_C + c0 + 2 * j], f.x, a[2 * j]);
                a[2 * j + 1] = fmaf(sw[k * GL_C + c0 + 2 * j + 1], f.y, a[2 * j + 1]);
            }
        }
        const size_t px = (size_t)Y * Wp + X;
        const uint4 q = __ldg(reinterpret_cast<const uint4 *>(ab + px * sab + c0));
        const half2 *h = reinterpret_cast<const half2 *>(&q);
        uint4 o;
        half2 *oh = reinterpret_cast<half2 *>(&o);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __half22float2(h[j]);
            oh[j] = __floats2half2_rn(gelu(f.x) / (1.f + __expf(-a[2 * j])), gelu(f.y) / (1.f + __expf(-a[2 * j + 1])));
        }
        *reinterpret_cast<uint4 *>(v + px * sv + c0) = o;
    }
}

// The tail's LR inputs, a thread per pixel and 8 channels. TM (48 channels): [0, 32) = d2s(o), or with r16 d2s(r16)
// one pixel up and left (d2s(o) in the first row and column); [32, 48) = xf's [16, 32). PHIN (64): [0, 32) = tact +
// d2s(dv) / 8, [32, 48) = xf's [16, 32), [48, 64) = pb.
__global__ void k_tail_tm(const half *o, const half *r16, int ss, const half *xf, half *dst, int w, int h)
{
    const int Wp = 2 * w;
    const long long n = (long long)Wp * 2 * h * 6, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = (int)(i % 6);
    const long long px = i / 6;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    uint4 r;
    if (g >= 4)
        r = __ldg(reinterpret_cast<const uint4 *>(xf + px * 32 + 16 + 8 * (g - 4)));
    else {
        float v[8];
        if (r16 && Y >= 1 && X >= 1) d2s8(r16, ss, w, Y - 1, X - 1, g, v);
        else d2s8(o, ss, w, Y, X, g, v);
        r = pack8(v);
    }
    *reinterpret_cast<uint4 *>(dst + px * 48 + 8 * g) = r;
}
__global__ void k_tail_phin(const half *tact, int st, const half *dv, int sdv, const half *xf, const half *pb, half *dst, int w, int h)
{
    const int Wp = 2 * w;
    const long long n = (long long)Wp * 2 * h * 8, i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int g = (int)(i & 7);
    const long long px = i >> 3;
    const int Y = (int)(px / Wp), X = (int)(px % Wp);
    uint4 r;
    if (g >= 6)
        r = __ldg(reinterpret_cast<const uint4 *>(pb + px * 16 + 8 * (g - 6)));
    else if (g >= 4)
        r = __ldg(reinterpret_cast<const uint4 *>(xf + px * 32 + 16 + 8 * (g - 4)));
    else {
        float v[8];
        d2s8(dv, sdv, w, Y, X, g, v);
        const uint4 t = __ldg(reinterpret_cast<const uint4 *>(tact + px * st + 8 * g));
        const half2 *th = reinterpret_cast<const half2 *>(&t);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(th[k]);
            v[2 * k] = f.x + 0.125f * v[2 * k];
            v[2 * k + 1] = f.y + 0.125f * v[2 * k + 1];
        }
        r = pack8(v);
    }
    *reinterpret_cast<uint4 *>(dst + px * 64 + 8 * g) = r;
}


// The same conv with fp32 sums (fr_conv128 acc32): 16 warps, each 2 rows x 16 pixels x 64 channels of the 16 x 16 tile.
// Each 16-channel slice (144 products) sums in fp16 at the tensor cores' full rate, then into fp32 totals (fp32 sums
// throughout run at half rate). out = round(sum + bias (+ r1)), in fp32.

template <bool GELU, int KS = 8, bool RS = false, int NP = 4>
__global__ void __launch_bounds__(512, 1) k_conv128f(const uint4 *wf, const half2 *bias, const half *in, int sin, half *out, int so, const half *r1,
                                                     int s1, int W, int H, const float *rs, bool rep)
{
    constexpr int C128_STAGE = c_stage(NP), C128_SP = 32 * NP + 8;
    extern __shared__ __align__(128) unsigned char csm[];
    __shared__ float sr[RS ? C128_HP : 1];
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(csm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = warp >> 1, ch = warp & 1;
    const int tx0 = (int)blockIdx.x * 16, ty0 = (int)blockIdx.y * 16;
    auto stage = [&](int ks, int buf) {
        const uint32_t hb = sbase + buf * C128_STAGE, wb = hb + C128_HALO;
        for (int i = tid; i < C128_HP * 2; i += 512) {
            const int px = i >> 1, c = i & 1;
            int gy = ty0 - 1 + px / 18, gx = tx0 - 1 + px % 18;
            if (rep) gy = min(max(gy, 0), H - 1), gx = min(max(gx, 0), W - 1);
            const bool ok = gy >= 0 && gy < H && gx >= 0 && gx < W;
            c_cp16(hb + px * 32 + ((c ^ ((px >> 2) & 1)) << 4), ok ? in + ((size_t)gy * W + gx) * sin + ks * 16 + c * 8 : in, ok ? 16 : 0);
        }
        const uint4 *src = wf + (size_t)ks * (9 * 2 * NP * 32);
        for (int j = tid; j < 9 * 2 * NP * 32; j += 512) c_cp16(wb + j * 16, src + j, 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    float acc[2][2 * NP][4];
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
        for (int n = 0; n < 2 * NP; n++) acc[r][n][0] = acc[r][n][1] = acc[r][n][2] = acc[r][n][3] = 0.f;
    if (RS) {
        c_load_rs<512>(sr, rs, tx0, ty0, W, H, tid, rep);
        __syncthreads();
    }
    stage(0, 0);
    const int apx = lane & 15, ach = lane >> 4;
#pragma unroll 1
    for (int ks = 0; ks < KS; ks++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        if (GELU || RS) c_prep_halo<512, GELU, RS>(csm + (ks & 1) * C128_STAGE, tid, sr);
        __syncthreads();
        if (ks + 1 < KS) stage(ks + 1, (ks + 1) & 1);
        const uint32_t hb = sbase + (ks & 1) * C128_STAGE, wb = hb + C128_HALO;
        uint32_t a16[2][2 * NP][2];
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int n = 0; n < 2 * NP; n++) a16[r][n][0] = a16[r][n][1] = 0u;
#pragma unroll
        for (int tap = 0; tap < 9; tap++) {
            const int dy = tap / 3, dx = tap % 3;
            uint4 b[4];
#pragma unroll
            for (int np = 0; np < NP; np++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[np].x), "=r"(b[np].y), "=r"(b[np].z), "=r"(b[np].w) : "r"(wb + ((tap * 2 * NP + ch * NP + np) * 32 + lane) * 16));
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int px = (rg * 2 + r + dy) * 18 + apx + dx;
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(hb + px * 32 + ((ach ^ ((px >> 2) & 1)) << 4)));
#pragma unroll
                for (int np = 0; np < NP; np++) {
                    c_mma16(a16[r][2 * np], a, b[np].x, b[np].y);
                    c_mma16(a16[r][2 * np + 1], a, b[np].z, b[np].w);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int n = 0; n < 2 * NP; n++) {
                const float2 p0 = __half22float2(*reinterpret_cast<const half2 *>(&a16[r][n][0])), p1 = __half22float2(*reinterpret_cast<const half2 *>(&a16[r][n][1]));
                acc[r][n][0] += p0.x, acc[r][n][1] += p0.y, acc[r][n][2] += p1.x, acc[r][n][3] += p1.y;
            }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    half *st = reinterpret_cast<half *>(csm);
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < 2 * NP; n++) {
        const int col = ch * 16 * NP + n * 8 + 2 * t;
        const float2 bb = __half22float2(bias[col / 2]);
#pragma unroll
        for (int r = 0; r < 2; r++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int px = (rg * 2 + r) * 16 + g + hh * 8, gy = ty0 + (px >> 4), gx = tx0 + (px & 15);
                float v0 = acc[r][n][2 * hh] + bb.x, v1 = acc[r][n][2 * hh + 1] + bb.y;
                if (r1 && gy < H && gx < W) {
                    const float2 q = __half22float2(*reinterpret_cast<const half2 *>(r1 + ((size_t)gy * W + gx) * s1 + col));
                    v0 += q.x, v1 += q.y;
                }
                *reinterpret_cast<half2 *>(st + px * C128_SP + col) = __floats2half2_rn(v0, v1);
            }
    }
    __syncthreads();
#pragma unroll 4
    for (int i = tid; i < 256 * 4 * NP; i += 512) {
        const int px = i / (4 * NP), c = i % (4 * NP), gy = ty0 + (px >> 4), gx = tx0 + (px & 15);
        if (gy >= H || gx >= W) continue;
        *reinterpret_cast<uint4 *>(out + ((size_t)gy * W + gx) * so + c * 8) = *reinterpret_cast<const uint4 *>(st + px * C128_SP + c * 8);
    }
}

// A 3x3 conv (16 KS -> 128 channels, zero padding) and the pixel gate on its output, x sigmoid(x G + g), in one kernel: 16 x 16
// pixel tiles and fp16 sums as k_conv128; the tile's 128 channels then stay on chip as the gate GEMM's A. shuf: stored as their
// pixel shuffle by 2 ([2H * 2W][32]). Shared memory: the conv's stages, then the tile (64 KB, a pixel's 16-byte chunks permuted
// by its column: conflict-free ldmatrix) and the gate's weights (32 KB).
constexpr int CG_T = 256 * 128 * 2, CG_W = 8 * 8 * 32 * 16, CG_SMEM = CG_T + CG_W;
static_assert(CG_SMEM >= C128_SMEM, "k_convgate128: shared memory");
__device__ __forceinline__ int cg_at(int px, int c) { return px * 256 + ((c ^ (px & 7)) << 4); }
template <int KS>
__global__ void __launch_bounds__(256, 1) k_convgate128(const uint4 *wf, const half2 *bias, const uint4 *gf, const half2 *gbias, const half *in, int sin,
                                                        half *out, int so, int W, int H, bool shuf)
{
    extern __shared__ __align__(128) unsigned char csm[];
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(csm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rg = warp >> 1, ch = warp & 1;
    const int tx0 = (int)blockIdx.x * 16, ty0 = (int)blockIdx.y * 16;
    auto stage = [&](int ks, int buf) {
        const uint32_t hb = sbase + buf * C128_STAGE, wb = hb + C128_HALO;
        for (int i = tid; i < C128_HP * 2; i += 256) {
            const int px = i >> 1, c = i & 1, gy = ty0 - 1 + px / 18, gx = tx0 - 1 + px % 18;
            const bool ok = gy >= 0 && gy < H && gx >= 0 && gx < W;
            c_cp16(hb + px * 32 + ((c ^ ((px >> 2) & 1)) << 4), ok ? in + ((size_t)gy * W + gx) * sin + ks * 16 + c * 8 : in, ok ? 16 : 0);
        }
        const uint4 *src = wf + (size_t)ks * (9 * 8 * 32);
        for (int j = tid; j < 9 * 8 * 32; j += 256) c_cp16(wb + j * 16, src + j, 16);
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    uint32_t x[4][8][2], acc[4][8][2];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int n = 0; n < 8; n++) x[r][n][0] = x[r][n][1] = acc[r][n][0] = acc[r][n][1] = 0u;
    stage(0, 0);
    const int apx = lane & 15, ach = lane >> 4;
#pragma unroll 1
    for (int ks = 0; ks < KS; ks++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (ks + 1 < KS) stage(ks + 1, (ks + 1) & 1);
        const uint32_t hb = sbase + (ks & 1) * C128_STAGE, wb = hb + C128_HALO;
#pragma unroll
        for (int tap = 0; tap < 9; tap++) {
            const int dy = tap / 3, dx = tap % 3;
            uint4 b[4];
#pragma unroll
            for (int np = 0; np < 4; np++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[np].x), "=r"(b[np].y), "=r"(b[np].z), "=r"(b[np].w) : "r"(wb + ((tap * 8 + ch * 4 + np) * 32 + lane) * 16));
#pragma unroll
            for (int r = 0; r < 4; r++) {
                const int px = (rg * 4 + r + dy) * 18 + apx + dx;
                uint32_t a[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(hb + px * 32 + ((ach ^ ((px >> 2) & 1)) << 4)));
#pragma unroll
                for (int np = 0; np < 4; np++) {
                    c_mma16(x[r][2 * np], a, b[np].x, b[np].y);
                    c_mma16(x[r][2 * np + 1], a, b[np].z, b[np].w);
                }
            }
        }
    }
    __syncthreads();
    for (int j = tid; j < CG_W / 16; j += 256) c_cp16(sbase + CG_T + j * 16, gf + j, 16);
    asm volatile("cp.async.commit_group;" ::: "memory");
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int col = ch * 64 + n * 8 + 2 * t;
        const uint32_t bb = *reinterpret_cast<const uint32_t *>(bias + col / 2);
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                x[r][n][hh] = c_hadd2(x[r][n][hh], bb);
                *reinterpret_cast<uint32_t *>(csm + cg_at((rg * 4 + r) * 16 + g + hh * 8, col >> 3) + t * 4) = x[r][n][hh];
            }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll 1
    for (int ks = 0; ks < 8; ks++) {
        uint4 b[4];
#pragma unroll
        for (int np = 0; np < 4; np++) asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[np].x), "=r"(b[np].y), "=r"(b[np].z), "=r"(b[np].w) : "r"(sbase + CG_T + ((ks * 8 + ch * 4 + np) * 32 + lane) * 16));
#pragma unroll
        for (int r = 0; r < 4; r++) {
            uint32_t a[4];
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(sbase + cg_at((rg * 4 + r) * 16 + apx, ks * 2 + ach)));
#pragma unroll
            for (int np = 0; np < 4; np++) {
                c_mma16(acc[r][2 * np], a, b[np].x, b[np].y);
                c_mma16(acc[r][2 * np + 1], a, b[np].z, b[np].w);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int col = ch * 64 + n * 8 + 2 * t;
        const float2 bb = __half22float2(gbias[col / 2]);
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&x[r][n][hh])), q = __half22float2(*reinterpret_cast<const half2 *>(&acc[r][n][hh]));
                *reinterpret_cast<half2 *>(csm + cg_at((rg * 4 + r) * 16 + g + hh * 8, col >> 3) + t * 4) =
                    __floats2half2_rn(v.x / (1.f + __expf(-(q.x + bb.x))), v.y / (1.f + __expf(-(q.y + bb.y))));
            }
    }
    __syncthreads();
    // a thread's (pixel, 32 channels) units: 4 chunks as they are, or 8 channels at each of the 4 phases
#pragma unroll
    for (int i = tid; i < 1024; i += 256) {
        const int px = i >> 2, k4 = (i & 3) * 4, gy = ty0 + (px >> 4), gx = tx0 + (px & 15);
        if (gy >= H || gx >= W) continue;
        uint4 u[4];
#pragma unroll
        for (int k = 0; k < 4; k++) u[k] = *reinterpret_cast<const uint4 *>(csm + cg_at(px, k4 + k));
        if (!shuf) {
            uint4 *d = reinterpret_cast<uint4 *>(out + ((size_t)gy * W + gx) * so) + k4;
#pragma unroll
            for (int k = 0; k < 4; k++) d[k] = u[k];
            continue;
        }
#pragma unroll
        for (int p = 0; p < 4; p++) {
            uint32_t v[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t a = p >> 1 ? u[k].y : u[k].x, b = p >> 1 ? u[k].w : u[k].z;
                v[k] = p & 1 ? (a >> 16) | (b & 0xffff0000u) : (a & 0xffffu) | (b << 16);
            }
            *reinterpret_cast<uint4 *>(out + ((size_t)(2 * gy + (p >> 1)) * 2 * W + 2 * gx + (p & 1)) * so + (k4 >> 2) * 8) = make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
}

}  // namespace

cudaError_t fr_convgate128(const void *wfrag, const void *bias, const void *gfrag, const void *gbias, const void *in, int sin, void *out, int so, int w, int h,
                           bool shuf, cudaStream_t s)
{
    if (sin % 8 || so % 8 || ((uintptr_t)in | (uintptr_t)out) % 16 || sin < 32 || so < (shuf ? 32 : 128)) return cudaErrorNotSupported;
    static const cudaError_t attr = cudaFuncSetAttribute(k_convgate128<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, CG_SMEM);
    if (attr != cudaSuccess) return attr;
    k_convgate128<2><<<dim3((unsigned)((w + 15) / 16), (unsigned)((h + 15) / 16)), 256, CG_SMEM, s>>>(
        (const uint4 *)wfrag, (const half2 *)bias, (const uint4 *)gfrag, (const half2 *)gbias, (const half *)in, sin, (half *)out, so, w, h, shuf);
    return cudaGetLastError();
}

cudaError_t fr_stem_pack(const void *in, bool in_f32, int w, int h, int Wp, int Hp, const StemW &sw, void *xf, void *p00, void *p11, cudaStream_t s)
{
    if (Wp - w > w - 1 || Hp - h > h - 1 || Wp % 2 || Hp % 2) return cudaErrorInvalidValue;
    const dim3 grid((unsigned)((Wp / 2 + SP_TX - 1) / SP_TX), (unsigned)((Hp / 2 + SP_TY - 1) / SP_TY));
    k_stem_pack<<<grid, 128, 0, s>>>(in, in_f32, w, h, Wp, Hp, sw, (half *)xf, (half *)p00, (half *)p11);
    return cudaGetLastError();
}

cudaError_t fr_cross_add(const void *j, int sj, void *ss, bool ss_f32, void *g16, int w, int h, cudaStream_t s)
{
    if (ss_f32)
        k_cross_add<<<blocks((long long)w * h * 128, 256), 256, 0, s>>>((const half *)j, sj, (float *)ss, (half *)g16, w, h);
    else
        k_cross_add<<<blocks((long long)w * h * 128, 256), 256, 0, s>>>((const half *)j, sj, (half *)ss, (half *)g16, w, h);
    return cudaGetLastError();
}

cudaError_t fr_unpack_fill(const void *src, int ss, int C, const void *base, int sb, bool base_packed, void *dst, int sd, bool avg, int w, int h,
                           cudaStream_t s)
{
    k_unpack_fill<<<blocks((long long)w * h * 4 * C, 256), 256, 0, s>>>((const half *)src, ss, C, (const half *)base, sb, base_packed, (half *)dst, sd, avg, w,
                                                                      h);
    return cudaGetLastError();
}

cudaError_t fr_src(const void *g, const void *tact, int st, const void *pb, int sp, const void *xf, int sx, const int *perm, const float *sgn, void *src,
                   bool f32, int w, int h, cudaStream_t s, int C)
{
    if (C == 64) {
        if (f32) return cudaErrorNotSupported;
        k_src<half, 2><<<blocks((long long)w * h, 4), 128, 0, s>>>((const half *)g, (const half *)tact, st, (const half *)pb, sp, (const half *)xf, sx, perm,
                                                                   sgn, (half *)src, w, h);
    } else if (C != 128) {
        return cudaErrorNotSupported;
    } else if (f32) {
        k_src<float, 4><<<blocks((long long)w * h, 4), 128, 0, s>>>((const float *)g, (const half *)tact, st, (const half *)pb, sp, (const half *)xf, sx, perm,
                                                                    sgn, (float *)src, w, h);
    } else {
        k_src<half, 4><<<blocks((long long)w * h, 4), 128, 0, s>>>((const half *)g, (const half *)tact, st, (const half *)pb, sp, (const half *)xf, sx, perm,
                                                                   sgn, (half *)src, w, h);
    }
    return cudaGetLastError();
}

cudaError_t fr_sub(const void *a, const void *b, bool f32, void *d16, int M, int C, cudaStream_t s)
{
    const long long n = (long long)M * C;
    if (f32)
        k_sub<<<blocks(n, 256), 256, 0, s>>>((const float *)a, (const float *)b, (half *)d16, n);
    else
        k_sub<<<blocks(n, 256), 256, 0, s>>>((const half *)a, (const half *)b, (half *)d16, n);
    return cudaGetLastError();
}

cudaError_t fr_gate_ln(const void *ab, int sab, const void *bin, int sbn, const float *lg, const float *lb, float eps, const float *dw, const float *dwb,
                       void *v, int sv, int Wp, int Hp, cudaStream_t s)
{
    if (sab % 8 || sbn % 8 || sv % 8) return cudaErrorNotSupported;
    const dim3 grid((unsigned)((Wp + GL_T - 1) / GL_T), (unsigned)((Hp + GL_T - 1) / GL_T));
    k_gate_ln<<<grid, 256, 0, s>>>((const half *)ab, sab, (const half *)bin, sbn, lg, lb, eps, dw, dwb, (half *)v, sv, Wp, Hp);
    return cudaGetLastError();
}

cudaError_t fr_gate(const void *ab, int sab, const void *bln, int sb, const float *dw, const float *dwb, void *v, int sv, int Wp, int Hp, int C,
                    cudaStream_t s)
{
    if (C % 8 == 0 && C <= 64 && sab % 8 == 0 && sb % 8 == 0 && sv % 8 == 0) {
        k_gate8<<<blocks((long long)Wp * Hp * (C / 8), 256), 256, 0, s>>>((const half *)ab, sab, (const half *)bln, sb, dw, dwb, (half *)v, sv, Wp, Hp, C);
        return cudaGetLastError();
    }
    k_gate<<<blocks((long long)Wp * Hp * C, 256), 256, 0, s>>>((const half *)ab, sab, (const half *)bln, sb, dw, dwb, (half *)v, sv, Wp, Hp, C);
    return cudaGetLastError();
}

template <int AC>
static cudaError_t atd_run(void *x, int sx, int w, int h, const float *dkhat, const float *dv, float spool, float sread, const float *gate, float *num,
                           float *den, float *atoms, float *cs, cudaStream_t s)
{
    const int th = (h + 31) / 32, tw = (w + 31) / 32;
    if (th * 32 - h > h - 1 || tw * 32 - w > w - 1 || sx % 8 || (uintptr_t)x % 16) return cudaErrorInvalidValue;
    constexpr int sm = (AT * (AC + 8) + 64 * (AC + 8) + 64 * WP) * 2 + 128 * 4;
    static const cudaError_t attr = cudaFuncSetAttribute(k_atd_pool16<AC>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if (attr != cudaSuccess) return attr;
    cudaError_t e = cudaMemsetAsync(num, 0, (size_t)th * tw * AT * AC * 4, s);
    if (e == cudaSuccess) e = cudaMemsetAsync(den, 0, (size_t)th * tw * AT * 4, s);
    if (e != cudaSuccess) return e;
    k_atd_pool16<AC><<<th * tw * 4, AC * 2, sm, s>>>((const half *)x, sx, w, h, tw, dkhat, spool, num, den, cs);
    k_atd_atoms<AC><<<th * tw, 256, 0, s>>>(num, den, th, tw, dv, atoms);
    k_atd_read16<AC><<<th * tw * 8, 256, 0, s>>>((half *)x, sx, w, h, tw, cs, atoms, sread, gate);
    return cudaGetLastError();
}

cudaError_t fr_atd(void *x, int sx, int w, int h, const float *dkhat, const float *dv, float spool, float sread, const float *gate, float *num,
                   float *den, float *atoms, float *cs, cudaStream_t s, int C)
{
    if (C == 192) return atd_run<192>(x, sx, w, h, dkhat, dv, spool, sread, gate, num, den, atoms, cs, s);
    if (C != 128) return cudaErrorNotSupported;
    const int th = (h + 31) / 32, tw = (w + 31) / 32;
    if (th * 32 - h > h - 1 || tw * 32 - w > w - 1 || sx % 8 || (uintptr_t)x % 16) return cudaErrorInvalidValue;
    const int sm1 = (AC * AT + PCH * AC + PCH * AT + PCH) * 4, sm2 = (AT * AC + 8 * 4 * AT) * 4;
    static const cudaError_t a1 = cudaFuncSetAttribute(k_atd_pool, cudaFuncAttributeMaxDynamicSharedMemorySize, sm1);
    static const cudaError_t a2 = cudaFuncSetAttribute(k_atd_read, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2);
    if (a1 != cudaSuccess) return a1;
    if (a2 != cudaSuccess) return a2;
    cudaError_t e = cudaMemsetAsync(num, 0, (size_t)th * tw * AT * AC * 4, s);
    if (e == cudaSuccess) e = cudaMemsetAsync(den, 0, (size_t)th * tw * AT * 4, s);
    if (e != cudaSuccess) return e;
    static const bool old_pool = std::getenv("AJI_FR_OLDPOOL") != nullptr;
    if (old_pool) {
        k_atd_pool<<<th * tw * 4, 256, sm1, s>>>((const half *)x, sx, w, h, tw, dkhat, spool, num, den, cs);
    } else {
        constexpr int sm3 = (AT * QP + 64 * QP + 64 * WP) * 2 + 128 * 4;
        static const cudaError_t a3 = cudaFuncSetAttribute(k_atd_pool16<AC>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm3);
        if (a3 != cudaSuccess) return a3;
        k_atd_pool16<AC><<<th * tw * 4, 256, sm3, s>>>((const half *)x, sx, w, h, tw, dkhat, spool, num, den, cs);
    }
    k_atd_atoms<AC><<<th * tw, 256, 0, s>>>(num, den, th, tw, dv, atoms);
    static const bool old_read = std::getenv("AJI_FR_OLDREAD") != nullptr;
    if (old_read)
        k_atd_read<<<th * tw * 8, 256, sm2, s>>>((half *)x, sx, w, h, tw, cs, atoms, sread, gate);
    else
        k_atd_read16<AC><<<th * tw * 8, 256, 0, s>>>((half *)x, sx, w, h, tw, cs, atoms, sread, gate);
    return cudaGetLastError();
}

cudaError_t fr_out(const void *to, int st, int Wp, const void *in, bool in_f32, int w, int h, void *out, bool out_f32, cudaStream_t s)
{
    const dim3 b(32, 8), g((unsigned)((2 * w + 31) / 32), (unsigned)((2 * h + 7) / 8));
    k_out<<<g, b, 0, s>>>((const half *)to, st, Wp, in, in_f32, w, h, out, out_f32);
    return cudaGetLastError();
}


cudaError_t fr_conv96(const void *wfrag, const void *bias, const void *in, int sin, void *out, int so, const void *r1, int s1, int w, int h, bool acc32,
                      const float *rs, cudaStream_t s)
{
    if (sin % 8 || so % 8 || (r1 && s1 % 8) || ((uintptr_t)in | (uintptr_t)out | (uintptr_t)r1) % 16 || sin < 192 || so < 96 || !rs) return cudaErrorNotSupported;
    const dim3 grid((unsigned)((w + 15) / 16), (unsigned)((h + 15) / 16));
    // the stages, or the output tile's staging
    constexpr int sm = 2 * c_stage(3) > 256 * 104 * 2 ? 2 * c_stage(3) : 256 * 104 * 2;
    static const cudaError_t attr = [&] {
        const cudaError_t e = cudaFuncSetAttribute(k_conv128<false, 12, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        return e != cudaSuccess ? e : cudaFuncSetAttribute(k_conv128f<false, 12, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    }();
    if (attr != cudaSuccess) return attr;
    if (acc32)
        k_conv128f<false, 12, true, 3><<<grid, 512, sm, s>>>((const uint4 *)wfrag, (const half2 *)bias, (const half *)in, sin, (half *)out, so, (const half *)r1, s1, w, h, rs, false);
    else
        k_conv128<false, 12, true, 3><<<grid, 256, sm, s>>>((const uint4 *)wfrag, (const half2 *)bias, (const half *)in, sin, (half *)out, so, (const half *)r1, s1, w, h, rs, false);
    return cudaGetLastError();
}

template <int KS>
cudaError_t conv128_ks(const void *wfrag, const void *bias, const void *in, int sin, void *out, int so, const void *r1, int s1, int w, int h, bool acc32,
                       cudaStream_t s, bool gelu_in, const float *rs, bool rep)
{
    const dim3 grid((unsigned)((w + 15) / 16), (unsigned)((h + 15) / 16));
    if (gelu_in && rs) return cudaErrorNotSupported;
    if (acc32) {
        static const cudaError_t attrf = [] {
            cudaError_t e = cudaSuccess;
            for (auto k : {k_conv128f<false, KS>, k_conv128f<true, KS>, k_conv128f<false, KS, true>})
                if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C128_SMEM);
            return e;
        }();
        if (attrf != cudaSuccess) return attrf;
        (rs ? k_conv128f<false, KS, true> : gelu_in ? k_conv128f<true, KS> : k_conv128f<false, KS>)<<<grid, 512, C128_SMEM, s>>>(
            (const uint4 *)wfrag, (const half2 *)bias, (const half *)in, sin, (half *)out, so, (const half *)r1, s1, w, h, rs, rep);
        return cudaGetLastError();
    }
    static const cudaError_t attr = [] {
        cudaError_t e = cudaSuccess;
        for (auto k : {k_conv128<false, KS>, k_conv128<true, KS>, k_conv128<false, KS, true>})
            if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C128_SMEM);
        return e;
    }();
    if (attr != cudaSuccess) return attr;
    (rs ? k_conv128<false, KS, true> : gelu_in ? k_conv128<true, KS> : k_conv128<false, KS>)<<<grid, 256, C128_SMEM, s>>>(
        (const uint4 *)wfrag, (const half2 *)bias, (const half *)in, sin, (half *)out, so, (const half *)r1, s1, w, h, rs, rep);
    return cudaGetLastError();
}

// FlashRelay v2's RMS conditioning: L = C / 8 lanes a pixel (C 64 or 128)
template <int L>
__global__ void __launch_bounds__(256) k_rms(const half *x, int sx, int M, float *r, half *out, int so)
{
    const int sub = threadIdx.x % L;
    const long long px = (long long)blockIdx.x * (256 / L) + threadIdx.x / L;
    const bool ok = px < M;
    uint4 u = ok ? __ldg(reinterpret_cast<const uint4 *>(x + px * sx + sub * 8)) : make_uint4(0u, 0u, 0u, 0u);
    half2 *h = reinterpret_cast<half2 *>(&u);
    float sq = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float2 f = __half22float2(h[k]);
        sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
#pragma unroll
    for (int o = L / 2; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rv = rsqrtf(1.f + sq * (1.f / (float)(8 * L)));
    if (!ok) return;
    if (r && sub == 0) r[px] = rv;
    if (out) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(h[k]);
            h[k] = __floats2half2_rn(f.x * rv, f.y * rv);
        }
        *reinterpret_cast<uint4 *>(out + px * so + sub * 8) = u;
    }
}

// k_rms at 192 channels: 8 lanes a pixel, three 16-byte chunks each
__global__ void __launch_bounds__(256) k_rms192(const half *x, int sx, int M, float *r, half *out, int so)
{
    const int sub = threadIdx.x & 7;
    const long long px = (long long)blockIdx.x * 32 + (threadIdx.x >> 3);
    const bool ok = px < M;
    uint4 u[3];
    float sq = 0.f;
#pragma unroll
    for (int j = 0; j < 3; j++) {
        u[j] = ok ? __ldg(reinterpret_cast<const uint4 *>(x + px * sx + (sub + 8 * j) * 8)) : make_uint4(0u, 0u, 0u, 0u);
        const half2 *h = reinterpret_cast<const half2 *>(&u[j]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 f = __half22float2(h[k]);
            sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
        }
    }
#pragma unroll
    for (int o = 4; o; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float rv = rsqrtf(1.f + sq * (1.f / 192.f));
    if (!ok) return;
    if (r && sub == 0) r[px] = rv;
    if (out)
#pragma unroll
        for (int j = 0; j < 3; j++) {
            half2 *h = reinterpret_cast<half2 *>(&u[j]);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float2 f = __half22float2(h[k]);
                h[k] = __floats2half2_rn(f.x * rv, f.y * rv);
            }
            *reinterpret_cast<uint4 *>(out + px * so + (sub + 8 * j) * 8) = u[j];
        }
}

// 16 lanes a token of the half-size path, 8 of its channels each: ss += pixel-unshuffle(j[..][0 .. 31]), g16 = R(gelu(ss))
__global__ void __launch_bounds__(256) k_side_in(const half *j, int sj, half *ss, half *g16, int w, int h)
{
    const int k = threadIdx.x & 15;
    const long long tok = (long long)blockIdx.x * 16 + (threadIdx.x >> 4);
    const bool ok = tok < (long long)w * h;
    const int ti = ok ? (int)(tok / w) : 0, tk = ok ? (int)(tok % w) : 0;
    float g[8], sq = 0.f;
    half2 o[4];
    const uint4 su = ok ? *reinterpret_cast<const uint4 *>(ss + tok * 128 + 8 * k) : make_uint4(0u, 0u, 0u, 0u);
    const half2 *sh = reinterpret_cast<const half2 *>(&su);
    // output channel c * 4 + dy * 2 + dx: this lane's c 2 k and 2 k + 1
    float jv[2][4];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const float2 f = __half22float2(*reinterpret_cast<const half2 *>(j + ((size_t)(2 * ti + (q >> 1)) * 2 * w + 2 * tk + (q & 1)) * sj + 2 * k));
        jv[0][q] = f.x, jv[1][q] = f.y;
    }
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const float2 f = __half22float2(sh[e]);
        o[e] = __floats2half2_rn(f.x + jv[e >> 1][(e & 1) * 2], f.y + jv[e >> 1][(e & 1) * 2 + 1]);
        const float2 v = __half22float2(o[e]);
        g[2 * e] = gelu(v.x), g[2 * e + 1] = gelu(v.y);
        sq = fmaf(g[2 * e], g[2 * e], fmaf(g[2 * e + 1], g[2 * e + 1], sq));
    }
#pragma unroll
    for (int s = 8; s; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    if (!ok) return;
    const float r = rsqrtf(1.f + sq * (1.f / 128.f));
    half2 gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) gh[e] = __floats2half2_rn(g[2 * e] * r, g[2 * e + 1] * r);
    *reinterpret_cast<uint4 *>(ss + tok * 128 + 8 * k) = *reinterpret_cast<const uint4 *>(o);
    *reinterpret_cast<uint4 *>(g16 + tok * 128 + 8 * k) = *reinterpret_cast<const uint4 *>(gh);
}
// up [2h * 2w][32] = pixel-shuffle(ss [h * w][128]); 4 lanes a pixel
__global__ void k_side_up(const half *ss, half *up, int w, int h)
{
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, px = i >> 2;
    const int g = (int)(i & 3);
    if (px >= (long long)w * h * 4) return;
    const int Y = (int)(px / (2 * w)), X = (int)(px % (2 * w));
    float v[8];
    d2s8(ss, 128, w, Y, X, g, v);
    *reinterpret_cast<uint4 *>(up + px * 32 + 8 * g) = pack8(v);
}
// out (NCHW, S w x S h) = the residual to [..][16] (Wo pixels a row) + the input's bicubic upscale by S (as k_out)
__global__ void k_out_scaled(const half *to, int Wo, int S, const void *in, bool in_f32, int w, int h, void *out, bool out_f32)
{
    const int OW = S * w, OH = S * h;
    const int ox = blockIdx.x * blockDim.x + threadIdx.x, oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (ox >= OW || oy >= OH) return;
    const float fx = (ox + 0.5f) / S - 0.5f, fy = (oy + 0.5f) / S - 0.5f, gx = floorf(fx), gy = floorf(fy);
    const int bx = (int)gx, by = (int)gy;
    float wx[4], wy[4];
    cubic_w(fx - gx, wx);
    cubic_w(fy - gy, wy);
    const size_t plane = (size_t)w * h, oplane = (size_t)OW * OH, opx = (size_t)oy * OW + ox;
    const half *tp = to + ((size_t)oy * Wo + ox) * 16;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        float v = __half2float(tp[c]);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float r = 0.f;
#pragma unroll
            for (int k = 0; k < 4; k++)
                r += wx[k] * ldin(in, in_f32, c * plane + (size_t)min(max(by - 1 + j, 0), h - 1) * w + min(max(bx - 1 + k, 0), w - 1));
            v += wy[j] * r;
        }
        if (out_f32) ((float *)out)[c * oplane + opx] = v;
        else ((half *)out)[c * oplane + opx] = __float2half(v);
    }
}

cudaError_t fr_side_in(const void *j, int sj, void *ss, void *g16, int w, int h, cudaStream_t s)
{
    k_side_in<<<blocks((long long)w * h, 16), 256, 0, s>>>((const half *)j, sj, (half *)ss, (half *)g16, w, h);
    return cudaGetLastError();
}
cudaError_t fr_side_up(const void *ss, void *up, int w, int h, cudaStream_t s)
{
    k_side_up<<<blocks((long long)w * h * 16, 256), 256, 0, s>>>((const half *)ss, (half *)up, w, h);
    return cudaGetLastError();
}
cudaError_t fr_out_scaled(const void *to, int Wo, int S, const void *in, bool in_f32, int w, int h, void *out, bool out_f32, cudaStream_t s)
{
    const dim3 b(32, 8), g((unsigned)((S * w + 31) / 32), (unsigned)((S * h + 7) / 8));
    k_out_scaled<<<g, b, 0, s>>>((const half *)to, Wo, S, in, in_f32, w, h, out, out_f32);
    return cudaGetLastError();
}

cudaError_t fr_rms(const void *x, int sx, int C, int M, float *r, void *out, int so, cudaStream_t s)
{
    if ((C != 64 && C != 128 && C != 192) || sx % 8 || (out && so % 8) || ((uintptr_t)x | (uintptr_t)out) % 16 || (!r && !out)) return cudaErrorNotSupported;
    if (C == 192)
        k_rms192<<<(unsigned)((M + 31) / 32), 256, 0, s>>>((const half *)x, sx, M, r, (half *)out, so);
    else if (C == 128)
        k_rms<16><<<(unsigned)((M + 15) / 16), 256, 0, s>>>((const half *)x, sx, M, r, (half *)out, so);
    else
        k_rms<8><<<(unsigned)((M + 31) / 32), 256, 0, s>>>((const half *)x, sx, M, r, (half *)out, so);
    return cudaGetLastError();
}

cudaError_t fr_conv128(const void *wfrag, const void *bias, const void *in, int sin, void *out, int so, const void *r1, int s1, int w, int h, bool acc32,
                       cudaStream_t s, bool gelu_in, int kin, const float *rs, bool rep)
{
    if ((kin != 128 && kin != 80) || sin % 8 || so % 8 || (r1 && s1 % 8) || ((uintptr_t)in | (uintptr_t)out | (uintptr_t)r1) % 16 || sin < kin || so < 128)
        return cudaErrorNotSupported;
    if (rs && kin != 128) return cudaErrorNotSupported;
    return kin == 80 ? conv128_ks<5>(wfrag, bias, in, sin, out, so, r1, s1, w, h, acc32, s, gelu_in, nullptr, rep)
                     : conv128_ks<8>(wfrag, bias, in, sin, out, so, r1, s1, w, h, acc32, s, gelu_in, rs, rep);
}


cudaError_t fr_tail_tm(const void *o, const void *r16, int ss, const void *xf, void *dst, int w, int h, cudaStream_t s)
{
    k_tail_tm<<<blocks((long long)w * h * 4 * 6, 256), 256, 0, s>>>((const half *)o, (const half *)r16, ss, (const half *)xf, (half *)dst, w, h);
    return cudaGetLastError();
}
cudaError_t fr_tail_phin(const void *tact, int st, const void *dv, int sdv, const void *xf, const void *pb, void *dst, int w, int h, cudaStream_t s)
{
    k_tail_phin<<<blocks((long long)w * h * 4 * 8, 256), 256, 0, s>>>((const half *)tact, st, (const half *)dv, sdv, (const half *)xf, (const half *)pb,
                                                                       (half *)dst, w, h);
    return cudaGetLastError();
}

}  // namespace ajinative
