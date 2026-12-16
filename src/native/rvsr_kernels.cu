// native/rvsr_kernels.cu — see rvsr_kernels.h.
#include "native/rvsr_kernels.h"

#include <cstdint>

#include <cuda_fp16.h>

namespace ajinative {
namespace {

__device__ __forceinline__ float sigm(float v) { return 1.f / (1.f + __expf(-v)); }

// Resize linear half_pixel x2 source coordinate for output index o along an axis of n inputs.
__device__ __forceinline__ void src2(int o, int n, int *i0, int *i1, float *f)
{
    float x = (o + 0.5f) * 0.5f - 0.5f;
    x = fminf(fmaxf(x, 0.f), (float)(n - 1));
    const int a = (int)x;
    *i0 = a;
    *i1 = min(a + 1, n - 1);
    *f = x - a;
}

__device__ __forceinline__ float2 upflow(const float2 *f, int h, int w, int y, int x)
{
    int y0, y1, x0, x1;
    float fy, fx;
    src2(y, h, &y0, &y1, &fy);
    src2(x, w, &x0, &x1, &fx);
    const float2 a = f[y0 * w + x0], b = f[y0 * w + x1], c = f[y1 * w + x0], d = f[y1 * w + x1];
    float2 r;
    r.x = 2.f * ((a.x * (1 - fx) + b.x * fx) * (1 - fy) + (c.x * (1 - fx) + d.x * fx) * fy);
    r.y = 2.f * ((a.y * (1 - fx) + b.y * fx) * (1 - fy) + (c.y * (1 - fx) + d.y * fx) * fy);
    return r;
}

struct Taps {
    int i[4];
    float w[4];
};
__device__ __forceinline__ Taps warp_taps(int y, int x, float2 u, int H, int W)
{
    const float fx0 = floorf(u.x), fy0 = floorf(u.y), ax = u.x - fx0, ay = u.y - fy0;
    const int xa = x + (int)fx0, ya = y + (int)fy0;
    const int x0 = min(max(xa, 0), W - 1), x1 = min(max(xa + 1, 0), W - 1);
    const int y0 = min(max(ya, 0), H - 1), y1 = min(max(ya + 1, 0), H - 1);
    Taps t;
    t.i[0] = y0 * W + x0;
    t.i[1] = y0 * W + x1;
    t.i[2] = y1 * W + x0;
    t.i[3] = y1 * W + x1;
    t.w[0] = (1 - ax) * (1 - ay);
    t.w[1] = ax * (1 - ay);
    t.w[2] = (1 - ax) * ay;
    t.w[3] = ax * ay;
    return t;
}

// One thread per trunk pixel: its 2x2 full-resolution block.
__global__ void k_frame_occ(const float2 *F1, const half *xt, const half *xa, int H, int W, half *B, int bs, int off)
{
    const int h = H / 2, w = W / 2;
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= h * w) return;
    const int qy = q / w, qx = q % w;
    const size_t plane = (size_t)H * W;
    float acc[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int dy = 0; dy < 2; dy++)
#pragma unroll
        for (int dx = 0; dx < 2; dx++) {
            const int y = 2 * qy + dy, x = 2 * qx + dx;
            const float2 u = upflow(F1, h, w, y, x);
            const Taps t = warp_taps(y, x, u, H, W);
#pragma unroll
            for (int c = 0; c < 3; c++) {
                const half *p = xa + c * plane;
                float v = 0.f;
#pragma unroll
                for (int k = 0; k < 4; k++) v += t.w[k] * __half2float(p[t.i[k]]);
                acc[c] += fabsf(__half2float(xt[c * plane + (size_t)y * W + x]) - v);
            }
        }
    half *o = B + (size_t)q * bs + off;
#pragma unroll
    for (int c = 0; c < 3; c++) o[c] = __float2half(0.25f * acc[c]);
}

// Trunk stride 1: one thread per full-resolution pixel (the flow 2 up(F1)).
__global__ void k_frame_occ1(const float2 *F1, const half *xt, const half *xa, int H, int W, half *B, int bs, int off)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= H * W) return;
    const int y = q / W, x = q % W;
    const size_t plane = (size_t)H * W;
    const Taps t = warp_taps(y, x, upflow(F1, H / 2, W / 2, y, x), H, W);
    half *o = B + (size_t)q * bs + off;
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const half *p = xa + c * plane;
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) v += t.w[k] * __half2float(p[t.i[k]]);
        o[c] = __float2half(fabsf(__half2float(xt[c * plane + q]) - v));
    }
}

// One thread per (pixel, 8 channels). full: the state is at the frame size (trunk stride 1), F1 at half.
template <bool full>
__global__ void k_warp_h(const float2 *F1, const half *hp, int hs, int C, int hh, int ww, int vh, int vw, half *B, int bs, int off)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hh * ww * G) return;
    const int g = i % G, p = i / G, y = p / ww, x = p % ww, c = g * 8;
    uint4 o = make_uint4(0, 0, 0, 0);
    if (y < vh && x < vw) {
        const float2 u = full ? upflow(F1, hh / 2, ww / 2, y, x) : F1[p];
        const Taps t = warp_taps(y, x, u, hh, ww);
        float a[8] = {};
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint4 v = *reinterpret_cast<const uint4 *>(hp + (size_t)t.i[k] * hs + c);
            const half2 *hv = reinterpret_cast<const half2 *>(&v);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(hv[j]);
                a[2 * j] += t.w[k] * f.x;
                a[2 * j + 1] += t.w[k] * f.y;
            }
        }
        uint32_t *po = reinterpret_cast<uint32_t *>(&o);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            half2 h2 = __floats2half2_rn(a[2 * j], a[2 * j + 1]);
            po[j] = *reinterpret_cast<uint32_t *>(&h2);
        }
    }
    *reinterpret_cast<uint4 *>(B + (size_t)p * bs + off + c) = o;
}

// One thread per (token, 8 channels).
__global__ void k_reset(const half *R, int rs, half *B, int bs, int off, int C, int M)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * G) return;
    const int g = i % G, t = i / G, c = g * 8;
    const uint4 r = *reinterpret_cast<const uint4 *>(R + (size_t)t * rs + c);
    uint4 *pb = reinterpret_cast<uint4 *>(B + (size_t)t * bs + off + c);
    uint4 b = *pb;
    const half2 *hr = reinterpret_cast<const half2 *>(&r);
    half2 *hb = reinterpret_cast<half2 *>(&b);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 rv = __half22float2(hr[j]), bv = __half22float2(hb[j]);
        hb[j] = __floats2half2_rn(sigm(rv.x) * bv.x, sigm(rv.y) * bv.y);
    }
    *pb = b;
}

__global__ void k_gru(const half *GZ, const half *B, int bs, int off, half *hn, int C, int hh, int ww, int vh, int vw)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= hh * ww * G) return;
    const int g = i % G, t = i / G, y = t / ww, x = t % ww, c = g * 8;
    uint4 o = make_uint4(0, 0, 0, 0);
    if (y < vh && x < vw) {
        const uint4 gv = *reinterpret_cast<const uint4 *>(GZ + (size_t)t * 2 * C + c);
        const uint4 zv = *reinterpret_cast<const uint4 *>(GZ + (size_t)t * 2 * C + C + c);
        const uint4 hv = *reinterpret_cast<const uint4 *>(B + (size_t)t * bs + off + c);
        const half2 *g2 = reinterpret_cast<const half2 *>(&gv), *z2 = reinterpret_cast<const half2 *>(&zv),
                    *h2 = reinterpret_cast<const half2 *>(&hv);
        half2 *o2 = reinterpret_cast<half2 *>(&o);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 gg = __half22float2(g2[j]), zz = __half22float2(z2[j]), hr = __half22float2(h2[j]);
            const float za = sigm(zz.x), zb = sigm(zz.y);
            o2[j] = __floats2half2_rn((1.f - za) * hr.x + za * tanhf(gg.x), (1.f - zb) * hr.y + zb * tanhf(gg.y));
        }
    }
    *reinterpret_cast<uint4 *>(hn + (size_t)t * C + c) = o;
}

int blocks(long long n) { return (int)((n + 255) / 256); }

}  // namespace

cudaError_t rv_frame_occ(const float *F1, const void *xt, const void *xa, int H, int W, void *B, int bs, int off, cudaStream_t s,
                         int stride)
{
    if (stride == 1) {
        k_frame_occ1<<<blocks((long long)H * W), 256, 0, s>>>((const float2 *)F1, (const half *)xt, (const half *)xa, H, W, (half *)B,
                                                              bs, off);
        return cudaGetLastError();
    }
    k_frame_occ<<<blocks((long long)(H / 2) * (W / 2)), 256, 0, s>>>((const float2 *)F1, (const half *)xt, (const half *)xa, H, W,
                                                                     (half *)B, bs, off);
    return cudaGetLastError();
}

cudaError_t rv_warp_h(const float *F1, const void *h, int hs, int C, int hh, int ww, int vh, int vw, void *B, int bs, int off,
                      cudaStream_t s, int stride)
{
    if (stride == 1) {
        k_warp_h<true><<<blocks((long long)hh * ww * (C / 8)), 256, 0, s>>>((const float2 *)F1, (const half *)h, hs, C, hh, ww, vh, vw,
                                                                           (half *)B, bs, off);
        return cudaGetLastError();
    }
    k_warp_h<false><<<blocks((long long)hh * ww * (C / 8)), 256, 0, s>>>((const float2 *)F1, (const half *)h, hs, C, hh, ww, vh, vw,
                                                                 (half *)B, bs, off);
    return cudaGetLastError();
}

cudaError_t rv_reset(const void *R, int rs, void *B, int bs, int off, int C, int M, cudaStream_t s)
{
    k_reset<<<blocks((long long)M * (C / 8)), 256, 0, s>>>((const half *)R, rs, (half *)B, bs, off, C, M);
    return cudaGetLastError();
}

cudaError_t rv_gru(const void *GZ, const void *B, int bs, int off, void *hn, int C, int hh, int ww, int vh, int vw, cudaStream_t s)
{
    k_gru<<<blocks((long long)hh * ww * (C / 8)), 256, 0, s>>>((const half *)GZ, (const half *)B, bs, off, (half *)hn, C, hh, ww,
                                                              vh, vw);
    return cudaGetLastError();
}

}  // namespace ajinative
