// native/rvsr_lr_kernels.cu — see rvsr_lr_kernels.h.
#include "native/rvsr_lr_kernels.h"

#include <cstdint>

#include <cuda_fp16.h>
#include <mma.h>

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

// 8 channels (one uint4) bilinearly from NHWC fp16 rows
__device__ __forceinline__ void gather8(const half *src, int st, const Taps &t, float *a)
{
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] = 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint4 v = *reinterpret_cast<const uint4 *>(src + (size_t)t.i[k] * st);
        const half2 *hv = reinterpret_cast<const half2 *>(&v);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 f = __half22float2(hv[j]);
            a[2 * j] += t.w[k] * f.x;
            a[2 * j + 1] += t.w[k] * f.y;
        }
    }
}

__device__ __forceinline__ uint4 pack8(const float *a)
{
    uint4 o;
    uint32_t *po = reinterpret_cast<uint32_t *>(&o);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        half2 h2 = __floats2half2_rn(a[2 * j], a[2 * j + 1]);
        po[j] = *reinterpret_cast<uint32_t *>(&h2);
    }
    return o;
}

__device__ __forceinline__ void unpack8(const uint4 &v, float *a)
{
    const half2 *hv = reinterpret_cast<const half2 *>(&v);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 f = __half22float2(hv[j]);
        a[2 * j] = f.x;
        a[2 * j + 1] = f.y;
    }
}

unsigned nb(long long n, int t) { return (unsigned)((n + t - 1) / t); }

__global__ void k_flag(RlCuts c, int *flag)
{
    int r = c.host_reset;
    if (c.thr > 0.f)
        for (int i = 0; i < c.n; i++) r |= *c.d[i] > c.thr;
    *flag = r;
}

__device__ __forceinline__ int padi(int i, int n, bool refl)
{
    if (i < n) return i;
    return refl ? 2 * (n - 1) - i : n - 1;
}

__global__ void k_pad(const half *src, int w, int h, half *dst, int W, int H, bool refl)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= W * H) return;
    const int y = q / W, x = q % W;
    const size_t si = (size_t)padi(y, h, refl) * w + padi(x, w, refl);
#pragma unroll
    for (int c = 0; c < 3; c++) dst[(size_t)c * W * H + q] = src[(size_t)c * w * h + si];
}

__global__ void k_cat_sel(const half *a, const half *b, const int *flag, int C, int ss, half *dst, int ds, int M)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * G) return;
    const half *src = (flag && *flag) ? b : a;
    const int p = i / G, c = (i % G) * 8;
    *reinterpret_cast<uint4 *>(dst + (size_t)p * ds + c) = *reinterpret_cast<const uint4 *>(src + (size_t)p * ss + c);
}

__global__ void k_up_warp_sel(const float *F, int h, int w, const half *fa, const half *fb, const int *flag, int fs, int C, half *dst,
                              int ds, int uoff, float *U)
{
    const int G = C / 8, H = 2 * h, W = 2 * w;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * G) return;
    const half *feat = (flag && *flag) ? fb : fa;
    const int g = i % G, p = i / G, y = p / W, x = p % W, c = g * 8;
    const float2 u = upflow((const float2 *)F, h, w, y, x);
    const Taps t = warp_taps(y, x, u, H, W);
    float a[8];
    gather8(feat + c, fs, t, a);
    *reinterpret_cast<uint4 *>(dst + (size_t)p * ds + c) = pack8(a);
    if (g == 0) {
        *reinterpret_cast<half2 *>(dst + (size_t)p * ds + uoff) = __floats2half2_rn(u.x, u.y);
        for (int k = uoff + 2; k < ds; k += 2) *reinterpret_cast<half2 *>(dst + (size_t)p * ds + k) = __floats2half2_rn(0.f, 0.f);
        reinterpret_cast<float2 *>(U)[p] = u;
    }
}

__global__ void k_occ(const float2 *F1, const half *xt, const half *xa, const half *xb, const int *flag, int H, int W, float2 *FF, half *Q,
                      int qs, int qo)
{
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= H * W) return;
    const int y = q / W, x = q % W;
    const size_t plane = (size_t)H * W;
    const half *xs = (flag && *flag) ? xb : xa;
    const float2 u = upflow(F1, H / 2, W / 2, y, x);
    FF[q] = u;
    const Taps t = warp_taps(y, x, u, H, W);
    float a[8] = {u.x, u.y};
#pragma unroll
    for (int c = 0; c < 3; c++) {
        const half *p = xs + c * plane;
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) v += t.w[k] * __half2float(p[t.i[k]]);
        a[2 + c] = fabsf(__half2float(xt[c * plane + q]) - v);
    }
    uint4 *o = reinterpret_cast<uint4 *>(Q + (size_t)q * qs + qo);
    o[0] = pack8(a);
    o[1] = make_uint4(0, 0, 0, 0);
}

__global__ void k_hwarp(const float2 *FF, const half *h, int C, const int *flag, int H, int W, half *Q, int qs, int qo)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * G) return;
    const int g = i % G, p = i / G, y = p / W, x = p % W, c = g * 8;
    float a[8] = {};
    if (!*flag) {
        const Taps t = warp_taps(y, x, FF[p], H, W);
        gather8(h + (size_t)g * H * W * 8, 8, t, a);
    }
    *reinterpret_cast<uint4 *>(Q + (size_t)p * qs + qo + c) = pack8(a);
}

__global__ void k_mask_copy(half *Q, int qs, int qi, int qo, int C, int H, int W, int vh, int vw)
{
    const int G = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * G) return;
    const int g = i % G, p = i / G, y = p / W, x = p % W, c = g * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (y < vh && x < vw) v = *reinterpret_cast<const uint4 *>(Q + (size_t)p * qs + qi + c);
    *reinterpret_cast<uint4 *>(Q + (size_t)p * qs + qo + c) = v;
}

// The deformable conv: 128 pixels a block, 8 warps of 16 rows; per tap the modulated samples [128][64] and the
// tap's weights [64][64] in shared memory (the weights copied asynchronously while the samples are taken), wmma
// 16x16x16 with fp32 accumulation. A thread samples 4 (pixel, group) items a tap, a warp's lanes one group at 32
// adjacent pixels (the memory is group-planar, so their reads of nearby positions share lines), with every corner
// load issued up front (out-of-range corners clamped, their weights zero).
constexpr int kDP = 128, kLD = 72, kLC = 68;
__device__ __forceinline__ float ftanh(float v)
{
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(v));
    return r;
}
__device__ __forceinline__ void cp16(void *sdst, const void *gsrc)
{
    const unsigned d = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d), "l"(gsrc));
}
__global__ void __launch_bounds__(256, 2) k_dcn(const half *h, const int *flag, const float2 *FF, const half *OFF, int os,
                                                const half *wt, const float *bias, float maxres, int H, int W, int vh, int vw,
                                                half *Q, int qs, int qo)
{
    using namespace nvcuda;
    constexpr int kA = kDP * kLD * 2, kB = 64 * kLD * 2, kO = kDP * 24 * 2, kC = kDP * kLC * 4;
    __shared__ __align__(128) unsigned char smem[kA + kB + 2 * kO > kC ? kA + kB + 2 * kO : kC];
    half *A = reinterpret_cast<half *>(smem);
    half *B = reinterpret_cast<half *>(smem + kA);
    float *Cs = reinterpret_cast<float *>(smem);
    // the block's pixels: a 16 x 8 tile (what its taps read stays compact, for the L1)
    const int tid = threadIdx.x, wid = tid / 32, tiles_x = W / 16, ty0 = (blockIdx.x / tiles_x) * 8, tx0 = (blockIdx.x % tiles_x) * 16;
    auto pix = [&](int q) { return (ty0 + q / 16) * W + tx0 + q % 16; };
    half *Os = reinterpret_cast<half *>(smem + kA + kB);  // the offset net's outputs of a tap, [2][128][24]
    // the tap's 48 bytes of offsets and masks a pixel, 3 copies of 16 bytes
    auto loadO = [&](int k, half *dst) {
        for (int i = tid; i < kDP * 3; i += 256) {
            const int q = i / 3, part = i % 3;
            cp16(dst + q * 24 + part * 8, OFF + (size_t)pix(q) * os + 24 * k + part * 8);
        }
    };
    const float keep = *flag ? 0.f : 1.f;
    const int px = tid % kDP, p = pix(px), y = ty0 + px / 16, x = tx0 + px % 16, g0 = tid / kDP;
    const float2 fl = FF[p];
    loadO(0, Os);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int n = 0; n < 4; n++) wmma::fill_fragment(acc[n], 0.f);
    for (int k = 0; k < 9; k++) {
        const int ky = k / 3, kx = k % 3;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int idx = tid + 256 * j, r = idx / 8, c = (idx % 8) * 8;
            cp16(B + r * kLD + c, wt + (size_t)k * 4096 + r * 64 + c);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        const half *o = Os + (k & 1) * kDP * 24 + px * 24;
        uint4 v[4][4];
        float cw[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int g = g0 + 2 * j;
            const float oy = __half2float(o[g]), ox = __half2float(o[8 + g]);
            const float m = keep / (1.f + __expf(-__half2float(o[16 + g])));
            const float sy = (float)(y - 1 + ky) + maxres * ftanh(oy) + fl.y, sx = (float)(x - 1 + kx) + maxres * ftanh(ox) + fl.x;
            const bool in = sy > -1.f && sy < (float)H && sx > -1.f && sx < (float)W;
            const float fy = floorf(sy), fx = floorf(sx);
            const int y0 = (int)fy, x0 = (int)fx;
            const float ly = sy - fy, lx = sx - fx;
            const float wy[2] = {(1.f - ly) * m, ly * m}, wx[2] = {1.f - lx, lx};
#pragma unroll
            for (int cy = 0; cy < 2; cy++)
#pragma unroll
                for (int cx = 0; cx < 2; cx++) {
                    const int yy = y0 + cy, xx = x0 + cx;
                    const bool ok = in && yy >= 0 && yy < H && xx >= 0 && xx < W;
                    const int yc = min(max(yy, 0), H - 1), xc = min(max(xx, 0), W - 1);
                    v[j][2 * cy + cx] = *reinterpret_cast<const uint4 *>(h + ((size_t)g * H * W + (size_t)yc * W + xc) * 8);
                    cw[j][2 * cy + cx] = ok ? wy[cy] * wx[cx] : 0.f;
                }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float a[8] = {};
#pragma unroll
            for (int q = 0; q < 4; q++) {
                float f[8];
                unpack8(v[j][q], f);
#pragma unroll
                for (int e = 0; e < 8; e++) a[e] += cw[j][q] * f[e];
            }
            *reinterpret_cast<uint4 *>(A + px * kLD + (g0 + 2 * j) * 8) = pack8(a);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (k < 8) {  // the next tap's offsets, while this one multiplies
            loadO(k + 1, Os + ((k + 1) & 1) * kDP * 24);
            asm volatile("cp.async.commit_group;" ::: "memory");
        }
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, A + wid * 16 * kLD + kk * 16, kLD);
#pragma unroll
            for (int n = 0; n < 4; n++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fb, B + kk * 16 * kLD + n * 16, kLD);
                wmma::mma_sync(acc[n], fa, fb, acc[n]);
            }
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");  // the next tap's offsets
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; n++) wmma::store_matrix_sync(Cs + wid * 16 * kLC + n * 16, acc[n], kLC, wmma::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int idx = tid + 256 * j, qx = idx / 8, c = (idx % 8) * 8;
        const int pp = pix(qx), yq = ty0 + qx / 16, xq = tx0 + qx % 16;
        const bool val = yq < vh && xq < vw;
        float a[8];
#pragma unroll
        for (int q = 0; q < 8; q++) a[q] = val ? Cs[qx * kLC + c + q] + bias[c + q] : 0.f;
        *reinterpret_cast<uint4 *>(Q + (size_t)pp * qs + qo + c) = pack8(a);
    }
}

// One thread per (trunk pixel, 8 memory channels): hr = sigmoid(r) h_al at its 4 frame pixels, into G and
// pixel-unshuffled into FIN (channel 4 c + 2 (y & 1) + (x & 1): 32 contiguous halves).
__global__ void k_reset_apply(const half *R, const half *Q, int qs, int qa, half *G, int gs, int go, half *FIN, int fs, int fo, int H, int W)
{
    const int w2 = W / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (H / 2) * w2 * 8) return;
    const int gq = i % 8, P = i / 8, Y = P / w2, X = P % w2, c = gq * 8;
    __align__(16) half f[32];
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        const size_t p = (size_t)(2 * Y + (sub >> 1)) * W + 2 * X + (sub & 1);
        float r[8], b[8];
        unpack8(*reinterpret_cast<const uint4 *>(R + p * 64 + c), r);
        unpack8(*reinterpret_cast<const uint4 *>(Q + p * qs + qa + c), b);
#pragma unroll
        for (int q = 0; q < 8; q++) b[q] *= sigm(r[q]);
        const uint4 o = pack8(b);
        *reinterpret_cast<uint4 *>(G + p * gs + go + c) = o;
        const half *ho = reinterpret_cast<const half *>(&o);
#pragma unroll
        for (int q = 0; q < 8; q++) f[4 * q + sub] = ho[q];
    }
    uint4 *dst = reinterpret_cast<uint4 *>(FIN + (size_t)P * fs + fo + 4 * c);
#pragma unroll
    for (int q = 0; q < 4; q++) dst[q] = reinterpret_cast<const uint4 *>(f)[q];
}

// One thread per (trunk pixel, 8 deep channels): pixel_shuffle onto the frame pixels' first Cd channels of G
// (channels Cd .. go zeroed).
__global__ void k_shuffle_deep(const half *deep, int ds, int Cd, half *G, int gs, int go, int H, int W)
{
    const int w2 = W / 2, nq = Cd / 2, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (H / 2) * w2 * nq) return;
    const int q = i % nq, P = i / nq, Y = P / w2, X = P % w2;
    const uint4 v = *reinterpret_cast<const uint4 *>(deep + (size_t)P * ds + 8 * q);
    const half *hv = reinterpret_cast<const half *>(&v);
#pragma unroll
    for (int sub = 0; sub < 4; sub++) {
        half *o = G + ((size_t)(2 * Y + (sub >> 1)) * W + 2 * X + (sub & 1)) * gs;
        *reinterpret_cast<half2 *>(o + 2 * q) = __halves2half2(hv[sub], hv[4 + sub]);
        if (q == 0)
            for (int z = Cd; z < go; z += 2) *reinterpret_cast<half2 *>(o + z) = __floats2half2_rn(0.f, 0.f);
    }
}

__global__ void k_gru(const half *GZ, const half *G, int gs, int go, half *hn, int C, int H, int W, int vh, int vw)
{
    const int Gn = C / 8;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H * W * Gn) return;
    const int g = i % Gn, p = i / Gn, y = p / W, x = p % W, c = g * 8;
    float o[8] = {};
    if (y < vh && x < vw) {
        float cd[8], z[8], hr[8];
        unpack8(*reinterpret_cast<const uint4 *>(GZ + (size_t)p * 2 * C + c), cd);
        unpack8(*reinterpret_cast<const uint4 *>(GZ + (size_t)p * 2 * C + C + c), z);
        unpack8(*reinterpret_cast<const uint4 *>(G + (size_t)p * gs + go + c), hr);
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const float zz = sigm(z[q]);
            o[q] = (1.f - zz) * hr[q] + zz * tanhf(cd[q]);
        }
    }
    *reinterpret_cast<uint4 *>(hn + ((size_t)g * H * W + p) * 8) = pack8(o);
}

__global__ void k_look_in(const half *E, const half *BO, const half *st, const float2 *BF, const float *cut, float thr, int h, int w, int vh,
                          int vw, half *LC, half *LG)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h * w * 4) return;
    const int g = i % 4, p = i / 4, y = p / w, x = p % w, c = g * 8;
    const uint4 e = *reinterpret_cast<const uint4 *>(E + (size_t)p * 32 + c);
    *reinterpret_cast<uint4 *>(LC + (size_t)p * 80 + c) = e;
    *reinterpret_cast<uint4 *>(LG + (size_t)p * 64 + c) = e;
    float a[8] = {};
    const bool keep = !(cut && thr > 0.f && *cut > thr);
    if (st && keep && y < vh && x < vw) {
        const Taps t = warp_taps(y, x, BF[p], h, w);
        gather8(st + c, 32, t, a);
    }
    *reinterpret_cast<uint4 *>(LC + (size_t)p * 80 + 48 + c) = pack8(a);
    if (g == 0) {
        half *o = LC + (size_t)p * 80 + 32;
#pragma unroll
        for (int q = 0; q < 3; q++) o[q] = BO ? BO[(size_t)p * 4 + q] : __float2half(0.f);
#pragma unroll
        for (int q = 3; q < 16; q++) o[q] = __float2half(0.f);
    }
}

__global__ void k_look_reset(const half *R, const half *LC, half *LG, int M)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 4) return;
    const int p = i / 4, c = (i % 4) * 8;
    float r[8], b[8];
    unpack8(*reinterpret_cast<const uint4 *>(R + (size_t)p * 32 + c), r);
    unpack8(*reinterpret_cast<const uint4 *>(LC + (size_t)p * 80 + 48 + c), b);
#pragma unroll
    for (int q = 0; q < 8; q++) b[q] *= sigm(r[q]);
    *reinterpret_cast<uint4 *>(LG + (size_t)p * 64 + 32 + c) = pack8(b);
}

__global__ void k_look_cell(const half *GZ, const half *LG, half *st, int M)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 4) return;
    const int p = i / 4, c = (i % 4) * 8;
    float cd[8], z[8], b[8];
    unpack8(*reinterpret_cast<const uint4 *>(GZ + (size_t)p * 64 + c), cd);
    unpack8(*reinterpret_cast<const uint4 *>(GZ + (size_t)p * 64 + 32 + c), z);
    unpack8(*reinterpret_cast<const uint4 *>(LG + (size_t)p * 64 + 32 + c), b);
#pragma unroll
    for (int q = 0; q < 8; q++) {
        const float zz = sigm(z[q]);
        b[q] = (1.f - zz) * b[q] + zz * tanhf(cd[q]);
    }
    *reinterpret_cast<uint4 *>(st + (size_t)p * 32 + c) = pack8(b);
}

__global__ void k_look_out(const half *R, const half *LC, half *FIN, int fs, int M)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M * 4) return;
    const int p = i / 4, c = (i % 4) * 8;
    float r[8], b[8];
    unpack8(*reinterpret_cast<const uint4 *>(R + (size_t)p * 32 + c), r);
    unpack8(*reinterpret_cast<const uint4 *>(LC + (size_t)p * 80 + 48 + c), b);
#pragma unroll
    for (int q = 0; q < 8; q++) b[q] *= sigm(r[q]);
    *reinterpret_cast<uint4 *>(FIN + (size_t)p * fs + c) = pack8(b);
}

}  // namespace

cudaError_t rl_flag(const RlCuts &c, int *flag, cudaStream_t s)
{
    k_flag<<<1, 1, 0, s>>>(c, flag);
    return cudaGetLastError();
}

cudaError_t rl_pad(const void *src, int w, int h, void *dst, int W, int H, cudaStream_t s)
{
    if (w > W || h > H || w < 1 || h < 1) return cudaErrorInvalidValue;
    const bool refl = (H - h) < h && (W - w) < w;
    k_pad<<<nb((long long)W * H, 256), 256, 0, s>>>((const half *)src, w, h, (half *)dst, W, H, refl);
    return cudaGetLastError();
}

cudaError_t rl_cat_sel(const void *a, const void *b, const int *flag, int C, int ss, void *dst, int ds, int M, cudaStream_t s)
{
    if (C % 8 || ss % 8 || ds % 8) return cudaErrorInvalidValue;
    k_cat_sel<<<nb((long long)M * (C / 8), 256), 256, 0, s>>>((const half *)a, (const half *)b, flag, C, ss, (half *)dst, ds, M);
    return cudaGetLastError();
}

cudaError_t rl_up_warp_sel(const float *F, int h, int w, const void *fa, const void *fb, const int *flag, int fs, int C, void *dst,
                           int ds, int uoff, float *U, cudaStream_t s)
{
    if (C % 8 || fs % 8 || ds % 8 || uoff % 2) return cudaErrorInvalidValue;
    k_up_warp_sel<<<nb(4ll * h * w * (C / 8), 256), 256, 0, s>>>(F, h, w, (const half *)fa, (const half *)fb, flag, fs, C, (half *)dst, ds,
                                                                   uoff, U);
    return cudaGetLastError();
}

cudaError_t rl_occ(const float *F1, const void *xt, const void *xa, const void *xb, const int *flag, int H, int W, float *FF,
                   void *Q, int qs, int qo, cudaStream_t s)
{
    k_occ<<<nb((long long)H * W, 256), 256, 0, s>>>((const float2 *)F1, (const half *)xt, (const half *)xa, (const half *)xb, flag, H, W,
                                                    (float2 *)FF, (half *)Q, qs, qo);
    return cudaGetLastError();
}

cudaError_t rl_hwarp(const float *FF, const void *h, int C, const int *flag, int H, int W, void *Q, int qs, int qo, cudaStream_t s)
{
    if (C % 8 || qs % 8 || qo % 8) return cudaErrorInvalidValue;
    k_hwarp<<<nb((long long)H * W * (C / 8), 256), 256, 0, s>>>((const float2 *)FF, (const half *)h, C, flag, H, W, (half *)Q, qs, qo);
    return cudaGetLastError();
}

cudaError_t rl_mask_copy(void *Q, int qs, int qi, int qo, int C, int H, int W, int vh, int vw, cudaStream_t s)
{
    k_mask_copy<<<nb((long long)H * W * (C / 8), 256), 256, 0, s>>>((half *)Q, qs, qi, qo, C, H, W, vh, vw);
    return cudaGetLastError();
}

cudaError_t rl_dcn(const void *h, const int *flag, const float *FF, const void *OFF, int os, const void *wt, const float *bias, float maxres,
                   int H, int W, int vh, int vw, void *Q, int qs, int qo, cudaStream_t s)
{
    if (W % 16 || H % 8 || qs % 8 || qo % 8 || os % 8) return cudaErrorInvalidValue;
    k_dcn<<<(unsigned)((long long)H * W / kDP), 256, 0, s>>>((const half *)h, flag, (const float2 *)FF, (const half *)OFF, os, (const half *)wt,
                                                             bias, maxres, H, W, vh, vw, (half *)Q, qs, qo);
    return cudaGetLastError();
}

cudaError_t rl_reset_apply(const void *R, const void *Q, int qs, int qa, void *G, int gs, int go, void *FIN, int fs, int fo, int H, int W,
                           cudaStream_t s)
{
    if (fo % 8 || fs % 8 || go % 8 || gs % 8) return cudaErrorInvalidValue;
    k_reset_apply<<<nb((long long)H * W * 2, 256), 256, 0, s>>>((const half *)R, (const half *)Q, qs, qa, (half *)G, gs, go, (half *)FIN, fs,
                                                                fo, H, W);
    return cudaGetLastError();
}

cudaError_t rl_shuffle_deep(const void *deep, int ds, int Cd, void *G, int gs, int go, int H, int W, cudaStream_t s)
{
    if (Cd % 8 || ds % 8 || gs % 2 || go % 2) return cudaErrorInvalidValue;
    k_shuffle_deep<<<nb((long long)H * W / 4 * (Cd / 2), 256), 256, 0, s>>>((const half *)deep, ds, Cd, (half *)G, gs, go, H, W);
    return cudaGetLastError();
}

cudaError_t rl_gru(const void *GZ, const void *G, int gs, int go, void *hn, int C, int H, int W, int vh, int vw, cudaStream_t s)
{
    k_gru<<<nb((long long)H * W * (C / 8), 256), 256, 0, s>>>((const half *)GZ, (const half *)G, gs, go, (half *)hn, C, H, W, vh, vw);
    return cudaGetLastError();
}

cudaError_t rl_look_in(const void *E, const void *BO, const void *state, const float *BF, const float *cut, float thr, int h, int w,
                       int vh, int vw, void *LC, void *LG, cudaStream_t s)
{
    k_look_in<<<nb((long long)h * w * 4, 256), 256, 0, s>>>((const half *)E, (const half *)BO, (const half *)state, (const float2 *)BF, cut,
                                                            thr, h, w, vh, vw, (half *)LC, (half *)LG);
    return cudaGetLastError();
}

cudaError_t rl_look_reset(const void *R, const void *LC, void *LG, int M, cudaStream_t s)
{
    k_look_reset<<<nb((long long)M * 4, 256), 256, 0, s>>>((const half *)R, (const half *)LC, (half *)LG, M);
    return cudaGetLastError();
}

cudaError_t rl_look_cell(const void *GZ, const void *LG, void *st, int M, cudaStream_t s)
{
    k_look_cell<<<nb((long long)M * 4, 256), 256, 0, s>>>((const half *)GZ, (const half *)LG, (half *)st, M);
    return cudaGetLastError();
}

cudaError_t rl_look_out(const void *R, const void *LC, void *FIN, int fs, int M, cudaStream_t s)
{
    k_look_out<<<nb((long long)M * 4, 256), 256, 0, s>>>((const half *)R, (const half *)LC, (half *)FIN, fs, M);
    return cudaGetLastError();
}

}  // namespace ajinative
