// native/fr_contour.cu — see fr_contour.h. The transport's maths follows FlashRelay's NativeTransport
// (github.com/Rift73/FlashRelay, MIT).
#include "native/fr_contour.h"

#include <cstdint>

#include <cuda_fp16.h>

namespace ajinative {
namespace {

using half = __half;
using half2 = __half2;

__device__ __forceinline__ float gelu(float x)  // as fr_kernels.cu's
{
    return 0.5f * x * (1.f + erff(x * 0.70710678118654752f));
}
__device__ __forceinline__ float ldin(const void *in, bool f32, size_t i) { return f32 ? ((const float *)in)[i] : __half2float(((const half *)in)[i]); }
__device__ __forceinline__ int clampi(int v, int n) { return min(max(v, 0), n - 1); }
__device__ __forceinline__ int site_y(int j) { const int k = (j & 7) + ((j & 7) >= 4), r = j < 8 ? 1 : 3; return (k / 3 - 1) * r; }
__device__ __forceinline__ int site_x(int j) { const int k = (j & 7) + ((j & 7) >= 4), r = j < 8 ? 1 : 3; return (k % 3 - 1) * r; }

// the input's tile of TW x TH pixels with an R-pixel border, as (Y, R - G, B - G) or RGB
constexpr int TW = 16, TH = 8;

// ---- weave: a thread per E pixel; its 64 channels in four 16-channel steps
constexpr int WR = 2;  // the E tile's pixels are up to 1 outside the map, clamped: a border of 1 for the inner sites is enough + 1
__global__ void __launch_bounds__(128) k_weave(const half *ctx, const half *xf, int Wp, const void *in, bool f32, int w, int h,
                                               const __grid_constant__ ContourBasis cb, half *nat)
{
    constexpr int SW = TW + 2 * WR, SH = TH + 2 * WR;
    __shared__ float t[3][SH][SW];
    const int tid = threadIdx.x, W = w + 2, H = h + 2;
    const int x0 = blockIdx.x * TW - 1, y0 = blockIdx.y * TH - 1;  // the tile's first pixel on the map
    const size_t plane = (size_t)w * h;
    for (int i = tid; i < SW * SH; i += 128) {
        const int sy = i / SW, sx = i % SW;
        const size_t p = (size_t)clampi(y0 + sy - WR, h) * w + clampi(x0 + sx - WR, w);
        const float r = ldin(in, f32, p), g = ldin(in, f32, p + plane), b = ldin(in, f32, p + 2 * plane);
        t[0][sy][sx] = 0.299f * r + 0.587f * g + 0.114f * b;
        t[1][sy][sx] = r - g;
        t[2][sy][sx] = b - g;
    }
    __syncthreads();
    const int ex = blockIdx.x * TW + tid % TW, ey = blockIdx.y * TH + tid / TW;
    if (ex >= W || ey >= H) return;
    const int X = clampi(ex - 1, w), Y = clampi(ey - 1, h);
    uint4 *d = reinterpret_cast<uint4 *>(nat + ((size_t)ey * W + ex) * 64);
    const uint4 *c = reinterpret_cast<const uint4 *>(ctx + ((size_t)(Y >> 1) * (Wp >> 1) + (X >> 1)) * 128);
    const bool hi = Y & 1, od = X & 1;
#pragma unroll
    for (int g = 0; g < 4; g++) {
        uint32_t v[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {  // uint4 4 g + k: channels 2 k' and 2 k' + 1 at the 4 phases
            const uint4 u = __ldg(c + 4 * g + k);
            const uint32_t a = hi ? u.y : u.x, b = hi ? u.w : u.z;
            v[k] = od ? (a >> 16) | (b & 0xffff0000u) : (a & 0xffffu) | (b << 16);
        }
        d[g] = make_uint4(v[0], v[1], v[2], v[3]);
    }
    const uint4 *f = reinterpret_cast<const uint4 *>(xf + ((size_t)Y * Wp + X) * 32 + 16);
    d[4] = __ldg(f);
    d[5] = __ldg(f + 1);
    const int sx = X - x0 + WR, sy = Y - y0 + WR;
    float l[8] = {}, r[4] = {}, b[4] = {};
    const float cy = t[0][sy][sx], cr = t[1][sy][sx], cbg = t[2][sy][sx];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int yy = sy + site_y(j), xx = sx + site_x(j);
        const float dy = t[0][yy][xx] - cy, dr = t[1][yy][xx] - cr, db = t[2][yy][xx] - cbg;
#pragma unroll
        for (int k = 0; k < 8; k++) l[k] += dy * cb.b[j][k];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float e = cb.b[j][k == 3 ? 7 : k];
            r[k] += dr * e;
            b[k] += db * e;
        }
    }
    half2 o[8];
#pragma unroll
    for (int k = 0; k < 4; k++) o[k] = __floats2half2_rn(l[2 * k], l[2 * k + 1]);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        o[4 + k] = __floats2half2_rn(r[2 * k], r[2 * k + 1]);
        o[6 + k] = __floats2half2_rn(b[2 * k], b[2 * k + 1]);
    }
    const uint32_t *q = reinterpret_cast<const uint32_t *>(o);
    d[6] = make_uint4(q[0], q[1], q[2], q[3]);
    d[7] = make_uint4(q[4], q[5], q[6], q[7]);
}

__device__ __forceinline__ float modulate(float a, float b) { return (0.75f * gelu(a) + 0.25f * a) * (1.f + tanhf(b)); }

// ---- codes: 6 lanes a pixel (the 32 hidden and the 16 guide channels, 8 each)
__global__ void k_codes(half *nat, const half *mix, int w, int h)
{
    const int W = w + 2, H = h + 2;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x, px = i / 6;
    const int g = (int)(i % 6);
    if (px >= (long long)W * H) return;
    const int Y = clampi((int)(px / W) - 1, h) + 1, X = clampi((int)(px % W) - 1, w) + 1;
    const uint4 *m = reinterpret_cast<const uint4 *>(mix + ((size_t)Y * W + X) * 96);
    uint4 ua = __ldg(m + (g < 4 ? g : g + 4)), ub = __ldg(m + (g < 4 ? g + 4 : g + 6));
    uint4 *d = reinterpret_cast<uint4 *>(nat + px * 64) + (g < 4 ? g : g + 2);
    uint4 o = make_uint4(0u, 0u, 0u, 0u);
    if (g < 4) o = *d;
    half2 *ho = reinterpret_cast<half2 *>(&o);
    const half2 *ha = reinterpret_cast<const half2 *>(&ua), *hbb = reinterpret_cast<const half2 *>(&ub);
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float2 a = __half22float2(ha[k]), b = __half22float2(hbb[k]), c = __half22float2(ho[k]);
        ho[k] = __floats2half2_rn(c.x + modulate(a.x, b.x), c.y + modulate(a.y, b.y));
    }
    *d = o;
}

// ---- out: a thread per LR pixel, its four phases
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
// the bicubic's (A = -0.75) taps of the low (t = 0.75) or high (t = 0.25) phase over p[0..4], centre p[2]
__device__ __forceinline__ float cub(float p0, float p1, float p2, float p3, float p4, int hi)
{
    return hi ? (-27.f * p1 + 225.f * p2 + 67.f * p3 - 9.f * p4) * (1.f / 256.f) : (-9.f * p0 + 67.f * p1 + 225.f * p2 - 27.f * p3) * (1.f / 256.f);
}
__device__ __forceinline__ float ramp(float dy, float dx, int p) { return -0.019136638615493578f * ((p >= 2 ? dy : -dy) + (p & 1 ? dx : -dx)); }

// out = the bicubic 2x of the input's tile t at (sy, sx) + dl, LR pixel (X, Y)
__device__ __forceinline__ void store2x(const float (*t)[TH + 6][TW + 6], int sy, int sx, const float (&dl)[3][4], void *out, bool of32, size_t plane, int w, int X,
                                            int Y)
{
    const size_t oplane = 4 * plane, o0 = (size_t)(2 * Y) * 2 * w + 2 * X;
#pragma unroll
    for (int d = 0; d < 3; d++) {
        float a[5], b[5];
#pragma unroll
        for (int j = 0; j < 5; j++) {
            const float *r = &t[d][sy + j - 2][sx - 2];
            a[j] = cub(r[0], r[1], r[2], r[3], r[4], 0);
            b[j] = cub(r[0], r[1], r[2], r[3], r[4], 1);
        }
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const float v0 = cub(a[0], a[1], a[2], a[3], a[4], j) + dl[d][2 * j], v1 = cub(b[0], b[1], b[2], b[3], b[4], j) + dl[d][2 * j + 1];
            const size_t i = d * oplane + o0 + (size_t)j * 2 * w;
            if (of32) *reinterpret_cast<float2 *>((float *)out + i) = make_float2(v0, v1);
            else *reinterpret_cast<half2 *>((half *)out + i) = __floats2half2_rn(v0, v1);
        }
    }
}

__global__ void __launch_bounds__(128) k_contour_out(const half *qm, int sq, const void *in, bool f32, int w, int h, const __grid_constant__ ContourBasis cb,
                                                     void *out, bool of32)
{
    constexpr int R0 = 3, SW = TW + 2 * R0, SH = TH + 2 * R0;
    __shared__ float t[3][SH][SW];
    const int tid = threadIdx.x, x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const size_t plane = (size_t)w * h;
    for (int i = tid; i < SW * SH; i += 128) {
        const int sy = i / SW, sx = i % SW;
        const size_t p = (size_t)clampi(y0 + sy - R0, h) * w + clampi(x0 + sx - R0, w);
#pragma unroll
        for (int c = 0; c < 3; c++) t[c][sy][sx] = ldin(in, f32, p + c * plane);
    }
    __syncthreads();
    const int X = x0 + tid % TW, Y = y0 + tid / TW;
    if (X >= w || Y >= h) return;
    const int sx = tid % TW + R0, sy = tid / TW + R0;
    auto axes = [&](int yy, int xx) {
        const float r = t[0][yy][xx], g = t[1][yy][xx], b = t[2][yy][xx];
        return make_float3(0.299f * r + 0.587f * g + 0.114f * b, r - g, b - g);
    };
    float Ym[18] = {}, R[16] = {}, B[16] = {};
    const float3 c = axes(sy, sx);
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const float3 a = axes(sy + site_y(j), sx + site_x(j));
        const float dy = a.x - c.x, dr = a.y - c.y, db = a.z - c.z;
#pragma unroll
        for (int k = j < 8 ? 0 : 8; k < 16; k++) {
            const float b = cb.b[j][k];
            Ym[k] += dy * b;
            R[k] += dr * b;
            B[k] += db * b;
        }
    }
    float h2 = 0.f, w2 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int dy = site_y(j), dx = site_x(j);
        const float v = axes(sy + 2 * dy, sx + 2 * dx).x - c.x;
        h2 += (float)dy * v;
        w2 += (float)dx * v;
    }
    // (5 / sqrt 6, 3 sqrt 10, 1 / sqrt 35)
    Ym[16] = (2.0412414523193152f * h2 - 10.f * Ym[0] - 9.4868329805051381f * Ym[8]) * 0.16903085094570331f;
    Ym[17] = (2.0412414523193152f * w2 - 10.f * Ym[1] - 9.4868329805051381f * Ym[9]) * 0.16903085094570331f;

    uint4 qu[17];
    {
        const uint4 *p = reinterpret_cast<const uint4 *>(qm + ((size_t)(Y + 1) * (w + 2) + X + 1) * sq);
#pragma unroll
        for (int k = 0; k < 17; k++) qu[k] = __ldg(p + k);
    }
    const half *q = reinterpret_cast<const half *>(qu);
    auto Q = [&](int i) { return __half2float(q[i]); };
    const float fy = Q(68), fx = Q(69), scale = rsqrtf(1.f + 24.f * (fy * fy + fx * fx));
    const float mr = (fy * R[0] + fx * R[1]) * scale, mb = (fy * B[0] + fx * B[1]) * scale;
    const float ay = sigmoid(Q(70)), ac = sigmoid(Q(71));
    const float tint = c.y * c.y + c.z * c.z;
    float xx = 0.f, xy = 0.f, yy = 0.f;
#pragma unroll
    for (int i = 8; i < 16; i++) xx += R[i] * R[i], xy += R[i] * B[i], yy += B[i] * B[i];
    constexpr float eps = 1e-12f;
    const float tau = 12.f * ac * ac;
    xx *= tau, xy *= tau, yy *= tau;
    const float e = xx + yy;
    float res = 0.f;
#pragma unroll
    for (int i = 8; i < 16; i++) {
        const float a = yy * R[i] - xy * B[i], b = xx * B[i] - xy * R[i];
        res += a * a + b * b;
    }
    const float det = tau * res / (e + eps);
    const float conf = det / (det + (16.f * e + eps) * (1.f / 65025.f));
    const float boost = conf / (1.01f * e + 0.25f * tint + eps);
    const float gain = e * rsqrtf((e + eps) * (tint + e + eps));
    const float reg = 1.f / (e + 0.32f * tint + eps);
    const float pr = (xx * c.y + xy * c.z) * reg, ps = (xy * c.y + yy * c.z) * reg;
    const float tangent = 2.f * gain * (c.y * ps - c.z * pr) / (tint + eps);
    float ey = 0.f, ec = 0.f;
#pragma unroll
    for (int k = 2; k < 18; k++) ey += Ym[k] * Ym[k];
#pragma unroll
    for (int k = 2; k < 16; k++) ec += R[k] * R[k] + B[k] * B[k];
    const float by = sqrtf(1.f + 16.f * ey * ey), bc = sqrtf(1.f + 16.f * ec * ec);
    float dl[3][4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        float nn = 0.f, mm = 0.f, dn = 0.f, df = 0.f, rr = 0.f, bb = 0.f, wr = 0.f, wb = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const float a = Q(4 + 16 * p + k);
            nn += a * a;
            (k < 6 ? dn : df) += a * Ym[2 + k];
        }
#pragma unroll
        for (int k = 0; k < 14; k++) {
            const float b = Q(72 + 14 * p + k);
            mm += b * b;
            (k < 6 ? rr : wr) += b * R[2 + k];
            (k < 6 ? bb : wb) += b * B[2 + k];
        }
        const float dy = (dn + ay * df) * rsqrtf(by + nn * (1.f / 12.f)) + ramp(Ym[0], Ym[1], p) + Q(p);
        const float v = rsqrtf(bc + mm * (1.f / 12.f));
        rr += ac * (wr + boost * (yy * wr - xy * wb));
        bb += ac * (wb + boost * (xx * wb - xy * wr));
        rr = rr * v + ramp(R[0], R[1], p) + mr;
        bb = bb * v + ramp(B[0], B[1], p) + mb;
        float a = Q(128 + 2 * p), k = Q(129 + 2 * p);
        const float rad = rsqrtf(1.f + a * a + k * k);
        a = rad * a * gain;
        k = rad * k * tangent;
        rr += a * c.y - k * c.z;
        bb += a * c.z + k * c.y;
        const float g = dy - 0.299f * rr - 0.114f * bb;
        dl[0][p] = g + rr;
        dl[1][p] = g;
        dl[2][p] = g + bb;
    }
    store2x(t, sy, sx, dl, out, of32, plane, w, X, Y);
}

// k_contour_out's luma alone (its luma is dy, whatever the colour transport), plus the free colour residual cc ([Hp*Wp][16]: R - G, then
// B - G, at the 4 phases), which has no luma. q [E][80]: the commands 0..67 and 70 (at 68).
__global__ void __launch_bounds__(128) k_contour_out_y(const half *qm, int sq, const half *cc, int Wp, const void *in, bool f32, int w, int h,
                                                       const __grid_constant__ ContourBasis cb, void *out, bool of32)
{
    constexpr int R0 = 3, SW = TW + 2 * R0, SH = TH + 2 * R0;
    __shared__ float t[4][SH][SW];
    const int tid = threadIdx.x, x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;
    const size_t plane = (size_t)w * h;
    for (int i = tid; i < SW * SH; i += 128) {
        const int sy = i / SW, sx = i % SW;
        const size_t p = (size_t)clampi(y0 + sy - R0, h) * w + clampi(x0 + sx - R0, w);
        const float r = ldin(in, f32, p), g = ldin(in, f32, p + plane), b = ldin(in, f32, p + 2 * plane);
        t[0][sy][sx] = r, t[1][sy][sx] = g, t[2][sy][sx] = b;
        t[3][sy][sx] = 0.299f * r + 0.587f * g + 0.114f * b;
    }
    __syncthreads();
    const int X = x0 + tid % TW, Y = y0 + tid / TW;
    if (X >= w || Y >= h) return;
    const int sx = tid % TW + R0, sy = tid / TW + R0;
    float Ym[18] = {};
    const float c = t[3][sy][sx];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const float dy = t[3][sy + site_y(j)][sx + site_x(j)] - c;
#pragma unroll
        for (int k = j < 8 ? 0 : 8; k < 16; k++) Ym[k] += dy * cb.b[j][k];
    }
    float h2 = 0.f, w2 = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int dy = site_y(j), dx = site_x(j);
        const float v = t[3][sy + 2 * dy][sx + 2 * dx] - c;
        h2 += (float)dy * v;
        w2 += (float)dx * v;
    }
    Ym[16] = (2.0412414523193152f * h2 - 10.f * Ym[0] - 9.4868329805051381f * Ym[8]) * 0.16903085094570331f;
    Ym[17] = (2.0412414523193152f * w2 - 10.f * Ym[1] - 9.4868329805051381f * Ym[9]) * 0.16903085094570331f;
    uint4 qu[9];
    {
        const uint4 *p = reinterpret_cast<const uint4 *>(qm + ((size_t)(Y + 1) * (w + 2) + X + 1) * sq);
#pragma unroll
        for (int k = 0; k < 9; k++) qu[k] = __ldg(p + k);
    }
    const half *q = reinterpret_cast<const half *>(qu);
    auto Q = [&](int i) { return __half2float(q[i]); };
    const uint4 cu = __ldg(reinterpret_cast<const uint4 *>(cc + ((size_t)Y * Wp + X) * 16));
    const half *cr = reinterpret_cast<const half *>(&cu);
    const float ay = sigmoid(Q(68));
    float ey = 0.f;
#pragma unroll
    for (int k = 2; k < 18; k++) ey += Ym[k] * Ym[k];
    const float by = sqrtf(1.f + 16.f * ey * ey);
    float dl[3][4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        float nn = 0.f, dn = 0.f, df = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) {
            const float a = Q(4 + 16 * p + k);
            nn += a * a;
            (k < 6 ? dn : df) += a * Ym[2 + k];
        }
        const float dr = __half2float(cr[p]), db = __half2float(cr[4 + p]);
        const float g = (dn + ay * df) * rsqrtf(by + nn * (1.f / 12.f)) + ramp(Ym[0], Ym[1], p) + Q(p) - 0.299f * dr - 0.114f * db;
        dl[0][p] = g + dr;
        dl[1][p] = g;
        dl[2][p] = g + db;
    }
    store2x(t, sy, sx, dl, out, of32, plane, w, X, Y);
}

// ---- the smoothed query: a CTA per window, each thread a token at a time in 8 passes of 128 (8 lanes a token's LayerNorm
// would be 16 loads of 16 bytes: a thread takes them all)
template <int C>
__global__ void __launch_bounds__(256) k_smooth_q(half *q, int sq, const half *x, int sx, const float *a, float asum, float b0, float eps, int w, int h)
{
    __shared__ float sum[8][24];
    __shared__ float as[C];
    const int tid = threadIdx.x, wy = blockIdx.y * 32, wx = blockIdx.x * 32;
    if (tid < C) as[tid] = a[tid];
    float m[24] = {};
    // the window's tokens, those past the edge mirrored (each thread 4 tokens)
#pragma unroll 1
    for (int i = tid; i < 1024; i += 256) {
        int Y = wy + (i >> 5), X = wx + (i & 31);
        if (Y >= h) Y = 2 * (h - 1) - Y;
        if (X >= w) X = 2 * (w - 1) - X;
        const half2 *p = reinterpret_cast<const half2 *>(q + ((size_t)Y * w + X) * sq);
#pragma unroll
        for (int k = 0; k < 12; k++) {
            const float2 f = __half22float2(p[k]);
            m[2 * k] += f.x;
            m[2 * k + 1] += f.y;
        }
    }
#pragma unroll
    for (int k = 0; k < 24; k++) {
        float v = m[k];
#pragma unroll
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if ((tid & 31) == k) sum[tid >> 5][k] = v;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 24; k++) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v += sum[i][k];
        m[k] = v * (1.f / 1024.f);
    }
#pragma unroll 1
    for (int i = tid; i < 1024; i += 256) {
        const int Y = wy + (i >> 5), X = wx + (i & 31);
        if (Y >= h || X >= w) continue;
        const uint4 *xp = reinterpret_cast<const uint4 *>(x + ((size_t)Y * w + X) * sx);
        float s1 = 0.f, s2 = 0.f, d = 0.f;
#pragma unroll
        for (int k = 0; k < C / 8; k++) {
            const uint4 u = __ldg(xp + k);
            const half2 *hu = reinterpret_cast<const half2 *>(&u);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(hu[j]);
                s1 += f.x + f.y;
                s2 = fmaf(f.x, f.x, fmaf(f.y, f.y, s2));
                d = fmaf(f.x, as[8 * k + 2 * j], fmaf(f.y, as[8 * k + 2 * j + 1], d));
            }
        }
        const float mean = s1 * (1.f / C), var = fmaxf(s2 * (1.f / C) - mean * mean, 0.f);
        const float lam = 1.f / (1.f + expf(-((d - mean * asum) * rsqrtf(var + eps) + b0)));
        half2 *p = reinterpret_cast<half2 *>(q + ((size_t)Y * w + X) * sq);
#pragma unroll
        for (int k = 0; k < 12; k++) {
            const float2 f = __half22float2(p[k]);
            p[k] = __floats2half2_rn(f.x + lam * (m[2 * k] - f.x), f.y + lam * (m[2 * k + 1] - f.y));
        }
    }
}

}  // namespace

cudaError_t fr_contour_weave(const void *ctx, const void *xf, int Wp, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *nat,
                             cudaStream_t s)
{
    const dim3 g((unsigned)((w + 2 + TW - 1) / TW), (unsigned)((h + 2 + TH - 1) / TH));
    k_weave<<<g, 128, 0, s>>>((const half *)ctx, (const half *)xf, Wp, in, in_f32, w, h, cb, (half *)nat);
    return cudaGetLastError();
}
cudaError_t fr_contour_codes(void *nat, const void *mix, int w, int h, cudaStream_t s)
{
    k_codes<<<(unsigned)(((long long)(w + 2) * (h + 2) * 6 + 191) / 192), 192, 0, s>>>((half *)nat, (const half *)mix, w, h);
    return cudaGetLastError();
}
cudaError_t fr_contour_out(const void *q, int sq, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *out, bool out_f32,
                           cudaStream_t s)
{
    const dim3 g((unsigned)((w + TW - 1) / TW), (unsigned)((h + TH - 1) / TH));
    k_contour_out<<<g, 128, 0, s>>>((const half *)q, sq, in, in_f32, w, h, cb, out, out_f32);
    return cudaGetLastError();
}
cudaError_t fr_contour_out_y(const void *q, int sq, const void *cc, int Wp, const void *in, bool in_f32, int w, int h, const ContourBasis &cb, void *out,
                             bool out_f32, cudaStream_t s)
{
    const dim3 g((unsigned)((w + TW - 1) / TW), (unsigned)((h + TH - 1) / TH));
    k_contour_out_y<<<g, 128, 0, s>>>((const half *)q, sq, (const half *)cc, Wp, in, in_f32, w, h, cb, out, out_f32);
    return cudaGetLastError();
}
cudaError_t fr_smooth_q(void *q, int sq, const void *x, int sx, const float *a, float asum, float b0, float eps, int w, int h, cudaStream_t s, int C)
{
    if (C != 128 && C != 192) return cudaErrorNotSupported;
    const dim3 g((unsigned)((w + 31) / 32), (unsigned)((h + 31) / 32));
    (C == 192 ? k_smooth_q<192> : k_smooth_q<128>)<<<g, 256, 0, s>>>((half *)q, sq, (const half *)x, sx, a, asum, b0, eps, w, h);
    return cudaGetLastError();
}

}  // namespace ajinative
