// native/tfm.cu — see tfm.h.
#include "native/allocation_count.h"
#include "native/tfm.h"
#ifdef AJI_TEST_ORDERED_TFM
#include "../../sanity/ordered_tfm.cuh"
#define TFM_PARTIALS(dst, blocks, width) \
    OrderedTfmPartials partial(dst, blocks, width, s); \
    if (partial.error != cudaSuccess) return partial.error; \
    dst = partial.parts
#define TFM_REDUCTION_RESULT() partial.finish(cudaGetLastError())
#else
#define TFM_PARTIALS(dst, blocks, width) ((void)0)
#define TFM_REDUCTION_RESULT() cudaGetLastError()
#endif

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>

#include "native/device.h"
#include "native/pack.h"

namespace ajinative {
namespace {

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ half2 u2h(uint32_t u) { return *reinterpret_cast<half2 *>(&u); }
__device__ __forceinline__ float gelu(float v) { return 0.5f * v * (1.f + erff(v / 1.4140625f)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TFM_OK 1
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void *p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void *p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void *s, const void *g, int bytes)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void cp4(void *s, const void *g, int bytes)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(a), "l"(g), "r"(bytes));
}
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.commit_group;\ncp.async.wait_all;" ::: "memory"); }
#else
#define TFM_OK 0
#endif

// ---- GEMM: CTA = 64 rows x 64 columns, 4 warps of 16 rows, K in chunks of 64 through shared memory.
struct GemmP {
    const half *a;
    int sa, M, kpad;
    const uint4 *w;
    int njt;  // Npad / 16
    const float *bias, *colscale;
    half *out;
    int so;
    const half *add1, *add2;
    int s1, s2, act;
    float slope;
    int act_last, out_f32, add1_f32;
    const float *add2scale;
    int k;  // A's real columns: those from k up to kpad load as zeros (A may be a slice whose row ends sooner)
    const float *lng, *lnb;  // k_gemm_rs only: A LayerNorm'd over its k channels on load, or null
    float lneps;
    float *stats;  // k_gemm_rs with STATS: per row (mean, 1 / std) of output columns [st_c0, st_c0 + st_n) as stored
    int st_c0, st_n;
    float st_eps;
    // k_gemm_rs with MIX (DAT's token-gate mix): z = a * cg + mo * sigm(w2 . out + b2) over A's k channels
    const half *mo;
    const float *mcg, *mw2;
    float mb2;
    int mr, smo;
    half *mz;
    const half *asub;  // k_gemm_rs: A - asub (fp16, A's stride), or null
};

// RES: out is one of the adds, an fp32 stream (prefetched, the epilogue in two passes; see below).
template <bool RES, bool PF = true>  // PF: the L2 prefetches (l2_prefetch())
__global__ void __launch_bounds__(128) k_gemm(GemmP p)
{
#if TFM_OK
    constexpr int BM = 64, KC = 64, AP = KC + 8;
    __shared__ __align__(16) half sa[BM * AP];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // linear grid with the column tiles of a row block adjacent: they run together and share its A rows in L2
    const int ncol = (p.njt + 3) / 4, m0 = (int)(blockIdx.x / ncol) * BM, j0 = (int)(blockIdx.x % ncol) * 4;  // 4 n16 chunks = 64 columns
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int k = 0; k < 4; k++) acc[n][k] = 0.f;
    // the tile's residual rows into L2 now, so the epilogue's reads don't wait on DRAM
    if (RES && PF) {
        const int cols = min(64, p.njt * 16 - j0 * 16);
        const int b1 = p.add1 ? cols * (p.add1_f32 ? 4 : 2) : 0, b2 = p.add2 ? cols * 2 : 0;
        const int l1 = (b1 + 127) / 128, l2 = (b2 + 127) / 128;
        for (int i = tid; i < BM * (l1 + l2); i += 128) {
            const int r = m0 + i / (l1 + l2), l = i % (l1 + l2);
            if (r >= p.M) break;
            const char *a = l < l1 ? reinterpret_cast<const char *>(p.add1) + ((size_t)r * p.s1 + j0 * 16) * (p.add1_f32 ? 4 : 2) + l * 128
                                   : reinterpret_cast<const char *>(p.add2 + (size_t)r * p.s2 + j0 * 16) + (l - l1) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
        }
    }
    for (int k0 = 0; k0 < p.kpad; k0 += KC) {
        const int kn = min(KC, p.kpad - k0);
        for (int i = tid; i < BM * (KC / 8); i += 128) {
            const int r = i / (KC / 8), v = i % (KC / 8);
            const int rem = p.k - (k0 + v * 8);  // real columns left from this chunk
            const bool ok = m0 + r < p.M && v * 8 < kn && rem > 0;
            cp16(sa + r * AP + v * 8, ok ? p.a + (size_t)(m0 + r) * p.sa + k0 + v * 8 : p.a, ok ? min(16, 2 * rem) : 0);
        }
        cp_wait();
        __syncthreads();
        for (int kc = 0; kc < kn / 16; kc++) {
            uint32_t a[4];
            ldsm_x4(a, sa + (warp * 16 + (lane & 15)) * AP + kc * 16 + (lane >> 4) * 8);
            const int kk = k0 / 16 + kc;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j0 + j >= p.njt) break;
                const uint4 b = __ldg(p.w + ((size_t)kk * p.njt + j0 + j) * 32 + lane);
                mma32(acc[2 * j], a, b.x, b.y);
                mma32(acc[2 * j + 1], a, b.z, b.w);
            }
        }
        __syncthreads();
    }
    // In place (out is one of the adds: a residual stream), the epilogue in two passes, every load then
    // every store: one pass would order each load after the previous store.
    const int g = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        const int c = (j0 * 2 + n) * 8 + tq * 2;
        if (c >= p.njt * 16) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = m0 + warp * 16 + g + h * 8;
            if (r >= p.M) continue;
            float v0 = acc[n][2 * h], v1 = acc[n][2 * h + 1];
            if (p.bias) {
                v0 += p.bias[c];
                v1 += p.bias[c + 1];
            }
            if (!p.act_last) {
                if (p.act == 1) {
                    v0 = gelu(v0);
                    v1 = gelu(v1);
                } else if (p.act == 2) {
                    v0 = v0 < 0.f ? v0 * p.slope : v0;
                    v1 = v1 < 0.f ? v1 * p.slope : v1;
                }
            }
            if (p.colscale) {
                v0 *= p.colscale[c];
                v1 *= p.colscale[c + 1];
            }
            if (p.add1) {
                const float2 f = p.add1_f32 ? *reinterpret_cast<const float2 *>(reinterpret_cast<const float *>(p.add1) + (size_t)r * p.s1 + c)
                                            : __half22float2(*reinterpret_cast<const half2 *>(p.add1 + (size_t)r * p.s1 + c));
                v0 += f.x;
                v1 += f.y;
            }
            if (p.add2) {
                float2 f = __half22float2(*reinterpret_cast<const half2 *>(p.add2 + (size_t)r * p.s2 + c));
                if (p.add2scale) {
                    f.x *= p.add2scale[c];
                    f.y *= p.add2scale[c + 1];
                }
                v0 += f.x;
                v1 += f.y;
            }
            if (p.act_last) {
                if (p.act == 1) {
                    v0 = gelu(v0);
                    v1 = gelu(v1);
                } else if (p.act == 2) {
                    v0 = v0 < 0.f ? v0 * p.slope : v0;
                    v1 = v1 < 0.f ? v1 * p.slope : v1;
                }
            }
            if (!RES) {
                if (p.out_f32)
                    *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + (size_t)r * p.so + c) = make_float2(v0, v1);
                else
                    *reinterpret_cast<half2 *>(p.out + (size_t)r * p.so + c) = __floats2half2_rn(v0, v1);
            }
            acc[n][2 * h] = v0;
            acc[n][2 * h + 1] = v1;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; n++) {
        if (!RES) break;
        const int c = (j0 * 2 + n) * 8 + tq * 2;
        if (c >= p.njt * 16) break;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = m0 + warp * 16 + g + h * 8;
            if (r >= p.M) continue;
            if (p.out_f32)
                *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + (size_t)r * p.so + c) = make_float2(acc[n][2 * h], acc[n][2 * h + 1]);
            else
                *reinterpret_cast<half2 *>(p.out + (size_t)r * p.so + c) = __floats2half2_rn(acc[n][2 * h], acc[n][2 * h + 1]);
        }
    }
#else
    __trap();
#endif
}

// ---- LayerNorm: one warp per token
__global__ void k_ln(const half *in, int sin, half *out, int sout, int M, int C, int cpad, const float *gm, const float *bt, float eps)
{
    const int t = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= M) return;
    const half *x = in + (size_t)t * sin;
    float v[8];
    int n = 0;
    float s = 0.f;
    for (int c = lane; c < C; c += 32) {
        v[n] = __half2float(x[c]);
        s += v[n++];
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float q = 0.f;
    for (int i = 0; i < n; i++) q += (v[i] - mean) * (v[i] - mean);
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rs = rsqrtf(q / C + eps);
    half *y = out + (size_t)t * sout;
    n = 0;
    for (int c = lane; c < C; c += 32) y[c] = __float2half((v[n++] - mean) * rs * gm[c] + bt[c]);
    for (int c = C + lane; c < cpad; c += 32) y[c] = __float2half(0.f);
}

// ---- window attention: one CTA per (window, head), 4 warps, query blocks of 16 rows per warp
constexpr int HP = 40;  // smem row pitch for 32-dim heads (conflict-free ldmatrix)

struct WinP {
    const half *qkv;
    int sq, qo, ko, vo, H, W, heads, hd, wh, ww, sy, sx, nwx, Hp, Wp;
    float scale;
    const float *bias;
    half *out;
    int so;
};

__device__ __forceinline__ bool win_tok(const WinP &p, int win, int t, int *pix)
{
    const int wy = win / p.nwx, wx = win % p.nwx;
    int y = wy * p.wh + t / p.ww, x = wx * p.ww + t % p.ww;
    if (y >= p.Hp || x >= p.Wp) return false;  // beyond the (padded) image: zero q/k/v, no output
    if (p.sy || p.sx) {
        y = (y + p.sy) % p.Hp;
        x = (x + p.sx) % p.Wp;
    }
    if (y >= p.H || x >= p.W) return false;
    *pix = y * p.W + x;
    return true;
}

__global__ void __launch_bounds__(128) k_winattn(WinP p)
{
#if TFM_OK
    extern __shared__ __align__(16) unsigned char smraw[];
    half *sq = reinterpret_cast<half *>(smraw);
    const int T = p.wh * p.ww;
    half *sk = sq + T * HP, *sv = sk + T * HP;
    const int win = (int)(blockIdx.x / p.heads), h = (int)(blockIdx.x % p.heads), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // gather q, k, v of this head (dims padded to 32 with zeros)
    for (int i = tid; i < T * 16; i += 128) {
        const int t = i / 16, d2 = (i % 16) * 2;
        int pix;
        half2 q = __float2half2_rn(0.f), k = q, v = q;
        if (d2 < p.hd && win_tok(p, win, t, &pix)) {
            const half *src = p.qkv + (size_t)pix * p.sq + h * p.hd + d2;
            q = *reinterpret_cast<const half2 *>(src + p.qo);
            k = *reinterpret_cast<const half2 *>(src + p.ko);
            v = *reinterpret_cast<const half2 *>(src + p.vo);
        }
        *reinterpret_cast<half2 *>(sq + t * HP + d2) = q;
        *reinterpret_cast<half2 *>(sk + t * HP + d2) = k;
        *reinterpret_cast<half2 *>(sv + t * HP + d2) = v;
    }
    __syncthreads();
    const int g = lane >> 2, tq = lane & 3;
    const float *bias = p.bias ? p.bias + (size_t)h * T * T : nullptr;
    for (int qb = warp; qb * 16 < T; qb += 4) {
        uint32_t qa[2][4];
        ldsm_x4(qa[0], sq + (qb * 16 + (lane & 15)) * HP + (lane >> 4) * 8);
        ldsm_x4(qa[1], sq + (qb * 16 + (lane & 15)) * HP + 16 + (lane >> 4) * 8);
        float o[4][4], mrow[2] = {-1e30f, -1e30f}, lrow[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int k = 0; k < 4; k++) o[n][k] = 0.f;
        const int r0 = qb * 16 + g, r1 = r0 + 8;
        for (int kb = 0; kb < T; kb += 64) {
            const int nk = min(64, T - kb);  // a multiple of 16
            float s[8][4];
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int k = 0; k < 4; k++) s[n][k] = 0.f;
#pragma unroll
            for (int np = 0; np < 4; np++) {
                if (np * 16 >= nk) break;
#pragma unroll
                for (int kc = 0; kc < 2; kc++) {
                    uint32_t b[4];
                    ldsm_x4(b, sk + (kb + np * 16 + (lane & 7) + (lane >> 4) * 8) * HP + kc * 16 + ((lane >> 3) & 1) * 8);
                    mma32(s[2 * np], qa[kc], b[0], b[1]);
                    mma32(s[2 * np + 1], qa[kc], b[2], b[3]);
                }
            }
            // scale, bias, online softmax (rows r0: s[..][0..1], r1: s[..][2..3])
            float mx[2] = {mrow[0], mrow[1]};
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n * 8 >= nk) break;
                const int c = kb + n * 8 + tq * 2;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int r = e < 2 ? r0 : r1, cc = c + (e & 1);
                    float v = s[n][e] * p.scale;
                    if (bias) v += bias[(size_t)r * T + cc];
                    s[n][e] = v;
                    mx[e >> 1] = fmaxf(mx[e >> 1], v);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            }
            const float al0 = __expf(mrow[0] - mx[0]), al1 = __expf(mrow[1] - mx[1]);
            mrow[0] = mx[0];
            mrow[1] = mx[1];
            float ls[2] = {0.f, 0.f};
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n * 8 >= nk) break;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    s[n][e] = __expf(s[n][e] - mx[e >> 1]);
                    ls[e >> 1] += s[n][e];
                }
            }
            lrow[0] = lrow[0] * al0 + ls[0];
            lrow[1] = lrow[1] * al1 + ls[1];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                o[n][0] *= al0;
                o[n][1] *= al0;
                o[n][2] *= al1;
                o[n][3] *= al1;
            }
            // o += P V (P from the score accumulators, fp16)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j * 16 >= nk) break;
                uint32_t pa[4];
                pa[0] = h2u(__floats2half2_rn(s[2 * j][0], s[2 * j][1]));
                pa[1] = h2u(__floats2half2_rn(s[2 * j][2], s[2 * j][3]));
                pa[2] = h2u(__floats2half2_rn(s[2 * j + 1][0], s[2 * j + 1][1]));
                pa[3] = h2u(__floats2half2_rn(s[2 * j + 1][2], s[2 * j + 1][3]));
#pragma unroll
                for (int dp = 0; dp < 2; dp++) {
                    uint32_t b[4];
                    ldsm_x4_t(b, sv + (kb + j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HP + dp * 16 + (lane >> 4) * 8);
                    mma32(o[2 * dp], pa, b[0], b[1]);
                    mma32(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 1);
        lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 2);
        lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 1);
        lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 2);
        const float i0 = 1.f / lrow[0], i1 = 1.f / lrow[1];
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int r = hh ? r1 : r0;
            int pix;
            if (r >= T || !win_tok(p, win, r, &pix)) continue;
            const float inv = hh ? i1 : i0;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const int d = n * 8 + tq * 2;
                if (d >= p.hd) continue;
                *reinterpret_cast<half2 *>(p.out + (size_t)pix * p.so + h * p.hd + d) =
                    __floats2half2_rn(o[n][2 * hh] * inv, o[n][2 * hh + 1] * inv);
            }
        }
    }
#else
    __trap();
#endif
}

// ---- depthwise 3x3: one thread per (token, channel pair)
__global__ void k_dw(const half *in, int sin, half *out, int sout, int H, int W, int C, const float *w, int gelu_)
{
    const int pairs = (C + 1) / 2;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)H * W * pairs) return;
    const int c = (int)(i % pairs) * 2, t = (int)(i / pairs), y = t / W, x = t % W;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int dy = -1; dy <= 1; dy++)
#pragma unroll
        for (int dx = -1; dx <= 1; dx++) {
            const int yy = y + dy, xx = x + dx;
            if (yy < 0 || yy >= H || xx < 0 || xx >= W) continue;
            const float2 v = __half22float2(*reinterpret_cast<const half2 *>(in + ((size_t)yy * W + xx) * sin + c));
            const int k = (dy + 1) * 3 + dx + 1;
            a0 += v.x * w[c * 9 + k];
            if (c + 1 < C) a1 += v.y * w[(c + 1) * 9 + k];
        }
    if (gelu_) {
        a0 = gelu(a0);
        a1 = gelu(a1);
    }
    if (c + 1 >= C) a1 = 0.f;
    *reinterpret_cast<half2 *>(out + (size_t)t * sout + c) = __floats2half2_rn(a0, a1);
}

// ---- channel sums: CTA of 256 threads over 256-token chunks
__global__ void k_colsum(const half *in, int sin, int M, int C, float *sums)
{
    const int t0 = blockIdx.x * 256;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float s = 0.f;
        for (int t = t0; t < min(M, t0 + 256); t++) s += __half2float(in[(size_t)t * sin + c]);
#ifdef AJI_TEST_ORDERED_TFM
        sums[(size_t)blockIdx.x * C + c] = s;
#else
        atomicAdd(sums + c, s);
#endif
    }
}

// ---- channel attention statistics: CTA over 256 tokens in sub-chunks of 64 (q, k slices in smem)
__global__ void __launch_bounds__(256) k_chanstats(const half *qkv, int sq, int qo, int ko, int M, int heads, int hd, float *stats)
{
    extern __shared__ __align__(16) unsigned char smraw[];
    const int C = heads * hd;
    half *s_q = reinterpret_cast<half *>(smraw), *s_k = s_q + 64 * C;
    const int pairs = heads * hd * hd, total = pairs + 2 * C;
    float acc[24];
    for (int i = 0; i < 24; i++) acc[i] = 0.f;
    const int t0 = blockIdx.x * 256;
    for (int sub = 0; sub < 4; sub++) {
        const int tb = t0 + sub * 64;
        __syncthreads();
        for (int i = threadIdx.x; i < 64 * C; i += 256) {
            const int t = i / C, c = i % C;
            const bool ok = tb + t < M;
            s_q[i] = ok ? qkv[(size_t)(tb + t) * sq + qo + c] : __float2half(0.f);
            s_k[i] = ok ? qkv[(size_t)(tb + t) * sq + ko + c] : __float2half(0.f);
        }
        __syncthreads();
        int n = 0;
        for (int id = threadIdx.x; id < total; id += 256, n++) {
            float s = 0.f;
            if (id < pairs) {
                const int h = id / (hd * hd), d = (id / hd) % hd, e = id % hd;
                for (int t = 0; t < 64; t++) s += __half2float(s_q[t * C + h * hd + d]) * __half2float(s_k[t * C + h * hd + e]);
            } else if (id < pairs + C) {
                const int c = id - pairs;
                for (int t = 0; t < 64; t++) {
                    const float v = __half2float(s_q[t * C + c]);
                    s += v * v;
                }
            } else {
                const int c = id - pairs - C;
                for (int t = 0; t < 64; t++) {
                    const float v = __half2float(s_k[t * C + c]);
                    s += v * v;
                }
            }
            acc[n] += s;
        }
    }
    int n = 0;
    for (int id = threadIdx.x; id < total; id += 256, n++)
#ifdef AJI_TEST_ORDERED_TFM
        stats[(size_t)blockIdx.x * total + id] = acc[n];
#else
        atomicAdd(stats + id, acc[n]);
#endif
}

// ---- vector paths (8 channels per thread, uint4 access): strides and channel offsets multiples of 8

__device__ __forceinline__ void unpack8(const uint4 &u, float (&v)[8])
{
    const half2 *h = reinterpret_cast<const half2 *>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float2 f = __half22float2(h[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
    }
}
__device__ __forceinline__ uint4 pack8(const float (&v)[8])
{
    uint4 u;
    uint32_t *p = reinterpret_cast<uint32_t *>(&u);
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = h2u(__floats2half2_rn(v[2 * j], v[2 * j + 1]));
    return u;
}

// LayerNorm: L lanes per token (cpad <= 8 L), each one uint4 of channels.
template <int L>
__global__ void __launch_bounds__(256) k_ln8(const half *in, int sin, half *out, int sout, int M, int C, int cpad, const float *gm,
                                             const float *bt, float eps)
{
    const int sub = threadIdx.x % L, t = (blockIdx.x * blockDim.x + threadIdx.x) / L, c = sub * 8;
    const bool ok = t < M, live = ok && c < cpad;
    float v[8] = {};
    if (live) unpack8(*reinterpret_cast<const uint4 *>(in + (size_t)t * sin + c), v);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (c + j >= C) v[j] = 0.f;
        s += v[j];
    }
#pragma unroll
    for (int o = L / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++)
        if (c + j < C) q += (v[j] - mean) * (v[j] - mean);
#pragma unroll
    for (int o = L / 2; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rs = rsqrtf(q / C + eps);
    if (!live) return;
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; j++) y[j] = c + j < C ? (v[j] - mean) * rs * gm[c + j] + bt[c + j] : 0.f;
    *reinterpret_cast<uint4 *>(out + (size_t)t * sout + c) = pack8(y);
}

// LayerNorm with fp32 and/or fp16 sides: L lanes per token, 8 channels each.
template <int L, typename TI, typename TO>
__global__ void __launch_bounds__(256) k_ln8x(const TI *in, int sin, TO *out, int sout, int M, int C, int cpad, const float *gm,
                                              const float *bt, float eps)
{
    const int sub = threadIdx.x % L, t = (blockIdx.x * blockDim.x + threadIdx.x) / L, c = sub * 8;
    const bool live = t < M && c < cpad;
    float v[8] = {};
    if (live) {
        if constexpr (sizeof(TI) == 4) {
            const float4 a = *reinterpret_cast<const float4 *>(in + (size_t)t * sin + c), b = *reinterpret_cast<const float4 *>(in + (size_t)t * sin + c + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        } else {
            unpack8(*reinterpret_cast<const uint4 *>(in + (size_t)t * sin + c), v);
        }
    }
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        if (c + j >= C) v[j] = 0.f;
        s += v[j];
    }
#pragma unroll
    for (int o = L / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / C;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++)
        if (c + j < C) q += (v[j] - mean) * (v[j] - mean);
#pragma unroll
    for (int o = L / 2; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float rs = rsqrtf(q / C + eps);
    if (!live) return;
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; j++) y[j] = c + j < C ? (v[j] - mean) * rs * gm[c + j] + bt[c + j] : 0.f;
    if constexpr (sizeof(TO) == 4) {
        *reinterpret_cast<float4 *>(out + (size_t)t * sout + c) = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4 *>(out + (size_t)t * sout + c + 4) = make_float4(y[4], y[5], y[6], y[7]);
    } else {
        *reinterpret_cast<uint4 *>(out + (size_t)t * sout + c) = pack8(y);
    }
}

// Copies between fp32 and fp16 token maps, 8 channels per thread, times a scale.
template <typename TI, typename TO>
__global__ void k_convert(const TI *in, int sin, TO *out, int sout, int M, int n, float scale)
{
    const int G = n / 8;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * G) return;
    const int t = (int)(i / G), c = (int)(i % G) * 8;
    float v[8];
    if constexpr (sizeof(TI) == 4) {
        const float4 a = *reinterpret_cast<const float4 *>(in + (size_t)t * sin + c), b = *reinterpret_cast<const float4 *>(in + (size_t)t * sin + c + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    } else {
        unpack8(*reinterpret_cast<const uint4 *>(in + (size_t)t * sin + c), v);
    }
    if (scale != 1.f)
        for (float &x : v) x *= scale;
    if constexpr (sizeof(TO) == 4) {
        *reinterpret_cast<float4 *>(out + (size_t)t * sout + c) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4 *>(out + (size_t)t * sout + c + 4) = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        *reinterpret_cast<uint4 *>(out + (size_t)t * sout + c) = pack8(v);
    }
}

// ---- window attention, general form: overlapping key windows (HAT's OCAB), Swin's shifted-window
// mask, and the bias as a relative-position table in shared memory. One CTA per (window, head); k and v
// of the key window in shared memory, q fragments straight from global memory.
struct WinG {
    WinP b;
    int kwh, kww, kpad;  // key window: kwh x kww tokens at (wy*wh - kpad, wx*ww - kpad); kwh = 0: the query window
    int mask;            // Swin mask (-100 between the regions the shift joins)
    const float *rtab;   // [heads][th*tw]: bias(q, k) = rtab[(ky - kpad - qy + offy) * tw + (kx - kpad - qx + offx)]
    int tw, offy, offx, tn;  // tn: table entries per head
};

// The Swin region (0..2 per axis) of rolled coordinate v on an axis of n with window w and shift s.
__device__ __forceinline__ int swin_rid(int v, int n, int w, int s) { return v < n - w ? 0 : (v < n - s ? 1 : 2); }

__global__ void __launch_bounds__(512) k_winattn_g(WinG P)
{
#if TFM_OK
    const WinP &p = P.b;
    extern __shared__ __align__(16) unsigned char smraw[];
    const int Tq = p.wh * p.ww, kw = P.kwh ? P.kww : p.ww, kh = P.kwh ? P.kwh : p.wh, Tk = kh * kw;
    half *sk = reinterpret_cast<half *>(smraw), *sv = sk + Tk * HP;
    float *stab = reinterpret_cast<float *>(sv + Tk * HP);
    // per key token: its pixel (the query window's own keys only: -1 outside the image), its offset
    // into the bias table, its Swin region; computed once here instead of per element / score
    int *spix = reinterpret_cast<int *>(stab + (P.rtab ? P.tn : 0));
    short *skid = reinterpret_cast<short *>(spix + (P.kwh ? 0 : Tk));
    signed char *sreg = reinterpret_cast<signed char *>(skid + (P.rtab ? Tk : 0));
    const int win = (int)(blockIdx.x / p.heads), h = (int)(blockIdx.x % p.heads), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wy = win / p.nwx, wx = win % p.nwx;
    // keys and values of this head (dims padded to 32 with zeros; tokens outside the image zero), and
    // the bias table: copies straight to shared memory, all in flight together (cp.async, 4 bytes:
    // a head's dims start 4-byte aligned)
    const int nt = (int)blockDim.x;  // 32 per warp, a warp per 16-query block in turn
    for (int t = tid; t < Tk; t += nt) {
        if (!P.kwh) {
            int px;
            spix[t] = win_tok(p, win, t, &px) ? px : -1;
        }
        if (P.rtab) skid[t] = (short)((t / kw - P.kpad) * P.tw + (t % kw - P.kpad));
        if (P.mask)
            sreg[t] = (signed char)(swin_rid(wy * p.wh + t / p.ww, p.Hp, p.wh, p.sy) * 3 + swin_rid(wx * p.ww + t % p.ww, p.Wp, p.ww, p.sx));
    }
    __syncthreads();
    for (int i = tid; i < Tk * 16; i += nt) {
        const int t = i / 16, d2 = (i % 16) * 2;
        int pix = -1;
        if (P.kwh) {
            const int y = wy * p.wh - P.kpad + t / kw, x = wx * p.ww - P.kpad + t % kw;
            if (y >= 0 && y < p.H && x >= 0 && x < p.W) pix = y * p.W + x;
        } else {
            pix = spix[t];
        }
        const bool ok = d2 < p.hd && pix >= 0;
        const half *src = ok ? p.qkv + (size_t)pix * p.sq + h * p.hd + d2 : p.qkv;
        cp4(sk + t * HP + d2, ok ? src + p.ko : src, ok ? 4 : 0);
        cp4(sv + t * HP + d2, ok ? src + p.vo : src, ok ? 4 : 0);
    }
    if (P.rtab)
        for (int i = tid; i < P.tn; i += nt) cp4(stab + i, P.rtab + (size_t)h * P.tn + i, 4);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();
    const int g = lane >> 2, tq = lane & 3;
    const float *bias = p.bias ? p.bias + (size_t)h * Tq * Tk : nullptr;
    for (int qb = warp; qb * 16 < Tq; qb += nt / 32) {
        const int r0 = qb * 16 + g, r1 = r0 + 8;
        // q fragments: a0 (r0, 2tq), a1 (r1, 2tq), a2 (r0, 2tq + 8), a3 (r1, 2tq + 8) per 16-dim chunk
        uint32_t qa[2][4];
        int p0 = -1, p1 = -1;
        if (P.kwh) {
            if (!win_tok(p, win, r0, &p0)) p0 = -1;
            if (!win_tok(p, win, r1, &p1)) p1 = -1;
        } else {
            p0 = r0 < Tq ? spix[r0] : -1;
            p1 = r1 < Tq ? spix[r1] : -1;
        }
        const bool v0 = p0 >= 0, v1 = p1 >= 0;
#pragma unroll
        for (int kc = 0; kc < 2; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int d = kc * 16 + 2 * tq + (j >> 1) * 8;
                const bool ok = d < p.hd && ((j & 1) ? v1 : v0);
                half2 q = __float2half2_rn(0.f);
                if (ok) q = *reinterpret_cast<const half2 *>(p.qkv + (size_t)((j & 1) ? p1 : p0) * p.sq + p.qo + h * p.hd + d);
                qa[kc][j] = h2u(q);
            }
        const int qy[2] = {r0 / p.ww, r1 / p.ww}, qx[2] = {r0 % p.ww, r1 % p.ww};
        int qreg[2] = {0, 0};
        const int qoff[2] = {(P.offy - qy[0]) * P.tw + (P.offx - qx[0]), (P.offy - qy[1]) * P.tw + (P.offx - qx[1])};
        if (P.mask)
#pragma unroll
            for (int i = 0; i < 2; i++)
                qreg[i] = swin_rid(wy * p.wh + qy[i], p.Hp, p.wh, p.sy) * 3 + swin_rid(wx * p.ww + qx[i], p.Wp, p.ww, p.sx);
        float o[4][4], mrow[2] = {-1e30f, -1e30f}, lrow[2] = {0.f, 0.f};
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
            for (int k = 0; k < 4; k++) o[n][k] = 0.f;
        for (int kb = 0; kb < Tk; kb += 64) {
            const int nk = min(64, Tk - kb);  // a multiple of 16
            float s[8][4];
#pragma unroll
            for (int n = 0; n < 8; n++)
#pragma unroll
                for (int k = 0; k < 4; k++) s[n][k] = 0.f;
#pragma unroll
            for (int np = 0; np < 4; np++) {
                if (np * 16 >= nk) break;
#pragma unroll
                for (int kc = 0; kc < 2; kc++) {
                    uint32_t b[4];
                    ldsm_x4(b, sk + (kb + np * 16 + (lane & 7) + (lane >> 4) * 8) * HP + kc * 16 + ((lane >> 3) & 1) * 8);
                    mma32(s[2 * np], qa[kc], b[0], b[1]);
                    mma32(s[2 * np + 1], qa[kc], b[2], b[3]);
                }
            }
            float mx[2] = {mrow[0], mrow[1]};
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n * 8 >= nk) break;
                const int c = kb + n * 8 + tq * 2;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int ri = e >> 1, r = ri ? r1 : r0, cc = c + (e & 1);
                    float v = s[n][e] * p.scale;
                    if (P.rtab) {
                        v += stab[skid[cc] + qoff[ri]];
                    } else if (bias) {
                        v += bias[(size_t)r * Tk + cc];
                    }
                    if (P.mask && sreg[cc] != qreg[ri]) v -= 100.f;
                    s[n][e] = v;
                    mx[ri] = fmaxf(mx[ri], v);
                }
            }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            }
            const float al0 = __expf(mrow[0] - mx[0]), al1 = __expf(mrow[1] - mx[1]);
            mrow[0] = mx[0];
            mrow[1] = mx[1];
            float ls[2] = {0.f, 0.f};
#pragma unroll
            for (int n = 0; n < 8; n++) {
                if (n * 8 >= nk) break;
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    s[n][e] = __expf(s[n][e] - mx[e >> 1]);
                    ls[e >> 1] += s[n][e];
                }
            }
            lrow[0] = lrow[0] * al0 + ls[0];
            lrow[1] = lrow[1] * al1 + ls[1];
#pragma unroll
            for (int n = 0; n < 4; n++) {
                o[n][0] *= al0;
                o[n][1] *= al0;
                o[n][2] *= al1;
                o[n][3] *= al1;
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                if (j * 16 >= nk) break;
                uint32_t pa[4];
                pa[0] = h2u(__floats2half2_rn(s[2 * j][0], s[2 * j][1]));
                pa[1] = h2u(__floats2half2_rn(s[2 * j][2], s[2 * j][3]));
                pa[2] = h2u(__floats2half2_rn(s[2 * j + 1][0], s[2 * j + 1][1]));
                pa[3] = h2u(__floats2half2_rn(s[2 * j + 1][2], s[2 * j + 1][3]));
#pragma unroll
                for (int dp = 0; dp < 2; dp++) {
                    uint32_t b[4];
                    ldsm_x4_t(b, sv + (kb + j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HP + dp * 16 + (lane >> 4) * 8);
                    mma32(o[2 * dp], pa, b[0], b[1]);
                    mma32(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 1);
        lrow[0] += __shfl_xor_sync(0xffffffffu, lrow[0], 2);
        lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 1);
        lrow[1] += __shfl_xor_sync(0xffffffffu, lrow[1], 2);
        const float i0 = 1.f / lrow[0], i1 = 1.f / lrow[1];
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int r = hh ? r1 : r0, pix = hh ? p1 : p0;
            if (r >= Tq || !(hh ? v1 : v0)) continue;
            const float inv = hh ? i1 : i0;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const int d = n * 8 + tq * 2;
                if (d >= p.hd) continue;
                *reinterpret_cast<half2 *>(p.out + (size_t)pix * p.so + h * p.hd + d) =
                    __floats2half2_rn(o[n][2 * hh] * inv, o[n][2 * hh + 1] * inv);
            }
        }
    }
#else
    __trap();
#endif
}

// Depthwise 3x3, one thread per (8 channels, column, strip of DW_R rows): the 3x3 window slides down
// the strip so each output row loads one new input row (3 pixels), weights held in registers.
constexpr int DW_R = 8;
template <int V> struct DwVec;
template <> struct DwVec<8> { using T = uint4; };
template <> struct DwVec<4> { using T = uint2; };
// V channels per thread (8, or 4: half the registers, ~100 instead of ~190, for 4+ CTAs per SM). C may
// stop inside the last group of V (C even; the rows are read V channels wide, so the strides cover the
// rounded-up width): the channels past C get zero weights and are neither stored nor summed (depthwise,
// so nothing of them reaches a real channel).
template <int V>
__global__ void __launch_bounds__(128) k_dw8s(const half *in, int sin, half *out, int sout, int H, int W, int C, const float *w, int gelu_,
                                              float *sums, const float *bias = nullptr, const half *mul = nullptr, int smul = 0)
{
    using VT = typename DwVec<V>::T;
    auto unpackv = [](const VT &u, float (&v)[V]) {
        const half2 *h = reinterpret_cast<const half2 *>(&u);
#pragma unroll
        for (int j = 0; j < V / 2; j++) {
            const float2 f = __half22float2(h[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
        }
    };
    __shared__ float ss[1024];
    if (sums) {
        for (int i = threadIdx.x; i < C; i += blockDim.x) ss[i] = 0.f;
        __syncthreads();
    }
    const int G = (C + V - 1) / V, strips = (H + DW_R - 1) / DW_R;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < G * W * strips;
    const int g = i % G, rest = i / G, x = rest % W, y0 = (rest / W) * DW_R, c = g * V;
    float part[V] = {};
    const bool full = c + V <= C;
    if (live) {
        float wr[9][V];
#pragma unroll
        for (int k = 0; k < 9; k++)
#pragma unroll
            for (int j = 0; j < V; j++) wr[k][j] = c + j < C ? __ldg(w + (c + j) * 9 + k) : 0.f;
        auto row = [&](int y, VT (&r)[3]) {
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                const int xx = x + dx - 1;
                r[dx] = (y >= 0 && y < H && xx >= 0 && xx < W) ? *reinterpret_cast<const VT *>(in + ((size_t)y * W + xx) * sin + c) : VT{};
            }
        };
        VT r0[3], r1[3], r2[3];
        row(y0 - 1, r0);
        row(y0, r1);
#pragma unroll 2
        for (int y = y0; y < min(H, y0 + DW_R); y++) {
            row(y + 1, r2);
            float a[V] = {};
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                float v[V];
                unpackv(r0[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[dx][j];
                unpackv(r1[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[3 + dx][j];
                unpackv(r2[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[6 + dx][j];
            }
            if (bias)
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += c + j < C ? __ldg(bias + c + j) : 0.f;
            if (gelu_)
#pragma unroll
                for (int j = 0; j < V; j++) a[j] = gelu(a[j]);
            if (mul) {
                float m[V];
                unpackv(*reinterpret_cast<const VT *>(mul + ((size_t)y * W + x) * smul + c), m);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] *= m[j];
            }
            VT pk;
            uint32_t *pw = reinterpret_cast<uint32_t *>(&pk);
#pragma unroll
            for (int j = 0; j < V / 2; j++) pw[j] = h2u(__floats2half2_rn(a[2 * j], a[2 * j + 1]));
            if (full) {
                *reinterpret_cast<VT *>(out + ((size_t)y * W + x) * sout + c) = pk;
            } else {
#pragma unroll
                for (int j = 0; j < V / 2; j++)
                    if (c + 2 * j < C) *reinterpret_cast<uint32_t *>(out + ((size_t)y * W + x) * sout + c + 2 * j) = pw[j];
            }
#pragma unroll
            for (int j = 0; j < V; j++) part[j] += c + j < C ? a[j] : 0.f;
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                r0[dx] = r1[dx];
                r1[dx] = r2[dx];
            }
        }
    }
    if (sums) {
#ifdef AJI_TEST_ORDERED_TFM
        ordered_dw_sums(sums, ss, c, C, live, part);
#else
        if (live)
#pragma unroll
            for (int j = 0; j < V; j++)
                if (c + j < C) atomicAdd(ss + c + j, part[j]);
        __syncthreads();
        for (int k = threadIdx.x; k < C; k += blockDim.x) atomicAdd(sums + k, ss[k]);
#endif
    }
}

// k_dw8s (no bias, no gate) of a LayerNorm of in that isn't stored: each pixel normalised as it loads from
// lst's per-token statistics (k_gemm_rs's STATS 2) and lg / lb, as tlayernorm then k_dw8s. A copy of its
// own, so k_dw8s compiles as before.
template <int V>
__global__ void __launch_bounds__(128) k_dw8s_ln(const half *in, int sin, half *out, int sout, int H, int W, int C, const float *w, int gelu_,
                                                 float *sums, const float *lst, const float *lg, const float *lb)
{
    using VT = typename DwVec<V>::T;
    auto unpackv = [](const VT &u, float (&v)[V]) {
        const half2 *h = reinterpret_cast<const half2 *>(&u);
#pragma unroll
        for (int j = 0; j < V / 2; j++) {
            const float2 f = __half22float2(h[j]);
            v[2 * j] = f.x;
            v[2 * j + 1] = f.y;
        }
    };
    __shared__ float ss[1024];
    if (sums) {
        for (int i = threadIdx.x; i < C; i += blockDim.x) ss[i] = 0.f;
        __syncthreads();
    }
    const int G = (C + V - 1) / V, strips = (H + DW_R - 1) / DW_R;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const bool live = i < G * W * strips;
    const int g = i % G, rest = i / G, x = rest % W, y0 = (rest / W) * DW_R, c = g * V;
    float part[V] = {};
    const bool full = c + V <= C;
    if (live) {
        float wr[9][V];
#pragma unroll
        for (int k = 0; k < 9; k++)
#pragma unroll
            for (int j = 0; j < V; j++) wr[k][j] = c + j < C ? __ldg(w + (c + j) * 9 + k) : 0.f;
        float gg[V], bb[V];
#pragma unroll
        for (int j = 0; j < V; j++) {
            gg[j] = c + j < C ? __ldg(lg + c + j) : 0.f;
            bb[j] = c + j < C ? __ldg(lb + c + j) : 0.f;
        }
        // a row's 3 pixels, LayerNorm'd (lst: per token mean, 1 / std) and rounded to fp16 as a stored LayerNorm;
        // zeros outside the map
        auto row = [&](int y, VT (&r)[3]) {
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                const int xx = x + dx - 1;
                r[dx] = VT{};
                if (y >= 0 && y < H && xx >= 0 && xx < W) {
                    const size_t t = (size_t)y * W + xx;
                    const float2 st = *reinterpret_cast<const float2 *>(lst + t * 2);
                    float v[V];
                    unpackv(*reinterpret_cast<const VT *>(in + t * sin + c), v);
                    uint32_t *pr = reinterpret_cast<uint32_t *>(&r[dx]);
#pragma unroll
                    for (int j = 0; j < V / 2; j++)
                        pr[j] = h2u(__floats2half2_rn((v[2 * j] - st.x) * st.y * gg[2 * j] + bb[2 * j], (v[2 * j + 1] - st.x) * st.y * gg[2 * j + 1] + bb[2 * j + 1]));
                }
            }
        };
        VT r0[3], r1[3], r2[3];
        row(y0 - 1, r0);
        row(y0, r1);
#pragma unroll 2
        for (int y = y0; y < min(H, y0 + DW_R); y++) {
            row(y + 1, r2);
            float a[V] = {};
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                float v[V];
                unpackv(r0[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[dx][j];
                unpackv(r1[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[3 + dx][j];
                unpackv(r2[dx], v);
#pragma unroll
                for (int j = 0; j < V; j++) a[j] += v[j] * wr[6 + dx][j];
            }
            if (gelu_)
#pragma unroll
                for (int j = 0; j < V; j++) a[j] = gelu(a[j]);
            VT pk;
            uint32_t *pw = reinterpret_cast<uint32_t *>(&pk);
#pragma unroll
            for (int j = 0; j < V / 2; j++) pw[j] = h2u(__floats2half2_rn(a[2 * j], a[2 * j + 1]));
            if (full) {
                *reinterpret_cast<VT *>(out + ((size_t)y * W + x) * sout + c) = pk;
            } else {
#pragma unroll
                for (int j = 0; j < V / 2; j++)
                    if (c + 2 * j < C) *reinterpret_cast<uint32_t *>(out + ((size_t)y * W + x) * sout + c + 2 * j) = pw[j];
            }
#pragma unroll
            for (int j = 0; j < V; j++) part[j] += c + j < C ? a[j] : 0.f;
#pragma unroll
            for (int dx = 0; dx < 3; dx++) {
                r0[dx] = r1[dx];
                r1[dx] = r2[dx];
            }
        }
    }
    if (sums) {
#ifdef AJI_TEST_ORDERED_TFM
        ordered_dw_sums(sums, ss, c, C, live, part);
#else
        if (live)
#pragma unroll
            for (int j = 0; j < V; j++)
                if (c + j < C) atomicAdd(ss + c + j, part[j]);
        __syncthreads();
        for (int k = threadIdx.x; k < C; k += blockDim.x) atomicAdd(sums + k, ss[k]);
#endif
    }
}

// Channel attention statistics on tensor cores: per head the Gram matrix q^T k over the CTA's tokens
// (64-token chunks in shared memory, each head's dims padded to 32), warp w doing heads w and w + 4;
// the squared norms on the CUDA cores while copying.
constexpr int CS_MAXH = 8;
constexpr int CS_ROWS = 32;  // k_chanstats_mma's tokens per step: 2 x 32 x (heads x 32 + 8) halves of shared memory, 3 CTAs per SM
__global__ void __launch_bounds__(128) k_chanstats_mma(const half *qkv, int sq, int qo, int ko, int M, int heads, int hd, int tpc, float *stats)
{
#if TFM_OK
    extern __shared__ __align__(16) unsigned char smraw[];
    const int P = heads * 32 + 8, C = heads * hd, pairs = C / 2;
#ifdef AJI_TEST_ORDERED_TFM
    stats += (size_t)blockIdx.x * (heads * hd * hd + 2 * C);
#endif
    constexpr int R = CS_ROWS;  // tokens per step
    half *s_q = reinterpret_cast<half *>(smraw), *s_k = s_q + R * P;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < R * P; i += 128) s_q[i] = s_k[i] = __float2half(0.f);
    float acc[2][2][4][4] = {};
    float nrm[2][2] = {};
    const int t0 = blockIdx.x * tpc, t1 = min(M, t0 + tpc);
    for (int tb = t0; tb < t1; tb += R) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int sl = tid + 128 * j;
            if (sl >= 2 * pairs) continue;
            const bool isk = sl >= pairs;
            const int c = 2 * (sl - (isk ? pairs : 0)), h = c / hd, d = c % hd;
            const half *src = qkv + (size_t)tb * sq + (isk ? ko : qo) + c;
            half *dst = (isk ? s_k : s_q) + h * 32 + d;
            float n0 = 0.f, n1 = 0.f;
#pragma unroll 8
            for (int r = 0; r < R; r++) {
                half2 v = __float2half2_rn(0.f);
                if (tb + r < t1) v = *reinterpret_cast<const half2 *>(src + (size_t)r * sq);
                *reinterpret_cast<half2 *>(dst + r * P) = v;
                const float2 f = __half22float2(v);
                n0 += f.x * f.x;
                n1 += f.y * f.y;
            }
            nrm[j][0] += n0;
            nrm[j][1] += n1;
        }
        __syncthreads();
#pragma unroll
        for (int hi = 0; hi < 2; hi++) {
            const int h = warp + 4 * hi;
            if (h >= heads) continue;
#pragma unroll
            for (int ks = 0; ks < R / 16; ks++) {
                const int r = ks * 16 + (lane & 7), mj = lane >> 3;
                uint32_t a[2][4], b[2][4];
#pragma unroll
                for (int mt = 0; mt < 2; mt++)  // A[d][t] = s_q[t][d]: matrix j at k + (j>>1)*8, m + (j&1)*8
                    ldsm_x4_t(a[mt], s_q + (size_t)(r + (mj >> 1) * 8) * P + h * 32 + mt * 16 + (mj & 1) * 8);
#pragma unroll
                for (int np = 0; np < 2; np++)  // B[t][e] = s_k[t][e]: matrix j at k + (j&1)*8, n + (j>>1)*8
                    ldsm_x4_t(b[np], s_k + (size_t)(r + (mj & 1) * 8) * P + h * 32 + np * 16 + (mj >> 1) * 8);
#pragma unroll
                for (int mt = 0; mt < 2; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) mma32(acc[hi][mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
            }
        }
    }
#pragma unroll
    for (int hi = 0; hi < 2; hi++) {
        const int h = warp + 4 * hi;
        if (h >= heads) continue;
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int d = mt * 16 + lane / 4 + (q >> 1) * 8, e = nt * 8 + (lane % 4) * 2 + (q & 1);
#ifdef AJI_TEST_ORDERED_TFM
                    if (d < hd && e < hd) stats[((size_t)h * hd + d) * hd + e] = acc[hi][mt][nt][q];
#else
                    if (d < hd && e < hd) atomicAdd(stats + ((size_t)h * hd + d) * hd + e, acc[hi][mt][nt][q]);
#endif
                }
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int sl = tid + 128 * j;
        if (sl >= 2 * pairs) continue;
        const bool isk = sl >= pairs;
        const int c = 2 * (sl - (isk ? pairs : 0));
        float *dst = stats + heads * hd * hd + (isk ? C : 0) + c;
#ifdef AJI_TEST_ORDERED_TFM
        dst[0] = nrm[j][0];
        dst[1] = nrm[j][1];
#else
        atomicAdd(dst, nrm[j][0]);
        atomicAdd(dst + 1, nrm[j][1]);
#endif
    }
#endif
}

// ---- GEMM without adds, row-stationary (the fused MLP's fc1 half): a warp owns 16 rows and keeps
// their A fragments in registers for the whole K; the CTA walks every 16-column chunk of W, two
// chunks per cp.async stage through shared memory (two stages), and writes each 16x16 result as it
// is done. No accumulator lives across chunks, so it runs at ~100 registers and 4 CTAs per SM, and
// W is read once per 64 rows instead of once per 64x64 tile. Same sums as k_gemm.
// AF32: A is an fp32 map, LayerNorm'd on load (p.lng required; as k_mlp's LN, tlayernorm2's maths).
// STATS 1: each row's mean and 1 / std over output columns [st_c0, st_c0 + st_n) of the fp16 values stored
// (one pass: E[x^2] - mean^2), for a LayerNorm the next kernel applies as it loads them (k_dwmm_ln). STATS 2:
// those of the fp16 A rows' LayerNorm on load (p.lng), for another reader of the same LayerNorm (k_dw8s_ln).
// MIX: a single 16-column chunk (W: A's k channels -> the token gate's hidden layer, GELU) whose rows are not
// stored: their first mr values (rounded to fp16) give the token gate g = sigm(mw2 . h + mb2), and the
// kernel writes z = a * mcg + mo * g (A's raw rows, fp16; zeros from k to KC1 * 16), as k_mix_tg. (A's rows
// are read with uint4s: sa a multiple of 8.)
template <int KC1, bool PF = true, bool AF32 = false, int STATS = 0, bool MIX = false>
__global__ void __launch_bounds__(128) k_gemm_rs(GemmP p)  // with p.lng: LayerNorm of A's rows on load (see below)
{
#if TFM_OK
    constexpr int CH = KC1 * 32, NT = 128;  // uint4 per chunk slice
    extern __shared__ __align__(16) uint4 smw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int nch = p.njt, npair = (nch + 1) / 2, r0 = (int)blockIdx.x * 64 + warp * 16 + g, r1 = r0 + 8;
    auto load_pair = [&](int c0, int st) {  // slice row q = idx / 32 of the pair: chunk q / KC1, k16 row q % KC1
#pragma unroll
        for (int k = 0; k < (2 * CH + NT - 1) / NT; k++) {
            const int idx = k * NT + tid, q = idx >> 5, c = c0 + q / KC1, sl = q % KC1;
            if (idx < 2 * CH && c < nch) cp16(smw + (size_t)st * 2 * CH + idx, p.w + ((size_t)sl * nch + c) * 32 + lane, 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_pair(0, 0);
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = hh ? r1 : r0;
        if (r >= p.M || !PF) continue;
        const char *ra = reinterpret_cast<const char *>(p.a) + (size_t)r * p.sa * (AF32 ? 4 : 2);
        for (int l = tq; l * 128 < KC1 * 32 * (AF32 ? 2 : 1); l += 4) asm volatile("prefetch.global.L2 [%0];" ::"l"(ra + l * 128));
    }
    uint32_t a[KC1][4];
    if constexpr (AF32) {
        // the fp32 rows' LayerNorm straight into the fragments: a row's channels are spread over the 4 lanes
        // of its quad, so the sums take two shuffles
        float2 x[KC1][4];
        float s[2] = {0.f, 0.f}, q[2] = {0.f, 0.f}, mean[2], rs[2];
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = (j & 1) ? r1 : r0, c = kc * 16 + 2 * tq + (j >> 1) * 8;
                x[kc][j] = r < p.M && c < p.k ? *reinterpret_cast<const float2 *>(reinterpret_cast<const float *>(p.a) + (size_t)r * p.sa + c)
                                              : make_float2(0.f, 0.f);
                s[j & 1] += x[kc][j].x + x[kc][j].y;
            }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1);
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
            mean[i] = s[i] / p.k;
        }
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (kc * 16 + 2 * tq + (j >> 1) * 8 < p.k) {
                    const float dx = x[kc][j].x - mean[j & 1], dy = x[kc][j].y - mean[j & 1];
                    q[j & 1] += dx * dx + dy * dy;
                }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 1);
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 2);
            rs[i] = rsqrtf(q[i] / p.k + p.lneps);
        }
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c = kc * 16 + 2 * tq + (j >> 1) * 8, i = j & 1;
                half2 v = __float2half2_rn(0.f);
                if (c < p.k) {
                    const float2 gm = __ldg(reinterpret_cast<const float2 *>(p.lng + c)), bt = __ldg(reinterpret_cast<const float2 *>(p.lnb + c));
                    v = __floats2half2_rn((x[kc][j].x - mean[i]) * rs[i] * gm.x + bt.x, (x[kc][j].y - mean[i]) * rs[i] * gm.y + bt.y);
                }
                a[kc][j] = h2u(v);
            }
    } else {
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = (j & 1) ? r1 : r0, c = kc * 16 + 2 * tq + (j >> 1) * 8;
                half2 v = __float2half2_rn(0.f);
                if (r < p.M && c < p.k) {
                    v = *reinterpret_cast<const half2 *>(p.a + (size_t)r * p.sa + c);
                    if (p.asub) v = __hsub2(v, *reinterpret_cast<const half2 *>(p.asub + (size_t)r * p.sa + c));
                }
                a[kc][j] = h2u(v);
            }
        if (p.lng) {
            // the rows' LayerNorm over their k channels, in place on the raw fp16 fragments (as tlayernorm):
            // a row's channels sit in its lane quad, so the sums take two shuffles
            float s[2] = {0.f, 0.f}, q[2] = {0.f, 0.f}, mean[2], rs[2];
#pragma unroll
            for (int kc = 0; kc < KC1; kc++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&a[kc][j]));
                    s[j & 1] += v.x + v.y;
                }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1);
                s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
                mean[i] = s[i] / p.k;
            }
#pragma unroll
            for (int kc = 0; kc < KC1; kc++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    if (kc * 16 + 2 * tq + (j >> 1) * 8 < p.k) {
                        const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&a[kc][j]));
                        const float d0 = v.x - mean[j & 1], d1 = v.y - mean[j & 1];
                        q[j & 1] += d0 * d0 + d1 * d1;
                    }
#pragma unroll
            for (int i = 0; i < 2; i++) {
                q[i] += __shfl_xor_sync(0xffffffffu, q[i], 1);
                q[i] += __shfl_xor_sync(0xffffffffu, q[i], 2);
                rs[i] = rsqrtf(q[i] / p.k + p.lneps);
            }
            if constexpr (STATS == 2) {
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int r = i ? r1 : r0;
                    if (!tq && r < p.M) *reinterpret_cast<float2 *>(p.stats + (size_t)r * 2) = make_float2(mean[i], rs[i]);
                }
            }
#pragma unroll
            for (int kc = 0; kc < KC1; kc++)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int c = kc * 16 + 2 * tq + (j >> 1) * 8, i = j & 1;
                    half2 y = __float2half2_rn(0.f);
                    if (c < p.k) {
                        const float2 v = __half22float2(*reinterpret_cast<const half2 *>(&a[kc][j]));
                        const float2 gm = __ldg(reinterpret_cast<const float2 *>(p.lng + c)), bt = __ldg(reinterpret_cast<const float2 *>(p.lnb + c));
                        y = __floats2half2_rn((v.x - mean[i]) * rs[i] * gm.x + bt.x, (v.y - mean[i]) * rs[i] * gm.y + bt.y);
                    }
                    a[kc][j] = h2u(y);
                }
        }
    }
    [[maybe_unused]] float ss[2] = {0.f, 0.f}, sq[2] = {0.f, 0.f}, mo[2] = {0.f, 0.f};
    for (int pp = 0; pp < npair; pp++) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        if (pp + 1 < npair) load_pair(2 * pp + 2, (pp + 1) & 1);
        const uint4 *sw = smw + (size_t)(pp & 1) * 2 * CH;
        const bool two = 2 * pp + 1 < nch;
        float h[2][2][4];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) h[c][n][e] = 0.f;
#pragma unroll
        for (int kc = 0; kc < KC1; kc++) {
            const uint4 b0 = sw[kc * 32 + lane];
            mma32(h[0][0], a[kc], b0.x, b0.y);
            mma32(h[0][1], a[kc], b0.z, b0.w);
            if (two) {
                const uint4 b1 = sw[CH + kc * 32 + lane];
                mma32(h[1][0], a[kc], b1.x, b1.y);
                mma32(h[1][1], a[kc], b1.z, b1.w);
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            if (c && !two) break;
#pragma unroll
            for (int n = 0; n < 2; n++) {
                const int col = (2 * pp + c) * 16 + n * 8 + 2 * tq;
                float2 bb = make_float2(0.f, 0.f), cs = make_float2(1.f, 1.f);
                if (p.bias) bb = __ldg(reinterpret_cast<const float2 *>(p.bias + col));
                if (p.colscale) cs = __ldg(reinterpret_cast<const float2 *>(p.colscale + col));
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int r = hh ? r1 : r0;
                    float v0 = h[c][n][2 * hh] + bb.x, v1 = h[c][n][2 * hh + 1] + bb.y;
                    if (p.act == 1) {
                        v0 = gelu(v0);
                        v1 = gelu(v1);
                    } else if (p.act == 2) {
                        v0 = v0 < 0.f ? v0 * p.slope : v0;
                        v1 = v1 < 0.f ? v1 * p.slope : v1;
                    }
                    if (p.colscale) {
                        v0 *= cs.x;
                        v1 *= cs.y;
                    }
                    if constexpr (MIX) {
                        const float2 f = __half22float2(__floats2half2_rn(v0, v1));
                        if (col < p.mr) mo[hh] += __ldg(p.mw2 + col) * f.x;
                        if (col + 1 < p.mr) mo[hh] += __ldg(p.mw2 + col + 1) * f.y;
                        continue;
                    }
                    if constexpr (STATS == 1) {
                        if (col >= p.st_c0 && col < p.st_c0 + p.st_n) {  // st_c0, st_n even: both columns or neither
                            const float2 f = __half22float2(__floats2half2_rn(v0, v1));
                            ss[hh] += f.x + f.y;
                            sq[hh] += f.x * f.x + f.y * f.y;
                        }
                    }
                    if (r >= p.M) continue;
                    if (p.add1) {  // fp16 (tgemm takes this kernel for no other add)
                        const float2 ad = __half22float2(*reinterpret_cast<const half2 *>(p.add1 + (size_t)r * p.s1 + col));
                        v0 += ad.x;
                        v1 += ad.y;
                    }
                    if (p.out_f32)
                        *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + (size_t)r * p.so + col) = make_float2(v0, v1);
                    else
                        *reinterpret_cast<half2 *>(p.out + (size_t)r * p.so + col) = __floats2half2_rn(v0, v1);
                }
            }
        }
    }
    if constexpr (MIX) {
        // the rows' gates through shared memory (the weight stages are done with), then z as k_mix_tg: a thread
        // per (row, 8 channels), coalesced (A's rows again, from L2)
        __syncthreads();
        float *gs = reinterpret_cast<float *>(smw);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            mo[hh] += __shfl_xor_sync(0xffffffffu, mo[hh], 1);
            mo[hh] += __shfl_xor_sync(0xffffffffu, mo[hh], 2);
            if (!tq) gs[warp * 16 + g + hh * 8] = 1.f / (1.f + __expf(-(mo[hh] + p.mb2)));
        }
        __syncthreads();
        constexpr int CPR = KC1 * 2;  // 8-channel chunks per row
        const int m0 = (int)blockIdx.x * 64;
        for (int i = tid; i < 64 * CPR; i += 128) {
            const int lr = i / CPR, c0 = (i % CPR) * 8, r = m0 + lr;
            if (r >= p.M) continue;
            const float k = gs[lr];
            const uint4 ua = *reinterpret_cast<const uint4 *>(p.a + (size_t)r * p.sa + c0), ub = *reinterpret_cast<const uint4 *>(p.mo + (size_t)r * p.smo + c0);
            const half2 *ha = reinterpret_cast<const half2 *>(&ua), *hb = reinterpret_cast<const half2 *>(&ub);
            uint4 uo;
            half2 *ho = reinterpret_cast<half2 *>(&uo);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int c = c0 + 2 * e;
                const float2 fa = __half22float2(ha[e]), fb = __half22float2(hb[e]);
                float2 q = make_float2(0.f, 0.f);
                if (c < p.k) {
                    q.x = fa.x * __ldg(p.mcg + c) + fb.x * k;
                    if (c + 1 < p.k) q.y = fa.y * __ldg(p.mcg + c + 1) + fb.y * k;
                }
                ho[e] = __floats2half2_rn(q.x, q.y);
            }
            *reinterpret_cast<uint4 *>(p.mz + (size_t)r * p.smo + c0) = uo;
        }
    }
    if constexpr (STATS == 1) {
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            ss[hh] += __shfl_xor_sync(0xffffffffu, ss[hh], 1);
            ss[hh] += __shfl_xor_sync(0xffffffffu, ss[hh], 2);
            sq[hh] += __shfl_xor_sync(0xffffffffu, sq[hh], 1);
            sq[hh] += __shfl_xor_sync(0xffffffffu, sq[hh], 2);
            const int r = hh ? r1 : r0;
            if (tq || r >= p.M) continue;
            const float mean = ss[hh] / p.st_n;
            *reinterpret_cast<float2 *>(p.stats + (size_t)r * 2) = make_float2(mean, rsqrtf(fmaxf(sq[hh] / p.st_n - mean * mean, 0.f) + p.st_eps));
        }
    }
#else
    __trap();
#endif
}

// ---- depthwise 3x3 then GEMM (FDAT's smix then fc2; DAT's SGFN gate then fc2):
//   out = A W + bias + add1,  A = round16((dw(in) + dwb) * mul)  (dwb, mul optional)
// for maps whose width is a multiple of 64 (a CTA's 64 tokens then sit in one image row). A warp owns 16
// tokens and keeps their accumulators (16 x N) in registers. Per 16-channel K chunk, a cp.async stage
// brings W's chunk slice, the chunk's 16 x 9 tap weights and 16 biases, the 3 x 66-token halo of the
// CTA's tokens (zeros outside the image) and the tokens' gate values into shared memory; each thread forms
// its A fragment from them in k_dw8s's order and rounding (as if the map were stored), then the chunk's
// MMAs. Three stages, one chunk each. The residual tile (fp16 or fp32) goes through shared memory at the
// end, as k_mlp. Same values as tdwconv2 then tgemm.
struct DwmmP {
    const half *in;
    int sin, H, W, M, dwc;  // dwc: channels the depthwise arrays hold (dw: dwc x 9 floats, dwb: dwc)
    const float *dw, *dwb;
    const half *mul;
    int smul;
    const float *dwt;  // k_dwmm_fr: dw as [dwc / 16][9][16]
    const uint4 *w;
    const float *bias;
    int nh;  // K chunks (W's Kpad / 16)
    void *out;
    int so, out_f32;
    const void *add1;
    int s1, add1_f32;
};
// k_dwmm_ln's input LayerNorm: per token (mean, 1 / std), gamma and beta of the first c channels
struct DwmmLn {
    const float *st, *g, *b;
    int c;
};

template <int NJ2>
struct DwmmSmem {
    // uint4: W slice, taps, biases, halo (3 x 66 tokens x 32 bytes), gate (64 tokens x 32 bytes)
    static constexpr int cw = NJ2 * 32, ct = 36, cb = 4, chalo = 3 * 66 * 2, cm = 64 * 2;
};

// F32: out and add1 fp32 (else fp16); GATE: the depthwise bias and the gate (else neither)
template <int NJ2, bool F32, bool GATE, bool PF = true>
__global__ void __launch_bounds__(128) k_dwmm(DwmmP p)
{
#if TFM_OK
    using S = DwmmSmem<NJ2>;
    constexpr int CW = S::cw, CT = S::ct, CB = GATE ? S::cb : 0, CHALO = S::chalo, CH = CW + CT + CB + CHALO + (GATE ? S::cm : 0), NT = 128, BM = 64;
    extern __shared__ __align__(16) uint4 smw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int m0 = (int)blockIdx.x * BM, y0 = m0 / p.W, x0 = m0 % p.W;
    const int r0 = m0 + warp * 16 + g, r1 = r0 + 8;
    const int tbytes = p.dwc * 36, bbytes = p.dwc * 4;  // the tap weights' and biases' bytes
    constexpr int nload = CH;
    auto load = [&](int c, int st) {
        if (c < p.nh) {
            uint4 *base = smw + (size_t)st * CH;
            for (int i = tid; i < nload; i += NT) {
                if (i < CW) {
                    cp16(base + i, p.w + (size_t)c * NJ2 * 32 + i, 16);
                } else if (i < CW + CT) {
                    const int off = c * 576 + (i - CW) * 16, n = min(16, max(0, tbytes - off));
                    cp16(base + i, reinterpret_cast<const char *>(p.dw) + (n ? off : 0), n);
                } else if (i < CW + CT + CB) {
                    const int off = c * 64 + (i - CW - CT) * 16, n = GATE ? min(16, max(0, bbytes - off)) : 0;
                    cp16(base + i, n ? reinterpret_cast<const char *>(p.dwb) + off : reinterpret_cast<const char *>(p.dw), n);
                } else if (i < CW + CT + CB + CHALO) {
                    const int e = i - CW - CT - CB, t = e >> 1, hf = e & 1, dy = t / 66, xx = x0 - 1 + t % 66, yy = y0 - 1 + dy;
                    const bool ok = yy >= 0 && yy < p.H && xx >= 0 && xx < p.W;
                    cp16(base + i, ok ? p.in + ((size_t)yy * p.W + xx) * p.sin + c * 16 + hf * 8 : p.in, ok ? 16 : 0);
                } else {
                    const int e = i - CW - CT - CB - CHALO, t = e >> 1, hf = e & 1;
                    cp16(base + i, p.mul + (size_t)(m0 + t) * p.smul + c * 16 + hf * 8, 16);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    load(1, 1);
    constexpr int res = F32 ? 4 : 2;
    if (p.add1 && PF)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
            for (int l = tq; l * 128 < NJ2 * 16 * res; l += 4)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char *>(p.add1) + (size_t)(hh ? r1 : r0) * p.s1 * res + l * 128));
    float acc[NJ2 * 2][4];
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
    for (int c = 0; c < p.nh; c++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");  // chunk c is in (c + 1 may still be landing)
        __syncthreads();  // ... for every thread; and every warp is done with chunk c - 1's stage
        load(c + 2, (c + 2) % 3);
        const uint4 *sw = smw + (size_t)(c % 3) * CH;
        const float *tw = reinterpret_cast<const float *>(sw + CW);                    // [16][9]
        const float *tb = reinterpret_cast<const float *>(sw + CW + CT);               // [16]
        const half *halo = reinterpret_cast<const half *>(sw + CW + CT + CB);          // [3][66][16]
        const half *gate = reinterpret_cast<const half *>(sw + CW + CT + CB + CHALO);  // [64][16]
        uint32_t pa[4];  // pa[j]: token (j & 1 ? r1 : r0), channels 2tq + (j >> 1) * 8, +1 of the chunk
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int lt = warp * 16 + g + (j & 1) * 8, cl = 2 * tq + (j >> 1) * 8;
            float a0 = 0.f, a1 = 0.f;
#pragma unroll
            for (int dx = 0; dx < 3; dx++)
#pragma unroll
                for (int dy = 0; dy < 3; dy++) {
                    const float2 v = __half22float2(*reinterpret_cast<const half2 *>(halo + (dy * 66 + lt + dx) * 16 + cl));
                    a0 += v.x * tw[cl * 9 + dy * 3 + dx];
                    a1 += v.y * tw[(cl + 1) * 9 + dy * 3 + dx];
                }
            if (GATE) {
                a0 += tb[cl];
                a1 += tb[cl + 1];
            }
            if (GATE) {
                const float2 m = __half22float2(*reinterpret_cast<const half2 *>(gate + lt * 16 + cl));
                a0 *= m.x;
                a1 *= m.y;
            }
            pa[j] = h2u(__floats2half2_rn(a0, a1));
        }
#pragma unroll
        for (int n = 0; n < NJ2; n++) {
            const uint4 b = sw[n * 32 + lane];
            mma32(acc[2 * n], pa, b.x, b.y);
            mma32(acc[2 * n + 1], pa, b.z, b.w);
        }
    }
    // the residual tile through shared memory, 16-byte chunks swizzled by row, then the epilogue
    constexpr int cpr = NJ2 * res;  // 16-byte chunks per row: 24 (fp16) or 48 (fp32)
    const unsigned char *sres = reinterpret_cast<const unsigned char *>(smw);
    if (p.add1) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int i = tid; i < BM * cpr; i += NT) {
            const int lr = i / cpr, chn = i % cpr;
            cp16(reinterpret_cast<unsigned char *>(smw) + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16),
                 reinterpret_cast<const char *>(p.add1) + (size_t)(m0 + lr) * p.s1 * res + chn * 16, 16);
        }
        cp_wait();
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
        const float2 bb = p.bias ? __ldg(reinterpret_cast<const float2 *>(p.bias + c)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = warp * 16 + g + hh * 8;
            float v0 = acc[n][2 * hh], v1 = acc[n][2 * hh + 1];
            if (p.bias) {
                v0 += bb.x;
                v1 += bb.y;
            }
            if (p.add1) {
                const unsigned char *row = sres + lr * cpr * 16;
                const float2 f = F32 ? *reinterpret_cast<const float2 *>(row + (((2 * n + (tq >> 1)) ^ g) * 16) + (tq & 1) * 8)
                                            : __half22float2(*reinterpret_cast<const half2 *>(row + ((n ^ g) * 16) + tq * 4));
                v0 += f.x;
                v1 += f.y;
            }
            acc[n][2 * hh] = v0;
            acc[n][2 * hh + 1] = v1;
        }
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const size_t r = (size_t)(hh ? r1 : r0);
            if (F32)
                *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + r * p.so + c) = make_float2(acc[n][2 * hh], acc[n][2 * hh + 1]);
            else
                *reinterpret_cast<half2 *>(reinterpret_cast<half *>(p.out) + r * p.so + c) = __floats2half2_rn(acc[n][2 * hh], acc[n][2 * hh + 1]);
        }
    }
#else
    __trap();
#endif
}

// FlashRelay's SpatialFFN + fc2 (k_dwmm<8, false, true> on an fp16 stream, N = 128): 8 warps, two per 16-token
// row group, each warp half of the 128 output columns; A16: fp16 sums (mma .f16 accumulators).
__device__ __forceinline__ void mma16x(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
#if TFM_OK
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// A CTA: 2 image rows of 64 tokens (the halo 4 x 66 tokens, the weights once for 128 tokens), a warp per 16
// tokens and all 128 columns; 16-channel K chunks in 2 stages.
constexpr int FR_CW = 256, FR_CT = 36, FR_CB = 4, FR_CHALO = 4 * 66 * 2, FR_CM = 128 * 2, FR_CH = FR_CW + FR_CT + FR_CB + FR_CHALO + FR_CM;
template <bool A16>
__global__ void __launch_bounds__(256, 2) k_dwmm_fr(DwmmP p)
{
#if TFM_OK
    constexpr int NJ2 = 8, CW = FR_CW, CT = FR_CT, CB = FR_CB, CHALO = FR_CHALO, CH = FR_CH, NT = 256;
    extern __shared__ __align__(16) uint4 smw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int xb = p.W / 64, y0 = (int)blockIdx.x / xb * 2, x0 = (int)blockIdx.x % xb * 64;
    const int wy = y0 + (warp >> 2), wx = x0 + (warp & 3) * 16 + g;  // the warp's row; lane's first token column
    const bool rowok = wy < p.H;
    const int tbytes = p.dwc * 36, bbytes = p.dwc * 4;
    auto load = [&](int c, int st) {
        if (c < p.nh) {
            uint4 *base = smw + (size_t)st * CH;
            for (int i = tid; i < CH; i += NT) {
                if (i < CW) {
                    cp16(base + i, p.w + (size_t)c * NJ2 * 32 + i, 16);
                } else if (i < CW + CT) {
                    const int off = c * 576 + (i - CW) * 16, n = min(16, max(0, tbytes - off));
                    cp16(base + i, reinterpret_cast<const char *>(p.dwt) + (n ? off : 0), n);
                } else if (i < CW + CT + CB) {
                    const int off = c * 64 + (i - CW - CT) * 16, n = min(16, max(0, bbytes - off));
                    cp16(base + i, n ? reinterpret_cast<const char *>(p.dwb) + off : reinterpret_cast<const char *>(p.dw), n);
                } else if (i < CW + CT + CB + CHALO) {
                    const int e = i - CW - CT - CB, t = e >> 1, hf = e & 1, xx = x0 - 1 + t % 66, yy = y0 - 1 + t / 66;
                    const bool ok = yy >= 0 && yy < p.H && xx >= 0 && xx < p.W;
                    cp16(base + i, ok ? p.in + ((size_t)yy * p.W + xx) * p.sin + c * 16 + hf * 8 : p.in, ok ? 16 : 0);
                } else {
                    const int e = i - CW - CT - CB - CHALO, t = e >> 1, hf = e & 1, yy = y0 + (t >> 6);
                    const bool ok = yy < p.H;
                    cp16(base + i, ok ? p.mul + ((size_t)yy * p.W + x0 + (t & 63)) * p.smul + c * 16 + hf * 8 : p.mul, ok ? 16 : 0);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    float acc[2 * NJ2][4];
    uint32_t a16[2 * NJ2][2];
#pragma unroll
    for (int n = 0; n < 2 * NJ2; n++) {
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
        a16[n][0] = a16[n][1] = 0u;
    }
    const int ry = warp >> 2, lx = (warp & 3) * 16 + g;  // the warp's row in the CTA; lane's halo column - 1
    for (int c = 0; c < p.nh; c++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // chunk c is in for every thread, and every warp is done with chunk c - 1's stage
        load(c + 1, (c + 1) & 1);
        const uint4 *sw = smw + (size_t)(c & 1) * CH;
        const float *tw = reinterpret_cast<const float *>(sw + CW);
        const float *tb = reinterpret_cast<const float *>(sw + CW + CT);
        const half *halo = reinterpret_cast<const half *>(sw + CW + CT + CB);   // [4][66][16]
        const half *gate = reinterpret_cast<const half *>(sw + CW + CT + CB + CHALO);  // [128][16]
        // A fragment j: token lx + 8 (j & 1), channels cl, cl + 1 (cl = 2 tq + 8 (j >> 1)); a channel pair's 9
        // weights (tw tap-major: [9][16]) loaded once for both of its tokens
        uint32_t pa[4];
#pragma unroll
        for (int jc = 0; jc < 2; jc++) {
            const int cl = 2 * tq + jc * 8;
            float2 wt[9];
#pragma unroll
            for (int t = 0; t < 9; t++) wt[t] = *reinterpret_cast<const float2 *>(tw + t * 16 + cl);
            const float2 bb = *reinterpret_cast<const float2 *>(tb + cl);
#pragma unroll
            for (int jt = 0; jt < 2; jt++) {
                const int lt = lx + jt * 8;
                float a0 = bb.x, a1 = bb.y;
#pragma unroll
                for (int dx = 0; dx < 3; dx++)
#pragma unroll
                    for (int dy = 0; dy < 3; dy++) {
                        const float2 v = __half22float2(*reinterpret_cast<const half2 *>(halo + ((ry + dy) * 66 + lt + dx) * 16 + cl));
                        a0 += v.x * wt[dy * 3 + dx].x;
                        a1 += v.y * wt[dy * 3 + dx].y;
                    }
                const float2 m = __half22float2(*reinterpret_cast<const half2 *>(gate + (ry * 64 + lt) * 16 + cl));
                pa[jt + 2 * jc] = h2u(__floats2half2_rn(a0 * m.x, a1 * m.y));
            }
        }
#pragma unroll
        for (int n = 0; n < NJ2; n++) {
            const uint4 b = sw[n * 32 + lane];
            if (A16) {
                mma16x(a16[2 * n], pa, b.x, b.y);
                mma16x(a16[2 * n + 1], pa, b.z, b.w);
            } else {
                mma32(acc[2 * n], pa, b.x, b.y);
                mma32(acc[2 * n + 1], pa, b.z, b.w);
            }
        }
    }
    if (A16)
#pragma unroll
        for (int n = 0; n < 2 * NJ2; n++) {
            const float2 u = __half22float2(*reinterpret_cast<half2 *>(&a16[n][0])), v = __half22float2(*reinterpret_cast<half2 *>(&a16[n][1]));
            acc[n][0] = u.x;
            acc[n][1] = u.y;
            acc[n][2] = v.x;
            acc[n][3] = v.y;
        }
    constexpr int cpr = NJ2 * 2;  // 16-byte chunks per fp16 row
    const unsigned char *sres = reinterpret_cast<const unsigned char *>(smw);
    if (p.add1) {
        __syncthreads();  // every warp is done with the stages
        for (int i = tid; i < 128 * cpr; i += NT) {
            const int lr = i / cpr, chn = i % cpr, yy = y0 + (lr >> 6);
            if (yy < p.H)
                cp16(reinterpret_cast<unsigned char *>(smw) + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16),
                     reinterpret_cast<const char *>(p.add1) + ((size_t)yy * p.W + x0 + (lr & 63)) * p.s1 * 2 + chn * 16, 16);
        }
        cp_wait();
        __syncthreads();
    }
    if (!rowok) return;
#pragma unroll
    for (int n = 0; n < 2 * NJ2; n++) {
        const int c = n * 8 + tq * 2;
        const float2 bb = p.bias ? __ldg(reinterpret_cast<const float2 *>(p.bias + c)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = warp * 16 + g + hh * 8;
            float v0 = acc[n][2 * hh] + bb.x, v1 = acc[n][2 * hh + 1] + bb.y;
            if (p.add1) {
                const float2 f = __half22float2(*reinterpret_cast<const half2 *>(sres + lr * cpr * 16 + ((n ^ g) * 16) + tq * 4));
                v0 += f.x;
                v1 += f.y;
            }
            const size_t r = (size_t)wy * p.W + wx + hh * 8;
            *reinterpret_cast<half2 *>(reinterpret_cast<half *>(p.out) + r * p.so + c) = __floats2half2_rn(v0, v1);
        }
    }
#else
    __trap();
#endif
}

// k_dwmm_fr with 512 threads (two CTAs an SM, 64 registers): per 16-channel chunk the 16 warps first compute
// the depthwise conv of the CTA's 128 tokens into a shared A tile (a thread: a token, 4 channels), then each
// warp multiplies 16 tokens by half of the 128 output columns (32 fp32 sums instead of 64).
constexpr int FR2_AS = 24;  // A tile row stride (halfs): conflict-free ldmatrix
__global__ void __launch_bounds__(512, 2) k_dwmm_fr2(DwmmP p)
{
#if TFM_OK
    constexpr int CW = FR_CW, CT = FR_CT, CB = FR_CB, CHALO = FR_CHALO, CH = FR_CH, NT = 512;
    extern __shared__ __align__(16) uint4 smw[];
    half *sA = reinterpret_cast<half *>(smw + 2 * CH);  // [128][FR2_AS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int xb = p.W / 64, y0 = (int)blockIdx.x / xb * 2, x0 = (int)blockIdx.x % xb * 64;
    // a chunk's pieces (weights, depthwise taps and bias, the halo, the gate half) are the same 16-byte slots for
    // every chunk, at a fixed step per chunk: each thread's (at most 3) are set up once (dwc == 16 nh: no tails)
    // slots tid and tid + 512 here; tid + 1024 (gate-half rows, tid < 56) computed per chunk
    static_assert(CW + CT + CB + CHALO <= 2 * NT && CH <= 3 * NT, "the slots' regions");
    const char *ls[2];
    int lpk[2];  // the step per chunk | bytes << 16 (16, or 0: a zero fill)
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int i = tid + k * NT;
        ls[k] = reinterpret_cast<const char *>(p.in);
        lpk[k] = 0;
        if (i < CW) {
            ls[k] = reinterpret_cast<const char *>(p.w + i);
            lpk[k] = 8 * 32 * 16 | 16 << 16;
        } else if (i < CW + CT) {
            ls[k] = reinterpret_cast<const char *>(p.dwt) + (i - CW) * 16;
            lpk[k] = 576 | 16 << 16;
        } else if (i < CW + CT + CB) {
            ls[k] = reinterpret_cast<const char *>(p.dwb) + (i - CW - CT) * 16;
            lpk[k] = 64 | 16 << 16;
        } else if (i < CW + CT + CB + CHALO) {
            const int e = i - CW - CT - CB, t = e >> 1, hf = e & 1, xx = x0 - 1 + t % 66, yy = y0 - 1 + t / 66;
            if (yy >= 0 && yy < p.H && xx >= 0 && xx < p.W) {
                ls[k] = reinterpret_cast<const char *>(p.in + ((size_t)yy * p.W + xx) * p.sin + hf * 8);
                lpk[k] = 32 | 16 << 16;
            }
        } else {
            const int e = i - CW - CT - CB - CHALO, t = e >> 1, hf = e & 1, yy = y0 + (t >> 6);
            if (yy < p.H) {
                ls[k] = reinterpret_cast<const char *>(p.mul + ((size_t)yy * p.W + x0 + (t & 63)) * p.smul + hf * 8);
                lpk[k] = 32 | 16 << 16;
            }
        }
    }
    auto load = [&](int c, int st) {
        if (c < p.nh) {
            uint4 *base = smw + (size_t)st * CH + tid;
#pragma unroll
            for (int k = 0; k < 2; k++) cp16(base + k * NT, ls[k] + c * (lpk[k] & 0xffff), lpk[k] >> 16);
            if (tid + 2 * NT < CH) {
                const int e = tid + 2 * NT - (CW + CT + CB + CHALO), t = e >> 1, yy = y0 + (t >> 6);
                const bool ok = yy < p.H;
                cp16(base + 2 * NT, ok ? p.mul + ((size_t)yy * p.W + x0 + (t & 63)) * p.smul + c * 16 + (e & 1) * 8 : p.mul, ok ? 16 : 0);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
    const int tg = warp >> 1, chh = warp & 1;            // the warp's 16 tokens and 64 columns
    const int dt = tid >> 2, dq = (tid & 3) * 4, dry = dt >> 6, dlt = dt & 63;  // the thread's dwconv token, channels
    for (int c = 0; c < p.nh; c++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // chunk c is in, and every warp is done with chunk c - 1's stage and A tile
        load(c + 1, (c + 1) & 1);
        const uint4 *sw = smw + (size_t)(c & 1) * CH;
        const float *tw = reinterpret_cast<const float *>(sw + CW);
        const float *tb = reinterpret_cast<const float *>(sw + CW + CT);
        const half *halo = reinterpret_cast<const half *>(sw + CW + CT + CB);          // [4][66][16]
        const half *gate = reinterpret_cast<const half *>(sw + CW + CT + CB + CHALO);  // [128][16]
        {
            // the depthwise conv in fp32 (fp16 pairs cost 0.5-1.5 dB), then times the gate half
            float4 a = *reinterpret_cast<const float4 *>(tb + dq);
#pragma unroll
            for (int dy = 0; dy < 3; dy++)
#pragma unroll
                for (int dx = 0; dx < 3; dx++) {
                    const uint2 v = *reinterpret_cast<const uint2 *>(halo + ((dry + dy) * 66 + dlt + dx) * 16 + dq);
                    const float4 wt = *reinterpret_cast<const float4 *>(tw + (dy * 3 + dx) * 16 + dq);
                    const float2 v0 = __half22float2(u2h(v.x)), v1 = __half22float2(u2h(v.y));
                    a.x = fmaf(v0.x, wt.x, a.x);
                    a.y = fmaf(v0.y, wt.y, a.y);
                    a.z = fmaf(v1.x, wt.z, a.z);
                    a.w = fmaf(v1.y, wt.w, a.w);
                }
            const uint2 m = *reinterpret_cast<const uint2 *>(gate + dt * 16 + dq);
            const float2 m0 = __half22float2(u2h(m.x)), m1 = __half22float2(u2h(m.y));
            *reinterpret_cast<uint2 *>(sA + dt * FR2_AS + dq) = make_uint2(h2u(__floats2half2_rn(a.x * m0.x, a.y * m0.y)), h2u(__floats2half2_rn(a.z * m1.x, a.w * m1.y)));
        }
        __syncthreads();
        uint32_t pa[4];
        ldsm_x4(pa, sA + (tg * 16 + (lane & 15)) * FR2_AS + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint4 b = sw[(chh * 4 + n) * 32 + lane];
            mma32(acc[2 * n], pa, b.x, b.y);
            mma32(acc[2 * n + 1], pa, b.z, b.w);
        }
    }
    // the output tile [128][128] fp16 in shared memory (16-byte chunks swizzled by row), the residual read from and
    // the sums written to the same places, then stored in whole 16-byte chunks
    constexpr int cpr = 16;  // 16-byte chunks per fp16 row of 128 columns
    unsigned char *sres = reinterpret_cast<unsigned char *>(smw);
    __syncthreads();  // every warp is done with the stages
    if (p.add1) {
        for (int i = tid; i < 128 * cpr; i += NT) {
            const int lr = i / cpr, chn = i % cpr, yy = y0 + (lr >> 6);
            if (yy < p.H)
                cp16(sres + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16),
                     reinterpret_cast<const char *>(p.add1) + ((size_t)yy * p.W + x0 + (lr & 63)) * p.s1 * 2 + chn * 16, 16);
        }
        cp_wait();
        __syncthreads();
    }
#pragma unroll
    for (int nn = 0; nn < 8; nn++) {
        const int N = chh * 8 + nn, c = N * 8 + tq * 2;
        const float2 bb = p.bias ? __ldg(reinterpret_cast<const float2 *>(p.bias + c)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = tg * 16 + g + hh * 8;
            half2 *e = reinterpret_cast<half2 *>(sres + lr * cpr * 16 + ((N ^ g) * 16) + tq * 4);
            float v0 = acc[nn][2 * hh] + bb.x, v1 = acc[nn][2 * hh + 1] + bb.y;
            if (p.add1) {
                const float2 f = __half22float2(*e);
                v0 += f.x;
                v1 += f.y;
            }
            *e = __floats2half2_rn(v0, v1);
        }
    }
    __syncthreads();
    for (int i = tid; i < 128 * cpr; i += NT) {
        const int lr = i / cpr, chn = i % cpr, yy = y0 + (lr >> 6);
        if (yy < p.H)
            *reinterpret_cast<uint4 *>(reinterpret_cast<half *>(p.out) + ((size_t)yy * p.W + x0 + (lr & 63)) * p.so + chn * 8) =
                *reinterpret_cast<const uint4 *>(sres + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16));
    }
#else
    __trap();
#endif
}


// k_dwmm_fr2 on a tile of TH rows by 128 / TH columns (less halo than 2 x 64): the gate rows in the two slots too
// k_dwmm_fr with 512 threads (two CTAs an SM, 64 registers): per 16-channel chunk the 16 warps first compute
// the depthwise conv of the CTA's 128 tokens into a shared A tile (a thread: a token, 4 channels), then each
// warp multiplies 16 tokens by half of the 128 output columns (32 fp32 sums instead of 64).
template <int TH>
__global__ void __launch_bounds__(512, 2) k_dwmm_fr4(DwmmP p)
{
#if TFM_OK
    constexpr int TW = 128 / TH, CW = FR_CW, CT = FR_CT, CB = FR_CB, CHALO = (TH + 2) * (TW + 2) * 2, CM = FR_CM, CH = CW + CT + CB + CHALO + CM, NT = 512;
    extern __shared__ __align__(16) uint4 smw[];
    half *sA = reinterpret_cast<half *>(smw + 2 * CH);  // [128][FR2_AS]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int xb = p.W / TW, y0 = (int)blockIdx.x / xb * TH, x0 = (int)blockIdx.x % xb * TW;
    // a chunk's pieces (weights, depthwise taps and bias, the halo, the gate half) are the same 16-byte slots for
    // every chunk, at a fixed step per chunk: each thread's (at most 3) are set up once (dwc == 16 nh: no tails)
    // slots tid and tid + 512 here; tid + 1024 (gate-half rows, tid < 56) computed per chunk
    static_assert(CH <= 2 * NT, "the slots' regions");
    const char *ls[2];
    int lpk[2];  // the step per chunk | bytes << 16 (16, or 0: a zero fill)
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const int i = tid + k * NT;
        ls[k] = reinterpret_cast<const char *>(p.in);
        lpk[k] = 0;
        if (i < CW) {
            ls[k] = reinterpret_cast<const char *>(p.w + i);
            lpk[k] = 8 * 32 * 16 | 16 << 16;
        } else if (i < CW + CT) {
            ls[k] = reinterpret_cast<const char *>(p.dwt) + (i - CW) * 16;
            lpk[k] = 576 | 16 << 16;
        } else if (i < CW + CT + CB) {
            ls[k] = reinterpret_cast<const char *>(p.dwb) + (i - CW - CT) * 16;
            lpk[k] = 64 | 16 << 16;
        } else if (i < CW + CT + CB + CHALO) {
            const int e = i - CW - CT - CB, t = e >> 1, hf = e & 1, xx = x0 - 1 + t % (TW + 2), yy = y0 - 1 + t / (TW + 2);
            if (yy >= 0 && yy < p.H && xx >= 0 && xx < p.W) {
                ls[k] = reinterpret_cast<const char *>(p.in + ((size_t)yy * p.W + xx) * p.sin + hf * 8);
                lpk[k] = 32 | 16 << 16;
            }
        } else if (i < CH) {
            const int e = i - CW - CT - CB - CHALO, t = e >> 1, hf = e & 1, yy = y0 + t / TW;
            if (yy < p.H) {
                ls[k] = reinterpret_cast<const char *>(p.mul + ((size_t)yy * p.W + x0 + t % TW) * p.smul + hf * 8);
                lpk[k] = 32 | 16 << 16;
            }
        }
    }
    auto load = [&](int c, int st) {
        if (c < p.nh) {
            uint4 *base = smw + (size_t)st * CH + tid;
#pragma unroll
            for (int k = 0; k < 2; k++)
                if (tid + k * NT < CH) cp16(base + k * NT, ls[k] + c * (lpk[k] & 0xffff), lpk[k] >> 16);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
    const int tg = warp >> 1, chh = warp & 1;            // the warp's 16 tokens and 64 columns
    const int dt = tid >> 2, dq = (tid & 3) * 4, dry = dt / TW, dlt = dt % TW;  // the thread's dwconv token, channels
    for (int c = 0; c < p.nh; c++) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();  // chunk c is in, and every warp is done with chunk c - 1's stage and A tile
        load(c + 1, (c + 1) & 1);
        const uint4 *sw = smw + (size_t)(c & 1) * CH;
        const float *tw = reinterpret_cast<const float *>(sw + CW);
        const float *tb = reinterpret_cast<const float *>(sw + CW + CT);
        const half *halo = reinterpret_cast<const half *>(sw + CW + CT + CB);          // [TH + 2][TW + 2][16]
        const half *gate = reinterpret_cast<const half *>(sw + CW + CT + CB + CHALO);  // [128][16]
        {
            // the depthwise conv in fp32 (fp16 pairs cost 0.5-1.5 dB), then times the gate half
            float4 a = *reinterpret_cast<const float4 *>(tb + dq);
#pragma unroll
            for (int dy = 0; dy < 3; dy++)
#pragma unroll
                for (int dx = 0; dx < 3; dx++) {
                    const uint2 v = *reinterpret_cast<const uint2 *>(halo + ((dry + dy) * (TW + 2) + dlt + dx) * 16 + dq);
                    const float4 wt = *reinterpret_cast<const float4 *>(tw + (dy * 3 + dx) * 16 + dq);
                    const float2 v0 = __half22float2(u2h(v.x)), v1 = __half22float2(u2h(v.y));
                    a.x = fmaf(v0.x, wt.x, a.x);
                    a.y = fmaf(v0.y, wt.y, a.y);
                    a.z = fmaf(v1.x, wt.z, a.z);
                    a.w = fmaf(v1.y, wt.w, a.w);
                }
            const uint2 m = *reinterpret_cast<const uint2 *>(gate + dt * 16 + dq);
            const float2 m0 = __half22float2(u2h(m.x)), m1 = __half22float2(u2h(m.y));
            *reinterpret_cast<uint2 *>(sA + dt * FR2_AS + dq) = make_uint2(h2u(__floats2half2_rn(a.x * m0.x, a.y * m0.y)), h2u(__floats2half2_rn(a.z * m1.x, a.w * m1.y)));
        }
        __syncthreads();
        uint32_t pa[4];
        ldsm_x4(pa, sA + (tg * 16 + (lane & 15)) * FR2_AS + (lane >> 4) * 8);
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const uint4 b = sw[(chh * 4 + n) * 32 + lane];
            mma32(acc[2 * n], pa, b.x, b.y);
            mma32(acc[2 * n + 1], pa, b.z, b.w);
        }
    }
    // the output tile [128][128] fp16 in shared memory (16-byte chunks swizzled by row), the residual read from and
    // the sums written to the same places, then stored in whole 16-byte chunks
    constexpr int cpr = 16;  // 16-byte chunks per fp16 row of 128 columns
    unsigned char *sres = reinterpret_cast<unsigned char *>(smw);
    __syncthreads();  // every warp is done with the stages
    if (p.add1) {
        for (int i = tid; i < 128 * cpr; i += NT) {
            const int lr = i / cpr, chn = i % cpr, yy = y0 + lr / TW;
            if (yy < p.H)
                cp16(sres + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16),
                     reinterpret_cast<const char *>(p.add1) + ((size_t)yy * p.W + x0 + lr % TW) * p.s1 * 2 + chn * 16, 16);
        }
        cp_wait();
        __syncthreads();
    }
#pragma unroll
    for (int nn = 0; nn < 8; nn++) {
        const int N = chh * 8 + nn, c = N * 8 + tq * 2;
        const float2 bb = p.bias ? __ldg(reinterpret_cast<const float2 *>(p.bias + c)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = tg * 16 + g + hh * 8;
            half2 *e = reinterpret_cast<half2 *>(sres + lr * cpr * 16 + ((N ^ g) * 16) + tq * 4);
            float v0 = acc[nn][2 * hh] + bb.x, v1 = acc[nn][2 * hh + 1] + bb.y;
            if (p.add1) {
                const float2 f = __half22float2(*e);
                v0 += f.x;
                v1 += f.y;
            }
            *e = __floats2half2_rn(v0, v1);
        }
    }
    __syncthreads();
    for (int i = tid; i < 128 * cpr; i += NT) {
        const int lr = i / cpr, chn = i % cpr, yy = y0 + lr / TW;
        if (yy < p.H)
            *reinterpret_cast<uint4 *>(reinterpret_cast<half *>(p.out) + ((size_t)yy * p.W + x0 + lr % TW) * p.so + chn * 8) =
                *reinterpret_cast<const uint4 *>(sres + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16));
    }
#else
    __trap();
#endif
}


// k_dwmm with its input LayerNorm'd per token as it is read (ln.st's statistics, rounded to fp16 as a stored
// LayerNorm would be), zero outside the map and past ln.c channels. A kernel of its own, with its parameters
// apart (more code or fields in k_dwmm change how every one of them compiles).
template <int NJ2, bool F32, bool GATE, bool PF = true>
__global__ void __launch_bounds__(128) k_dwmm_ln(DwmmP p, DwmmLn ln)
{
#if TFM_OK
    using S = DwmmSmem<NJ2>;
    constexpr int CW = S::cw, CT = S::ct, CB = GATE ? S::cb : 0, CHALO = S::chalo, CH = CW + CT + CB + CHALO + (GATE ? S::cm : 0), NT = 128, BM = 64;
    extern __shared__ __align__(16) uint4 smw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int m0 = (int)blockIdx.x * BM, y0 = m0 / p.W, x0 = m0 % p.W;
    const int r0 = m0 + warp * 16 + g, r1 = r0 + 8;
    const int tbytes = p.dwc * 36, bbytes = p.dwc * 4;  // the tap weights' and biases' bytes
    constexpr int nload = CH;
    auto load = [&](int c, int st) {
        if (c < p.nh) {
            uint4 *base = smw + (size_t)st * CH;
            for (int i = tid; i < nload; i += NT) {
                if (i < CW) {
                    cp16(base + i, p.w + (size_t)c * NJ2 * 32 + i, 16);
                } else if (i < CW + CT) {
                    const int off = c * 576 + (i - CW) * 16, n = min(16, max(0, tbytes - off));
                    cp16(base + i, reinterpret_cast<const char *>(p.dw) + (n ? off : 0), n);
                } else if (i < CW + CT + CB) {
                    const int off = c * 64 + (i - CW - CT) * 16, n = GATE ? min(16, max(0, bbytes - off)) : 0;
                    cp16(base + i, n ? reinterpret_cast<const char *>(p.dwb) + off : reinterpret_cast<const char *>(p.dw), n);
                } else if (i < CW + CT + CB + CHALO) {
                    const int e = i - CW - CT - CB, t = e >> 1, hf = e & 1, dy = t / 66, xx = x0 - 1 + t % 66, yy = y0 - 1 + dy;
                    const bool ok = yy >= 0 && yy < p.H && xx >= 0 && xx < p.W;
                    cp16(base + i, ok ? p.in + ((size_t)yy * p.W + xx) * p.sin + c * 16 + hf * 8 : p.in, ok ? 16 : 0);
                } else {
                    const int e = i - CW - CT - CB - CHALO, t = e >> 1, hf = e & 1;
                    cp16(base + i, p.mul + (size_t)(m0 + t) * p.smul + c * 16 + hf * 8, 16);
                }
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load(0, 0);
    load(1, 1);
    // LN: the halo tokens' mean, 1 / std and 1 (0 outside the map, where the stored LayerNorm is zero padding)
    {
        float *lst = reinterpret_cast<float *>(smw + 3 * CH);  // [3][66] x {mean, rs, in}
        for (int t = tid; t < 3 * 66; t += NT) {
            const int yy = y0 - 1 + t / 66, xx = x0 - 1 + t % 66;
            const bool ok = yy >= 0 && yy < p.H && xx >= 0 && xx < p.W;
            const float2 st = ok ? *reinterpret_cast<const float2 *>(ln.st + ((size_t)yy * p.W + xx) * 2) : make_float2(0.f, 0.f);
            lst[3 * t] = st.x;
            lst[3 * t + 1] = st.y;
            lst[3 * t + 2] = ok ? 1.f : 0.f;
        }
    }
    constexpr int res = F32 ? 4 : 2;
    if (p.add1 && PF)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
            for (int l = tq; l * 128 < NJ2 * 16 * res; l += 4)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const char *>(p.add1) + (size_t)(hh ? r1 : r0) * p.s1 * res + l * 128));
    float acc[NJ2 * 2][4];
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
    for (int c = 0; c < p.nh; c++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");  // chunk c is in (c + 1 may still be landing)
        __syncthreads();  // ... for every thread; and every warp is done with chunk c - 1's stage
        load(c + 2, (c + 2) % 3);
        const uint4 *sw = smw + (size_t)(c % 3) * CH;
        const float *tw = reinterpret_cast<const float *>(sw + CW);                    // [16][9]
        const float *tb = reinterpret_cast<const float *>(sw + CW + CT);               // [16]
        const half *halo = reinterpret_cast<const half *>(sw + CW + CT + CB);          // [3][66][16]
        const half *gate = reinterpret_cast<const half *>(sw + CW + CT + CB + CHALO);  // [64][16]
        uint32_t pa[4];  // pa[j]: token (j & 1 ? r1 : r0), channels 2tq + (j >> 1) * 8, +1 of the chunk
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int lt = warp * 16 + g + (j & 1) * 8, cl = 2 * tq + (j >> 1) * 8;
            float a0 = 0.f, a1 = 0.f;
            float2 lg = make_float2(0.f, 0.f), lb = make_float2(0.f, 0.f);
            const int ch = c * 16 + cl;  // lnc even: both channels or neither
            if (ch < ln.c) {
                lg = __ldg(reinterpret_cast<const float2 *>(ln.g + ch));
                lb = __ldg(reinterpret_cast<const float2 *>(ln.b + ch));
            }
#pragma unroll
            for (int dx = 0; dx < 3; dx++)
#pragma unroll
                for (int dy = 0; dy < 3; dy++) {
                    float2 v = __half22float2(*reinterpret_cast<const half2 *>(halo + (dy * 66 + lt + dx) * 16 + cl));
                    {
                        const float *st = reinterpret_cast<const float *>(smw + 3 * CH) + 3 * (dy * 66 + lt + dx);
                        v = __half22float2(__floats2half2_rn((v.x - st[0]) * st[1] * lg.x + lb.x * st[2], (v.y - st[0]) * st[1] * lg.y + lb.y * st[2]));
                    }
                    a0 += v.x * tw[cl * 9 + dy * 3 + dx];
                    a1 += v.y * tw[(cl + 1) * 9 + dy * 3 + dx];
                }
            if (GATE) {
                a0 += tb[cl];
                a1 += tb[cl + 1];
            }
            if (GATE) {
                const float2 m = __half22float2(*reinterpret_cast<const half2 *>(gate + lt * 16 + cl));
                a0 *= m.x;
                a1 *= m.y;
            }
            pa[j] = h2u(__floats2half2_rn(a0, a1));
        }
#pragma unroll
        for (int n = 0; n < NJ2; n++) {
            const uint4 b = sw[n * 32 + lane];
            mma32(acc[2 * n], pa, b.x, b.y);
            mma32(acc[2 * n + 1], pa, b.z, b.w);
        }
    }
    // the residual tile through shared memory, 16-byte chunks swizzled by row, then the epilogue
    constexpr int cpr = NJ2 * res;  // 16-byte chunks per row: 24 (fp16) or 48 (fp32)
    const unsigned char *sres = reinterpret_cast<const unsigned char *>(smw);
    if (p.add1) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();
        for (int i = tid; i < BM * cpr; i += NT) {
            const int lr = i / cpr, chn = i % cpr;
            cp16(reinterpret_cast<unsigned char *>(smw) + lr * cpr * 16 + ((chn ^ (lr & 7)) * 16),
                 reinterpret_cast<const char *>(p.add1) + (size_t)(m0 + lr) * p.s1 * res + chn * 16, 16);
        }
        cp_wait();
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
        const float2 bb = p.bias ? __ldg(reinterpret_cast<const float2 *>(p.bias + c)) : make_float2(0.f, 0.f);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = warp * 16 + g + hh * 8;
            float v0 = acc[n][2 * hh], v1 = acc[n][2 * hh + 1];
            if (p.bias) {
                v0 += bb.x;
                v1 += bb.y;
            }
            if (p.add1) {
                const unsigned char *row = sres + lr * cpr * 16;
                const float2 f = F32 ? *reinterpret_cast<const float2 *>(row + (((2 * n + (tq >> 1)) ^ g) * 16) + (tq & 1) * 8)
                                            : __half22float2(*reinterpret_cast<const half2 *>(row + ((n ^ g) * 16) + tq * 4));
                v0 += f.x;
                v1 += f.y;
            }
            acc[n][2 * hh] = v0;
            acc[n][2 * hh + 1] = v1;
        }
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const size_t r = (size_t)(hh ? r1 : r0);
            if (F32)
                *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + r * p.so + c) = make_float2(acc[n][2 * hh], acc[n][2 * hh + 1]);
            else
                *reinterpret_cast<half2 *>(reinterpret_cast<half *>(p.out) + r * p.so + c) = __floats2half2_rn(acc[n][2 * hh], acc[n][2 * hh + 1]);
        }
    }
#else
    __trap();
#endif
}

// Whether the GEMM / MLP / depthwise-GEMM kernels prefetch their rows into L2 ahead of use (they only
// pay where L2 holds them until then: large_l2()). AJI_NATIVE_L2PREFETCH=0 / 1 overrides.
static int l2_prefetch()
{
    static const int env = [] {
        const char *v = std::getenv("AJI_NATIVE_L2PREFETCH");
        return v && *v ? std::atoi(v) : -1;
    }();
    if (env >= 0) return env ? 1 : 0;
    // RTX 5090: HAT-L proj 40.6 -> 34.8 ms per 512 tile with them, 4090 HAT-L -8%; RTX A5000: HAT-L and
    // DAT-2 ~3% slower with them
    return large_l2() ? 1 : 0;
}

template <int NJ2, bool F32, bool GATE, bool LN = false>
cudaError_t launch_dwmm(const DwmmP &p, cudaStream_t s, const DwmmLn &ln = DwmmLn{})
{
    using S = DwmmSmem<NJ2>;
    constexpr int stages = 3 * (S::cw + S::ct + S::chalo + (GATE ? S::cb + S::cm : 0)) * 16, res = 64 * NJ2 * 16 * (F32 ? 4 : 2);
    constexpr int sm = (stages + (LN ? 3 * 66 * 3 * 4 : 0)) > res ? stages + (LN ? 3 * 66 * 3 * 4 : 0) : res;
    const bool pf = l2_prefetch();
    auto k1 = [] {
        if constexpr (LN) return k_dwmm_ln<NJ2, F32, GATE, true>;
        else return k_dwmm<NJ2, F32, GATE, true>;
    }();
    auto k0 = [] {
        if constexpr (LN) return k_dwmm_ln<NJ2, F32, GATE, false>;
        else return k_dwmm<NJ2, F32, GATE, false>;
    }();
    static const cudaError_t attr = cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    static const cudaError_t attr0 = cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if ((pf ? attr : attr0) != cudaSuccess) return pf ? attr : attr0;
    if constexpr (LN) {
        if (pf) k1<<<(unsigned)(p.M / 64), 128, sm, s>>>(p, ln);
        else k0<<<(unsigned)(p.M / 64), 128, sm, s>>>(p, ln);
    } else {
        if (pf) k1<<<(unsigned)(p.M / 64), 128, sm, s>>>(p);
        else k0<<<(unsigned)(p.M / 64), 128, sm, s>>>(p);
    }
    return cudaGetLastError();
}

// ---- fused MLP: out = epi(act(A W1 + b1) W2 + b2), the hidden kept on chip (flash-attention style).
// A warp owns 16 rows: their A fragments stay in registers for the whole K, and the fc2 accumulators
// (16 x N2) too. Per 16-column hidden chunk: fc1 into a 16x16 fragment, bias and GELU, rounded to fp16
// and reused in registers as fc2's A fragment (as P in attention). The weight slices of each chunk (W1:
// its 16 columns over K, W2: its 16 rows over N2) go through shared memory, two chunks per stage, two
// stages, shared by the CTA's warps. Same accumulation order and roundings as k_gemm fc1 then fc2.
struct MlpP {
    const void *a;  // fp16, or with LN the fp32 stream (normalised over its first k channels on load)
    int sa, M, k;   // k: A's real columns (zeros from k on)
    const uint4 *w1, *w2;
    const float *b1, *b2;
    int nh;  // hidden 16-column chunks (W1's Npad / 16 = W2's Kpad / 16)
    half *out;
    int so, out_f32;
    const half *add1;
    int s1, add1_f32;
    const float *lg, *lb;  // LN: gamma, beta [k]
    float eps;
    half *lo;              // or null: the LayerNorm (over the first n2 channels) of the output rows, fp16
    int slo, n2;
    const float *log_, *lob;
    float loeps;
};

template <int KC1, int NJ2>
struct MlpSmem {
    static constexpr int chunk = (KC1 + NJ2) * 32;  // uint4 per hidden chunk: W1 slice, then W2 slice
    static constexpr int bytes = 4 * chunk * 16;    // two stages of two chunks
};

template <int KC1, int NJ2, int NW, bool LN, bool PF = true>
__global__ void __launch_bounds__(NW * 32, 8 / NW) k_mlp(MlpP p)
{
#if TFM_OK
    constexpr int CH = MlpSmem<KC1, NJ2>::chunk, NT = NW * 32, BM = 16 * NW;
    static_assert(CH % NT == 0, "a chunk's weights split evenly over the threads");
    extern __shared__ __align__(16) uint4 smw[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int npair = (p.nh + 1) / 2, r0 = (int)blockIdx.x * BM + warp * 16 + g, r1 = r0 + 8;
    // the weights of hidden chunks c0, c0 + 1 into stage st (slice row sl = 32 uint4: W1 rows, then W2's)
    auto load_pair = [&](int c0, int st) {
#pragma unroll
        for (int k = 0; k < 2 * CH / NT; k++) {
            const int c = c0 + k / (CH / NT), sl = warp + (k % (CH / NT)) * NW;
            if (c < p.nh) {
                const uint4 *src = sl < KC1 ? p.w1 + ((size_t)sl * p.nh + c) * 32 + lane : p.w2 + ((size_t)c * NJ2 + (sl - KC1)) * 32 + lane;
                cp16(smw + (size_t)st * 2 * CH + k * NT + tid, src, 16);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    load_pair(0, 0);
    // this thread's two rows of A and of the residual into L2 first: the A fragment loads below then
    // wait less, and the epilogue's residual reads (after the whole K) don't wait on DRAM
    {
        const int res = p.add1_f32 ? 4 : 2;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int r = hh ? r1 : r0;
            if (r >= p.M || !PF) continue;
            const char *ra = reinterpret_cast<const char *>(p.a) + (size_t)r * p.sa * (LN ? 4 : 2);
            for (int l = tq; l * 128 < KC1 * 16 * (LN ? 4 : 2); l += 4) asm volatile("prefetch.global.L2 [%0];" ::"l"(ra + l * 128));
            if (!p.add1) continue;
            const char *rr = reinterpret_cast<const char *>(p.add1) + (size_t)r * p.s1 * res;
            for (int l = tq; l * 128 < NJ2 * 16 * res; l += 4) asm volatile("prefetch.global.L2 [%0];" ::"l"(rr + l * 128));
        }
    }
    // A fragments: a0 (r0, 2tq), a1 (r1, 2tq), a2 (r0, 2tq + 8), a3 (r1, 2tq + 8) per k16 chunk
    uint32_t a[KC1][4];
    if constexpr (LN) {
        // LayerNorm of the fp32 rows straight into the fragments: a row's channels are spread over
        // the 4 lanes of its quad (lanes 4g..4g+3), so the sums take two shuffles (as tlayernorm2's maths)
        float2 x[KC1][4];
        float s[2] = {0.f, 0.f}, q[2] = {0.f, 0.f};
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = (j & 1) ? r1 : r0, c = kc * 16 + 2 * tq + (j >> 1) * 8;
                x[kc][j] = r < p.M && c < p.k ? *reinterpret_cast<const float2 *>(reinterpret_cast<const float *>(p.a) + (size_t)r * p.sa + c)
                                              : make_float2(0.f, 0.f);
                s[j & 1] += x[kc][j].x + x[kc][j].y;
            }
        float mean[2], rs[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1);
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
            mean[i] = s[i] / p.k;
        }
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++)
                if (kc * 16 + 2 * tq + (j >> 1) * 8 < p.k) {
                    const float dx = x[kc][j].x - mean[j & 1], dy = x[kc][j].y - mean[j & 1];
                    q[j & 1] += dx * dx + dy * dy;
                }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 1);
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 2);
            rs[i] = rsqrtf(q[i] / p.k + p.eps);
        }
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c = kc * 16 + 2 * tq + (j >> 1) * 8, i = j & 1;
                half2 v = __float2half2_rn(0.f);
                if (c < p.k) {
                    const float2 gm = __ldg(reinterpret_cast<const float2 *>(p.lg + c)), bt = __ldg(reinterpret_cast<const float2 *>(p.lb + c));
                    v = __floats2half2_rn((x[kc][j].x - mean[i]) * rs[i] * gm.x + bt.x, (x[kc][j].y - mean[i]) * rs[i] * gm.y + bt.y);
                }
                a[kc][j] = h2u(v);
            }
    } else {
#pragma unroll
        for (int kc = 0; kc < KC1; kc++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int r = (j & 1) ? r1 : r0, c = kc * 16 + 2 * tq + (j >> 1) * 8;
                half2 v = __float2half2_rn(0.f);
                if (r < p.M && c < p.k) v = *reinterpret_cast<const half2 *>(reinterpret_cast<const half *>(p.a) + (size_t)r * p.sa + c);
                a[kc][j] = h2u(v);
            }
    }
    float acc[NJ2 * 2][4];
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++)
#pragma unroll
        for (int e = 0; e < 4; e++) acc[n][e] = 0.f;
    for (int pp = 0; pp < npair; pp++) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncthreads();  // this pair's weights are in; every warp is done with the other stage
        if (pp + 1 < npair) load_pair(2 * pp + 2, (pp + 1) & 1);
        const uint4 *sw = smw + (size_t)(pp & 1) * 2 * CH;
        const bool two = 2 * pp + 1 < p.nh;
        float h[2][2][4];
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e = 0; e < 4; e++) h[c][n][e] = 0.f;
#pragma unroll
        for (int kc = 0; kc < KC1; kc++) {
            const uint4 b0 = sw[kc * 32 + lane];
            mma32(h[0][0], a[kc], b0.x, b0.y);
            mma32(h[0][1], a[kc], b0.z, b0.w);
            if (two) {
                const uint4 b1 = sw[CH + kc * 32 + lane];
                mma32(h[1][0], a[kc], b1.x, b1.y);
                mma32(h[1][1], a[kc], b1.z, b1.w);
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++) {
            if (c && !two) break;
            const int col = (2 * pp + c) * 16 + 2 * tq;
            const float2 b01 = __ldg(reinterpret_cast<const float2 *>(p.b1 + col)), b89 = __ldg(reinterpret_cast<const float2 *>(p.b1 + col + 8));
            const float bb[4] = {b01.x, b01.y, b89.x, b89.y};
            uint32_t pa[4];  // C fragment -> A fragment: pa[2n + hh] = (row g + 8hh, columns 8n + 2tq, +1)
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int hh = 0; hh < 2; hh++)
                    pa[n * 2 + hh] = h2u(__floats2half2_rn(gelu(h[c][n][2 * hh] + bb[2 * n]), gelu(h[c][n][2 * hh + 1] + bb[2 * n + 1])));
            const uint4 *s2 = sw + c * CH + KC1 * 32;
#pragma unroll
            for (int n = 0; n < NJ2; n++) {
                const uint4 b = s2[n * 32 + lane];
                mma32(acc[2 * n], pa, b.x, b.y);
                mma32(acc[2 * n + 1], pa, b.z, b.w);
            }
        }
    }
    // The residual tile goes through shared memory (the weight stages are free now): one batch of
    // copies, all in flight at once, where register loads would wait one by one (the registers are
    // all taken, and out is usually add1 itself, so they couldn't pass the stores either). 16-byte
    // chunks XOR-swizzled by row so a warp's reads hit every bank once per wavefront.
    const int es = p.add1_f32 ? 4 : 2, cpr = NJ2 * es;  // chunks per row: 48 (fp32) or 24 (fp16)
    const unsigned char *sres = reinterpret_cast<const unsigned char *>(smw);
    if (p.add1) {
        __syncthreads();  // every warp is done with the weights
        for (int i = tid; i < BM * cpr; i += NT) {
            const int lr = i / cpr, ch = i % cpr, r = (int)blockIdx.x * BM + lr;
            const char *src = reinterpret_cast<const char *>(p.add1) + ((size_t)r * p.s1 * es + ch * 16);
            cp16(reinterpret_cast<unsigned char *>(smw) + lr * cpr * 16 + ((ch ^ (lr & 7)) * 16), r < p.M ? src : reinterpret_cast<const char *>(p.add1),
                 r < p.M ? 16 : 0);
        }
        cp_wait();
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
        const float2 bb = __ldg(reinterpret_cast<const float2 *>(p.b2 + c));
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int lr = warp * 16 + g + hh * 8;  // lr & 7 = g
            float v0 = acc[n][2 * hh] + bb.x, v1 = acc[n][2 * hh + 1] + bb.y;
            if (p.add1) {
                const unsigned char *row = sres + lr * cpr * 16;
                const float2 f = p.add1_f32 ? *reinterpret_cast<const float2 *>(row + (((2 * n + (tq >> 1)) ^ g) * 16) + (tq & 1) * 8)
                                            : __half22float2(*reinterpret_cast<const half2 *>(row + ((n ^ g) * 16) + tq * 4));
                v0 += f.x;
                v1 += f.y;
            }
            acc[n][2 * hh] = v0;
            acc[n][2 * hh + 1] = v1;
        }
    }
    if (p.lo) {
        // the next LayerNorm of the rows just made (as tlayernorm2 on the output; zeros past n2)
        float s[2] = {0.f, 0.f}, q[2] = {0.f, 0.f}, mean[2], rs[2];
#pragma unroll
        for (int n = 0; n < NJ2 * 2; n++)
            if (n * 8 + tq * 2 < p.n2)
#pragma unroll
                for (int hh = 0; hh < 2; hh++) s[hh] += acc[n][2 * hh] + acc[n][2 * hh + 1];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 1);
            s[i] += __shfl_xor_sync(0xffffffffu, s[i], 2);
            mean[i] = s[i] / p.n2;
        }
#pragma unroll
        for (int n = 0; n < NJ2 * 2; n++)
            if (n * 8 + tq * 2 < p.n2)
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const float d0 = acc[n][2 * hh] - mean[hh], d1 = acc[n][2 * hh + 1] - mean[hh];
                    q[hh] += d0 * d0 + d1 * d1;
                }
#pragma unroll
        for (int i = 0; i < 2; i++) {
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 1);
            q[i] += __shfl_xor_sync(0xffffffffu, q[i], 2);
            rs[i] = rsqrtf(q[i] / p.n2 + p.loeps);
        }
#pragma unroll
        for (int n = 0; n < NJ2 * 2; n++) {
            const int c = n * 8 + tq * 2;
            float2 gm = make_float2(0.f, 0.f), bt = gm;
            if (c < p.n2) {
                gm = __ldg(reinterpret_cast<const float2 *>(p.log_ + c));
                bt = __ldg(reinterpret_cast<const float2 *>(p.lob + c));
            }
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                const int r = hh ? r1 : r0;
                if (r >= p.M) continue;
                *reinterpret_cast<half2 *>(p.lo + (size_t)r * p.slo + c) =
                    __floats2half2_rn((acc[n][2 * hh] - mean[hh]) * rs[hh] * gm.x + bt.x, (acc[n][2 * hh + 1] - mean[hh]) * rs[hh] * gm.y + bt.y);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < NJ2 * 2; n++) {
        const int c = n * 8 + tq * 2;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int r = hh ? r1 : r0;
            if (r >= p.M) continue;
            if (p.out_f32)
                *reinterpret_cast<float2 *>(reinterpret_cast<float *>(p.out) + (size_t)r * p.so + c) = make_float2(acc[n][2 * hh], acc[n][2 * hh + 1]);
            else
                *reinterpret_cast<half2 *>(p.out + (size_t)r * p.so + c) = __floats2half2_rn(acc[n][2 * hh], acc[n][2 * hh + 1]);
        }
    }
#else
    __trap();
#endif
}

template <int KC1, int NJ2, int NW, bool LN>
cudaError_t launch_mlp(const MlpP &p, cudaStream_t s)
{
    constexpr int sm = MlpSmem<KC1, NJ2>::bytes;
    const bool pf = l2_prefetch();
    static const cudaError_t attr = cudaFuncSetAttribute(k_mlp<KC1, NJ2, NW, LN, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    static const cudaError_t attr0 = cudaFuncSetAttribute(k_mlp<KC1, NJ2, NW, LN, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    if ((pf ? attr : attr0) != cudaSuccess) return pf ? attr : attr0;
    const unsigned grid = (unsigned)((p.M + 16 * NW - 1) / (16 * NW));
    if (pf) k_mlp<KC1, NJ2, NW, LN, true><<<grid, NW * 32, sm, s>>>(p);
    else k_mlp<KC1, NJ2, NW, LN, false><<<grid, NW * 32, sm, s>>>(p);
    return cudaGetLastError();
}

// pack.h's layout: per (k16 chunk kc, n16 chunk j, lane) one uint4 = {b0, b1} of n-tile 2j, then of
// 2j + 1; b0 = {B[2t][g], B[2t+1][g]}, b1 = {B[2t+8][g], B[2t+9][g]}, lane = g*4 + t.
__global__ void k_pack(const float *w, int K, int N, int Kpad, int Npad, half *frag)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)Kpad * Npad) return;
    const int k = (int)(i / Npad), n = (int)(i % Npad);
    const float v = k < K && n < N ? w[(size_t)k * N + n] : 0.f;
    const int kc = k / 16, r = k % 16, nt = n / 8, g = n % 8, j = nt / 2, sub = nt % 2;
    const int hi = r >= 8, rr = r % 8, t = rr / 2, lo = rr % 2, lane = g * 4 + t;
    const size_t word = (((size_t)kc * (Npad / 16) + j) * 32 + lane) * 4 + sub * 2 + hi;
    frag[word * 2 + lo] = __float2half(v);
}

}  // namespace

cudaError_t tmat_alloc(TMat &m, int K, int N, const float *bias_dev)
{
    m = TMat{};
    m.K = K;
    m.N = N;
    m.Kpad = (K + 15) / 16 * 16;
    m.Npad = (N + 15) / 16 * 16;
    cudaError_t e = model_malloc(&m.frag, (size_t)m.Kpad * m.Npad * 2, AllocationKind::Activation);
    if (e == cudaSuccess) e = cudaMemset(m.frag, 0, (size_t)m.Kpad * m.Npad * 2);
    if (e == cudaSuccess && bias_dev) {
        e = model_malloc(&m.bias, (size_t)m.Npad * 4, AllocationKind::Activation);
        if (e == cudaSuccess) e = cudaMemset(m.bias, 0, (size_t)m.Npad * 4);
        if (e == cudaSuccess) e = cudaMemcpy(m.bias, bias_dev, (size_t)N * 4, cudaMemcpyDeviceToDevice);
    }
    if (e != cudaSuccess) tmat_release(m);
    return e;
}

cudaError_t tmat_pack(TMat &m, const float *w_dev, cudaStream_t s)
{
    const size_t n = (size_t)m.Kpad * m.Npad;
    k_pack<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(w_dev, m.K, m.N, m.Kpad, m.Npad, (half *)m.frag);
    return cudaGetLastError();
}

cudaError_t tmat_upload(TMat &m, const float *w, const float *bias, int K, int N)
{
    m = TMat{};
    m.K = K;
    m.N = N;
    m.Kpad = (K + 15) / 16 * 16;
    m.Npad = (N + 15) / 16 * 16;
    std::vector<uint16_t> wh((size_t)K * N);
    for (size_t i = 0; i < wh.size(); i++) wh[i] = float_to_half_bits(w[i]);
    std::vector<uint32_t> f = pack_fragments(wh.data(), 1, K, m.Kpad, N, m.Npad);
    std::vector<float> b(m.Npad, 0.f);
    if (bias)
        for (int i = 0; i < N; i++) b[i] = bias[i];
    cudaError_t e = model_malloc(&m.frag, f.size() * 4, AllocationKind::Weight);
    if (e == cudaSuccess) e = cudaMemcpy(m.frag, f.data(), f.size() * 4, cudaMemcpyHostToDevice);
    if (e == cudaSuccess && bias) e = model_malloc(&m.bias, b.size() * 4, AllocationKind::Weight);
    if (e == cudaSuccess && bias) e = cudaMemcpy(m.bias, b.data(), b.size() * 4, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) tmat_release(m);
    return e;
}

void tmat_release(TMat &m)
{
    cudaFree(m.frag);
    cudaFree(m.bias);
    m = TMat{};
}

cudaError_t tgemm(const TMat &w, const TGemm &g, cudaStream_t s)
{
    if (g.sa % 8 || g.so % 2 || (g.add1 && g.s1 % 2) || (g.add2 && g.s2 % 2) || g.sa < w.Kpad || g.so < w.Npad ||
        (g.add2scale && !g.add2))
        return cudaErrorInvalidValue;
    GemmP p{(const half *)g.a, g.sa, g.M, w.Kpad, (const uint4 *)w.frag, w.Npad / 16, (const float *)w.bias, g.colscale,
            (half *)g.out, g.so, (const half *)g.add1, (const half *)g.add2, g.s1, g.s2, (int)g.act, g.slope, g.act_last ? 1 : 0, g.out_f32 ? 1 : 0, g.add1_f32 ? 1 : 0, g.add2scale};
    p.k = w.K;
    const bool pf = l2_prefetch();
    p.lng = g.ln_gamma;
    p.lnb = g.ln_beta;
    p.lneps = g.ln_eps;
    if (g.ln_gamma && (g.add1 || g.add2 || g.act_last || w.K % 2 || !g.ln_beta || !(w.Kpad == 128 || w.Kpad == 192 || w.Kpad == 224 || w.Kpad == 256)))
        return cudaErrorNotSupported;
    if (g.a_f32 && !g.ln_gamma) return cudaErrorNotSupported;
    p.stats = g.a_stats_out ? g.a_stats_out : g.stats_out;
    if (g.a_stats_out && (g.stats_out || g.a_f32 || !g.ln_gamma)) return cudaErrorNotSupported;
    p.st_c0 = g.stats_c0;
    p.st_n = g.stats_n;
    p.st_eps = g.stats_eps;
    if (g.stats_out && (!g.a_f32 || g.out_f32 || g.stats_c0 % 2 || g.stats_n % 2 || g.stats_n < 2 || g.stats_c0 + g.stats_n > w.Npad))
        return cudaErrorNotSupported;
    p.mo = (const half *)g.mix_other;
    p.mcg = g.mix_cg;
    p.mw2 = g.mix_w2;
    p.mb2 = g.mix_b2;
    p.mr = g.mix_r;
    p.smo = g.mix_s;
    p.mz = (half *)g.mix_z;
    if (g.mix_z) {
        if (w.Npad != 16 || w.Kpad != 192 || g.ln_gamma || g.stats_out || g.a_stats_out || g.act != TAct::Gelu || g.mix_r > 16 || !g.mix_other || !g.mix_cg ||
            !g.mix_w2 || g.mix_s % 8 || g.mix_s < w.Kpad || g.sa < w.Kpad)
            return cudaErrorNotSupported;
        const unsigned grid = (unsigned)((g.M + 63) / 64);
        if (pf) k_gemm_rs<12, true, false, 0, true><<<grid, 128, 4 * 12 * 32 * 16, s>>>(p);
        else k_gemm_rs<12, false, false, 0, true><<<grid, 128, 4 * 12 * 32 * 16, s>>>(p);
        return cudaGetLastError();
    }
    // without adds, K = 128 / 192 / 224 / 256 (the transformers' qkv / fc1): the row-stationary kernel
    // (AJI_NATIVE_GEMM_RS=0: k_gemm)
    static const bool rs = [] {
        const char *v = std::getenv("AJI_NATIVE_GEMM_RS");
        return !v || std::atoi(v) != 0;
    }();
    p.asub = (const half *)g.a_sub;
    const bool add16 = g.add1 && g.rs_add && !g.add1_f32 && !g.out_f32 && !g.ln_gamma && !g.a_f32 && !g.stats_out && !g.a_stats_out && !g.mix_z;
    if (g.a_sub && (g.ln_gamma || g.a_f32 || g.add2 || g.act_last || g.mix_z || !(w.Kpad == 128 || w.Kpad == 192 || w.Kpad == 224 || w.Kpad == 256)))
        return cudaErrorNotSupported;
    if ((rs || g.ln_gamma || g.a_sub) && (!g.add1 || add16) && !g.add2 && !g.act_last && (w.Kpad == 128 || w.Kpad == 192 || w.Kpad == 224 || w.Kpad == 256)) {
        const unsigned grid = (unsigned)((g.M + 63) / 64);
        switch (w.Kpad) {
#define RSL(K, PF_, AF_, ST_) k_gemm_rs<K, PF_, AF_, ST_><<<grid, 128, 4 * K * 32 * 16, s>>>(p)
#define RS(K)                                                                                                                 \
    (g.stats_out     ? (pf ? RSL(K, true, true, 1) : RSL(K, false, true, 1))                                                  \
     : g.a_stats_out ? (pf ? RSL(K, true, false, 2) : RSL(K, false, false, 2))                                                \
     : g.a_f32       ? (pf ? RSL(K, true, true, 0) : RSL(K, false, true, 0))                                                  \
                     : (pf ? RSL(K, true, false, 0) : RSL(K, false, false, 0)))
        case 128: RS(8); break;
        case 192: RS(12); break;
        case 224: RS(14); break;
        default: RS(16); break;
#undef RS
#undef RSL
        }
        return cudaGetLastError();
    }
    const unsigned grid = (unsigned)((g.M + 63) / 64) * (unsigned)((w.Npad / 16 + 3) / 4);
    // an fp32 stream in place: see k_gemm's epilogue (with fp16 streams, as FDAT's, one pass is faster)
    if (g.out_f32 && ((g.add1 && g.add1 == g.out) || (g.add2 && g.add2 == g.out))) {
        if (pf) k_gemm<true, true><<<grid, 128, 0, s>>>(p);
        else k_gemm<true, false><<<grid, 128, 0, s>>>(p);
    } else
        k_gemm<false><<<grid, 128, 0, s>>>(p);
    return cudaGetLastError();
}

cudaError_t tmlp(const TMat &w1, const TMat &w2, const TMlp &g, cudaStream_t s)
{
    // AJI_NATIVE_FMLP: 0 runs the two GEMMs instead, 1 the fused MLP without the LayerNorm (default 2)
    static const int mode = [] {
        const char *v = std::getenv("AJI_NATIVE_FMLP");
        return v && *v ? std::atoi(v) : 2;
    }();
    const bool ln = g.ln_gamma != nullptr;
    if (!mode || ((ln || g.lno) && mode < 2) || (ln && !g.ln_beta) || (g.lno && (!g.lno_gamma || !g.lno_beta || g.slno % 2 || g.slno < w2.Npad)) ||
        !w1.bias || !w2.bias || w2.Kpad != w1.Npad || w1.K % 2 || w2.N % 2 || g.sa % 2 || g.so % 2 ||
        (g.add1 && (g.s1 * (g.add1_f32 ? 4 : 2) % 16 || (uintptr_t)g.add1 % 16)) || g.sa < w1.Kpad || g.so < w2.Npad)
        return cudaErrorNotSupported;
    MlpP p{g.a, g.sa, g.M, w1.K, (const uint4 *)w1.frag, (const uint4 *)w2.frag, (const float *)w1.bias, (const float *)w2.bias,
           w1.Npad / 16, (half *)g.out, g.so, g.out_f32 ? 1 : 0, (const half *)g.add1, g.s1, g.add1_f32 ? 1 : 0,
           g.ln_gamma, g.ln_beta, g.ln_eps, (half *)g.lno, g.slno, w2.N, g.lno_gamma, g.lno_beta, g.lno_eps};
    const int kc1 = w1.Kpad / 16, nj2 = w2.Npad / 16;
    if (kc1 == 12 && nj2 == 12) return ln ? launch_mlp<12, 12, 4, true>(p, s) : launch_mlp<12, 12, 4, false>(p, s);
    return cudaErrorNotSupported;
}

cudaError_t tdwgemm(const TMat &w, const TDwGemm &g, cudaStream_t s)
{
    static const bool on = [] {
        const char *v = std::getenv("AJI_NATIVE_DWMM");
        return !v || std::atoi(v) != 0;
    }();
    const int nj2 = w.Npad / 16, dwc = g.dwc ? g.dwc : w.K, rs = g.add1_f32 ? 4 : 2;
    if (!on || (nj2 != 8 && nj2 != 12) || w.K % 2 || dwc > w.Kpad || g.sin % 8 || g.sin < w.Kpad || (uintptr_t)g.in % 16 || g.so % 2 ||
        g.so < w.Npad || (uintptr_t)g.dw % 16 || (g.dwb && (uintptr_t)g.dwb % 16) || (g.mul && (g.smul % 8 || g.smul < w.Kpad || (uintptr_t)g.mul % 16)) ||
        (g.add1 && (g.s1 * rs % 16 || g.s1 < w.Npad || (uintptr_t)g.add1 % 16)) || g.H < 1 || g.W < 1 || g.W % 64)
        return cudaErrorNotSupported;
    DwmmP p{(const half *)g.in, g.sin, g.H, g.W, g.H * g.W, dwc, g.dw, g.dwb, (const half *)g.mul, g.smul, g.dw_t, (const uint4 *)w.frag,
            (const float *)w.bias, w.Kpad / 16, g.out, g.so, g.out_f32 ? 1 : 0, g.add1, g.s1, g.add1_f32 ? 1 : 0};
    // fp16 stream without a gate (FDAT) or fp32 stream with one (DAT)
    const bool gate = g.mul || g.dwb;
    if (g.out_f32 != g.add1_f32 && g.add1) return cudaErrorNotSupported;
    if (g.ln_stats) {
        if (!g.ln_gamma || !g.ln_beta || g.ln_c % 2 || g.ln_c > w.Kpad || !(g.out_f32 && gate && g.mul && g.dwb)) return cudaErrorNotSupported;
        // DAT (180 channels: 12 column tiles) and FlashRelay (128: 8)
        return nj2 == 12 ? launch_dwmm<12, true, true, true>(p, s, DwmmLn{g.ln_stats, g.ln_gamma, g.ln_beta, g.ln_c})
                         : launch_dwmm<8, true, true, true>(p, s, DwmmLn{g.ln_stats, g.ln_gamma, g.ln_beta, g.ln_c});
    }
    if (!g.out_f32 && !gate) return nj2 == 8 ? launch_dwmm<8, false, false>(p, s) : launch_dwmm<12, false, false>(p, s);
    if (g.out_f32 && gate && g.mul && g.dwb) return nj2 == 12 ? launch_dwmm<12, true, true>(p, s) : launch_dwmm<8, true, true>(p, s);
    // fp16 stream with the gate (FlashRelay)
    if (!g.out_f32 && gate && g.mul && g.dwb && nj2 == 8) {
        // fp32 sums: fp16 ones save ~4% here and cost 0.6 dB
        static const bool a16 = std::getenv("AJI_FR_DWMM16") != nullptr;
        constexpr int sm = 2 * FR_CH * 16;
        static_assert(sm >= 128 * 16 * 16, "the residual tile fits in the stages");
        auto k = a16 ? k_dwmm_fr<true> : k_dwmm_fr<false>;
        static const cudaError_t attr = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
        if (attr != cudaSuccess) return attr;
        if ((g.add1 && g.add1_f32) || !g.dw_t || dwc % 16 || (uintptr_t)g.dw_t % 16) return cudaErrorNotSupported;
        static const bool old1 = std::getenv("AJI_FR_DWMM_OLD") != nullptr;
        if (!a16 && !old1 && g.so % 8 == 0 && (uintptr_t)g.out % 16 == 0 && dwc == w.Kpad && g.dwb) {
            constexpr int sm2 = 2 * FR_CH * 16 + 128 * FR2_AS * 2;
            static const cudaError_t attr2 = cudaFuncSetAttribute(k_dwmm_fr2, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2);
            if (attr2 != cudaSuccess) return attr2;
            // AJI_FR_DWMM_T=2|4|8|16: the tile's rows (2: the 2 x 64 tile); default 16 x 8, a third less halo
            static const int th = [] { const char *e = std::getenv("AJI_FR_DWMM_T"); return e ? std::atoi(e) : 16; }();
            if (th == 2) {
                k_dwmm_fr2<<<(unsigned)((g.H + 1) / 2 * (g.W / 64)), 512, sm2, s>>>(p);
                return cudaGetLastError();
            }
            auto k4 = th == 4 ? k_dwmm_fr4<4> : th == 16 ? k_dwmm_fr4<16> : k_dwmm_fr4<8>;
            const int tw = 128 / (th == 4 || th == 16 ? th : 8), tr = 128 / tw;
            if (g.W % tw) return cudaErrorNotSupported;
            static const cudaError_t attr4 = [&] {
                cudaError_t e = cudaSuccess;
                for (auto kk : {k_dwmm_fr4<4>, k_dwmm_fr4<8>, k_dwmm_fr4<16>})
                    if (e == cudaSuccess) e = cudaFuncSetAttribute(kk, cudaFuncAttributeMaxDynamicSharedMemorySize, sm2);
                return e;
            }();
            if (attr4 != cudaSuccess) return attr4;
            k4<<<(unsigned)((g.H + tr - 1) / tr * (g.W / tw)), 512, sm2, s>>>(p);
            return cudaGetLastError();
        }
        k<<<(unsigned)((g.H + 1) / 2 * (g.W / 64)), 256, sm, s>>>(p);
        return cudaGetLastError();
    }
    return cudaErrorNotSupported;
}

cudaError_t tlayernorm(const void *in, int sin, void *out, int sout, int M, int C, int cpad, const float *gamma, const float *beta,
                       float eps, cudaStream_t s)
{
    if (C > 256) return cudaErrorInvalidValue;
    const bool vec = cpad % 8 == 0 && cpad <= 256 && sin % 8 == 0 && sout % 8 == 0 && ((uintptr_t)in | (uintptr_t)out) % 16 == 0;
    if (vec && cpad <= 128)
        k_ln8<16><<<(M + 15) / 16, 256, 0, s>>>((const half *)in, sin, (half *)out, sout, M, C, cpad, gamma, beta, eps);
    else if (vec)
        k_ln8<32><<<(M + 7) / 8, 256, 0, s>>>((const half *)in, sin, (half *)out, sout, M, C, cpad, gamma, beta, eps);
    else
        k_ln<<<(M + 7) / 8, 256, 0, s>>>((const half *)in, sin, (half *)out, sout, M, C, cpad, gamma, beta, eps);
    return cudaGetLastError();
}

cudaError_t tlayernorm2(const void *in, bool in_f32, int sin, void *out, bool out_f32, int sout, int M, int C, int cpad,
                        const float *gamma, const float *beta, float eps, cudaStream_t s)
{
    if (C > 256 || cpad % 8 || cpad > 256 || sin % 8 || sout % 8 || ((uintptr_t)in | (uintptr_t)out) % 16) return cudaErrorInvalidValue;
    const bool l16 = cpad <= 128;
    const unsigned grid = (unsigned)((M + (l16 ? 15 : 7)) / (l16 ? 16 : 8));
#define LNX(TI, TO)                                                                                                                       \
    do {                                                                                                                                  \
        if (l16)                                                                                                                          \
            k_ln8x<16, TI, TO><<<grid, 256, 0, s>>>((const TI *)in, sin, (TO *)out, sout, M, C, cpad, gamma, beta, eps);                \
        else                                                                                                                              \
            k_ln8x<32, TI, TO><<<grid, 256, 0, s>>>((const TI *)in, sin, (TO *)out, sout, M, C, cpad, gamma, beta, eps);                \
    } while (0)
    if (in_f32 && out_f32) LNX(float, float);
    else if (in_f32) LNX(float, half);
    else if (out_f32) LNX(half, float);
    else LNX(half, half);
#undef LNX
    return cudaGetLastError();
}

cudaError_t tconvert(const void *in, bool in_f32, int sin, void *out, bool out_f32, int sout, int M, int n, cudaStream_t s, float scale)
{
    if (n % 8 || sin % 8 || sout % 8 || ((uintptr_t)in | (uintptr_t)out) % 16) return cudaErrorInvalidValue;
    const unsigned grid = (unsigned)(((size_t)M * (n / 8) + 255) / 256);
    if (in_f32 && !out_f32) k_convert<float, half><<<grid, 256, 0, s>>>((const float *)in, sin, (half *)out, sout, M, n, scale);
    else if (!in_f32 && out_f32) k_convert<half, float><<<grid, 256, 0, s>>>((const half *)in, sin, (float *)out, sout, M, n, scale);
    else if (in_f32) k_convert<float, float><<<grid, 256, 0, s>>>((const float *)in, sin, (float *)out, sout, M, n, scale);
    else k_convert<half, half><<<grid, 256, 0, s>>>((const half *)in, sin, (half *)out, sout, M, n, scale);
    return cudaGetLastError();
}

bool tbias_table(const std::vector<float> &bias, int heads, int wh, int ww, int kwh, int kww, int kpad, std::vector<float> *tab,
                 int *rt_w, int *rt_offy, int *rt_offx)
{
    const int kh = kwh ? kwh : wh, kw = kwh ? kww : ww, kp = kwh ? kpad : 0, Tq = wh * ww, Tk = kh * kw;
    const int th = kh + wh - 1, tw = kw + ww - 1, offy = kp + wh - 1, offx = kp + ww - 1;
    if ((int)bias.size() != heads * Tq * Tk) return false;
    tab->assign((size_t)heads * th * tw, 0.f);
    std::vector<char> seen((size_t)heads * th * tw, 0);
    for (int h = 0; h < heads; h++)
        for (int r = 0; r < Tq; r++)
            for (int c = 0; c < Tk; c++) {
                const int dy = c / kw - kp - r / ww + offy, dx = c % kw - kp - r % ww + offx;
                if (dy < 0 || dy >= th || dx < 0 || dx >= tw) return false;
                const size_t ti = ((size_t)h * th + dy) * tw + dx;
                const float v = bias[((size_t)h * Tq + r) * Tk + c];
                if (seen[ti] && (*tab)[ti] != v) return false;
                seen[ti] = 1;
                (*tab)[ti] = v;
            }
    *rt_w = tw;
    *rt_offy = offy;
    *rt_offx = offx;
    return true;
}

cudaError_t twinattn(const TWinAttn &a, cudaStream_t s)
{
    const int T = a.wh * a.ww;
    if (a.kwh || a.mask || a.rtab || (a.Hp && a.Hp != a.H) || (a.Wp && a.Wp != a.W)) {
        const int Tk = a.kwh ? a.kwh * a.kww : T;
        if (a.hd > 32 || a.hd % 2 || T % 16 || Tk % 16 || T > 1024 || a.sq % 2 || a.so % 2 || (a.kwh && (a.shift_y || a.shift_x)) ||
            (a.mask && a.kwh))
            return cudaErrorInvalidValue;
        const int Hp = a.Hp ? a.Hp : a.H, Wp = a.Wp ? a.Wp : a.W;
        if (Hp < a.H || Wp < a.W || (a.kwh && (Hp != a.H || Wp != a.W))) return cudaErrorInvalidValue;
        const int nwx = (Wp + a.ww - 1) / a.ww, nwy = (Hp + a.wh - 1) / a.wh;
        const int tn = a.rtab ? ((a.kwh ? a.kwh : a.wh) + a.wh - 1) * a.rt_w : 0;
        WinG g{{(const half *)a.qkv, a.sq, a.qo, a.ko, a.vo, a.H, a.W, a.heads, a.hd, a.wh, a.ww, a.shift_y, a.shift_x, nwx, Hp, Wp, a.scale,
                a.bias, (half *)a.out, a.so},
               a.kwh, a.kww, a.kpad, a.mask ? 1 : 0, a.rtab, a.rt_w, a.rt_offy, a.rt_offx, tn};
        const int smem = (Tk * HP * 2 * 2 + tn * 4 + (a.kwh ? 0 : Tk * 4) + (a.rtab ? Tk * 2 : 0) + (a.mask ? Tk : 0) + 15) / 16 * 16;
        static int set = 0;
        if (smem > 48 * 1024 && smem > set) {
            if (cudaFuncSetAttribute(k_winattn_g, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) return cudaErrorInvalidValue;
            set = smem;
        }
        // Warps per CTA: as many as the registers allow with the CTAs the shared memory fits per SM
        // (each CTA's warps take 16-query blocks in turn); AJI_NATIVE_WINWARPS overrides.
        static const int smem_sm = [] {
            int dev = 0, v = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
            return v;
        }();
        static const int force = [] {
            const char *v = std::getenv("AJI_NATIVE_WINWARPS");
            return v ? std::atoi(v) : 0;
        }();
        const int per_sm = std::max(1, smem_sm / (smem + 1024));
        int nw = force > 0 ? force : per_sm >= 4 ? 4 : per_sm >= 2 ? 8 : 16;
        nw = std::max(1, std::min({nw, 16, T / 16}));
        k_winattn_g<<<(unsigned)(nwx * nwy) * (unsigned)a.heads, 32 * nw, smem, s>>>(g);
        return cudaGetLastError();
    }
    if (a.hd > 32 || a.hd % 2 || T % 16 || T > 256 || a.sq % 2 || a.so % 2) return cudaErrorInvalidValue;
    const int nwx = (a.W + a.ww - 1) / a.ww, nwy = (a.H + a.wh - 1) / a.wh;
    WinP p{(const half *)a.qkv, a.sq, a.qo, a.ko, a.vo, a.H, a.W, a.heads, a.hd, a.wh, a.ww, a.shift_y, a.shift_x, nwx, a.H, a.W, a.scale,
           a.bias, (half *)a.out, a.so};
    const int smem = 3 * T * HP * 2;
    if (smem > 48 * 1024) {
        static bool set = false;
        if (!set) {
            cudaFuncSetAttribute(k_winattn, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 256 * HP * 2);
            set = true;
        }
    }
    k_winattn<<<(unsigned)(nwx * nwy) * (unsigned)a.heads, 128, smem, s>>>(p);
    return cudaGetLastError();
}

// k_dw8s's channels per thread: 4 (AJI_NATIVE_DWV=8: 8)
static int dw_vec()
{
    static const int v = [] {
        const char *e = std::getenv("AJI_NATIVE_DWV");
        return e && std::atoi(e) == 8 ? 8 : 4;
    }();
    return v;
}

cudaError_t tdwconv(const void *in, int sin, void *out, int sout, int H, int W, int C, const float *w, bool gelu_, float *sums,
                    cudaStream_t s)
{
    const int C8 = (C + 7) / 8 * 8;  // k_dw8s reads (not writes) the rows this wide
    const bool vec = C % 2 == 0 && C <= 1024 && sin % 8 == 0 && sout % 8 == 0 && sin >= C8 && sout >= C8 &&
                     ((uintptr_t)in | (uintptr_t)out) % 16 == 0;
    if (vec) {
        const long long n = (long long)(C8 / 8) * W * ((H + DW_R - 1) / DW_R);
        if (n < (1ll << 31)) {
            TFM_PARTIALS(sums, (n * (dw_vec() == 8 ? 1 : 2) + 127) / 128, C);
            if (dw_vec() == 8)
                k_dw8s<8><<<(unsigned)((n + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums);
            else
                k_dw8s<4><<<(unsigned)((n * 2 + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums);
            return TFM_REDUCTION_RESULT();
        }
    }
    const size_t n = (size_t)H * W * ((C + 1) / 2);
    k_dw<<<(unsigned)((n + 255) / 256), 256, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0);
    cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess && sums) e = tcolsum(out, sout, H * W, C, sums, s);
    return e;
}

cudaError_t tdwconv2(const void *in, int sin, void *out, int sout, int H, int W, int C, const float *w, const float *bias, bool gelu_,
                     const void *mul, int smul, float *sums, cudaStream_t s)
{
    const int C8 = (C + 7) / 8 * 8;
    if (C % 2 || C > 1024 || sin % 8 || sout % 8 || sin < C8 || sout < C8 || (mul && (smul % 8 || smul < C8)) ||
        ((uintptr_t)in | (uintptr_t)out | (uintptr_t)mul) % 16)
        return cudaErrorInvalidValue;
    const long long n = (long long)(C8 / 8) * W * ((H + DW_R - 1) / DW_R);
    TFM_PARTIALS(sums, (n * (dw_vec() == 8 ? 1 : 2) + 127) / 128, C);
    if (dw_vec() == 8)
        k_dw8s<8><<<(unsigned)((n + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums, bias,
                                                      (const half *)mul, smul);
    else
        k_dw8s<4><<<(unsigned)((n * 2 + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums, bias,
                                                      (const half *)mul, smul);
    return TFM_REDUCTION_RESULT();
}

cudaError_t tdwconv_ln(const void *in, int sin, void *out, int sout, int H, int W, int C, const float *w, bool gelu_, float *sums,
                       const float *stats, const float *gamma, const float *beta, cudaStream_t s)
{
    const int C8 = (C + 7) / 8 * 8;
    if (C % 2 || C > 1024 || sin % 8 || sout % 8 || sin < C8 || sout < C8 || ((uintptr_t)in | (uintptr_t)out) % 16 || !stats || !gamma || !beta)
        return cudaErrorNotSupported;
    const long long n = (long long)(C8 / 8) * W * ((H + DW_R - 1) / DW_R);
    if (n >= (1ll << 30)) return cudaErrorNotSupported;
    TFM_PARTIALS(sums, (n * (dw_vec() == 8 ? 1 : 2) + 127) / 128, C);
    if (dw_vec() == 8)
        k_dw8s_ln<8><<<(unsigned)((n + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums, stats, gamma, beta);
    else
        k_dw8s_ln<4><<<(unsigned)((n * 2 + 127) / 128), 128, 0, s>>>((const half *)in, sin, (half *)out, sout, H, W, C, w, gelu_ ? 1 : 0, sums, stats, gamma, beta);
    return TFM_REDUCTION_RESULT();
}

cudaError_t tdwconv(const void *in, int sin, void *out, int sout, int H, int W, int C, const float *w, bool gelu_, cudaStream_t s)
{
    return tdwconv(in, sin, out, sout, H, W, C, w, gelu_, nullptr, s);
}

cudaError_t tcolsum(const void *in, int sin, int M, int C, float *sums, cudaStream_t s)
{
    TFM_PARTIALS(sums, (M + 255) / 256, C);
    k_colsum<<<(M + 255) / 256, 128, 0, s>>>((const half *)in, sin, M, C, sums);
    return TFM_REDUCTION_RESULT();
}

cudaError_t tchanstats(const void *qkv, int sq, int qo, int ko, int M, int heads, int hd, float *stats, cudaStream_t s)
{
    const int C = heads * hd, total = heads * hd * hd + 2 * C;
    if (hd <= 32 && hd % 2 == 0 && heads <= CS_MAXH && C <= 256 && sq % 2 == 0 && qo % 2 == 0 && ko % 2 == 0 && (uintptr_t)qkv % 4 == 0) {
        const int smem = 2 * CS_ROWS * (heads * 32 + 8) * 2;
        static const bool attr = [] {
            cudaFuncSetAttribute(k_chanstats_mma, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * CS_ROWS * (CS_MAXH * 32 + 8) * 2);
            return true;
        }();
        (void)attr;
        const int sms = sm_count();
        // ~2 waves of 3 CTAs per SM (each CTA's partial sums go out as atomics: fewer, longer CTAs)
        const int tpc = std::max(CS_ROWS, (M + 6 * sms - 1) / (6 * sms) + CS_ROWS - 1) / CS_ROWS * CS_ROWS;
        TFM_PARTIALS(stats, (M + tpc - 1) / tpc, total);
        k_chanstats_mma<<<(M + tpc - 1) / tpc, 128, smem, s>>>((const half *)qkv, sq, qo, ko, M, heads, hd, tpc, stats);
        return TFM_REDUCTION_RESULT();
    }
    if ((total + 255) / 256 > 24) return cudaErrorInvalidValue;
    const int smem = 2 * 64 * C * 2;
    if (smem > 48 * 1024) cudaFuncSetAttribute(k_chanstats, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    TFM_PARTIALS(stats, (M + 255) / 256, total);
    k_chanstats<<<(M + 255) / 256, 256, smem, s>>>((const half *)qkv, sq, qo, ko, M, heads, hd, stats);
    return TFM_REDUCTION_RESULT();
}

}  // namespace ajinative
