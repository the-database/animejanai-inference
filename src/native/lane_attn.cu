// native/lane_attn.cu — see lane_attn.h.
#include "native/lane_attn.h"

#include <cstdint>
#include <cstdlib>

#include <cuda_fp16.h>

namespace ajinative {
namespace {

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t *>(&h); }
__device__ __forceinline__ half2 u2h(uint32_t u) { return *reinterpret_cast<half2 *>(&u); }
// sigmoid of two gate logits in fp16 (exp2 and rcp in half2; the gated output is stored as fp16 anyway)
// sigmoid(g) = (tanh(g / 2) + 1) / 2: one MUFU an element (exp and reciprocal: two)
__device__ __forceinline__ half2 sigm2(half2 g)
{
    const half2 hf = __float2half2_rn(0.5f);
    uint32_t t;
    asm("tanh.approx.f16x2 %0, %1;" : "=r"(t) : "r"(h2u(__hmul2(g, hf))));
    return __hfma2(u2h(t), hf, hf);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define LANE_OK 1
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
__device__ __forceinline__ void mma16(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x)
{
    uint32_t r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ float ex2f(float x)
{
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t (&r)[2], const void *p)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ float2 u2f(uint32_t u) { return __half22float2(*reinterpret_cast<const half2 *>(&u)); }
// through L1 (cp.async.ca): the near kernel's rows share lines (Q and K of a pixel) and every window reads the same lane tables
__device__ __forceinline__ void cp16ca(void *dst, const void *src)
{
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp16(void *s, const void *g)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(a), "l"(g));
}
// the same on shared addresses already converted (k_far hoists them out of its loop)
__device__ __forceinline__ uint32_t smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4a(uint32_t (&r)[4], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_ta(uint32_t (&r)[4], uint32_t a)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void cp16a(uint32_t a, const void *g) { asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(a), "l"(g)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait()
{
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
#else
#define LANE_OK 0
#endif

constexpr int BQ = 128, BK = 64, VP = 40;  // queries per CTA (4 warps x 32 rows), keys per block, V row pitch

struct LaneP {
    const half *qkv;
    int sq, qo, ko, vo, hqk, hv, ho;
    int H, W, heads, ws, shift, nwx, nwin, nqb, T;
    const half *qlane, *klane;
    const int *tiles;
    const float *kfreq;
    float *mass;
    int ntx, nt;
    const half *gate;
    int sg, go;
    half *out;
    int so, oo;
    int o16;  // out rows 16-byte aligned (so, oo, ho multiples of 8): k_far / k_near store whole chunks
    int rev;  // k_far / k_near: blocks in reverse order (the previous kernel's last rows are still in L2)
};

// mirror reflection without repeating the edge (one reflection: the callers keep pads under n)
__device__ __forceinline__ int mref(int i, int n) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; }

// MODE 0: windows of 128+ tokens (nqb query blocks each); 1: 8 x 8 windows, two per CTA (warps 0-1 the
// first, 2-3 the second; key block kb is window kb's); 2: 16 x 16 tiles with 4 routed key tiles (16 blocks).
template <int CC, int MODE>  // CC: content chunks of 8 dims (1 or 3); one lane chunk of 8
__global__ void __launch_bounds__(128) k_laneattn(LaneP p)
{
#if LANE_OK
    constexpr int QCH = CC + 1, DK = QCH * 8, KC = DK / 16, KP = DK + 8;
    static_assert(DK % 16 == 0, "q . k dims a multiple of 16");
    extern __shared__ __align__(16) unsigned char smraw[];
    half *sk = reinterpret_cast<half *>(smraw);  // [2][BK][KP]
    half *sv = sk + 2 * BK * KP;                 // [2][BK][VP]
    // QAL: the queries sit in the V buffers until they are in registers (one CTA more per SM)
    constexpr bool QAL = MODE != 1 && BQ * KP <= 2 * BK * VP;
    half *sq = QAL ? sv : sv + 2 * BK * VP;      // [BQ][KP]
    int *spx = reinterpret_cast<int *>(sv + 2 * BK * VP + (QAL ? 0 : BQ * KP));  // [2][BK]: pixel of each key row of a block
    __shared__ int stile[4];
    __shared__ float sred[4][4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    int h, qb = 0, win = 0, pair = 0, tile = 0;
    if (MODE == 0) {
        qb = (int)(blockIdx.x % p.nqb);
        const int wh = (int)(blockIdx.x / p.nqb);
        h = wh % p.heads;
        win = wh / p.heads;
    } else if (MODE == 1) {
        h = (int)(blockIdx.x % p.heads);
        pair = (int)(blockIdx.x / p.heads);
    } else {
        qb = (int)(blockIdx.x & 1);
        const int th = (int)(blockIdx.x >> 1);
        h = th % p.heads;
        tile = th / p.heads;
    }
    const int ws = MODE == 1 ? 8 : MODE == 2 ? 16 : p.ws;
    // window (or tile) origin of query row r / key block kb
    auto worg = [&](int w, int &y0, int &x0) {
        if (MODE == 2) {
            y0 = (w / p.ntx) * 16;
            x0 = (w % p.ntx) * 16;
        } else {
            y0 = (w / p.nwx) * ws - p.shift;
            x0 = (w % p.nwx) * ws - p.shift;
        }
    };
    int qy0, qx0;  // the query window / tile's origin (MODE 1: the first window's)
    worg(MODE == 0 ? win : MODE == 1 ? 2 * pair : tile, qy0, qx0);
    if (MODE == 0) {
        const int r0 = qb * BQ / ws, r1 = (qb * BQ + BQ - 1) / ws;
        if (qy0 + r1 < 0 || qy0 + r0 >= p.H) return;
    }
    if (MODE == 2 && !p.mass && qy0 + qb * 8 >= p.H) return;
    // query row r: window token and pixel (unreflected)
    auto qtok = [&](int r, int &t, int &y, int &x) {
        if (MODE == 1) {
            const int w = min(2 * pair + (r >> 6), p.nwin - 1);
            int y0, x0;
            worg(w, y0, x0);
            t = r & 63;
            y = y0 + (t >> 3);
            x = x0 + (t & 7);
        } else {
            t = qb * BQ + r;
            y = qy0 + t / ws;
            x = qx0 + t % ws;
        }
    };
    if (MODE == 2 && tid < 4) stile[tid] = p.tiles[((size_t)h * p.nt + tile) * 4 + tid];
    const half *qtab = p.qlane + (size_t)h * (MODE == 2 ? 256 : p.T) * 8;
    const half *ktab = MODE == 2 ? nullptr : p.klane + (size_t)h * p.T * 8;
    const int qc = p.qo + h * p.hqk, kc0 = p.ko + h * p.hqk, vc = p.vo + h * p.hv;
    __syncthreads();  // stile

    // key block kb, row r: pixel index and (tile mode) the key's offset from the query tile's centre
    auto kpix = [&](int kb, int r) -> int {
        int y0, x0, t;
        if (MODE == 0) {
            t = kb * BK + r;
            y0 = qy0;
            x0 = qx0;
        } else if (MODE == 1) {
            worg(min(2 * pair + kb, p.nwin - 1), y0, x0);
            t = r;
        } else {
            worg(stile[kb >> 2], y0, x0);
            t = (kb & 3) * BK + r;
        }
        return mref(y0 + t / ws, p.H) * p.W + mref(x0 + t % ws, p.W);
    };
    const int nkb = MODE == 0 ? p.T / BK : MODE == 1 ? 2 : 16;
    auto load_kv = [&](int kb, int buf, int part = 0) {  // part 0: K and V, 1: K, 2: V
        half *dk = sk + buf * BK * KP, *dv = sv + buf * BK * VP;
        const int *px = spx + buf * BK;
        const int c0 = part == 2 ? QCH : 0, nc = part == 0 ? QCH + 4 : part == 1 ? QCH : 4;
        for (int i = tid; i < BK * nc; i += 128) {
            const int r = i / nc, c = c0 + i % nc;
            const half *row = p.qkv + (size_t)px[r] * p.sq;
            if (c < CC) {
                cp16(dk + r * KP + c * 8, row + kc0 + c * 8);
            } else if (c == CC) {
                if (MODE == 2) {
                    // [cos, sin] of the phase at the key's offset from the query tile's centre
                    const int tk = stile[kb >> 2], t = (kb & 3) * BK + r;
                    const float dy = (float)((tk / p.ntx - tile / p.ntx) * 16 + t / 16) - 7.5f;
                    const float dx = (float)((tk % p.ntx - tile % p.ntx) * 16 + t % 16) - 7.5f;
                    const float *f = p.kfreq + h * 8;
                    float cs[4], sn[4];
#pragma unroll
                    for (int j = 0; j < 4; j++) sincosf(dy * f[2 * j] + dx * f[2 * j + 1], &sn[j], &cs[j]);
                    uint4 u;
                    u.x = h2u(__floats2half2_rn(cs[0], cs[1]));
                    u.y = h2u(__floats2half2_rn(cs[2], cs[3]));
                    u.z = h2u(__floats2half2_rn(sn[0], sn[1]));
                    u.w = h2u(__floats2half2_rn(sn[2], sn[3]));
                    *reinterpret_cast<uint4 *>(dk + r * KP + c * 8) = u;
                } else {
                    cp16(dk + r * KP + c * 8, ktab + (size_t)(MODE == 0 ? kb * BK + r : r) * 8);
                }
            } else {
                cp16(dv + r * VP + (c - QCH) * 8, row + vc + (c - QCH) * 8);
            }
        }
    };
    if (MODE == 1) {
        spx[tid] = kpix(tid >> 6, tid & 63);
    } else if (tid < BK) {
        spx[tid] = kpix(0, tid);
        if (nkb > 1) spx[BK + tid] = kpix(1, tid);
    }
    __syncthreads();  // spx
    if (MODE == 1) {
        // both windows' tokens are the queries and the keys: per token, q, its lane, k, its lane, v (12 chunks)
        constexpr int NC = CC + 1 + CC + 1 + 4;
        for (int i = tid; i < BQ * NC; i += 128) {
            const int r = i / NC, c = i % NC;
            const half *row = p.qkv + (size_t)spx[r] * p.sq;
            // one copy, its ends picked without branches
            const bool isq = c <= CC, isv = c >= 2 * CC + 2, lanec = c == CC || c == 2 * CC + 1;
            const int cc = isq ? c : isv ? c - 2 * CC - 2 : c - CC - 1;  // chunk within its part
            const half *src = lanec ? (isq ? qtab : ktab) + (size_t)(r & 63) * 8 : row + (isq ? qc : isv ? vc : kc0) + cc * 8;
            half *dst = (isv ? sv + r * VP : (isq ? sq : sk) + r * KP) + cc * 8;
            cp16(dst, src);
        }
        cp_commit();
    }
    // the queries and the first key block in one wait
    if (MODE != 1)
    for (int i = tid; i < BQ * QCH; i += 128) {
        const int r = i / QCH, c = i % QCH;
        int t, y, x;
        qtok(r, t, y, x);
        const size_t px = (size_t)mref(y, p.H) * p.W + mref(x, p.W);
        cp16(sq + r * KP + c * 8, c < CC ? p.qkv + px * p.sq + qc + c * 8 : qtab + (size_t)t * 8);
    }
    uint32_t qa[2][KC][4];
    if (QAL) {
        load_kv(0, 0, 1);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 2; mt++)
#pragma unroll
            for (int kc = 0; kc < KC; kc++) ldsm_x4(qa[mt][kc], sq + (warp * 32 + mt * 16 + (lane & 15)) * KP + kc * 16 + (lane >> 4) * 8);
        __syncthreads();  // every warp has its queries: the V buffers take values now
        load_kv(0, 0, 2);
        cp_commit();
    } else if (MODE != 1) {
        load_kv(0, 0);
        cp_commit();
    }
    float o[2][4][4], mrow[2][2], lrow[2][2], lsl[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        mrow[mt][0] = mrow[mt][1] = -1e30f;
        lrow[mt][0] = lrow[mt][1] = 0.f;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            lsl[mt][0][n] = lsl[mt][1][n] = 0.f;
#pragma unroll
            for (int e = 0; e < 4; e++) o[mt][n][e] = 0.f;
        }
    }
    const bool track = MODE == 2 && p.mass;
    for (int kbi = 0; kbi < (MODE == 1 ? 1 : nkb); kbi++) {
        const int buf = MODE == 1 ? warp >> 1 : kbi & 1;
        if (MODE != 1 && kbi + 1 < nkb) load_kv(kbi + 1, buf ^ 1);
        cp_commit();
        if (MODE == 1)
            cp_wait<0>();
        else
            cp_wait<1>();
        __syncthreads();
        if (MODE != 1 && tid < BK && kbi + 2 < nkb) spx[buf * BK + tid] = kpix(kbi + 2, tid);
        if (!QAL && kbi == 0)
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int kc = 0; kc < KC; kc++) ldsm_x4(qa[mt][kc], sq + (warp * 32 + mt * 16 + (lane & 15)) * KP + kc * 16 + (lane >> 4) * 8);
        {
            const half *ck = sk + buf * BK * KP, *cv = sv + buf * BK * VP;
            // S = Q K^T, fp16 sums (32 dims; full tensor rate on GeForce)
            uint32_t s16[2][8][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int n = 0; n < 8; n++) s16[mt][n][0] = s16[mt][n][1] = 0u;
#pragma unroll
            for (int np = 0; np < 4; np++)
#pragma unroll
                for (int kc = 0; kc < KC; kc++) {
                    uint32_t b[4];
                    ldsm_x4(b, ck + (np * 16 + (lane & 7) + (lane >> 4) * 8) * KP + kc * 16 + ((lane >> 3) & 1) * 8);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) {
                        mma16(s16[mt][2 * np], qa[mt][kc], b[0], b[1]);
                        mma16(s16[mt][2 * np + 1], qa[mt][kc], b[2], b[3]);
                    }
                }
            uint32_t pa[2][4][4];  // P (fp16) as the A fragments of the PV product, by 16-key step
            float al[2][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                // row maxima in half2 (rows g, g + 8 of the m-tile), then exp2(s - max) two at a time in fp16
                half2 m0 = *reinterpret_cast<const half2 *>(&s16[mt][0][0]), m1 = *reinterpret_cast<const half2 *>(&s16[mt][0][1]);
#pragma unroll
                for (int n = 1; n < 8; n++) {
                    m0 = __hmax2(m0, *reinterpret_cast<const half2 *>(&s16[mt][n][0]));
                    m1 = __hmax2(m1, *reinterpret_cast<const half2 *>(&s16[mt][n][1]));
                }
                float mx[2] = {fmaxf(__low2float(m0), __high2float(m0)), fmaxf(__low2float(m1), __high2float(m1))};
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
                    mx[i] = fmaxf(fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2)), mrow[mt][i]);
                    al[mt][i] = ex2f(mrow[mt][i] - mx[i]);
                    mrow[mt][i] = mx[i];
                }
#pragma unroll
                for (int n = 0; n < 8; n++) {
                    const float2 u = u2f(s16[mt][n][0]), v = u2f(s16[mt][n][1]);
                    pa[mt][n >> 1][(n & 1) * 2] = h2u(__floats2half2_rn(ex2f(u.x - mx[0]), ex2f(u.y - mx[0])));
                    pa[mt][n >> 1][(n & 1) * 2 + 1] = h2u(__floats2half2_rn(ex2f(v.x - mx[1]), ex2f(v.y - mx[1])));
                }
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    o[mt][n][0] *= al[mt][0];
                    o[mt][n][1] *= al[mt][0];
                    o[mt][n][2] *= al[mt][1];
                    o[mt][n][3] *= al[mt][1];
                }
            }
            // O += P V; the row sums from P in half2 (this lane's 16 of the block's 64 keys, quad-reduced at the end)
            uint32_t pv[2][4][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int n = 0; n < 4; n++) pv[mt][n][0] = pv[mt][n][1] = 0u;
#pragma unroll
            for (int j = 0; j < 4; j++) {
#pragma unroll
                for (int dp = 0; dp < 2; dp++) {
                    uint32_t b[4];
                    ldsm_x4_t(b, cv + (j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * VP + dp * 16 + (lane >> 4) * 8);
#pragma unroll
                    for (int mt = 0; mt < 2; mt++) {
                        mma16(pv[mt][2 * dp], pa[mt][j], b[0], b[1]);
                        mma16(pv[mt][2 * dp + 1], pa[mt][j], b[2], b[3]);
                    }
                }
            }
            const int slot = kbi >> 2;
#pragma unroll
            for (int mt = 0; mt < 2; mt++) {
#pragma unroll
                for (int n = 0; n < 4; n++) {
                    const float2 u = u2f(pv[mt][n][0]), v = u2f(pv[mt][n][1]);
                    o[mt][n][0] += u.x;
                    o[mt][n][1] += u.y;
                    o[mt][n][2] += v.x;
                    o[mt][n][3] += v.y;
                }
                    half2 h0 = __hadd2(u2h(pa[mt][0][0]), u2h(pa[mt][0][2])), h1 = __hadd2(u2h(pa[mt][0][1]), u2h(pa[mt][0][3]));
#pragma unroll
                for (int j = 1; j < 4; j++) {
                    h0 = __hadd2(h0, __hadd2(u2h(pa[mt][j][0]), u2h(pa[mt][j][2])));
                    h1 = __hadd2(h1, __hadd2(u2h(pa[mt][j][1]), u2h(pa[mt][j][3])));
                }
                const float ls0 = __low2float(h0) + __high2float(h0), ls1 = __low2float(h1) + __high2float(h1);
                lrow[mt][0] = lrow[mt][0] * al[mt][0] + ls0;
                lrow[mt][1] = lrow[mt][1] * al[mt][1] + ls1;
                if (track) {
#pragma unroll
                    for (int sl = 0; sl < 4; sl++) {
                        lsl[mt][0][sl] = lsl[mt][0][sl] * al[mt][0] + (sl == slot ? ls0 : 0.f);
                        lsl[mt][1][sl] = lsl[mt][1][sl] * al[mt][1] + (sl == slot ? ls1 : 0.f);
                    }
                }
            }
        }
        __syncthreads();  // every warp is done with buf before the next iteration loads into it
    }
    const int g = lane >> 2, tq = lane & 3;
    float msum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            float l = lrow[mt][hh];
            l += __shfl_xor_sync(0xffffffffu, l, 1);
            l += __shfl_xor_sync(0xffffffffu, l, 2);
            const float inv = 1.f / l;
            if (track) {
#pragma unroll
                for (int sl = 0; sl < 4; sl++) {
                    float v = lsl[mt][hh][sl];
                    v += __shfl_xor_sync(0xffffffffu, v, 1);
                    v += __shfl_xor_sync(0xffffffffu, v, 2);
                    msum[sl] += v * inv;
                }
            }
            int t, y, x;
            qtok(warp * 32 + mt * 16 + g + hh * 8, t, y, x);
            if (y < 0 || y >= p.H || x < 0 || x >= p.W) continue;
            if (MODE == 1 && 2 * pair + (warp >> 1) >= p.nwin) continue;
            const size_t px = (size_t)y * p.W + x;
#pragma unroll
            for (int n = 0; n < 4; n++) {
                const int d = n * 8 + tq * 2;
                float v0 = o[mt][n][2 * hh] * inv, v1 = o[mt][n][2 * hh + 1] * inv;
                if (p.gate) {
                    const float2 gl = __half22float2(*reinterpret_cast<const half2 *>(p.gate + px * p.sg + p.go + h * p.ho + d));
                    v0 *= 1.f / (1.f + __expf(-gl.x));
                    v1 *= 1.f / (1.f + __expf(-gl.y));
                }
                *reinterpret_cast<half2 *>(p.out + px * p.so + p.oo + h * p.ho + d) = __floats2half2_rn(v0, v1);
            }
        }
    if (track) {
        // the CTA's 128 rows: lanes with tq == 0 hold rows g, g + 8 of both m-tiles; sum over g, then warps
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            float v = msum[sl];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 16);
            if (lane == 0) sred[warp][sl] = v;
        }
        __syncthreads();
        if (tid < 4) atomicAdd(p.mass + ((size_t)h * p.nt + tile) * 4 + tid, (sred[0][tid] + sred[1][tid] + sred[2][tid] + sred[3][tid]) * (1.f / 256));
    }
#else
    __trap();
#endif
}

__device__ __forceinline__ int nswz(int r, int c8) { return c8 ^ ((r >> 1) & 3); }

// ---- 256 queries a CTA (16 warps of 16 rows, two CTAs an SM), 24 content dims + 8 lane dims, 1024 keys in blocks of 64
// through swizzled [64][32] K and V buffers (two stages), online softmax per block (exp2 in fp16, as the scores).
// TILE false: windows of ws x ws (ws <= 32, ws^2 a multiple of 256), the queries a 256-token slice of the window.
// TILE true: a 16 x 16 query tile against its 4 routed key tiles; the keys' lane dims are [cos, sin] of the phase at
// their offset from the query tile's centre, by angle addition (the tile offset's and the position's angles), and with
// p.mass each key tile's share of the softmax mass is added up per query tile.
template <bool TILE, int WSC = 0>
__global__ void __launch_bounds__(512, 2) k_far(LaneP p)
{
#if LANE_OK
    __shared__ __align__(128) half sq[256][32], sk[2][64][32], sv[2][64][32];
    __shared__ int sy[TILE ? 5 : 1][32], sx[TILE ? 5 : 1][32];  // TILE: [key tile][16], query tile at [4]
    __shared__ __align__(16) float sloc[TILE ? 256 : 1][8];    // [cos, sin] x 4 of a position's angle
    __shared__ __align__(16) float srot[TILE ? 4 : 1][8];      // [cos, sin] x 4 of a key tile's offset angle
    __shared__ half2 smass[TILE ? 4 : 1][TILE ? 256 : 1];  // per key tile: (sum, max) of each row (the max is an fp16 score)
    __shared__ int stile[4];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int bid = p.rev ? (int)(gridDim.x - 1 - blockIdx.x) : (int)blockIdx.x;
    int h, qb = 0, tile = 0, qy0, qx0, ws;
    if (TILE) {
        h = bid % p.heads;
        tile = bid / p.heads;
        ws = 16;
        qy0 = (tile / p.ntx) * 16;
        qx0 = (tile % p.ntx) * 16;
        if (tid < 4) stile[tid] = p.tiles[((size_t)h * p.nt + tile) * 4 + tid];
        __syncthreads();
        if (tid < 64) {
            const int kt = tid >> 4, i = tid & 15, tk = stile[kt];
            sy[kt][i] = mref((tk / p.ntx) * 16 + i, p.H) * p.W;
            sx[kt][i] = mref((tk % p.ntx) * 16 + i, p.W);
        } else if (tid < 80) {
            sy[4][tid - 64] = mref(qy0 + tid - 64, p.H) * p.W;
            sx[4][tid - 64] = mref(qx0 + tid - 64, p.W);
        } else if (tid < 96) {
            const int kt = (tid - 80) >> 2, j = (tid - 80) & 3, tk = stile[kt];
            const float *f = p.kfreq + h * 8;
            const float a = (float)((tk / p.ntx - tile / p.ntx) * 16) * f[2 * j] + (float)((tk % p.ntx - tile % p.ntx) * 16) * f[2 * j + 1];
            sincosf(a, &srot[kt][4 + j], &srot[kt][j]);
        }
        for (int i = tid; i < 1024; i += 512) {
            const int t = i >> 2, j = i & 3;
            const float *f = p.kfreq + h * 8;
            const float a = ((float)(t >> 4) - 7.5f) * f[2 * j] + ((float)(t & 15) - 7.5f) * f[2 * j + 1];
            sincosf(a, &sloc[t][4 + j], &sloc[t][j]);
        }
    } else {
        ws = WSC ? WSC : p.ws;
        const int nqb = p.T >> 8, wh = bid / nqb;
        qb = bid % nqb;
        h = wh % p.heads;
        const int win = wh / p.heads;
        qy0 = (win / p.nwx) * ws - p.shift;
        qx0 = (win % p.nwx) * ws - p.shift;
        const int r0 = (qb << 8) / ws, r1 = ((qb << 8) + 255) / ws;
        if (qy0 + r1 < 0 || qy0 + r0 >= p.H) return;
        if (tid < ws) {
            sy[0][tid] = mref(qy0 + tid, p.H) * p.W;
            sx[0][tid] = mref(qx0 + tid, p.W);
        }
    }
    __syncthreads();
    const int qc = p.qo + h * p.hqk, kc0 = p.ko + h * p.hqk, vc = p.vo + h * p.hv;
    const half *qtab = p.qlane + (size_t)h * (TILE ? 256 : p.T) * 8, *ktab = TILE ? nullptr : p.klane + (size_t)h * p.T * 8;
    // the queries: 256 rows x 4 chunks, 2 a thread
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int i = tid + j * 512, r = i >> 2, c = i & 3, t = (qb << 8) + r;
        const int px = TILE ? sy[4][t >> 4] + sx[4][t & 15] : sy[0][t / ws] + sx[0][t % ws];
        cp16(&sq[r][nswz(r, c) * 8], c < 3 ? p.qkv + (size_t)px * p.sq + qc + c * 8 : qtab + (size_t)t * 8);
    }
    auto stage = [&](int kb, int buf) {  // 64 keys x (4 K + 4 V chunks), one a thread
        const int r = tid >> 3, c = tid & 7, t = kb * 64 + r;
        int px;
        if (TILE) {
            const int kt = kb >> 2, l = t & 255;
            px = sy[kt][l >> 4] + sx[kt][l & 15];
            if (c == 3) {
                const float4 lc = *reinterpret_cast<const float4 *>(&sloc[l][0]), ls = *reinterpret_cast<const float4 *>(&sloc[l][4]);
                const float4 rc = *reinterpret_cast<const float4 *>(&srot[kt][0]), rs = *reinterpret_cast<const float4 *>(&srot[kt][4]);
                uint4 u;
                u.x = h2u(__floats2half2_rn(lc.x * rc.x - ls.x * rs.x, lc.y * rc.y - ls.y * rs.y));
                u.y = h2u(__floats2half2_rn(lc.z * rc.z - ls.z * rs.z, lc.w * rc.w - ls.w * rs.w));
                u.z = h2u(__floats2half2_rn(ls.x * rc.x + lc.x * rs.x, ls.y * rc.y + lc.y * rs.y));
                u.w = h2u(__floats2half2_rn(ls.z * rc.z + lc.z * rs.z, ls.w * rc.w + lc.w * rs.w));
                *reinterpret_cast<uint4 *>(&sk[buf][r][nswz(r, 3) * 8]) = u;
                return;
            }
        } else {
            px = sy[0][t / ws] + sx[0][t % ws];
        }
        const half *row = p.qkv + (size_t)px * p.sq;
        if (c < 4)
            cp16(&sk[buf][r][nswz(r, c) * 8], c < 3 ? row + kc0 + c * 8 : ktab + (size_t)t * 8);
        else
            cp16(&sv[buf][r][nswz(r, c - 4) * 8], row + vc + (c - 4) * 8);
    };
    // WSC (a divisor of 64): the thread's chunk of every stage is at a fixed shared address and a fixed column; only
    // the key row's window row changes (its column is the same in every block), or with the lane dims a fixed step
    constexpr bool FIX = !TILE && WSC > 0 && 64 % (WSC ? WSC : 1) == 0;
    const int sr = tid >> 3, scn = tid & 7;
    const uint32_t sdst = scn < 4 ? smem(&sk[0][sr][nswz(sr, scn) * 8]) : smem(&sv[0][sr][nswz(sr, scn - 4) * 8]);
    const half *sbase = scn == 3 ? (FIX ? ktab + sr * 8 : nullptr) : p.qkv + (scn < 3 ? kc0 + scn * 8 : vc + (scn - 4) * 8);
    const int sxc = FIX ? sx[0][sr % (WSC ? WSC : 1)] : 0;
    auto stage_fix = [&](int kb, int buf) {
        constexpr int RPB = 64 / (WSC ? WSC : 64);  // window rows a block
        const size_t off = scn == 3 ? (size_t)kb * 512 : (size_t)(sy[0][kb * RPB + sr / (WSC ? WSC : 1)] + sxc) * p.sq;
        cp16a(sdst + buf * 4096, sbase + off);
    };
    // the fragments' shared addresses: K's and V's 16-row steps are 1024 bytes, the second 16-dim step the chunk ^ 2
    // (bit 5 of the address: the rows' swizzle depends on row bits 1-2 only)
    const uint32_t qadr = smem(&sq[warp * 16 + (lane & 15)][nswz(warp * 16 + (lane & 15), lane >> 4) * 8]);
    const int kr0 = (lane & 7) + (lane >> 4) * 8, vr0 = (lane & 7) + ((lane >> 3) & 1) * 8;
    const uint32_t kadr = smem(&sk[0][kr0][nswz(kr0, (lane >> 3) & 1) * 8]), vadr = smem(&sv[0][vr0][nswz(vr0, lane >> 4) * 8]);
    if (FIX)
        stage_fix(0, 0);
    else
        stage(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    const int nkb = TILE ? 16 : p.T >> 6;
    const bool track = TILE && p.mass;
    uint32_t qa[2][4];
    float o[4][4] = {}, m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f, t0 = 0.f, t1 = 0.f;
    for (int kb = 0; kb < nkb; kb++) {
        const int buf = kb & 1;
        if (kb + 1 < nkb) {
            if (FIX)
                stage_fix(kb + 1, buf ^ 1);
            else
                stage(kb + 1, buf ^ 1);
        }
        cp_commit();
        ldsm_x4a(qa[0], qadr);
        ldsm_x4a(qa[1], qadr ^ 32);
        const uint32_t ka = kadr + buf * 4096, va = vadr + buf * 4096;
        uint32_t sc[8][2];
#pragma unroll
        for (int np = 0; np < 4; np++) {
            uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                uint32_t b[4];
                ldsm_x4a(b, (kc ? ka ^ 32 : ka) + np * 1024);
                mma16(d0, qa[kc], b[0], b[1]);
                mma16(d1, qa[kc], b[2], b[3]);
            }
            sc[2 * np][0] = d0[0];
            sc[2 * np][1] = d0[1];
            sc[2 * np + 1][0] = d1[0];
            sc[2 * np + 1][1] = d1[1];
        }
        if (p.gate && kb == nkb - 1) {
            // the warp's 16 query rows in sq are read for the last time (S above consumed them): copy the gate
            // logits of the same rows there, under this iteration's softmax and PV
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int i = lane + j * 32, r = warp * 16 + (i >> 2), c = i & 3, t = (qb << 8) + r;
                const int y = qy0 + t / ws, x = qx0 + t % ws;
                if (y >= 0 && y < p.H && x >= 0 && x < p.W) cp16(&sq[r][c * 8], p.gate + ((size_t)y * p.W + x) * p.sg + p.go + h * p.ho + c * 8);
            }
            cp_commit();
        }
        half2 x0 = u2h(sc[0][0]), x1 = u2h(sc[0][1]);
#pragma unroll
        for (int n = 1; n < 8; n++) {
            x0 = __hmax2(x0, u2h(sc[n][0]));
            x1 = __hmax2(x1, u2h(sc[n][1]));
        }
        float mx0 = fmaxf(__low2float(x0), __high2float(x0)), mx1 = fmaxf(__low2float(x1), __high2float(x1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2)), m0);
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2)), m1);
        const float al0 = ex2f(m0 - mx0), al1 = ex2f(m1 - mx1);
        m0 = mx0;
        m1 = mx1;
        // exp2(s - max) two at a time in fp16 (the scores are fp16 already)
        uint32_t pa[4][4];
        const half2 hm0 = __float2half2_rn(mx0), hm1 = __float2half2_rn(mx1);
#pragma unroll
        for (int n = 0; n < 8; n++) {
            pa[n >> 1][(n & 1) * 2] = ex2h2(h2u(__hsub2(u2h(sc[n][0]), hm0)));
            pa[n >> 1][(n & 1) * 2 + 1] = ex2h2(h2u(__hsub2(u2h(sc[n][1]), hm1)));
        }
        half2 s0 = __hadd2(u2h(pa[0][0]), u2h(pa[0][2])), s1 = __hadd2(u2h(pa[0][1]), u2h(pa[0][3]));
#pragma unroll
        for (int j = 1; j < 4; j++) {
            s0 = __hadd2(s0, __hadd2(u2h(pa[j][0]), u2h(pa[j][2])));
            s1 = __hadd2(s1, __hadd2(u2h(pa[j][1]), u2h(pa[j][3])));
        }
        const float b0 = __low2float(s0) + __high2float(s0), b1 = __low2float(s1) + __high2float(s1);
        l0 = l0 * al0 + b0;
        l1 = l1 * al1 + b1;
        if (track) {
            // this key tile's mass so far (this lane's columns), relative to the running max
            t0 = t0 * al0 + b0;
            t1 = t1 * al1 + b1;
            if ((kb & 3) == 3) {
                t0 += __shfl_xor_sync(0xffffffffu, t0, 1);
                t0 += __shfl_xor_sync(0xffffffffu, t0, 2);
                t1 += __shfl_xor_sync(0xffffffffu, t1, 1);
                t1 += __shfl_xor_sync(0xffffffffu, t1, 2);
                if (tq == 0) {
                    const int r = warp * 16 + g;
                    smass[kb >> 2][r] = __floats2half2_rn(t0, m0);
                    smass[kb >> 2][r + 8] = __floats2half2_rn(t1, m1);
                }
                t0 = t1 = 0.f;
            }
        }
        uint32_t pv[4][2] = {};
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int dp = 0; dp < 2; dp++) {
                uint32_t b[4];
                ldsm_x4_ta(b, (dp ? va ^ 32 : va) + j * 1024);
                mma16(pv[2 * dp], pa[j], b[0], b[1]);
                mma16(pv[2 * dp + 1], pa[j], b[2], b[3]);
            }
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const float2 u = u2f(pv[n][0]), v = u2f(pv[n][1]);
            o[n][0] = o[n][0] * al0 + u.x;
            o[n][1] = o[n][1] * al0 + u.y;
            o[n][2] = o[n][2] * al1 + v.x;
            o[n][3] = o[n][3] * al1 + v.y;
        }
        // block kb + 1 is in for every thread, and every warp is done with buf (the next iteration stages into it)
        cp_wait<0>();
        __syncthreads();
    }
    if (p.gate) {
        cp_wait<0>();
        __syncwarp();
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        float l = hh ? l1 : l0;
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const float inv = 1.f / l;
        const int r = warp * 16 + g + hh * 8, t = (qb << 8) + r;
        if (track && tq == 0) {
            const float m = hh ? m1 : m0;
#pragma unroll
            for (int sl = 0; sl < 4; sl++) {
                const float2 v = __half22float2(smass[sl][r]);
                smass[sl][r] = __floats2half2_rn(v.x * ex2f(v.y - m) * inv, 0.f);
            }
        }
        const int y = qy0 + t / ws, x = qx0 + t % ws;
        if (y < 0 || y >= p.H || x < 0 || x >= p.W) continue;
        const size_t px = (size_t)y * p.W + x;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            const int d = n * 8 + tq * 2;
            float v0 = o[n][2 * hh] * inv, v1 = o[n][2 * hh + 1] * inv;
            half2 ov = __floats2half2_rn(v0, v1);
            if (p.gate) ov = __hmul2(ov, sigm2(*reinterpret_cast<const half2 *>(&sq[r][d])));
            if (p.o16)
                *reinterpret_cast<half2 *>(&sq[r][d]) = ov;  // the warp's own rows (its gate element read above)
            else
                *reinterpret_cast<half2 *>(p.out + px * p.so + p.oo + h * p.ho + d) = ov;
        }
    }
    if (p.o16) {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = lane + j * 32, r = warp * 16 + (i >> 2), c = i & 3, t = (qb << 8) + r;
            const int y = qy0 + t / ws, x = qx0 + t % ws;
            if (y >= 0 && y < p.H && x >= 0 && x < p.W)
                *reinterpret_cast<uint4 *>(p.out + ((size_t)y * p.W + x) * p.so + p.oo + h * p.ho + c * 8) = *reinterpret_cast<const uint4 *>(&sq[r][c * 8]);
        }
    }
    if (track) {
        __syncthreads();
        if (warp < 4) {
            float v = 0.f;
            for (int r = lane; r < 256; r += 32) v += __low2float(smass[warp][r]);
#pragma unroll
            for (int o2 = 16; o2; o2 >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o2);
            if (lane == 0) atomicAdd(p.mass + ((size_t)h * p.nt + tile) * 4 + warp, v * (1.f / 256));
        }
    }
#else
    __trap();
#endif
}

// ---- 8 x 8 windows, 24 content dims + 8 lane dims: a unit is one window and one head (4 warps, 16 queries each),
// two units a CTA. K [64][32] and V [64][32] in shared memory with 16-byte chunks XOR-swizzled (no padding,
// 8 KB a unit), the queries straight into A fragments, one 64-key softmax (no rescaling).

// GS: the gate logits staged in shared memory too (16-byte aligned rows)
template <bool GS>
__global__ void __launch_bounds__(256, 3) k_near(LaneP p, int units)
{
#if LANE_OK
    __shared__ __align__(16) half sk[2][64][32], sv[2][64][32], sq[2][64][32], sg[GS ? 2 : 1][GS ? 64 : 1][32];
    const int tid = threadIdx.x, un = tid >> 7, lt = tid & 127, warp = (tid >> 5) & 3, lane = tid & 31, g = lane >> 2, tq = lane & 3;
    const int u0 = (p.rev ? (int)(gridDim.x - 1 - blockIdx.x) : (int)blockIdx.x) * 2 + un, u = min(u0, units - 1), win = u / p.heads, h = u % p.heads;
    const int y0 = (win / p.nwx) * 8 - p.shift, x0 = (win % p.nwx) * 8 - p.shift;
    // the window's pixel of row r (reflected at the image's edges; no table in shared memory: 32 KB a CTA keeps 3 on an SM)
    auto pix = [&](int r) { return mref(y0 + (r >> 3), p.H) * p.W + mref(x0 + (r & 7), p.W); };
    const int px0 = pix(lt >> 2), px1 = pix((lt + 128) >> 2);
    const int qc = p.qo + h * p.hqk, kc0 = p.ko + h * p.hqk, vc = p.vo + h * p.hv;
    const half *ktab = p.klane + (size_t)h * 64 * 8, *qtab = p.qlane + (size_t)h * 64 * 8;
    // group 0: K and Q (3 content chunks + the lane chunk each); group 1: V (4 chunks) and with GS the gate logits
    // of the window's pixels (4 chunks; none for pixels outside the image, whose outputs aren't stored), waited
    // for only before P V. 256 copies a unit and group, 2 a thread.
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const int i = lt + (j & 1) * 128, r = i >> 2, c = i & 3;
        const half *row = p.qkv + (size_t)(j & 1 ? px1 : px0) * p.sq;
        if (j < 2) {
            cp16ca(&sk[un][r][nswz(r, c) * 8], c < 3 ? row + kc0 + c * 8 : ktab + r * 8);
        } else {
            cp16ca(&sq[un][r][nswz(r, c) * 8], c < 3 ? row + qc + c * 8 : qtab + r * 8);
        }
    }
    cp_commit();
#pragma unroll
    for (int j = 0; j < (GS ? 4 : 2); j++) {
        const int i = lt + (j & 1) * 128, r = i >> 2, c = i & 3;
        if (j < 2) {
            cp16ca(&sv[un][r][nswz(r, c) * 8], p.qkv + (size_t)(j & 1 ? px1 : px0) * p.sq + vc + c * 8);
        } else if (GS) {
            const int y = y0 + (r >> 3), x = x0 + (r & 7);
            if (y >= 0 && y < p.H && x >= 0 && x < p.W)
                cp16ca(&sg[un][r][nswz(r, c) * 8], p.gate + ((size_t)y * p.W + x) * p.sg + p.go + h * p.ho + c * 8);
        }
    }
    cp_commit();
    // the gate logits of this lane's outputs, loaded now so their latency hides under the attention
    uint32_t gl[2][4] = {};
    if (!GS && p.gate)
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int r = warp * 16 + g + hh * 8, y = y0 + (r >> 3), x = x0 + (r & 7);
            if (y < 0 || y >= p.H || x < 0 || x >= p.W) continue;
            const half *gt = p.gate + ((size_t)y * p.W + x) * p.sg + p.go + h * p.ho + 2 * tq;
#pragma unroll
            for (int n = 0; n < 4; n++) gl[hh][n] = __ldg(reinterpret_cast<const unsigned *>(gt + n * 8));
        }
    cp_wait<1>();
    __syncthreads();
    // the queries: A fragments of rows 16 warp .. + 15
    uint32_t qa[2][4];
#pragma unroll
    for (int kc = 0; kc < 2; kc++) {
        const int r = warp * 16 + (lane & 15);
        ldsm_x4(qa[kc], &sq[un][r][nswz(r, kc * 2 + (lane >> 4)) * 8]);
    }
    // S = Q K^T (fp16 sums): s[n][0] rows g, s[n][1] rows g + 8, keys 8 n + 2 tq (+1)
    uint32_t sc[8][2];
#pragma unroll
    for (int np = 0; np < 4; np++) {
        uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
        const int kr = np * 16 + (lane & 7) + (lane >> 4) * 8;
#pragma unroll
        for (int kc = 0; kc < 2; kc++) {
            uint32_t b[4];
            ldsm_x4(b, &sk[un][kr][nswz(kr, kc * 2 + ((lane >> 3) & 1)) * 8]);
            mma16(d0, qa[kc], b[0], b[1]);
            mma16(d1, qa[kc], b[2], b[3]);
        }
        sc[2 * np][0] = d0[0];
        sc[2 * np][1] = d0[1];
        sc[2 * np + 1][0] = d1[0];
        sc[2 * np + 1][1] = d1[1];
    }
    half2 m0 = *reinterpret_cast<const half2 *>(&sc[0][0]), m1 = *reinterpret_cast<const half2 *>(&sc[0][1]);
#pragma unroll
    for (int n = 1; n < 8; n++) {
        m0 = __hmax2(m0, *reinterpret_cast<const half2 *>(&sc[n][0]));
        m1 = __hmax2(m1, *reinterpret_cast<const half2 *>(&sc[n][1]));
    }
    float mx0 = fmaxf(__low2float(m0), __high2float(m0)), mx1 = fmaxf(__low2float(m1), __high2float(m1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    // P = exp2(s - max) in fp16, two at a time (as k_far)
    uint32_t pa[4][4];
    const half2 hm0 = __float2half2_rn(mx0), hm1 = __float2half2_rn(mx1);
    half2 hs0 = __float2half2_rn(0.f), hs1 = hs0;
#pragma unroll
    for (int n = 0; n < 8; n++) {
        pa[n >> 1][(n & 1) * 2] = ex2h2(h2u(__hsub2(u2h(sc[n][0]), hm0)));
        pa[n >> 1][(n & 1) * 2 + 1] = ex2h2(h2u(__hsub2(u2h(sc[n][1]), hm1)));
        hs0 = __hadd2(hs0, u2h(pa[n >> 1][(n & 1) * 2]));
        hs1 = __hadd2(hs1, u2h(pa[n >> 1][(n & 1) * 2 + 1]));
    }
    float l0 = __low2float(hs0) + __high2float(hs0), l1 = __low2float(hs1) + __high2float(hs1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    cp_wait<0>();
    __syncthreads();
    // O = P V (fp16 sums over the 64 keys)
    uint32_t pv[4][2] = {};
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int dp = 0; dp < 2; dp++) {
            uint32_t b[4];
            const int vr = j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
            ldsm_x4_t(b, &sv[un][vr][nswz(vr, dp * 2 + (lane >> 4)) * 8]);
            mma16(pv[2 * dp], pa[j], b[0], b[1]);
            mma16(pv[2 * dp + 1], pa[j], b[2], b[3]);
        }
    if (u0 >= units) return;
    const float i0 = 1.f / l0, i1 = 1.f / l1;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int r = warp * 16 + g + hh * 8, y = y0 + (r >> 3), x = x0 + (r & 7);
        if (y < 0 || y >= p.H || x < 0 || x >= p.W) continue;
        const float iv = hh ? i1 : i0;
        const size_t px = (size_t)y * p.W + x;
        half *o = p.out + px * p.so + p.oo + h * p.ho + 2 * tq;
#pragma unroll
        for (int n = 0; n < 4; n++) {
            float2 v = u2f(pv[n][hh]);
            v.x *= iv;
            v.y *= iv;
            half2 ov = __floats2half2_rn(v.x, v.y);
            if (GS) ov = __hmul2(ov, sigm2(*reinterpret_cast<const half2 *>(&sg[un][r][nswz(r, n) * 8 + 2 * tq])));
            else if (p.gate) ov = __hmul2(ov, sigm2(u2h(gl[hh][n])));  // O * sigmoid(gate)
            if (p.o16)
                *reinterpret_cast<half2 *>(&sq[un][r][nswz(r, n) * 8 + 2 * tq]) = ov;  // the warp's own query rows
            else
                *reinterpret_cast<half2 *>(o + n * 8) = ov;
        }
    }
    if (p.o16) {
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = lane + j * 32, r = warp * 16 + (i >> 2), c = i & 3, y = y0 + (r >> 3), x = x0 + (r & 7);
            if (y >= 0 && y < p.H && x >= 0 && x < p.W)
                *reinterpret_cast<uint4 *>(p.out + ((size_t)y * p.W + x) * p.so + p.oo + h * p.ho + c * 8) =
                    *reinterpret_cast<const uint4 *>(&sq[un][r][nswz(r, c) * 8]);
        }
    }
#else
    __trap();
#endif
}

// ---- tile routing
__global__ void k_tile_desc(const half *qkv, int sq, int qo, int ko, int hqk, int cd, int heads, int H, int W, int ntx, int nt, float *dq, float *dk)
{
    const int h = (int)(blockIdx.x % heads), tile = (int)(blockIdx.x / heads), c = threadIdx.x;
    __shared__ float sv[64];
    float a = 0.f;
    if (c < 2 * cd) {
        const int col = (c < cd ? qo + c : ko + c - cd) + h * hqk, y0 = (tile / ntx) * 16, x0 = (tile % ntx) * 16;
        for (int t = 0; t < 256; t++) a += __half2float(qkv[((size_t)mref(y0 + t / 16, H) * W + mref(x0 + t % 16, W)) * sq + col]);
        a *= 1.f / 256;
    }
    sv[c] = a * a;
    __syncthreads();
    if (c < 2 * cd) {
        float n = 0.f;
        const int b = c < cd ? 0 : cd;
        for (int j = 0; j < cd; j++) n += sv[b + j];
        const float v = a / fmaxf(sqrtf(n), 1e-6f);
        (c < cd ? dq : dk)[((size_t)h * nt + tile) * cd + (c % cd)] = v;
    }
}

// k_tile_desc for 24-channel descriptors at 8-half alignment: a thread sums 8 tokens of one 8-channel chunk with
// 16-byte loads, then the 32 token groups are added in a fixed order (as fast as the tile's reads allow).
__global__ void __launch_bounds__(192) k_tile_desc24(const half *qkv, int sq, int qo, int ko, int hqk, int heads, int H, int W, int ntx, int nt, float *dq, float *dk)
{
    constexpr int cd = 24;
    const int h = (int)(blockIdx.x % heads), tile = (int)(blockIdx.x / heads), tid = threadIdx.x;
    const int c6 = tid % 6, tg = tid / 6, y0 = (tile / ntx) * 16, x0 = (tile % ntx) * 16;
    const int col0 = (c6 < 3 ? qo + c6 * 8 : ko + (c6 - 3) * 8) + h * hqk;
    __shared__ float part[32][2 * cd + 1];
    __shared__ float sv[2 * cd];
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int t = tg * 8 + j;
        const uint4 u = __ldg(reinterpret_cast<const uint4 *>(qkv + ((size_t)mref(y0 + t / 16, H) * W + mref(x0 + t % 16, W)) * sq + col0));
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float2 f = __half22float2(*reinterpret_cast<const half2 *>(&w[q]));
            a[2 * q] += f.x, a[2 * q + 1] += f.y;
        }
    }
#pragma unroll
    for (int q = 0; q < 8; q++) part[tg][c6 * 8 + q] = a[q];
    __syncthreads();
    float m = 0.f;
    if (tid < 2 * cd) {
        for (int g = 0; g < 32; g++) m += part[g][tid];
        m *= 1.f / 256;
        sv[tid] = m * m;
    }
    __syncthreads();
    if (tid < 2 * cd) {
        float n = 0.f;
        const int b = tid < cd ? 0 : cd;
        for (int j = 0; j < cd; j++) n += sv[b + j];
        const float v = m / fmaxf(sqrtf(n), 1e-6f);
        (tid < cd ? dq : dk)[((size_t)h * nt + tile) * cd + (tid % cd)] = v;
    }
}

// k_tile_desc24 for NH heads: a CTA per tile reads every head's q and k columns at once (each token's NH x 48
// values in 16-byte chunks, a token row of the tile per 6 NH threads) instead of a CTA per head
template <int NH>
__global__ void __launch_bounds__(NH * 96) k_tile_desc24x4(const half *qkv, int sq, int qo, int ko, int hqk, int H, int W, int ntx, int nt, float *dq,
                                                        float *dk)
{
    constexpr int cd = 24, NC = 2 * NH * cd / 8;  // 6 NH chunks of 8 a token: head c / 6, q (c % 6 < 3) or k
    const int tile = (int)blockIdx.x, tid = threadIdx.x, c = tid % NC, tg = tid / NC;  // tg: the tile's row
    const int hc = c / 6, jc = c % 6;
    const int y0 = (tile / ntx) * 16, x0 = (tile % ntx) * 16, col0 = (jc < 3 ? qo + jc * 8 : ko + (jc - 3) * 8) + hc * hqk;
    __shared__ float part[16][NC * 8 + 1];
    __shared__ float sv[NC * 8];
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const half *row = qkv + (size_t)mref(y0 + tg, H) * W * sq + col0;
#pragma unroll 8
    for (int j = 0; j < 16; j++) {
        const uint4 u = __ldg(reinterpret_cast<const uint4 *>(row + (size_t)mref(x0 + j, W) * sq));
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float2 f = __half22float2(*reinterpret_cast<const half2 *>(&w[q]));
            a[2 * q] += f.x, a[2 * q + 1] += f.y;
        }
    }
#pragma unroll
    for (int q = 0; q < 8; q++) part[tg][c * 8 + q] = a[q];
    __syncthreads();
    // value v: head v / 48, q (v % 48 < 24) or k, element v % 24; each run of 24 is normalised on its own
    float m = 0.f;
    if (tid < NC * 8) {
        for (int g = 0; g < 16; g++) m += part[g][tid];
        m *= 1.f / 256;
        sv[tid] = m * m;
    }
    __syncthreads();
    if (tid < NC * 8) {
        float n = 0.f;
        const int b = tid / cd * cd;
        for (int j2 = 0; j2 < cd; j2++) n += sv[b + j2];
        const float v = m / fmaxf(sqrtf(n), 1e-6f);
        const int h = tid / (2 * cd), kk = tid % (2 * cd) >= cd;
        (kk ? dk : dq)[((size_t)h * nt + tile) * cd + (tid % cd)] = v;
    }
}

__constant__ int kSeedOff[16][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1},  {1, -1},  {1, 0},  {1, 1},
                                    {-2, 0},  {2, 0},  {0, -2}, {0, 2},  {-3, -3}, {-3, 3}, {3, -3}, {3, 3}};

// a candidate tile's routing score: the descriptors' dot product less the distance penalty and the index
// tie-break, every operation rounded on its own (no contraction)
__device__ __forceinline__ float route_score(const float *vq, const float *vk, int cd, int cand, int ntx, int qy, int qx, float lambda, int nt)
{
    float d = 0.f;
    for (int e = 0; e < cd; e++) d = __fadd_rn(d, __fmul_rn(vq[e], vk[e]));
    const float ddy = (float)(cand / ntx - qy), ddx = (float)(cand % ntx - qx);
    const float dist = __fsqrt_rn(__fadd_rn(__fadd_rn(__fmul_rn(ddy, ddy), __fmul_rn(ddx, ddx)), 1e-12f));
    return __fsub_rn(__fsub_rn(d, __fmul_rn(__fmul_rn(lambda, dist), 1.f / 16)), __fmul_rn((float)cand, 1e-6f / nt));
}

// A warp per (head, tile): lane j scores candidate j (deduplicated: the query's own tile and repeats score -1e9),
// then three warp-wide picks of the best unused one, ties to the lower index. (A thread per query left most SMs
// idle.)
__global__ void __launch_bounds__(256) k_tile_route(const float *dq, const float *dk, int cd, int heads, int ntx, int nty, bool explore,
                                                      const int *seed_ids, const float *seed_mass, float lambda, int *ids)
{
    const int nt = ntx * nty, i = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (i >= heads * nt) return;
    const int h = i / nt, q = i % nt, qy = q / ntx, qx = q % ntx;
    int n, cand = q;
    if (!explore) {
        n = 16;
        if (lane < 16) {
            const int cy = min(max(qy + kSeedOff[lane][0], 0), nty - 1), cx = min(max(qx + kSeedOff[lane][1], 0), ntx - 1);
            cand = cy * ntx + cx;
        }
    } else {
        n = 11;
        const int *sid = seed_ids + (size_t)i * 4;
        const float *sm = seed_mass + (size_t)i * 4;
        float m[3];
        for (int j = 0; j < 3; j++) m[j] = sm[j + 1] - (float)sid[j + 1] * (1e-6f / nt);
        int a = 0;
        for (int j = 1; j < 3; j++)
            if (m[j] > m[a]) a = j;
        int b = a == 0 ? 1 : 0;
        for (int j = 0; j < 3; j++)
            if (j != a && m[j] > m[b]) b = j;
        if (lane < 3) cand = sid[lane + 1];
        else if (lane < 7) cand = seed_ids[((size_t)h * nt + sid[a + 1]) * 4 + lane - 3];
        else if (lane < 11) cand = seed_ids[((size_t)h * nt + sid[b + 1]) * 4 + lane - 7];
    }
    bool ok = lane < n && cand != q;
    for (int k = 0; k < 16; k++) {
        const int ck = __shfl_sync(0xffffffffu, cand, k);
        if (k < lane && ck == cand) ok = false;
    }
    float sc = -1e9f;
    if (ok) {
        sc = route_score(dq + (size_t)i * cd, dk + ((size_t)h * nt + cand) * cd, cd, cand, ntx, qy, qx, lambda, nt);
    }
    bool used = lane >= n;
    int out[3];
    for (int k = 0; k < 3; k++) {
        float bv = used ? -INFINITY : sc;
        int bj = used ? 64 : lane;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oj = __shfl_xor_sync(0xffffffffu, bj, o);
            if (ov > bv || (ov == bv && oj < bj)) bv = ov, bj = oj;
        }
        const int cb = __shfl_sync(0xffffffffu, cand, bj & 31);
        if (lane == bj) used = true;
        out[k] = bv > -1e8f ? cb : q;
    }
    if (lane == 0) {
        int *o = ids + (size_t)i * 4;
        o[0] = q;
        o[1] = out[0];
        o[2] = out[1];
        o[3] = out[2];
    }
}

}  // namespace

cudaError_t tlaneattn(const TLaneAttn &a, cudaStream_t s)
{
    const bool tile = a.tiles != nullptr;
    if ((a.cd != 8 && a.cd != 24) || a.heads < 1 || a.H < 1 || a.W < 1 || a.sq % 8 || a.qo % 8 || a.ko % 8 || a.vo % 8 || a.hqk % 8 ||
        a.hv % 8 || a.ho % 2 || a.so % 2 || a.oo % 2 || (a.gate && (a.sg % 2 || a.go % 2)) || (uintptr_t)a.qkv % 16 || (uintptr_t)a.qlane % 16 || !a.out)
        return cudaErrorInvalidValue;
    LaneP p{};
    p.rev = a.rev;
    p.qkv = (const half *)a.qkv;
    p.sq = a.sq;
    p.qo = a.qo;
    p.ko = a.ko;
    p.vo = a.vo;
    p.hqk = a.hqk;
    p.hv = a.hv;
    p.ho = a.ho ? a.ho : a.hv;
    p.H = a.H;
    p.W = a.W;
    p.heads = a.heads;
    p.qlane = (const half *)a.qlane;
    p.klane = (const half *)a.klane;
    p.gate = (const half *)a.gate;
    p.sg = a.sg;
    p.go = a.go;
    p.out = (half *)a.out;
    p.so = a.so;
    p.oo = a.oo;
    p.o16 = a.so % 8 == 0 && a.oo % 8 == 0 && p.ho % 8 == 0 && (uintptr_t)a.out % 16 == 0;
    int mode;
    unsigned grid;
    if (tile) {
        if (!a.kfreq) return cudaErrorInvalidValue;
        p.ntx = (a.W + 15) / 16;
        const int nty = (a.H + 15) / 16;
        p.nt = p.ntx * nty;
        if (nty * 16 - a.H > a.H - 1 || p.ntx * 16 - a.W > a.W - 1) return cudaErrorInvalidValue;
        p.tiles = a.tiles;
        p.kfreq = a.kfreq;
        p.mass = a.mass;
        p.ws = 16;
        mode = 2;
        grid = (unsigned)p.nt * a.heads * 2;
    } else {
        if (!a.klane || (uintptr_t)a.klane % 16 || a.shift < 0 || a.shift >= a.ws) return cudaErrorInvalidValue;
        const int T = a.ws * a.ws;
        if (a.ws != 8 && (a.ws < 16 || T % BQ)) return cudaErrorInvalidValue;
        const int nwy = (a.H + a.shift + a.ws - 1) / a.ws, nwx = (a.W + a.shift + a.ws - 1) / a.ws;
        if (a.shift > a.H - 1 || a.shift > a.W - 1 || nwy * a.ws - a.shift - a.H > a.H - 1 || nwx * a.ws - a.shift - a.W > a.W - 1)
            return cudaErrorInvalidValue;  // one reflection
        p.ws = a.ws;
        p.shift = a.shift;
        p.nwx = nwx;
        p.nwin = nwy * nwx;
        p.T = T;
        if (a.ws == 8) {
            mode = 1;
            grid = (unsigned)((p.nwin + 1) / 2) * a.heads;
        } else {
            mode = 0;
            p.nqb = T / BQ;
            grid = (unsigned)p.nwin * a.heads * p.nqb;
        }
    }
    auto launch = [&](auto kern, int kp) -> cudaError_t {
        const bool qal = mode != 1 && BQ * kp <= 2 * BK * VP;
        const int smem = (2 * BK * kp + 2 * BK * VP + (qal ? 0 : BQ * kp)) * 2 + 2 * BK * 4;
        kern<<<grid, 128, smem, s>>>(p);
        return cudaGetLastError();
    };
    if (mode == 1 && a.cd == 24 && !std::getenv("AJI_LANE_OLDNEAR")) {
        const int units = p.nwin * a.heads;
        const bool gs = a.gate && a.sg % 8 == 0 && a.go % 8 == 0 && p.ho % 8 == 0 && (uintptr_t)a.gate % 16 == 0;
        (gs ? k_near<true> : k_near<false>)<<<(unsigned)((units + 1) / 2), 256, 0, s>>>(p, units);
        return cudaGetLastError();
    }
    // k_far copies the gate logits in 16-byte pieces
    const bool g16 = !a.gate || (a.sg % 8 == 0 && a.go % 8 == 0 && p.ho % 8 == 0 && (uintptr_t)a.gate % 16 == 0);
    if (mode == 0 && a.cd == 24 && a.ws <= 32 && p.T % 256 == 0 && g16 && !std::getenv("AJI_LANE_OLDFAR")) {
        if (a.ws == 32) k_far<false, 32><<<(unsigned)p.nwin * a.heads * (p.T / 256), 512, 0, s>>>(p);
        else k_far<false><<<(unsigned)p.nwin * a.heads * (p.T / 256), 512, 0, s>>>(p);
        return cudaGetLastError();
    }
    if (mode == 2 && a.cd == 24 && g16 && !std::getenv("AJI_LANE_OLDFAR")) {
        k_far<true><<<(unsigned)p.nt * a.heads, 512, 0, s>>>(p);
        return cudaGetLastError();
    }
    if (a.cd == 24) {
        if (mode == 0) return launch(k_laneattn<3, 0>, 40);
        if (mode == 1) return launch(k_laneattn<3, 1>, 40);
        return launch(k_laneattn<3, 2>, 40);
    }
    if (mode == 0) return launch(k_laneattn<1, 0>, 24);
    if (mode == 1) return launch(k_laneattn<1, 1>, 24);
    return launch(k_laneattn<1, 2>, 24);
}

cudaError_t tile_desc(const void *qkv, int sq, int qo, int ko, int hqk, int cd, int heads, int H, int W, float *dq, float *dk, cudaStream_t s)
{
    if (cd < 1 || cd > 32) return cudaErrorInvalidValue;
    const int ntx = (W + 15) / 16, nt = ntx * ((H + 15) / 16);
    static const bool desc_x4 = !std::getenv("AJI_FR_DESC1");
    if (desc_x4 && cd == 24 && (heads == 2 || heads == 4) && sq % 8 == 0 && qo % 8 == 0 && ko % 8 == 0 && hqk % 8 == 0 && (uintptr_t)qkv % 16 == 0) {
        (heads == 2 ? k_tile_desc24x4<2> : k_tile_desc24x4<4>)<<<(unsigned)nt, heads * 96, 0, s>>>((const half *)qkv, sq, qo, ko, hqk, H, W, ntx, nt, dq, dk);
        return cudaGetLastError();
    }
    if (cd == 24 && sq % 8 == 0 && qo % 8 == 0 && ko % 8 == 0 && hqk % 8 == 0 && (uintptr_t)qkv % 16 == 0)
        k_tile_desc24<<<(unsigned)(nt * heads), 192, 0, s>>>((const half *)qkv, sq, qo, ko, hqk, heads, H, W, ntx, nt, dq, dk);
    else
        k_tile_desc<<<(unsigned)(nt * heads), 64, 0, s>>>((const half *)qkv, sq, qo, ko, hqk, cd, heads, H, W, ntx, nt, dq, dk);
    return cudaGetLastError();
}

cudaError_t tile_route(const float *dq, const float *dk, int cd, int heads, int H, int W, bool explore, const int *seed_ids,
                       const float *seed_mass, float lambda, int *ids, cudaStream_t s)
{
    const int ntx = (W + 15) / 16, nty = (H + 15) / 16, n = ntx * nty * heads;
    if (explore && (!seed_ids || !seed_mass)) return cudaErrorInvalidValue;
    k_tile_route<<<(unsigned)((n + 7) / 8), 256, 0, s>>>(dq, dk, cd, heads, ntx, nty, explore, seed_ids, seed_mass, lambda, ids);
    return cudaGetLastError();
}

}  // namespace ajinative
