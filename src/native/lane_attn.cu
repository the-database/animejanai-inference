// native/lane_attn.cu — see lane_attn.h.
#include "native/lane_attn.h"

#include <cstdint>

#include <cuda_fp16.h>

namespace ajinative {
namespace {

__device__ __forceinline__ uint32_t h2u(half2 h) { return *reinterpret_cast<uint32_t *>(&h); }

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
__device__ __forceinline__ void cp16(void *s, const void *g)
{
    const uint32_t a = (uint32_t)__cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(a), "l"(g));
}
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
    // V's pad columns 32..39 hold ones: the PV product's extra n8 tile is P's row sums (the queries, aliased
    // there, take columns 0..KP-1: set after they are in registers)
    auto ones = [&] {
        for (int i = tid; i < 2 * BK; i += 128) *reinterpret_cast<uint4 *>(sv + i * VP + 32) = make_uint4(0x3c003c00u, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u);
    };
    if (!QAL) ones();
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
        ones();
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
            // O += P V and the row sums (V's ones tile): the block's 64 keys summed in fp16, added in fp32
            uint32_t pv[2][5][2];
#pragma unroll
            for (int mt = 0; mt < 2; mt++)
#pragma unroll
                for (int n = 0; n < 5; n++) pv[mt][n][0] = pv[mt][n][1] = 0u;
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
                uint32_t b1[2];
                ldsm_x2_t(b1, cv + (j * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * VP + 32);
#pragma unroll
                for (int mt = 0; mt < 2; mt++) mma16(pv[mt][4], pa[mt][j], b1[0], b1[1]);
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
                // the row sums, every lane (all 8 ones columns hold them); quad-reduced later, so a quarter each
                const float ls0 = __low2float(*reinterpret_cast<const half2 *>(&pv[mt][4][0])) * 0.25f;
                const float ls1 = __low2float(*reinterpret_cast<const half2 *>(&pv[mt][4][1])) * 0.25f;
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

__constant__ int kSeedOff[16][2] = {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1},  {1, -1},  {1, 0},  {1, 1},
                                    {-2, 0},  {2, 0},  {0, -2}, {0, 2},  {-3, -3}, {-3, 3}, {3, -3}, {3, 3}};

__global__ void k_tile_route(const float *dq, const float *dk, int cd, int heads, int ntx, int nty, bool explore, const int *seed_ids,
                             const float *seed_mass, float lambda, int *ids)
{
    const int nt = ntx * nty, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * nt) return;
    const int h = i / nt, q = i % nt, qy = q / ntx, qx = q % ntx;
    int cand[16], n = 0;
    if (!explore) {
        for (int j = 0; j < 16; j++) {
            const int cy = min(max(qy + kSeedOff[j][0], 0), nty - 1), cx = min(max(qx + kSeedOff[j][1], 0), ntx - 1);
            cand[n++] = cy * ntx + cx;
        }
    } else {
        const int *sid = seed_ids + (size_t)i * 4;
        const float *sm = seed_mass + (size_t)i * 4;
        // the two non-self slots with the largest mass (minus the tie-break by tile index), larger first
        float m[3];
        for (int j = 0; j < 3; j++) m[j] = sm[j + 1] - (float)sid[j + 1] * (1e-6f / nt);
        int a = 0;
        for (int j = 1; j < 3; j++)
            if (m[j] > m[a]) a = j;
        int b = a == 0 ? 1 : 0;
        for (int j = 0; j < 3; j++)
            if (j != a && m[j] > m[b]) b = j;
        for (int j = 1; j < 4; j++) cand[n++] = sid[j];
        const int *l1 = seed_ids + ((size_t)h * nt + sid[a + 1]) * 4, *l2 = seed_ids + ((size_t)h * nt + sid[b + 1]) * 4;
        for (int j = 0; j < 4; j++) cand[n++] = l1[j];
        for (int j = 0; j < 4; j++) cand[n++] = l2[j];
    }
    const float *vq = dq + (size_t)i * cd;
    float sc[16];
    for (int j = 0; j < n; j++) {
        bool ok = cand[j] != q;
        for (int k = 0; k < j && ok; k++)
            if (cand[k] == cand[j]) ok = false;
        if (!ok) {
            sc[j] = -1e9f;
            continue;
        }
        const float *vk = dk + ((size_t)h * nt + cand[j]) * cd;
        float d = 0.f;
        for (int e = 0; e < cd; e++) d += vq[e] * vk[e];
        const float ddy = (float)(cand[j] / ntx - qy), ddx = (float)(cand[j] % ntx - qx);
        sc[j] = d - lambda * sqrtf(ddy * ddy + ddx * ddx + 1e-12f) * (1.f / 16) - (float)cand[j] * (1e-6f / nt);
    }
    int *o = ids + (size_t)i * 4;
    o[0] = q;
    unsigned used = 0;
    for (int k = 0; k < 3; k++) {
        int best = -1;
        for (int j = 0; j < n; j++)
            if (!(used >> j & 1) && (best < 0 || sc[j] > sc[best])) best = j;
        used |= 1u << best;
        o[k + 1] = sc[best] > -1e8f ? cand[best] : q;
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
    k_tile_desc<<<(unsigned)(nt * heads), 64, 0, s>>>((const half *)qkv, sq, qo, ko, hqk, cd, heads, H, W, ntx, nt, dq, dk);
    return cudaGetLastError();
}

cudaError_t tile_route(const float *dq, const float *dk, int cd, int heads, int H, int W, bool explore, const int *seed_ids,
                       const float *seed_mass, float lambda, int *ids, cudaStream_t s)
{
    const int ntx = (W + 15) / 16, nty = (H + 15) / 16, n = ntx * nty * heads;
    if (explore && (!seed_ids || !seed_mass)) return cudaErrorInvalidValue;
    k_tile_route<<<(unsigned)((n + 127) / 128), 128, 0, s>>>(dq, dk, cd, heads, ntx, nty, explore, seed_ids, seed_mass, lambda, ids);
    return cudaGetLastError();
}

}  // namespace ajinative
