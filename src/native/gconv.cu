// native/gconv.cu — see gconv.h. Instantiates k_gconv for a fixed set of shapes.
#include "native/allocation_count.h"
#include "native/gconv.h"
#include "native/gconv_workspace.h"
#include "native/gconv.cuh"
#include "native/device.h"
#include "native/pack.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace ajinative {
namespace {

using GFn = cudaError_t (*)(const gdev::GParams &, int, cudaStream_t);
// A variant is a CTA shape (warps x rows of 16 pixels per warp) and a cap on the K chunk: variants 0-5 take the
// largest chunk the input allows (64 channels, 32 at stride 2), 6-11 the same shapes with chunks of at most 32
// channels (smaller tiles, more CTAs per SM; the 64-channel kernels' variants 6-11 are the 32-channel kernels').
constexpr int kGShapes = 6, kGVariants = 2 * kGShapes;
constexpr int kWarps[kGShapes] = {8, 4, 2, 8, 4, 2}, kRows[kGShapes] = {1, 1, 1, 2, 2, 2};
int vrows(int v) { return kWarps[v % kGShapes] * kRows[v % kGShapes]; }  // output rows per CTA
int vcap(int v) { return v < kGShapes ? 64 : 32; }

template <int KCH, int COUTP, int S, int IN, int OUT, int WARPS, int ACC = 0, int SUMS = 0, int WR = 1, int BAT = 0>
cudaError_t run_g(const gdev::GParams &p, int zdim, cudaStream_t s)
{
    // the shared body uses two halo buffers when the convolution has more than one K chunk
    const int smem = gdev::gconv_smem_bytes<KCH, COUTP, S, WARPS, WR>(WR == 1 && IN == 0 && KCH <= 32 && p.nchunks > 1 && p.ksplit == 1);
    auto k = [] {
        if constexpr (WR == 1)
            return gdev::k_gconv<KCH, COUTP, S, IN, OUT, WARPS, ACC, SUMS, BAT>;
        else return gdev::k_gconv_rows<KCH, COUTP, S, IN, OUT, WARPS, ACC, SUMS, WR, BAT>;
    }();
    if (smem > 48 * 1024) {
        static int set = 0;
        if (smem > set) {
            cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (e != cudaSuccess) return e;
            set = smem;
        }
    }
    const int ty = (p.H + WARPS * WR - 1) / (WARPS * WR);
    if constexpr (BAT) {
        gdev::GParams q = p;
        q.tiles_y = ty;
        k<<<dim3((p.W + gdev::TW - 1) / gdev::TW, ty * p.nb, zdim), WARPS * 32, smem, s>>>(q);
    } else {
        k<<<dim3((p.W + gdev::TW - 1) / gdev::TW, ty, zdim), WARPS * 32, smem, s>>>(p);
    }
    return cudaGetLastError();
}

struct GKey {
    int kch, coutp, s, in, out, acc, sums = 0, bat = 0;
    bool operator==(const GKey &o) const
    {
        return kch == o.kch && coutp == o.coutp && s == o.s && in == o.in && out == o.out && acc == o.acc && sums == o.sums && bat == o.bat;
    }
};
struct GEntry {
    GKey key;
    GFn fn[kGShapes];
};

#define AJI_GSH(K, C, S, IN, OUT, ACC, SUMS)                                                                                   \
    {&run_g<K, C, S, IN, OUT, 8, ACC, SUMS>, &run_g<K, C, S, IN, OUT, 4, ACC, SUMS>, &run_g<K, C, S, IN, OUT, 2, ACC, SUMS>,          \
     &run_g<K, C, S, IN, OUT, 8, ACC, SUMS, 2>, &run_g<K, C, S, IN, OUT, 4, ACC, SUMS, 2>, &run_g<K, C, S, IN, OUT, 2, ACC, SUMS, 2>}
#define AJI_G(K, C, S, IN, OUT) {{K, C, S, IN, OUT, 0}, AJI_GSH(K, C, S, IN, OUT, 0, 0)}
#define AJI_G32(K, C) {{K, C, 1, 0, 0, 1}, AJI_GSH(K, C, 1, 0, 0, 1, 0)}
#define AJI_G32_COUT(K) AJI_G32(K, 16), AJI_G32(K, 32), AJI_G32(K, 48), AJI_G32(K, 64)
// with the channel sums (HAT's CAB: 64 -> 192 channels)
#define AJI_GS(K, C) {{K, C, 1, 0, 0, 0, 1}, AJI_GSH(K, C, 1, 0, 0, 0, 1)}
#define AJI_G_COUT(K, S, IN, OUT) AJI_G(K, 16, S, IN, OUT), AJI_G(K, 32, S, IN, OUT), AJI_G(K, 48, S, IN, OUT), AJI_G(K, 64, S, IN, OUT)
// batched (GConvArgs::nb): NHWC in and out, fp16 accumulation
#define AJI_GBSH(K, C, S)                                                                                                     \
    {&run_g<K, C, S, 0, 0, 8, 0, 0, 1, 1>, &run_g<K, C, S, 0, 0, 4, 0, 0, 1, 1>, &run_g<K, C, S, 0, 0, 2, 0, 0, 1, 1>,            \
     &run_g<K, C, S, 0, 0, 8, 0, 0, 2, 1>, &run_g<K, C, S, 0, 0, 4, 0, 0, 2, 1>, &run_g<K, C, S, 0, 0, 2, 0, 0, 2, 1>}
#define AJI_GB(K, C, S) {{K, C, S, 0, 0, 0, 0, 1}, AJI_GBSH(K, C, S)}

const GEntry kG[] = {
    // stride 1, NHWC (residuals are a runtime option)
    AJI_G_COUT(16, 1, 0, 0), AJI_G_COUT(32, 1, 0, 0), AJI_G_COUT(64, 1, 0, 0),
    // stride 1, phase scatter (transposed convs)
    AJI_G_COUT(16, 1, 0, 1), AJI_G_COUT(32, 1, 0, 1), AJI_G_COUT(64, 1, 0, 1),
    // stride 2, NHWC and NCHW planes
    AJI_G_COUT(16, 2, 0, 0), AJI_G_COUT(32, 2, 0, 0), AJI_G_COUT(16, 2, 1, 0),
    // stride 1, NHWC, fp32 accumulation
    AJI_G32_COUT(16), AJI_G32_COUT(32), AJI_G32_COUT(64),
    // stride 1, NHWC, with the channel sums
    AJI_GS(64, 64),
    // batched: TemporalFix's first two aligner stages (its 6 supports); another shape runs image by image
    AJI_GB(16, 48, 2), AJI_GB(32, 32, 2), AJI_GB(32, 64, 2), AJI_GB(32, 16, 1), AJI_GB(32, 48, 1), AJI_GB(64, 16, 1),
};

bool gfail(std::string *why, const char *m)
{
    if (why) *why = m;
    return false;
}

int kch_for(const GWeights &w, const GConvArgs &a, int cap = 64)
{
    if (a.nchw) return 16;
    const int maxk = a.stride == 2 || cap < 64 ? 32 : 64;
    for (int k = maxk; k >= 16; k /= 2)
        if (w.cin_pad % k == 0) return k;
    return 0;
}

const GEntry *gfind(const GWeights &w, const GConvArgs &a, std::string *why, int cap = 64)
{
    if (!w.frag) return gfail(why, "no weights"), nullptr;
    if (a.stride != 1 && a.stride != 2) return gfail(why, "stride must be 1 or 2"), nullptr;
    if (a.nchw && (a.stride != 2 || w.cin != 3)) return gfail(why, "NCHW input: 3 channels, stride 2"), nullptr;
    if (a.up2 && (a.nchw || a.stride != 1 || a.IH % 2 || a.IW % 2)) return gfail(why, "upsampled input: NHWC, stride 1, even size"), nullptr;
    const bool res = a.r1 || a.r2;
    if (res && (a.stride != 1 || a.R)) return gfail(why, "residuals need stride 1 and NHWC output"), nullptr;
    if (a.R && (a.stride != 1 || (a.R != 2 && a.R != 4) || (w.cout_pad / a.R) % 8 || (w.cout_pad / a.R) % w.coutp && w.coutp % (w.cout_pad / a.R)))
        return gfail(why, "phase scatter: stride 1, R 2 or 4, 8-channel groups"), nullptr;
    if (a.phase_stack && (a.R != 2 || a.stride != 1 || a.nchw || a.acc32 || a.out_f32 || a.sums || a.nb != 1 ||
                          w.coutp != w.cout_pad || (w.cout_pad / (a.R * a.R)) % 8))
        return gfail(why, "stacked row phases: R=2, stride 1, one output chunk, 8-channel groups"), nullptr;
    if (!a.nchw && (a.src_stride % 8 || a.src_stride < w.cin_pad)) return gfail(why, "input pixel stride"), nullptr;
    const int dst_need = a.phase_stack ? w.cout_pad / (a.R * a.R) : a.R ? w.cout_pad / a.R : w.coutp;
    if (a.dst_stride % 8 || a.dst_stride < dst_need) return gfail(why, "output pixel stride"), nullptr;
    if ((a.r1 && a.r1_stride % 2) || (a.r2 && a.r2_stride % 2)) return gfail(why, "residual stride"), nullptr;
    if (a.acc32 && (a.stride != 1 || a.nchw || a.R)) return gfail(why, "fp32 accumulation: stride 1, NHWC in and out"), nullptr;
    if (a.out_f32 && (!a.acc32 || a.r1 || a.r2 || a.act == GAct::Gelu)) return gfail(why, "fp32 output: fp32 accumulation, r1f only, no GELU"), nullptr;
    if (a.sums && (a.out_f32 || a.R)) return gfail(why, "channel sums: fp16 NHWC output"), nullptr;
    if (a.nb < 1 || (a.nb > 1 && (a.nchw || a.R || a.up2 || a.acc32 || a.out_f32 || a.sums)))
        return gfail(why, "batched: NHWC in and out, fp16 accumulation"), nullptr;
    const GKey k{kch_for(w, a, cap), w.coutp, a.stride, a.nchw ? 1 : 0, a.R ? 1 : 0, a.acc32 ? 1 : 0, a.sums ? 1 : 0, a.nb > 1 ? 1 : 0};
    if (!k.kch) return gfail(why, "input channels"), nullptr;
    for (const GEntry &e : kG)
        if (e.key == k) return &e;
    gfail(why, "no gconv kernel for this shape");
    return nullptr;
}

// K splits for a at `rows` output rows per CTA: enough CTAs to cover the SMs about twice, at most one split per
// (tap, K chunk).
int ksplit_for(const GWeights &w, const GConvArgs &a, int rows, int cap = 64)
{
    const int kch = kch_for(w, a, cap);
    if (!kch) return 1;
    const size_t ctas = size_t((a.W + gdev::TW - 1) / gdev::TW) * ((a.H + rows - 1) / rows) * (w.cout_pad / w.coutp) * a.nb;
    return gconv_split_count(ctas, (a.nchw ? 1 : w.cin_pad / kch) * 9, sm_count());
}

gdev::GParams params(const GWeights &w, const GConvArgs &a, int ksplit, int cap)
{
    gdev::GParams p{};
    const int kch = kch_for(w, a, cap);
    p.src = (const half *)a.src;
    p.sstride = a.src_stride;
    p.IH = a.IH;
    p.IW = a.IW;
    p.nchunks = a.nchw ? 1 : w.cin_pad / kch;
    p.kct = w.cin_pad / 16;
    p.dst = (half *)a.dst;
    p.dstride = a.dst_stride;
    p.H = a.H;
    p.W = a.W;
    p.w = (const uint4 *)w.frag;
    p.wchunk = (size_t)9 * (w.cin_pad / 16) * (w.coutp / 16) * 32;
    p.bias = (const half2 *)w.bias;
    p.r1 = (const half *)a.r1;
    p.r2 = (const half *)a.r2;
    p.r1s = a.r1_stride;
    p.r2s = a.r2_stride;
    p.c1 = __float2half2_rn(a.c1);
    p.c2 = __float2half2_rn(a.c2);
    p.slope = __float2half2_rn(a.slope);
    p.act = (int)a.act;
    p.R = a.R;
    p.sy = a.sy;
    p.pstack = a.phase_stack;
    p.coutp_all = w.cout_pad;
    p.ksplit = ksplit;
    p.ws = a.ws;
    p.up2 = a.up2 ? 1 : 0;
    p.outf = a.out_f32 ? 1 : 0;
    p.dstf = (float *)a.dst;
    p.r1f = a.r1f;
    p.r1fs = a.r1f_stride;
    p.sums = a.sums;
    p.slopef = a.slope;
    p.nb = a.nb;
    return p;
}

}  // namespace

cudaError_t gupload(GWeights &out, const uint16_t *w, const float *bias, int cin, int cin_pad, int cout, int cout_pad)
{
    out = GWeights{};
    if (cin_pad % 16 || cout_pad % 16 || cin > cin_pad || cout > cout_pad) return cudaErrorInvalidValue;
    int coutp = 16;
    for (int c : {64, 48, 32})
        if (cout_pad % c == 0) { coutp = c; break; }
    const int chunks = cout_pad / coutp;
    std::vector<uint32_t> all;
    std::vector<uint16_t> part((size_t)9 * cin * coutp);
    for (int ch = 0; ch < chunks; ch++) {
        std::fill(part.begin(), part.end(), (uint16_t)0);
        const int c0 = ch * coutp, cn = std::min(coutp, cout - c0);
        for (int t = 0; t < 9; t++)
            for (int i = 0; i < cin; i++)
                for (int o = 0; o < cn; o++) part[((size_t)t * cin + i) * coutp + o] = w[((size_t)t * cin + i) * cout + c0 + o];
        std::vector<uint32_t> f = pack_fragments(part.data(), 9, cin, cin_pad, coutp, coutp);
        all.insert(all.end(), f.begin(), f.end());
    }
    std::vector<uint16_t> b(cout_pad, 0);
    if (bias)
        for (int o = 0; o < cout; o++) b[o] = float_to_half_bits(bias[o]);
    cudaError_t e = model_malloc(&out.frag, all.size() * 4, AllocationKind::Weight);
    if (e == cudaSuccess) e = cudaMemcpy(out.frag, all.data(), all.size() * 4, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = model_malloc(&out.bias, b.size() * 2, AllocationKind::Weight);
    if (e == cudaSuccess) e = cudaMemcpy(out.bias, b.data(), b.size() * 2, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        grelease(out);
        return e;
    }
    out.device_bytes = all.size() * sizeof(all[0]) + b.size() * sizeof(b[0]);
    out.cin = cin;
    out.cin_pad = cin_pad;
    out.cout = cout;
    out.cout_pad = cout_pad;
    out.coutp = coutp;
    return cudaSuccess;
}

void grelease(GWeights &w)
{
    cudaFree(w.frag);
    cudaFree(w.bias);
    w = GWeights{};
}

bool gsupported(const GWeights &w, const GConvArgs &a, std::string *why) { return gfind(w, a, why) != nullptr; }
int gvariant_count() { return kGVariants; }

namespace {

// Variant per kernel bucket and GPU generation (-1: not measured, use gvariant_rule).
// Bucket: kernel class (K chunk, output chunk, stride, NCHW input, pixel-shuffle output), band (0 whole map,
// 1 splits K at 8 warps: small maps, 2 unsplit but under 8 CTAs per SM: only where measured apart), output
// chunks (1, 2, 3+) and K chunks (1, 2, 3+). Each entry is the variant with the least summed time (each
// layer alone) over the bucket's layers in ESRGAN 2x / 4x (256 and 512 tiles), DAT, HAT, FDAT-M / XL, SPAN-S,
// RIFE 4.14 / 4.22 / 4.26 (1080p, 480p), TFix (DVD, 720p, 1080p) and TFDAT, every model weighted the same, on
// an RTX 3090 (Ampere), 4090 (Ada), 5090 (Blackwell); the commented ones were set from whole-network runs.
// The 3090 and 4090 columns choose among variants 0-2 (one row per warp, the largest K chunk: measured before the
// others existed); the 5090's among all twelve, changed from the earlier pick only where the bucket gained 1.5%+.
// The generations want different shapes for the same layers (ESRGAN's 64 -> 32 convs: 2 warps on the 3090, 8 on
// the 4090, 4 x 2 rows with 32-channel chunks on the 5090), more than SM count or occupancy explains.
struct GPick {
    signed char kch, coutp, s, in, out, band, ch, kc, v[3];
};
constexpr GPick kGPick[] = {
    {16, 16, 1, 0, 0, 0, 1, 1, {1, 1, 9}},
    {16, 16, 1, 0, 0, 0, 1, 3, {1, -1, -1}},
    {16, 16, 1, 0, 0, 1, 1, 3, {1, 2, 1}},
    {16, 16, 1, 0, 0, 2, 1, 1, {-1, -1, 0}},
    {16, 16, 1, 0, 1, 0, 1, 1, {1, 1, 9}},
    {16, 16, 1, 0, 1, 2, 1, 1, {-1, -1, 0}},
    {16, 16, 2, 1, 0, 0, 1, 1, {1, 1, 1}},
    {16, 32, 1, 0, 0, 0, 1, 1, {1, 0, 10}},
    {16, 32, 1, 0, 0, 0, 1, 3, {1, 1, 0}},
    {16, 32, 2, 0, 0, 0, 1, 1, {2, 0, 0}},
    {16, 32, 2, 0, 0, 1, 1, 1, {-1, 1, 1}},
    {16, 32, 2, 1, 0, 0, 1, 1, {2, 1, 0}},
    {16, 48, 2, 0, 0, 0, 2, 3, {5, 1, 0}},  // Ampere: 2 warps x 2 rows, 3080 measured 15% faster than v1
    {16, 48, 2, 0, 0, 1, 1, 1, {2, 2, 2}},
    {16, 48, 2, 0, 0, 1, 2, 1, {2, 2, 2}},
    {16, 48, 2, 0, 0, 1, 2, 3, {1, 2, 2}},
    {16, 48, 2, 0, 0, 2, 2, 3, {5, -1, 4}},  // Ampere: 2 warps x 2 rows, 3080 measured 15% faster than v1
    {16, 64, 1, 0, 0, 0, 1, 1, {1, 0, 7}},
    {16, 64, 1, 0, 0, 0, 1, 3, {2, 0, 0}},
    {16, 64, 1, 0, 0, 0, 2, 1, {0, 2, 1}},
    {16, 64, 1, 0, 0, 0, 3, 1, {2, 2, 1}},
    {16, 64, 1, 0, 0, 1, 1, 1, {2, 2, 2}},
    {16, 64, 1, 0, 0, 2, 1, 1, {-1, -1, 0}},
    {16, 64, 1, 0, 0, 2, 1, 3, {-1, -1, 10}},
    {32, 16, 1, 0, 0, 0, 1, 1, {0, 0, 3}},
    {32, 16, 1, 0, 0, 1, 1, 3, {1, 2, 2}},
    {32, 16, 1, 0, 0, 2, 1, 1, {-1, -1, 0}},
    {32, 16, 1, 0, 1, 0, 1, 1, {0, 0, 9}},
    {32, 16, 1, 0, 1, 2, 1, 1, {-1, -1, 0}},
    {32, 16, 2, 0, 0, 0, 1, 1, {2, 2, 1}},
    {32, 16, 2, 0, 0, 2, 1, 1, {-1, -1, 6}},
    {32, 32, 1, 0, 0, 0, 1, 1, {0, 0, 3}},
    {32, 32, 1, 0, 0, 0, 1, 3, {0, 0, 4}},
    {32, 32, 1, 0, 0, 1, 1, 1, {-1, 1, 1}},
    {32, 32, 1, 0, 0, 1, 1, 3, {1, 0, 2}},
    {32, 32, 1, 0, 0, 2, 1, 1, {-1, -1, 10}},
    {32, 32, 1, 0, 0, 2, 1, 3, {-1, -1, 10}},
    {32, 32, 1, 0, 1, 0, 1, 1, {4, -1, -1}},  // Ampere: stacked encoder row phases, 3080 measured 18% faster than v1
    {32, 32, 1, 0, 1, 0, 1, 3, {1, -1, -1}},
    {32, 32, 1, 0, 1, 1, 1, 3, {-1, 1, 5}},
    {32, 32, 2, 0, 0, 0, 1, 1, {2, 1, 1}},
    {32, 32, 2, 0, 0, 1, 1, 1, {2, 2, 2}},
    {32, 48, 1, 0, 0, 0, 2, 3, {4, 0, 2}},  // Ampere: 4 warps x 2 rows, 3080 measured 20% faster than v1
    {32, 48, 1, 0, 0, 1, 2, 3, {1, 0, 5}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
    {32, 48, 2, 0, 0, 0, 1, 1, {2, 0, 0}},
    {32, 48, 2, 0, 0, 0, 2, 2, {1, -1, -1}},
    {32, 48, 2, 0, 0, 1, 1, 1, {2, 1, 2}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
    {32, 48, 2, 0, 0, 1, 2, 1, {1, 1, 2}},
    {32, 48, 2, 0, 0, 1, 2, 2, {-1, 1, 1}},
    {32, 64, 1, 0, 1, 0, 1, 1, {2, 0, 0}},
    {32, 64, 1, 0, 1, 1, 1, 1, {-1, 1, 1}},
    {32, 64, 1, 0, 1, 1, 1, 3, {1, 0, 1}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
    {32, 64, 2, 0, 0, 0, 1, 1, {1, 0, 0}},
    {32, 64, 2, 0, 0, 1, 1, 1, {2, 1, 2}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
    {32, 64, 2, 0, 0, 1, 2, 2, {2, 2, 2}},
    {32, 64, 2, 0, 0, 1, 3, 3, {1, 1, 1}},
    {32, 64, 2, 0, 0, 0, 3, 3, {3, -1, -1}},  // Ampere: 8 warps x 2 rows, 3080 measured 27% faster than v0
    {32, 64, 2, 0, 0, 2, 3, 3, {4, -1, -1}},  // Ampere: 4 warps x 2 rows, 3080 measured 24% faster than v0
    {64, 16, 1, 0, 0, 0, 1, 1, {0, 1, 3}},
    {64, 16, 1, 0, 0, 1, 1, 1, {2, 2, 5}},
    {64, 16, 1, 0, 0, 2, 1, 1, {-1, -1, 4}},
    {64, 32, 1, 0, 0, 0, 1, 1, {2, 0, 10}},
    {64, 32, 1, 0, 0, 0, 1, 2, {2, 0, 10}},
    {64, 32, 1, 0, 0, 1, 1, 1, {2, 1, 2}},
    {64, 32, 1, 0, 0, 1, 1, 2, {2, 0, 2}},
    {64, 32, 1, 0, 1, 0, 1, 1, {1, 0, 0}},
    {64, 32, 1, 0, 1, 0, 1, 2, {1, 1, 10}},
    {64, 32, 1, 0, 1, 0, 1, 3, {1, 0, 10}},
    {64, 32, 1, 0, 1, 1, 1, 2, {2, 1, 11}},
    {64, 32, 1, 0, 1, 1, 1, 3, {1, 1, 1}},
    {64, 32, 1, 0, 1, 2, 1, 1, {-1, -1, 10}},
    {64, 48, 1, 0, 0, 0, 2, 3, {0, -1, -1}},
    {64, 48, 1, 0, 0, 1, 2, 3, {-1, 1, 10}},
    {64, 64, 1, 0, 0, 0, 1, 1, {1, 1, 10}},
    {64, 64, 1, 0, 0, 0, 1, 2, {1, 1, 10}},
    {64, 64, 1, 0, 0, 0, 1, 3, {1, 1, 10}},
    {64, 64, 1, 0, 0, 0, 2, 2, {1, 1, 10}},
    {64, 64, 1, 0, 0, 0, 3, 1, {0, 0, 3}},
    {64, 64, 1, 0, 0, 0, 3, 3, {1, 1, 10}},
    {64, 64, 1, 0, 0, 1, 1, 1, {2, 1, 1}},
    {64, 64, 1, 0, 0, 1, 1, 3, {1, 1, 10}},
    {64, 64, 1, 0, 0, 1, 2, 2, {1, 1, 1}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
    {64, 64, 1, 0, 0, 1, 3, 3, {1, 1, 1}},
    {64, 64, 1, 0, 0, 2, 1, 1, {-1, -1, 0}},
    {64, 64, 1, 0, 0, 2, 1, 3, {-1, 2, 7}},  // Ada, under 8 CTAs per SM: ESRGAN 2x 153.1 -> 151.2 ms (4 warps stay ahead at 512 x 512)
    {64, 64, 1, 0, 1, 0, 1, 1, {2, -1, -1}},
    {64, 64, 1, 0, 1, 0, 2, 1, {1, 1, 3}},
    {64, 64, 1, 0, 1, 0, 3, 2, {1, 1, 10}},
    {64, 64, 1, 0, 1, 0, 3, 3, {1, 1, 10}},
    {64, 64, 1, 0, 1, 1, 1, 1, {2, 1, 7}},
    {64, 64, 1, 0, 1, 1, 1, 2, {2, 1, 7}},
    {64, 64, 1, 0, 1, 1, 1, 3, {1, 2, 1}},  // Ada: whole-network RIFE 4.26 (2.67 -> 2.56 ms with the others here)
};

int gvariant_rule(const GWeights &w, const GConvArgs &a, const GKey &k)
{
    // 192+ output channels (HAT / DAT / FDAT-XL, 3+ chunks of 64): 8 warps
    if (w.coutp && w.cout_pad / w.coutp >= 3) return 0;
    if (k.s == 1 && k.in == 0 && k.out == 0 && k.coutp == 32) {
        if (k.kch == 64) return 0;
        if (k.kch == 32) {  // 8 warps where they would split K (small maps), else 4
            const long c8 = (long)((a.W + gdev::TW - 1) / gdev::TW) * ((a.H + 7) / 8) * (w.coutp ? w.cout_pad / w.coutp : 1);
            return c8 < 2L * sm_count() ? 0 : 1;
        }
    }
    return 1;
}

}  // namespace

int gvariant_for(const GWeights &w, const GConvArgs &a)
{
    static const int env = [] {
        const char *e = std::getenv("AJI_NATIVE_GVARIANT");
        const int n = e && *e ? std::atoi(e) : -1;
        return n >= 0 && n < kGVariants ? n : -1;
    }();
    if (env >= 0) return env;
    const GEntry *e = gfind(w, a, nullptr);
    if (!e) return 1;
    const GKey &k = e->key;
    const int split = ksplit_for(w, a, 8) > 1 ? 1 : 0;
    const int ch = std::min(w.coutp ? w.cout_pad / w.coutp : 1, 3), kc = k.in ? 1 : std::min(w.cin_pad / k.kch, 3);
    const int gen = gpu_gen();
    // band 2: unsplit but under 8 CTAs per SM at 8 warps; only where it was measured, else the unsplit entry
    const long c8 = (long)((a.W + gdev::TW - 1) / gdev::TW) * ((a.H + 7) / 8) * (w.coutp ? w.cout_pad / w.coutp : 1) * a.nb;
    const int band = split ? 1 : c8 < 8L * sm_count() ? 2 : 0;
    for (int pass = band == 2 ? 0 : 1; pass < 2; pass++) {
        const int want = pass ? (band == 2 ? 0 : band) : 2;
        for (const GPick &g : kGPick)
            if (g.kch == k.kch && g.coutp == k.coutp && g.s == k.s && g.in == k.in && g.out == k.out && g.band == want && g.ch == ch && g.kc == kc &&
                g.v[gen] >= 0)
                return g.v[gen];
    }
    return gvariant_rule(w, a, k);
}

size_t gworkspace(const GWeights &w, const GConvArgs &a, bool all_variants)
{
    // room for the one-row-per-warp variants and the one this GPU's table picks (another variant whose split
    // doesn't fit runs unsplit), or for every variant
    size_t m = 0;
    const int pick = gfind(w, a, nullptr) ? gvariant_for(w, a) : 0;
    for (int v = 0; v < kGVariants; v++) {
        if (!all_variants && v > 2 && v != pick) continue;
        const int k = ksplit_for(w, a, vrows(v), vcap(v));
        if (k > 1) m = std::max(m, (size_t)k * a.nb * a.H * a.W * w.cout_pad);
    }
    return m;
}

int gvariant_rows(int variant)
{
    return vrows(variant >= 0 && variant < kGVariants ? variant : 0);
}

size_t gworkspace_for_subtiles(const GWeights &w, const GConvArgs &largest, size_t stock_limit)
{
    if (largest.sums) return 0; // the channel-sum epilogue always runs unsplit
    static_assert(gdev::TW == gconv_tile_width);
    int max_rows = 0;
    for (int v = 0; v < kGShapes; ++v) max_rows = std::max(max_rows, vrows(v));
    return gconv_workspace_bound(sm_count(), max_rows, w.coutp, 0, stock_limit);
}

cudaError_t glaunch(const GWeights &w, const GConvArgs &a, int variant, cudaStream_t s)
{
    if (variant < 0 || variant >= kGVariants) variant = 0;
    int cap = vcap(variant);
    const GEntry *e = gfind(w, a, nullptr, cap);
    if (!e && cap < 64) e = gfind(w, a, nullptr, cap = 64);  // no 32-channel kernel for this shape
    if (!e) return cudaErrorInvalidValue;
    // the sums come from the unsplit epilogue; stacked row phases write directly from the epilogue
    int ks = a.sums || a.phase_stack ? 1 : ksplit_for(w, a, vrows(variant), cap);
    if (ks > 1 && (!a.ws || (size_t)ks * a.nb * a.H * a.W * w.cout_pad > a.ws_floats)) ks = 1;
    const gdev::GParams p = params(w, a, ks, cap);
    cudaError_t r = e->fn[variant % kGShapes](p, (w.cout_pad / w.coutp) * ks, s);
    if (r != cudaSuccess || ks == 1) return r;
    // batched: the reduce sees the images as one tall image ([split][image][pixel] is [split][pixel] of it)
    gdev::GParams pr = p;
    pr.H *= a.nb;
    const size_t n = (size_t)pr.H * a.W * (w.cout_pad / 2);
    gdev::k_gconv_reduce<<<(unsigned)((n + 255) / 256), 256, 0, s>>>(pr);
    return cudaGetLastError();
}

RowPhasePlan gplan_row_phases(const GWeights &w, const GConvArgs &a, int variant, size_t available)
{
    // The measured specialization is NHWC -> phase scatter, one row per warp.
    // F=16 lastconvs (coutp 64) use 4 warps and KCH 32; F=8 lastconvs (coutp 32) use KCH 32 or 64
    // with the 4-warp or 2-warp one-row-per-warp variant (variants 1 and 2).
    if ((variant % kGShapes != 1 && variant % kGShapes != 2) || a.R != 4 || a.nchw || a.stride != 1 ||
        a.nb != 1 || a.acc32 || a.out_f32 || a.sums || (w.coutp != 64 && w.coutp != 32))
        return {};
    const int kch = kch_for(w, a, vcap(variant));
    if (kch != 32 && !(kch == 64 && w.coutp == 32)) return {};
    const int warps = vrows(variant);
    if (w.coutp == 64 && (warps != 4 || kch != 32)) return {};
    const int splits = ksplit_for(w, a, warps, vcap(variant));
    RowPhasePlan plan = row_phase_plan(splits, size_t(a.H) * a.W, w.cout_pad, std::min(available, a.ws_floats));
    plan.kch = kch;
    plan.warps = warps;
    return plan;
}

namespace {
using gdev::RowPhases;

template<int N, int KCH, int COUTP, int WARPS>
cudaError_t launch_phases(const GWeights *const weights[4], const GConvArgs &a, const RowPhasePlan &plan, cudaStream_t s)
{
    const GWeights &w = *weights[0];
    const dim3 grid((a.W + gdev::TW - 1) / gdev::TW, (a.H + WARPS - 1) / WARPS, N * (w.cout_pad / w.coutp) * plan.splits);
    const int smem = gdev::gconv_smem_bytes<KCH, COUTP, 1, WARPS, 1>(KCH <= 32 && w.cin_pad / KCH > 1 && plan.splits == 1);
    for (int first = 0; first < 4; first += N) {
        RowPhases<N> phases{};
        for (int j = 0; j < N; ++j) {
            auto &row = phases.row[j];
            row = params(*weights[first + j], a, plan.splits, KCH);
            row.sy = first + j;
            if (plan.phase_floats) row.ws += j * plan.phase_floats;
        }
        gdev::k_row_phases<N, KCH, COUTP, WARPS><<<grid, WARPS * 32, smem, s>>>(phases);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        if (plan.splits > 1) {
            const size_t pairs = size_t(a.H) * a.W * (w.cout_pad / 2);
            gdev::k_reduce_phases<<<dim3((unsigned)((pairs + 255) / 256), N), 256, 0, s>>>(phases);
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}
}  // namespace

cudaError_t glaunch_row_phases(const GWeights *const weights[4], const GConvArgs &a, const RowPhasePlan &plan, cudaStream_t s)
{
    const int coutp = weights[0]->coutp;
    if (coutp == 64)
        return plan.batch == 4 ? launch_phases<4, 32, 64, 4>(weights, a, plan, s) : launch_phases<2, 32, 64, 4>(weights, a, plan, s);
    if (plan.warps == 2) {
        if (plan.kch == 64)
            return plan.batch == 4 ? launch_phases<4, 64, 32, 2>(weights, a, plan, s) : launch_phases<2, 64, 32, 2>(weights, a, plan, s);
        return plan.batch == 4 ? launch_phases<4, 32, 32, 2>(weights, a, plan, s) : launch_phases<2, 32, 32, 2>(weights, a, plan, s);
    }
    if (plan.kch == 64)
        return plan.batch == 4 ? launch_phases<4, 64, 32, 4>(weights, a, plan, s) : launch_phases<2, 64, 32, 4>(weights, a, plan, s);
    return plan.batch == 4 ? launch_phases<4, 32, 32, 4>(weights, a, plan, s) : launch_phases<2, 32, 32, 4>(weights, a, plan, s);
}

int gpick(const GWeights &w, const GConvArgs &a, cudaStream_t s, float *best_ms)
{
    if (!gfind(w, a, nullptr)) return -1;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    int best = -1;
    float bt = 1e30f;
    for (int v = 0; v < kGVariants; v++) {
        for (int i = 0; i < 2; i++) glaunch(w, a, v, s);
        cudaEventRecord(e0, s);
        for (int i = 0; i < 5; i++) glaunch(w, a, v, s);
        cudaEventRecord(e1, s);
        if (cudaEventSynchronize(e1) != cudaSuccess) break;
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms < bt) {
            bt = ms;
            best = v;
        }
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (best_ms) *best_ms = bt / 5;
    return best;
}

}  // namespace ajinative
