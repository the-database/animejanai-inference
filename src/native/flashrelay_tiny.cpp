// native/flashrelay_tiny.cpp — FlashRelay tiny x2 (traiNNer-redux's flashrelay_tiny: FlashRelay's structure at 64
// channels with two 32-channel heads, the group, synthesis and exit depths and the far heads configurable) on
// native kernels, from a weights export like experimental/native-flashrelay/export.py's (the folded parameters as
// named initializers of a stub graph).
//
// As FlashRelay (flashrelay.cpp): the input (padded to 4) packed into the (0, 0) and (1, 1) half-resolution token
// grids; the (0, 0) trunk's groups of bifocal blocks (W8 near head, W32 far head) each closed by a residual 3x3 conv;
// PhaseCrossings onto the (1, 1) stream after the first, the middle and the last group, the stream fed back after the
// middle and the last; an optional regional token dictionary (Flash-ATD); a synthesis stage on a chart of the trunk
// and the stem with one readout tap; the dual-origin tail; an exit tower on a Haar source; the phase head; the 2x
// output plus the bicubic upscale.
//
// v2 (traiNNer's arch_version 2, the _flashrelay_schema marker [2, ...] among the weights) as FlashRelay v2: the
// bounded Q/K norm in qkvg's GEMM epilogue; R(x) = x / sqrt(1 + mean(x^2)) on the inputs of the groups' convs, the
// crossings' convs (after their GELU: in the crossing kernel), mid_conv_synth, conv_synth, conv_after, tail_unpack
// (fr_rms into RX, for gconv) and side_unpack (in its GEMM).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "native/fr_kernels.h"
#include "native/imgnet.h"
#include "native/recbackbone.h"
#include "native/lane_attn.h"
#include "native/pack.h"
#include "native/tblk.h"
#include "native/netres.h"

namespace ajinative {
namespace {

using namespace onnxread;

constexpr float kLog2e = 1.4426950408889634f;
// D: the stream's width (2 heads of 32); qkvg's columns: [q 24 | k 24 | v 32] per head at 80 h, zeros to QG, the gates
// at QG (QS in all; the attention reads the first QG, the projection kernel recomputes the gates); TC: the tail's
// half-resolution width (4 x 32 LR channels)
constexpr int D = 64, QG = 192, QS = 256, TC = 128;

struct Ln {
    float *g = nullptr, *b = nullptr, eps = 1e-5f;
};
struct Blk {
    Ln n1, n2, ng;
    TMat *qkvg = nullptr, *proj = nullptr, *fc1 = nullptr, *fc2p = nullptr;  // fc2p: tblk layout (tffn2)
    float *dw = nullptr, *dwb = nullptr;
    int nn = 0, nf = 0, nshift = 0, fshift = 0;
    void *nq = nullptr, *nk = nullptr, *fq = nullptr, *fk = nullptr;  // lane tables
    float qf[2] = {1.f, 1.f};  // v2: each head's q pre-scale's 1 / square (the Q/K norm's mean factor)
};
struct Cross {
    Ln n;
    TMat *proj = nullptr;
    GOp conv;
};
struct Ffn {
    Ln n2, ng;
    TMat *fc1 = nullptr, *fc2p = nullptr;
    float *dw = nullptr, *dwb = nullptr;
};

class FrTiny : public ImgNet, public RecBackbone {
public:
    ~FrTiny() override
    {
        if (side) cudaStreamDestroy(side);
        if (fork) cudaEventDestroy(fork);
        if (join) cudaEventDestroy(join);
    }
    static std::unique_ptr<ImgNet> build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);
    cudaError_t run(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s) override
    {
        if (!accepts(w, h)) return cudaErrorInvalidValue;
        return exec(in, in_f32, out, out_f32, w, h, s, nullptr);
    }
    int scale() const override { return 2; }
    std::string describe() const override { return what; }
    size_t device_bytes() const override { return res.bytes; }
    size_t weight_bytes() const override { return res.weight_bytes; }
    // half-resolution grids of 32+ (the W32 windows' and the dictionary tiles' reflections stay inside)
    bool accepts(int w, int h) const override { return w >= 64 && h >= 64 && w <= maxw && h <= maxh; }

    // The recurrent split (RVSR, recbackbone.h) at the size built for (a multiple of 4): the shallow features are
    // the stem's (0, 0) stream (FIRST: the first block's input and conv_after's residual, so the fused features are
    // both, as traiNNer's forward_body), the deep ones the trunk's g (before the synthesis crossing).
    int channels() const override { return D; }
    int feat_stride() const override { return D; }
    int trunk_stride() const override { return 2; }
    cudaError_t rec_shallow(const void *in, cudaStream_t s) override
    {
        rec_in = in;
        return exec(in, false, nullptr, false, maxw, maxh, s, nullptr, 0, 1);
    }
    cudaError_t rec_body(cudaStream_t s) override { return exec(rec_in, false, nullptr, false, maxw, maxh, s, nullptr, 1, 2); }
    cudaError_t rec_tail(void *out, cudaStream_t s) override { return exec(rec_in, false, out, false, maxw, maxh, s, nullptr, 2, 3); }
    void *feat() override { return FIRST; }
    const void *deep() override { return GS; }
    std::string rec_describe() const override { return what; }
    size_t rec_device_bytes() const override { return res.bytes; }

private:
    DevRes res;
    int maxw = 0, maxh = 0;
    std::string what;
    StemW stem;
    GOp stem_pack, mid_synth, conv_synth, conv_after, tail_unpack, tail_mix, tail_last, side_tap, in_conv, out_conv;
    std::vector<std::vector<Blk>> groups;
    std::vector<GOp> gconv;
    int mid = 0;
    bool has_mid = false, has_atd = false;
    Cross cfirst, cmid, clast, csynth;
    Ffn side_ffn;
    TMat *rev_mid = nullptr, *rev_last = nullptr, *chart_d = nullptr, *chart_e = nullptr, *synth_proj = nullptr, *side_unpack = nullptr,
         *exit_proj = nullptr;
    std::vector<Blk> synth, exitb;
    float *atd_dk = nullptr, *atd_dv = nullptr, *atd_g = nullptr, spool = 0.f, sread = 0.f;
    Ln gate_norm;
    float *gate_dw = nullptr, *gate_dwb = nullptr;
    int *perm = nullptr;
    float *sgn = nullptr;
    void *XA = nullptr, *XB = nullptr, *XF = nullptr, *P00 = nullptr, *P11 = nullptr, *QKVG = nullptr, *O = nullptr, *H1 = nullptr, *PB = nullptr,
         *R16 = nullptr, *TM0 = nullptr, *TM1 = nullptr, *T0 = nullptr, *TACT = nullptr, *PHIN = nullptr, *TL = nullptr, *AB = nullptr, *V = nullptr,
         *TO = nullptr, *DV = nullptr, *FIRST = nullptr, *SS = nullptr, *X5 = nullptr, *Z0 = nullptr, *GS = nullptr, *BODY = nullptr, *SRC = nullptr,
         *ATDX = nullptr;
    bool v2 = false;
    void *RX = nullptr;  // v2: a conditioned conv input [M][D]
    float *wsp = nullptr;
    size_t ws_floats = 0;
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    const void *rec_in = nullptr;

    // phases [p0, p1) of: 0 the stem (1-3), 1 the trunk and synthesis (4-8), 2 the tail (9-23)
    cudaError_t exec(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s,
                     std::vector<std::pair<GOp *, GConvArgs>> *collect, int p0 = 0, int p1 = 3);
};

struct Loader {
    const Reader &rd;
    DevRes &r;
    std::string *why;
    bool v2 = false;
    bool get(const std::string &n, std::vector<int64_t> dims, std::vector<float> *v)
    {
        const OnnxTensor *t = rd.tensor(n);
        if (!t || !t->floats(v)) return refuse(why, "missing " + n);
        size_t cnt = 1;
        for (int64_t d : dims) cnt *= (size_t)d;
        if (v->size() != cnt || (t->dims != dims && !(dims.size() == 1 && t->dims.empty() && cnt == 1))) return refuse(why, "shape of " + n);
        return true;
    }
    bool ln(const std::string &n, int c, Ln *l)
    {
        std::vector<float> g, b;
        if (!get(n + ".weight", {c}, &g) || !get(n + ".bias", {c}, &b)) return false;
        l->g = r.dfl(g, c);
        l->b = r.dfl(b, c);
        return true;
    }
    // nn.Linear [Nm][K] (+ bias) as GEMM weights [K][N]: output column o from the model's omap[o] (-1: zero), or o
    TMat *lin(const std::string &n, int K, int Nm, int N, bool bias, const std::vector<float> *colscale = nullptr, float scale = 1.f, bool tb = false,
              const std::vector<int> *omap = nullptr)
    {
        std::vector<float> w, b0, b;
        if (!get(n + ".weight", {Nm, K}, &w) || (bias && !get(n + ".bias", {Nm}, &b0))) return nullptr;
        std::vector<float> t((size_t)K * N, 0.f);
        if (bias) b.assign(N, 0.f);
        for (int o = 0; o < N; o++) {
            const int src = omap ? (*omap)[o] : o;
            if (src < 0) continue;
            const float sc = (colscale ? (*colscale)[src] : 1.f) * scale;
            for (int k = 0; k < K; k++) t[(size_t)k * N + o] = w[(size_t)src * K + k] * sc;
            if (bias) b[o] = b0[src] * sc;
        }
        if (tb && !tblk_permute(t.data(), bias ? b.data() : nullptr, K, N)) return nullptr;
        return r.mat(t, bias ? &b : nullptr, K, N);
    }
    bool conv(const std::string &n, int I, int O, int ipad, int opad, GOp *op, const std::vector<float> *pre = nullptr)
    {
        std::vector<float> w, b;
        if (!get(n + ".weight", {O, I, 3, 3}, &w) || !get(n + ".bias", {O}, &b)) return false;
        std::vector<float> ww = w, bb = b;
        int Oo = O;
        if (pre) {
            Oo = (int)(pre->size() / O);
            ww.assign((size_t)Oo * I * 9, 0.f);
            bb.assign(Oo, 0.f);
            for (int o2 = 0; o2 < Oo; o2++)
                for (int o = 0; o < O; o++) {
                    const float a = (*pre)[(size_t)o2 * O + o];
                    if (a == 0.f) continue;
                    bb[o2] += a * b[o];
                    for (size_t k = 0; k < (size_t)I * 9; k++) ww[(size_t)o2 * I * 9 + k] += a * w[(size_t)o * I * 9 + k];
                }
        }
        std::vector<uint16_t> t((size_t)9 * I * Oo);
        for (int o = 0; o < Oo; o++)
            for (int i = 0; i < I; i++)
                for (int k = 0; k < 9; k++) t[((size_t)k * I + i) * Oo + o] = hb(ww[((size_t)o * I + i) * 9 + k]);
        op->w = r.gup(t, bb, I, ipad, Oo, opad);
        return op->w != nullptr;
    }
    bool dw(const std::string &n, int c, float **w, float **b)
    {
        std::vector<float> v, bb;
        if (!get(n + ".weight", {c, 1, 3, 3}, &v) || !get(n + ".bias", {c}, &bb)) return false;
        *w = r.dfl(v, v.size());
        *b = r.dfl(bb, c);
        return true;
    }
    void *upload16(const std::vector<uint16_t> &v)
    {
        void *p = r.alloc(v.size() * 2, AllocationKind::Weight);
        if (!p) return nullptr;
        r.weight_bytes += v.size() * 2;
        cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        return p;
    }
    // A head group's Fourier lanes over a ws x ws grid (as flashrelay.cpp's)
    bool lanes(const std::string &n, int heads, int ws, void **q, void **k)
    {
        std::vector<float> f, ac, as;
        if (!get(n + ".frequency", {heads, 4, 2}, &f) || !get(n + ".amplitude_cos", {heads, 4}, &ac) || !get(n + ".amplitude_sin", {heads, 4}, &as))
            return false;
        const int T = ws * ws;
        std::vector<uint16_t> tq((size_t)heads * T * 8), tk(tq.size());
        const double c0 = (ws - 1) * 0.5;
        for (int h = 0; h < heads; h++)
            for (int t = 0; t < T; t++) {
                const double y = t / ws - c0, x = t % ws - c0;
                for (int c = 0; c < 4; c++) {
                    const double ph = y * f[(h * 4 + c) * 2] + x * f[(h * 4 + c) * 2 + 1];
                    const double a = 2.0 * std::tanh(ac[h * 4 + c] / 2.0), b = 2.0 * std::tanh(as[h * 4 + c] / 2.0);
                    const double cs = std::cos(ph), sn = std::sin(ph);
                    tq[((size_t)h * T + t) * 8 + c] = hb((float)((a * cs + b * sn) * kLog2e));
                    tq[((size_t)h * T + t) * 8 + 4 + c] = hb((float)((a * sn - b * cs) * kLog2e));
                    tk[((size_t)h * T + t) * 8 + c] = hb((float)cs);
                    tk[((size_t)h * T + t) * 8 + 4 + c] = hb((float)sn);
                }
            }
        *q = upload16(tq);
        *k = upload16(tk);
        return *q && *k;
    }
    bool ffn(const std::string &P, const std::string &norm, Ffn *f)
    {
        return ln(norm, D, &f->n2) && ln(P + "norm_g", D, &f->ng) && (f->fc1 = lin(P + "fc1", D, 2 * D, 2 * D, true, nullptr, 1.f, true)) &&
               (f->fc2p = lin(P + "fc2", D, D, D, true, nullptr, 1.f, true)) && dw(P + "dw", D, &f->dw, &f->dwb);
    }
    // a block's Q/K gain (`qk_gain`): its per-head 4^tanh(p) into g, if the model has one (v2 only: it follows the Q/K norm)
    bool qgain(const std::string &P, int heads, float *g)
    {
        const OnnxTensor *t = rd.tensor(P + "q_gain");
        if (!t) return true;
        std::vector<float> p;
        if (!v2) return refuse(why, "FlashRelay tiny: a Q/K gain needs v2"), false;
        if (!t->floats(&p) || (int)p.size() != heads) return refuse(why, "FlashRelay tiny: " + P + "q_gain must have one value per head"), false;
        for (int h = 0; h < heads; h++) {
            g[h] = std::pow(4.f, std::tanh(p[h]));
            if (!std::isfinite(g[h])) return refuse(why, "FlashRelay tiny: non-finite " + P + "q_gain"), false;
        }
        return true;
    }
    // block i of a stack: near heads shifted by 4 and the far head by 16 in the odd ones
    bool block(const std::string &P, int i, int nf, Blk *b)
    {
        b->nf = nf;
        b->nn = 2 - nf;
        b->nshift = 4 * (i % 2);
        b->fshift = i % 2 ? 16 : 0;
        // the model's rows: q (2 x 24), k (2 x 24), v (64), gates (64); q pre-scaled by the attention scale times log2(e),
        // and by the Q/K gain 4^tanh(p) per head where the model has one (it scales the normalised q's content only)
        constexpr int NM = 2 * 48 + 2 * D;
        std::vector<float> cs(NM, 1.f);
        float g[2] = {1.f, 1.f};
        if (!qgain(P, 2, g)) return false;
        const float qs = kLog2e / std::sqrt(24.f);
        for (int c = 0; c < 48; c++) cs[c] = qs * g[c / 24];
        for (int hh = 0; hh < 2; hh++) b->qf[hh] = 1.f / (qs * g[hh] * qs * g[hh]);
        std::vector<int> om(QS, -1);
        for (int hh = 0; hh < 2; hh++)
            for (int c = 0; c < 80; c++) om[80 * hh + c] = c < 24 ? 24 * hh + c : c < 48 ? 48 + 24 * hh + c - 24 : 96 + 32 * hh + c - 48;
        for (int c = 0; c < D; c++) om[QG + c] = 2 * 48 + D + c;
        Ffn f;
        if (!ln(P + "norm1", D, &b->n1) || !(b->qkvg = lin(P + "qkvg", D, NM, QS, true, &cs, 1.f, true, &om)) ||
            !(b->proj = lin(P + "proj", D, D, D, true, nullptr, 1.f, true)) || !ffn(P + "ffn.", P + "norm2", &f) ||
            !lanes(P + "near_pos", b->nn, 8, &b->nq, &b->nk))
            return false;
        b->n2 = f.n2, b->ng = f.ng, b->fc1 = f.fc1, b->fc2p = f.fc2p, b->dw = f.dw, b->dwb = f.dwb;
        return !nf || lanes(P + "far_pos", nf, 32, &b->fq, &b->fk);
    }
    bool cross(const std::string &P, Cross *x)
    {
        return ln(P + "norm_x", D, &x->n) && (x->proj = lin(P + "proj_x", D, D, D, true, nullptr, 1.f, true)) && conv(P + "conv_s", D, D, D, D, &x->conv);
    }
};

int count(const Reader &rd, const std::string &pre, const std::string &post)
{
    int n = 0;
    while (rd.tensor(pre + std::to_string(n) + post)) n++;
    return n;
}

std::unique_ptr<ImgNet> FrTiny::build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    if (!rd.tensor("cross_first.proj_x.weight") || !rd.tensor("side_unpack.weight") || !rd.tensor("groups.0.blocks.0.qkvg.weight"))
        return refuse(why, "not a FlashRelay tiny graph"), nullptr;
    {
        const OnnxTensor *t = rd.tensor("stem_pack.weight");
        if (!t || t->dims.size() != 4 || t->dims[0] != D) return refuse(why, "FlashRelay tiny: only 64 channels"), nullptr;
    }
    std::unique_ptr<FrTiny> f(new FrTiny);
    if (const OnnxTensor *t = rd.tensor("_flashrelay_schema")) {  // [version, folds...] (v1: none)
        std::vector<float> sv;
        if (!t->floats(&sv) || sv.empty()) return refuse(why, "FlashRelay tiny: unreadable _flashrelay_schema"), nullptr;
        const int ver = (int)std::lround(sv[0]);
        if (ver != 1 && ver != 2) return refuse(why, "FlashRelay tiny: unsupported version " + std::to_string(ver)), nullptr;
        f->v2 = ver == 2;
    }
    if (cudaStreamCreateWithFlags(&f->side, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&f->fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&f->join, cudaEventDisableTiming) != cudaSuccess)
        return refuse(why, "cannot create a CUDA stream"), nullptr;
    DevRes &r = f->res;
    Loader L{rd, r, why, f->v2};
    const OnnxTensor *fp = rd.tensor("groups.0.blocks.0.far_pos.frequency");
    const int nf = fp && !fp->dims.empty() ? (int)fp->dims[0] : 0;
    if (nf > 1) return refuse(why, "FlashRelay tiny: at most one far head"), nullptr;
    std::vector<float> v, v2;
    if (!L.get("stem_full.weight", {16, 3, 3, 3}, &v) || !L.get("stem_full.bias", {16}, &v2)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.w);
    std::copy(v2.begin(), v2.end(), f->stem.b);
    if (!L.get("mean", {1, 3, 1, 1}, &v)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.m);
    if (!L.conv("stem_pack", 76, D, 80, D, &f->stem_pack)) return nullptr;
    const int G = count(rd, "groups.", ".conv.weight");
    if (G < 2) return refuse(why, "FlashRelay tiny: at least 2 groups"), nullptr;
    f->groups.resize(G);
    f->gconv.resize(G);
    int nblk = 0;
    for (int gi = 0; gi < G; gi++) {
        const std::string P = "groups." + std::to_string(gi) + ".blocks.";
        const int n = count(rd, P, ".qkvg.weight");
        for (int i = 0; i < n; i++) {
            Blk b;
            if (!L.block(P + std::to_string(i) + ".", i, nf, &b)) return nullptr;
            f->groups[gi].push_back(b);
        }
        nblk += n;
        if (!L.conv("groups." + std::to_string(gi) + ".conv", D, D, D, D, &f->gconv[gi])) return nullptr;
    }
    f->mid = (G - 1) / 2;
    f->has_mid = f->mid != 0;
    if (!L.cross("cross_first.", &f->cfirst) || (f->has_mid && !L.cross("cross_mid.", &f->cmid)) || !L.cross("cross_last.", &f->clast) ||
        !L.cross("cross_synth.", &f->csynth) || !L.ffn("side_ffn.", "side_norm", &f->side_ffn) ||
        !(f->rev_mid = L.lin("rev_proj_mid", D, D, D, true, nullptr, 1.f, true)) || !(f->rev_last = L.lin("rev_proj_last", D, D, D, true, nullptr, 1.f, true)))
        return nullptr;
    f->has_atd = rd.tensor("atd.dict_key_init") != nullptr;
    if (f->has_atd) {  // Flash-ATD at 128 channels on a zero-padded copy (the padding stays zero through it)
        std::vector<float> ki, kd, vi, vd, tp, tr, ga;
        if (!L.get("atd.dict_key_init", {64, D}, &ki) || !L.get("atd.dict_key_delta", {64, D}, &kd) || !L.get("atd.dict_val_init", {64, D}, &vi) ||
            !L.get("atd.dict_val_delta", {64, D}, &vd) || !L.get("atd.tau_pool_raw", {1}, &tp) || !L.get("atd.tau_read_raw", {1}, &tr) ||
            !L.get("atd.gate", {D}, &ga))
            return nullptr;
        std::vector<float> dk(64 * 128, 0.f), dv(64 * 128, 0.f), gg(128, 0.f);
        for (int a = 0; a < 64; a++) {
            double n = 0;
            for (int c = 0; c < D; c++) {
                const float k = ki[a * D + c] + kd[a * D + c];
                dk[a * 128 + c] = k;
                dv[a * 128 + c] = vi[a * D + c] + vd[a * D + c];
                n += (double)k * k;
            }
            const double inv = 1.0 / std::max(std::sqrt(n), 1e-6);
            for (int c = 0; c < D; c++) dk[a * 128 + c] = (float)(dk[a * 128 + c] * inv);
        }
        for (int c = 0; c < D; c++) gg[c] = ga[c];
        f->atd_dk = r.dfl(dk, dk.size());
        f->atd_dv = r.dfl(dv, dv.size());
        f->atd_g = r.dfl(gg, 128);
        f->spool = (float)(8.0 / (1.0 + std::exp(-(double)tp[0])));
        f->sread = (float)(8.0 / (1.0 + std::exp(-(double)tr[0])));
    }
    const int NS = count(rd, "synth_blocks.", ".qkvg.weight"), NE = count(rd, "exit_blocks.", ".qkvg.weight");
    if (NS < 1 || NE < 1) return refuse(why, "FlashRelay tiny: no synthesis or exit blocks (not supported)"), nullptr;
    if (!L.conv("mid_conv_synth", D, D, D, D, &f->mid_synth) || !(f->chart_d = L.lin("chart_d", D, D, D, false, nullptr, 1.f, true)) ||
        !(f->synth_proj = L.lin("synth_proj", D, D, D, false, nullptr, 1.f, true)))
        return nullptr;
    {  // z0 += pixel-unshuffle(chart_e(full)) over the packed stream p00 (channel (3 + j) * 4 + q is full[j] at phase q), K 80
        std::vector<float> e;
        if (!L.get("chart_e.weight", {D / 4, 16}, &e)) return nullptr;
        std::vector<float> we((size_t)80 * D, 0.f);
        for (int c = 0; c < D / 4; c++)
            for (int j = 0; j < 16; j++)
                for (int q = 0; q < 4; q++) we[(size_t)((3 + j) * 4 + q) * D + c * 4 + q] = e[c * 16 + j];
        f->chart_e = r.mat(we, nullptr, 80, D);
    }
    for (int i = 0; i < NS; i++) {
        Blk b;
        if (!L.block("synth_blocks." + std::to_string(i) + ".", i, nf, &b)) return nullptr;
        f->synth.push_back(b);
    }
    for (int i = 0; i < NE; i++) {
        Blk b;
        if (!L.block("exit_blocks." + std::to_string(i) + ".", i, nf, &b)) return nullptr;
        f->exitb.push_back(b);
    }
    if (!L.conv("conv_synth", D, D, D, D, &f->conv_synth) || !L.conv("conv_after", D, D, D, D, &f->conv_after) ||
        !L.conv("tail_unpack", D, TC, D, TC, &f->tail_unpack) || !(f->side_unpack = L.lin("side_unpack", D, TC, TC, true, nullptr, 1.f, true)) ||
        !(f->exit_proj = L.lin("exit_proj", D, TC, TC, false, nullptr, 1.f, true)) || !L.conv("tail_mix", 48, 32, 48, 32, &f->tail_mix) ||
        !L.conv("tail_last", 32, 12, 32, 16, &f->tail_last) || !L.conv("phase_head.side_tap", D, 64, D, 64, &f->side_tap) ||
        !L.conv("phase_head.in_conv", 64, 96, 64, 96, &f->in_conv) || !L.ln("phase_head.gate_norm", 48, &f->gate_norm) ||
        !L.dw("phase_head.gate_dw", 48, &f->gate_dw, &f->gate_dwb))
        return nullptr;
    {  // out_conv's 9 Haar details -> the 12 phase outputs (channel c * 4 + q), folded into its weights
        std::vector<float> A((size_t)12 * 9, 0.f);
        const float hv[4][3] = {{1, 1, 1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, 1}};
        for (int c = 0; c < 3; c++)
            for (int q = 0; q < 4; q++)
                for (int k = 0; k < 3; k++) A[(size_t)(c * 4 + q) * 9 + c * 3 + k] = 0.5f * hv[q][k];
        if (!L.conv("phase_head.out_conv", 48, 9, 48, 16, &f->out_conv, &A)) return nullptr;
    }
    {
        std::vector<float> pi, ps;
        if (!L.get("perm_idx", {D}, &pi) || !L.get("perm_sgn", {D}, &ps)) return nullptr;
        std::vector<int> ip(D);
        for (int c = 0; c < D; c++) {
            ip[c] = (int)pi[c];
            if (ip[c] < 0 || ip[c] >= 128) return refuse(why, "FlashRelay tiny: perm_idx"), nullptr;
        }
        f->perm = (int *)r.alloc(D * 4, AllocationKind::Weight);
        if (f->perm) cudaMemcpy(f->perm, ip.data(), D * 4, cudaMemcpyHostToDevice);
        f->sgn = r.dfl(ps, D);
    }
    if (r.failed) return refuse(why, "weight upload failed"), nullptr;

    f->maxw = max_w;
    f->maxh = max_h;
    const int Wp = (max_w + 3) / 4 * 4, Hp = (max_h + 3) / 4 * 4, w = Wp / 2, h = Hp / 2;
    const size_t M = (size_t)w * h, LM = (size_t)Wp * Hp;
    // the steps as flashrelay.cpp's: 1 stem, 2 pack, 3 stem convs, 4 trunk, 5 y, 6 z0, 7 synthesis blocks, 8 g, 9 cross,
    // 10 body, 11 TM0, 12 T0, 13 TM1, 14 TACT, 15 SRC, 16 exit tower, 17 DV, 18 PHIN, 19 TL, 20 AB, 21 V, 22 TO, 23 out
    Lifetimes lt;
    lt.add(&f->XF, LM * 64, {{1, 18}});
    lt.add(&f->P00, M * 160, {{2, 6}});
    lt.add(&f->P11, M * 160, {{2, 3}});
    lt.add(&f->FIRST, M * D * 2, {{3, 10}});
    lt.add(&f->XA, M * D * 2, {{3, 9}, {15, 17}});
    lt.add(&f->XB, M * D * 2, {{3, 9}});
    lt.add(&f->SS, M * D * 2, {{3, 13}});
    lt.add(&f->PB, LM * 32, {{4, 18}});
    lt.add(&f->QKVG, M * QS * 2, {{4, 9}, {16, 16}});
    lt.add(&f->O, M * TC * 2, {{4, 13}, {16, 17}});
    lt.add(&f->H1, M * 2 * D * 2, {{4, 7}, {16, 16}});
    lt.add(&f->X5, M * D * 2, {{5, 8}});
    lt.add(&f->Z0, M * D * 2, {{6, 7}});
    lt.add(&f->GS, M * D * 2, {{8, 15}});
    lt.add(&f->BODY, M * D * 2, {{10, 11}});
    lt.add(&f->R16, M * TC * 2, {{13, 13}});
    lt.add(&f->TM0, LM * 96, {{11, 12}});
    lt.add(&f->T0, LM * 64, {{12, 14}});
    lt.add(&f->TM1, LM * 96, {{13, 14}});
    lt.add(&f->TACT, LM * 64, {{14, 19}});
    lt.add(&f->SRC, M * D * 2, {{15, 17}});
    lt.add(&f->DV, M * TC * 2, {{17, 18}});
    lt.add(&f->PHIN, LM * 128, {{18, 20}});
    lt.add(&f->TL, LM * 32, {{19, 22}});
    lt.add(&f->AB, LM * 192, {{20, 21}});
    lt.add(&f->V, LM * 96, {{21, 22}});
    lt.add(&f->TO, LM * 32, {{22, 23}});
    if (f->has_atd) lt.add(&f->ATDX, M * 128 * 2, {{4, 4}});
    if (f->v2) lt.add(&f->RX, M * D * 2, {{4, 10}});
    if (!lt.assign(r)) return refuse(why, "out of GPU memory"), nullptr;
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    f->ws_floats = gworkspace_max(ops);
    if (f->ws_floats && !(f->wsp = (float *)r.alloc(f->ws_floats * 4))) return refuse(why, "out of GPU memory"), nullptr;
    ops.clear();
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    if (!gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    char d[160];
    std::snprintf(d, sizeof(d), "FlashRelay tiny%s 2x, 64 channels, %d groups, %d + %d + %d bifocal blocks (W8%s)%s, fp16 streams", f->v2 ? " v2" : "", G, nblk, NS, NE,
                  nf ? " + W32" : "", f->has_atd ? ", Flash-ATD" : "");
    f->what = d;
    return std::unique_ptr<ImgNet>(f.release());
}

cudaError_t FrTiny::exec(const void *in, bool in_f32, void *out, bool out_f32, int w_in, int h_in, cudaStream_t s,
                         std::vector<std::pair<GOp *, GConvArgs>> *collect, int p0, int p1)
{
    const bool ph0 = p0 <= 0 && 0 < p1, ph1 = p0 <= 1 && 1 < p1, ph2 = p0 <= 2 && 2 < p1;
    const int Wp = (w_in + 3) / 4 * 4, Hp = (h_in + 3) / 4 * 4, w = Wp / 2, h = Hp / 2, M = w * h;
    StepProf pr(s, !collect);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define K(x) do { if (!collect) CK(x); } while (0)
    auto Gc = [&](GOp &op, GConvArgs a) -> cudaError_t {
        a.ws = wsp;
        a.ws_floats = ws_floats;
        if (collect) {
            collect->push_back({&op, a});
            return cudaSuccess;
        }
        return glaunch(*op.w, a, op.variant, s);
    };
    // rcond (v2): the input RMS-conditioned into RX first (D channels)
    auto conv16 = [&](GOp &op, const void *src, int ss, void *dst, int ds, int hh, int ww, GAct act, const void *r1 = nullptr, int s1 = 0,
                      bool a32 = true, bool rcond = false) -> cudaError_t {
        if (rcond) {
            if (ss != D) return cudaErrorNotSupported;
            K(fr_rms(src, ss, D, ww * hh, nullptr, RX, D, s));
            src = RX;
        }
        GConvArgs a = ga(src, ss, hh, ww, dst, ds, hh, ww);
        a.acc32 = a32;
        a.act = act;
        a.r1 = r1;
        a.r1_stride = s1;
        return Gc(op, a);
    };
    static const bool acc16 = !std::getenv("AJI_FR_ACC32");
    static const bool rev = [] { const char *e = std::getenv("AJI_FR_REV"); return !e || std::atoi(e) != 0; }();
    static const bool serial = std::getenv("AJI_FR_SERIAL") != nullptr;
    // x (in place) += fc2((dw(LN_g(g)) + b) * gelu(fc1_a(LN2(z)))) with g' = H1 (tblk wrote it)
    auto ffn2 = [&](const Ln &n2, const TMat &fc1, const TMat &fc2p, const float *dw, const float *dwb, void *x) -> cudaError_t {
        TFfn2 q;
        q.z = x; q.g = H1; q.out = x; q.H = h; q.W = w; q.ln_g = n2.g; q.ln_b = n2.b; q.ln_eps = n2.eps; q.C = D; q.fc1 = &fc1; q.fc2 = &fc2p;
        q.dw = dw; q.dwb = dwb; q.rev = rev;
        return tffn2(q, s);
    };
    // xin (or null): the block's input, left as it is; x gets its output
    auto block = [&](Blk &b, void *x, void *xin = nullptr) -> cudaError_t {
        if (collect) return cudaSuccess;
        {
            TBlk q;  // qkvg = LN1(x) W, the gates left to the projection kernel
            q.x = xin ? xin : x; q.sx = D; q.M = M; q.ln_g = b.n1.g; q.ln_b = b.n1.b; q.ln_eps = b.n1.eps; q.C = D; q.w2 = b.qkvg; q.out = QKVG; q.so = QG;
            q.w2_n = QG; q.acc16 = acc16;
            if (v2) {  // the bounded Q/K norm on the store (q stored times the attention scale times log2(e))
                q.qk_heads = 2, q.qk_qf[0] = b.qf[0], q.qk_qf[1] = b.qf[1];
            }
            CK(tblk(q, s));
        }
        pr.mark(P_QKV);
        TLaneAttn t;
        t.qkv = QKVG; t.sq = QG; t.hqk = 80; t.hv = 80; t.ho = 32; t.cd = 24; t.H = h; t.W = w; t.out = O; t.so = D;
        t.qo = 0; t.ko = 24; t.vo = 48; t.oo = 0; t.heads = b.nn; t.ws = 8; t.shift = b.nshift; t.qlane = b.nq; t.klane = b.nk; t.rev = rev;
        if (b.nf && !serial) {
            // the near head on the side stream beside the far head (two kernels too small to fill the GPU alone)
            const TLaneAttn tn = t;
            CK(cudaEventRecord(fork, s));
            CK(cudaStreamWaitEvent(side, fork, 0));
            t.qo = b.nn * 80; t.ko = b.nn * 80 + 24; t.vo = b.nn * 80 + 48; t.oo = b.nn * 32; t.heads = b.nf; t.ws = 32; t.shift = b.fshift;
            t.qlane = b.fq; t.klane = b.fk;
            CK(tlaneattn(t, s));
            CK(tlaneattn(tn, side));
            CK(cudaEventRecord(join, side));
            CK(cudaStreamWaitEvent(s, join, 0));
        } else {
            CK(tlaneattn(t, s));
            if (b.nf) {
                t.qo = b.nn * 80; t.ko = b.nn * 80 + 24; t.vo = b.nn * 80 + 48; t.oo = b.nn * 32; t.heads = b.nf; t.ws = 32; t.shift = b.fshift;
                t.qlane = b.fq; t.klane = b.fk;
                CK(tlaneattn(t, s));
            }
        }
        pr.mark(P_WIN);
        {
            TBlk f;  // x += proj(O * sigmoid(gate)); g' = LN_g(gelu(fc1_g(LN2(x)))) to H1 ([M][64])
            f.a1 = O; f.sa1 = D; f.w1 = b.proj; f.x = xin ? xin : x; f.xo = x; f.sx = D; f.M = M; f.ln_g = b.n2.g; f.ln_b = b.n2.b; f.ln_eps = b.n2.eps; f.C = D;
            f.w2 = b.fc1; f.w2_c0 = D; f.w2_n = D; f.out = H1; f.so = D; f.act = TAct::Gelu; f.oln_g = b.ng.g; f.oln_b = b.ng.b; f.oln_eps = b.ng.eps; f.oln_c0 = 0;
            f.acc16 = acc16; f.gw = b.qkvg; f.gw_c0 = QG; f.g_ln_g = b.n1.g; f.g_ln_b = b.n1.b; f.g_ln_eps = b.n1.eps;
            CK(tblk(f, s));
        }
        pr.mark(P_PROJ);
        CK(ffn2(b.n2, *b.fc1, *b.fc2p, b.dw, b.dwb, x));
        pr.mark(P_FC2);
        return cudaSuccess;
    };
    auto resconv16 = [&](GOp &op, const void *x, void *y) -> cudaError_t {
        CK(conv16(op, x, D, y, D, h, w, GAct::None, x, D, !acc16, v2));
        pr.mark(P_CONV);
        return cudaSuccess;
    };
    // PhaseCrossing: ss += pack11(d2s(proj(LN(x)))); ss += conv(gelu(ss))
    void *J = QKVG, *G16 = (uint16_t *)QKVG + (size_t)M * D;
    auto crossing = [&](Cross &c, void *x) -> cudaError_t {
        if (!collect) {
            TBlk q;
            q.x = x; q.sx = D; q.M = M; q.ln_g = c.n.g; q.ln_b = c.n.b; q.ln_eps = c.n.eps; q.C = D; q.w2 = c.proj; q.out = J; q.so = D; q.acc16 = acc16;
            q.rms_in = v2;  // v2: g16 = R(gelu(ss))
            CK(tblk_cross(q, SS, SS, G16, w, h, s));
        }
        CK(conv16(c.conv, G16, D, SS, D, h, w, GAct::None, SS, D, !acc16));
        return cudaSuccess;
    };
    // out = (a - sub) W + bias (+ add), the D -> D / 128 linears
    auto lin16 = [&](const TMat &m, const void *a, const void *sub, const void *add, void *o, int so, bool rcond = false) -> cudaError_t {
        if (collect) return cudaSuccess;
        TBlk q;
        q.x = const_cast<void *>(a); q.sx = D; q.M = M; q.C = D; q.w2 = &m; q.out = o; q.so = so; q.asub = sub; q.add1 = add; q.s1 = so; q.acc16 = acc16;
        q.rms_in = rcond;
        return tblk(q, s);
    };
    // x += unpack_shift(ss) W (the packed (1, 1) stream onto the (0, 0) grid in the GEMM's loads)
    auto unz = [&](const TMat &m, const void *ss, void *x) -> cudaError_t {
        if (collect) return cudaSuccess;
        TBlk q;
        q.x = const_cast<void *>(ss); q.sx = D; q.M = M; q.C = D; q.w2 = &m; q.out = x; q.so = D; q.add1 = x; q.s1 = D; q.unz_w = w;
        return tblk(q, s);
    };

    // 1-3: stem and the two packed streams
    void *xs = XA, *xo = XB;
    if (ph0) {
    K(fr_stem_pack(in, in_f32, w_in, h_in, Wp, Hp, stem, XF, P00, P11, s));
    CK(conv16(stem_pack, P00, 80, FIRST, D, h, w, GAct::None));
    CK(conv16(stem_pack, P11, 80, SS, D, h, w, GAct::None));
    pr.mark(P_CONV);
    }
    if (ph1) {
    // 4: trunk
    const int last = (int)groups.size() - 1;
    for (int gi = 0; gi <= last; gi++) {
        for (size_t i = 0; i < groups[gi].size(); i++) CK(block(groups[gi][i], xs, gi == 0 && i == 0 ? FIRST : nullptr));
        CK(resconv16(gconv[gi], xs, xo));
        std::swap(xs, xo);
        if (gi == last) {
            if (!collect) {
                TBlk f;  // the side FFN: g' of the (1, 1) stream, then tffn2 on it
                f.x = SS; f.sx = D; f.M = M; f.ln_g = side_ffn.n2.g; f.ln_b = side_ffn.n2.b; f.ln_eps = side_ffn.n2.eps; f.C = D; f.w2 = side_ffn.fc1;
                f.w2_c0 = D; f.w2_n = D; f.out = H1; f.so = D; f.act = TAct::Gelu; f.oln_g = side_ffn.ng.g; f.oln_b = side_ffn.ng.b; f.oln_eps = side_ffn.ng.eps;
                f.oln_c0 = 0; f.acc16 = acc16;
                CK(tblk(f, s));
                CK(ffn2(side_ffn.n2, *side_ffn.fc1, *side_ffn.fc2p, side_ffn.dw, side_ffn.dwb, SS));
            }
            CK(crossing(clast, xs));
            CK(unz(*rev_last, SS, xs));
            if (has_atd) {
                K(cudaMemsetAsync(ATDX, 0, (size_t)M * 256, s));
                K(tconvert(xs, false, D, ATDX, false, 128, M, D, s));
                const size_t tiles = (size_t)((w + 31) / 32) * ((h + 31) / 32);
                float *num = (float *)QKVG, *atoms = num + tiles * 64 * 128, *den = atoms + tiles * 64 * 128, *cs = den + tiles * 64;
                K(fr_atd(ATDX, 128, w, h, atd_dk, atd_dv, spool, sread, atd_g, num, den, atoms, cs, s));
                K(tconvert(ATDX, false, 128, xs, false, D, M, D, s));
            }
            continue;
        }
        if (gi == 0) CK(crossing(cfirst, xs));
        if (gi == mid) {
            if (has_mid) CK(crossing(cmid, xs));
            // the side taps: of the (1, 1) stream now, of the trunk after the feedback
            void *Q1 = H1, *Q2 = (uint16_t *)H1 + (size_t)M * 64;
            CK(conv16(side_tap, SS, D, Q2, 64, h, w, GAct::None, nullptr, 0, !acc16));
            CK(unz(*rev_mid, SS, xs));
            CK(conv16(side_tap, xs, D, Q1, 64, h, w, GAct::None, nullptr, 0, !acc16));
            K(fr_unpack_fill(Q2, 64, 16, Q1, 64, true, PB, 16, true, w, h, s));
        }
    }
    // 5-8: synthesis: y = x + conv(x), z0 = chart_d(y) + chart_e(packed full), the blocks on z0, y += synth_proj(cur - z0)
    CK(resconv16(mid_synth, xs, X5));
    CK(lin16(*chart_d, X5, nullptr, nullptr, Z0, D));
    if (!collect) {
        TGemm gm;
        gm.a = P00; gm.sa = 80; gm.M = M; gm.out = Z0; gm.so = D; gm.add1 = Z0; gm.s1 = D;
        CK(tgemm(*chart_e, gm, s));
    }
    for (size_t i = 0; i < synth.size(); i++) CK(block(synth[i], xs, i == 0 ? Z0 : nullptr));
    CK(lin16(*synth_proj, xs, Z0, X5, X5, D));
    CK(conv16(conv_synth, X5, D, GS, D, h, w, GAct::None, X5, D, !acc16, v2));  // g_state
    pr.mark(P_CONV);
    }
    if (ph2) {
    CK(crossing(csynth, GS));
    // 10-14: dual-origin tail
    CK(conv16(conv_after, GS, D, BODY, D, h, w, GAct::None, FIRST, D, true, v2));
    CK(conv16(tail_unpack, BODY, D, O, TC, h, w, GAct::None, nullptr, 0, true, v2));
    K(fr_tail_tm(O, nullptr, TC, XF, TM0, w, h, s));
    CK(conv16(tail_mix, TM0, 48, T0, 32, Hp, Wp, GAct::Gelu));
    CK(lin16(*side_unpack, SS, nullptr, nullptr, R16, TC, v2));
    K(fr_tail_tm(O, R16, TC, XF, TM1, w, h, s));
    {  // TACT = (T0 + gelu(conv(TM1))) / 2, in the conv's epilogue
        GConvArgs a = ga(TM1, 48, Hp, Wp, TACT, 32, Hp, Wp);
        a.acc32 = false;
        a.act = GAct::Gelu;
        a.r1 = T0;
        a.r1_stride = 32;
        a.res_after_act = true;
        a.c0 = a.c1 = 0.5f;
        CK(Gc(tail_mix, a));
    }
    pr.mark(P_UP);
    // 15-17: Haar exit tower
    K(fr_src(GS, TACT, 32, PB, 16, XF, 32, perm, sgn, SRC, false, w, h, s, D));
    xs = XA;
    for (size_t i = 0; i < exitb.size(); i++) CK(block(exitb[i], xs, i == 0 ? SRC : nullptr));
    CK(lin16(*exit_proj, xs, SRC, nullptr, DV, TC));
    // 18-23: phase head and output
    K(fr_tail_phin(TACT, 32, DV, TC, XF, PB, PHIN, w, h, s));
    CK(conv16(tail_last, TACT, 32, TL, 16, Hp, Wp, GAct::None));
    CK(conv16(in_conv, PHIN, 64, AB, 96, Hp, Wp, GAct::None, nullptr, 0, false));
    K(fr_gate_ln(AB, 96, (const uint16_t *)AB + 48, 96, gate_norm.g, gate_norm.b, gate_norm.eps, gate_dw, gate_dwb, V, 48, Wp, Hp, s));
    CK(conv16(out_conv, V, 48, TO, 16, Hp, Wp, GAct::None, TL, 16));
    K(fr_out(TO, 16, Wp, in, in_f32, w_in, h_in, out, out_f32, s));
    pr.mark(P_UP);
    }
#undef K
#undef CK
    if (!collect) {
        char label[48];
        snprintf(label, sizeof(label), "flashrelay-tiny %dx%d", w_in, h_in);
        pr.report(label);
    }
    return cudaSuccess;
}

}  // namespace

std::unique_ptr<ImgNet> build_flashrelay_tiny(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    return FrTiny::build(g, max_w, max_h, s, why);
}

}  // namespace ajinative
