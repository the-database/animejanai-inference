// native/flashrelay.cpp — FlashRelay x2 (github.com/Rift73/FlashRelay, MIT) on native kernels, from the
// weights export of experimental/native-flashrelay/export.py (the folded parameters as named initializers
// of a stub graph; the block layout is the released architecture's, fixed here).
//
// The input (padded to 4) is pixel-unshuffled into two half-resolution token grids, origins (0, 0)
// and (1, 1). The (0, 0) trunk runs 33 bifocal blocks in 5 groups, then a 13-block synthesis stage
// with taps; the (1, 1) stream follows it through PhaseCrossings and feeds back twice; a regional
// token dictionary (Flash-ATD) after group 4; a 2-block exit tower on a Haar source; a phase head;
// the 2x output plus the bicubic upscale of the input.
//
// A bifocal block: x += proj((near W8 heads | far W32 or tile-routed heads) * sigmoid(gate)) over
// LN(x)'s qkvg projection, every head's relative Fourier bias as 8 position lanes (lane_attn); then
// x += fc2((dw(LN_g(g)) + b) * a), [a, g] = gelu(fc1(LN(x))) (tdwgemm, DAT's SGFN path). The streams
// are fp32; activations fp16 with fp32 sums.
//
// FlashRelay v2 (upstream's _flashrelay_schema [2, ...] among the weights): each block's q and k content per head
// times sqrt(2) / sqrt(1 + mean(q^2)) before the position lanes and the tile routing (in qkvg's GEMM epilogue), and
// the RMS conditioning R(x) = x / sqrt(1 + mean(x^2)) on the inputs of the groups' convs, the crossings' convs (after
// their GELU), mid_conv_g5, conv_g5, conv_after, tail_unpack and side_unpack (fused: the crossing kernel writes
// R(gelu), side_unpack's GEMM conditions its A, the 3x3 convs scale their halo by per-pixel factors from fr_rms).
// Schema 12 (upstream e5c2fa6) keeps v2's trunk and synthesis stage, blends one head's queries with their window mean
// (fr_smooth_q) and replaces everything after conv_after by two bifocal blocks and the contour head (fr_contour.h).
// Its other changes (bounded LayerNorm gains, spectral conv bounds, bounded Q/K gains) fold into the weights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "native/fr_contour.h"
#include "native/fr_kernels.h"
#include "native/imgnet.h"
#include "native/lane_attn.h"
#include "native/pack.h"
#include "native/tblk.h"
#include "native/netres.h"

namespace ajinative {
namespace {

using namespace onnxread;

constexpr float kLog2e = 1.4426950408889634f;
constexpr int C = 128, QS = 448;

// (near heads, near shift, far shift) per block, and the Flash-IET roles (FlashRelay's _TRUNK_SPECS, _G5_SPEC)
struct Spec {
    int nn, nshift;
    bool fshift;
};
const std::vector<std::vector<Spec>> kTrunk = {
    {{4, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}, {2, 0, true}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}, {2, 0, true}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}},
    {{2, 0, false}, {2, 4, true}, {1, 0, false}, {1, 0, true}, {2, 4, false}, {1, 0, true}, {2, 4, false}},
};
const std::vector<Spec> kG5 = {{2, 0, false}, {2, 4, false}, {1, 0, true}, {1, 4, false}, {2, 0, false}, {2, 4, false}, {1, 0, true},
                               {1, 4, false}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {1, 4, false}, {2, 0, false}};
enum Role { STD = 0, SEED, REUSE, EXPLORE };
Role trunk_role(int g, int i)
{
    if (g == 2) return i == 2 ? SEED : i == 3 ? REUSE : i == 5 ? EXPLORE : STD;
    if (g == 4) return i == 4 ? SEED : i == 6 ? EXPLORE : STD;
    return STD;
}
Role g5_role(int i) { return i == 0 ? SEED : i == 1 ? REUSE : i == 4 ? EXPLORE : i == 5 ? REUSE : STD; }

struct Ln {
    float *g = nullptr, *b = nullptr, eps = 1e-5f;
};
struct Blk {
    Ln n1, n2, ng;
    TMat *qkvg = nullptr, *proj = nullptr, *fc1 = nullptr, *fc2 = nullptr, *fc2p = nullptr;  // fc2p: tblk layout (tffn2)
    float *dw = nullptr, *dwb = nullptr;
    int nn = 0, nshift = 0, fshift = 0;
    Role role = STD;
    void *nq = nullptr, *nk = nullptr, *fq = nullptr, *fk = nullptr;  // lane tables
    float qf[4] = {1.f, 1.f, 1.f, 1.f};  // v2: each head's q pre-scale's 1 / square (the Q/K norm's mean factor)
    float *sq_a = nullptr, sq_asum = 0.f, sq_b0 = 0.f;                 // head 2's query smoothed (fr_smooth_q), or null
    float *ffreq = nullptr;                                            // tile mode
};
struct Cross {
    Ln n;
    TMat *proj = nullptr;
    GOp conv;
};
struct Ffn {
    Ln n2, ng;
    TMat *fc1 = nullptr, *fc2 = nullptr;
    float *dw = nullptr, *dwb = nullptr;
};

struct Loader;
class FlashRelay : public ImgNet {
public:
    ~FlashRelay() override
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

private:
    DevRes res;
    int maxw = 0, maxh = 0;
    std::string what;
    StemW stem;  // the stem's weights, a kernel parameter
    GOp stem_pack, mid_g5, conv_g5, conv_after, tail_unpack, tail_mix, tail_last, side_tap, in_conv, out_conv;
    std::vector<std::vector<Blk>> groups;
    GOp gmid[5], gconv[5];
    Cross cross[4];  // g0, g2, g4, g5
    Ffn side_ffn;
    TMat *rev2 = nullptr, *rev4 = nullptr, *chart_d = nullptr, *chart_e = nullptr, *tap_h1 = nullptr, *tap_h2 = nullptr, *tap_u = nullptr,
         *tap_h13 = nullptr, *side_unpack = nullptr, *priv_proj = nullptr;
    std::vector<Blk> g5;
    Blk priv[2];
    // the contour head's (schema 12)
    bool contour = false;
    Blk refine[2];
    GOp context, mix, control;
    ContourBasis basis;
    void *NAT = nullptr, *MIX = nullptr, *CMD = nullptr;
    // traiNNer-redux's chroma_path "only": the head's luma, and the colour from a path of its own off conv_after:
    // gelu(conv 128 -> 32), twice conv 32 -> 128 with a pixel gate and a pixel shuffle, conv 32 -> 2. The last shuffle is
    // folded into that conv (128 -> 8 on the LR grid).
    bool chroma = false;
    GOp ch_in, ch_up[2], ch_out;
    void *ch_gate[2] = {}, *ch_gbias[2] = {};
    void *C1 = nullptr, *C2 = nullptr, *C3 = nullptr, *CC = nullptr;
    bool load_chroma(Loader &L);
    bool load_contour(Loader &L);
    bool load_phase_head(Loader &L);
    float *atd_dk = nullptr, *atd_dv = nullptr, *atd_g = nullptr, spool = 0.f, sread = 0.f;
    Ln gate_norm;
    float *gate_dw = nullptr, *gate_dwb = nullptr;
    int *perm = nullptr;
    float *sgn = nullptr;
    // buffers (see build's lifetimes)
    void *XA = nullptr, *XB = nullptr;
    void *XF = nullptr, *P00 = nullptr, *P11 = nullptr, *QKVG = nullptr, *O = nullptr, *H1 = nullptr, *PB = nullptr, *R16 = nullptr,
         *TM0 = nullptr, *TM1 = nullptr, *T0 = nullptr, *TACT = nullptr, *PHIN = nullptr, *TL = nullptr, *AB = nullptr,
         *V = nullptr, *TO = nullptr, *DV = nullptr;
    // the side maps, fp16 as the streams: the first features, the (1,1) stream, the synthesis state and its taps' bases, ...
    void *FIRST = nullptr, *SS = nullptr, *X5 = nullptr, *Z0 = nullptr, *U = nullptr, *GS = nullptr, *BODY = nullptr, *SRC = nullptr;
    float *LST = nullptr, *wsp = nullptr;
    bool v2 = false;          // FlashRelay v2 (see the top)
    float *RSC = nullptr;     // v2: the RMS conditioning's per-pixel factors [M]
    float *DQ = nullptr, *DK = nullptr, *MASS = nullptr;
    int *IDS_SEED = nullptr, *IDS_EXP = nullptr;
    size_t ws_floats = 0;
    // the W8 attention runs on a side stream beside the long-range attention (two kernels too small to fill the GPU alone)
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;

    cudaError_t exec(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s,
                     std::vector<std::pair<GOp *, GConvArgs>> *collect);
};

// ---- weights by name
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
    bool ln(const std::string &n, Ln *l)
    {
        std::vector<float> g, b;
        if (!get(n + ".weight", {C}, &g) || !get(n + ".bias", {C}, &b)) return false;
        l->g = r.dfl(g, C);
        l->b = r.dfl(b, C);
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
    // nn.Linear [N][K] (+ bias) as GEMM weights [K][N]; colscale per output column
    // tb: a tblk operand (permuted for its fragment I/O)
    // omap: output column order (new -> old), or the model's
    TMat *lin(const std::string &n, int K, int N, bool bias, const std::vector<float> *colscale = nullptr, float scale = 1.f, bool tb = false,
              const std::vector<int> *omap = nullptr)
    {
        std::vector<float> w, b0, b;
        if (!get(n + ".weight", {N, K}, &w) || (bias && !get(n + ".bias", {N}, &b0))) return nullptr;
        std::vector<float> t((size_t)K * N);
        if (bias) b.resize(N);
        for (int o = 0; o < N; o++) {
            const int src = omap ? (*omap)[o] : o;
            const float sc = (colscale ? (*colscale)[src] : 1.f) * scale;
            for (int k = 0; k < K; k++) t[(size_t)k * N + o] = w[(size_t)src * K + k] * sc;
            if (bias) b[o] = b0[src] * sc;
        }
        if (tb && !tblk_permute(t.data(), bias ? b.data() : nullptr, K, N)) return nullptr;
        return r.mat(t, bias ? &b : nullptr, K, N);
    }
    // Conv2d 3x3 [O][I][3][3] (+ bias) as gconv weights, output channels mapped by omap (new -> old, or all)
    bool conv(const std::string &n, int I, int O, int ipad, int opad, GOp *op, const std::vector<float> *pre = nullptr)
    {
        std::vector<float> w, b;
        if (!get(n + ".weight", {O, I, 3, 3}, &w) || !get(n + ".bias", {O}, &b)) return false;
        std::vector<float> ww = w, bb = b;
        int Oo = O;
        if (pre) {  // a linear map of the outputs (rows of pre: [Oo][O])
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
        if (op->w && ((I == 128 && ipad == 128) || ipad == 80 || ipad == 32) && Oo == 128 && opad == 128) {  // 128 -> 128, the stem (76 -> 128)
            // fr_conv128's weights: pack_fragments' [tap][k16][n16 pair][lane] reordered to [k16][tap][n16 pair][lane]
            const int nk = ipad / 16;
            const std::vector<uint32_t> f = pack_fragments(t.data(), 9, I, ipad, 128, 128);
            const size_t blk = (size_t)8 * 32 * 4;  // one tap's k16 slice: 8 pairs x 32 lanes x 4 words
            std::vector<uint16_t> g(f.size() * 2);
            for (int k = 0; k < nk; k++)
                for (int tap = 0; tap < 9; tap++)
                    std::memcpy(&g[((size_t)k * 9 + tap) * blk * 2], &f[((size_t)tap * nk + k) * blk], blk * 4);
            op->frag128 = upload16(g);
            op->frag_k = ipad;
            if (!op->frag128) return false;
            // gconv's copy is only for AJI_FR_GCONV=1 (its bias stays: fr_conv128 reads it)
            if (!std::getenv("AJI_FR_GCONV") && op->w->frag) {
                const size_t fb = (size_t)9 * op->w->cin_pad * op->w->cout_pad * 2;
                cudaFree(op->w->frag);
                op->w->frag = nullptr;
                op->w->device_bytes -= fb;
                r.bytes -= fb;
                r.weight_bytes -= fb;
            }
        }
        return op->w != nullptr;
    }
    bool dw(const std::string &n, int c, float **w, float **b)
    {
        std::vector<float> v, bb;
        if (!get(n + ".weight", {c, 1, 3, 3}, &v) || !get(n + ".bias", {c}, &bb)) return false;
        // [c][9], then (c a multiple of 16) the same tap-major per 16 channels, [c / 16][9][16], for tdwgemm's dw_t
        if (c % 16 == 0) {
            v.resize((size_t)c * 18);
            for (int k = 0; k < c; k++)
                for (int t = 0; t < 9; t++) v[(size_t)c * 9 + (k / 16) * 144 + t * 16 + k % 16] = v[(size_t)k * 9 + t];
        }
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
    // A head group's Fourier lanes over a ws x ws grid centred at its middle: pq = [a cos + b sin, a sin - b cos]
    // * sqrt(24) * scale * log2(e) (= log2(e)), pk = [cos, sin]; [heads][ws*ws][8] fp16
    bool lanes(const std::string &n, int heads, int ws, void **q, void **k, float **freq_out)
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
        if (k) *k = upload16(tk);
        if (freq_out) *freq_out = r.dfl(f, (size_t)heads * 8);
        return *q && (!k || *k);
    }
    // a block's Q/K gain (`qk_gain`): its per-head 4^tanh(p) into g, if the model has one (v2 only: it follows the Q/K norm)
    bool qgain(const std::string &P, float *g)
    {
        const OnnxTensor *t = rd.tensor(P + "q_gain");
        if (!t) return true;
        std::vector<float> p;
        if (!v2) return refuse(why, "FlashRelay: a Q/K gain needs v2"), false;
        if (!t->floats(&p) || p.size() != 4) return refuse(why, "FlashRelay: " + P + "q_gain must have one value per head"), false;
        for (int h = 0; h < 4; h++) {
            g[h] = std::pow(4.f, std::tanh(p[h]));
            if (!std::isfinite(g[h])) return refuse(why, "FlashRelay: non-finite " + P + "q_gain"), false;
        }
        return true;
    }
    bool block(const std::string &P, const Spec &sp, Role role, Blk *b)
    {
        b->nn = sp.nn;
        b->nshift = sp.nshift;
        b->fshift = sp.fshift ? 16 : 0;
        b->role = role;
        const int nf = 4 - sp.nn;
        std::vector<float> cs(QS, 1.f);
        // q pre-scaled by the attention scale times log2(e), and by the Q/K gain 4^tanh(p) per head where the model
        // has one (it scales the normalised q's content only; the routing reads the same q, as the model's does)
        float g[4] = {1.f, 1.f, 1.f, 1.f};
        if (!qgain(P, g)) return false;
        const float qs = kLog2e / std::sqrt(24.f);
        for (int i = 0; i < 96; i++) cs[i] = qs * g[i / 24];
        for (int hh = 0; hh < 4; hh++) b->qf[hh] = 1.f / (qs * g[hh] * qs * g[hh]);
        // qkvg's columns by head, [q 24 | k 24 | v 32] at 80 h (each head's run sector-aligned for the
        // attention's loads), then the gates as the model has them
        std::vector<int> om(QS);
        for (int hh = 0; hh < 4; hh++)
            for (int i = 0; i < 80; i++) om[80 * hh + i] = i < 24 ? 24 * hh + i : i < 48 ? 96 + 24 * hh + i - 24 : 192 + 32 * hh + i - 48;
        for (int i = 320; i < QS; i++) om[i] = i;
        if (!ln(P + "norm1", &b->n1) || !ln(P + "norm2", &b->n2) || !ln(P + "ffn.norm_g", &b->ng) || !(b->qkvg = lin(P + "qkvg", C, QS, true, &cs, 1.f, true, &om)) ||
            !(b->proj = lin(P + "proj", C, C, true, nullptr, 1.f, true)) || !(b->fc1 = lin(P + "ffn.fc1", C, 2 * C, true, nullptr, 1.f, true)) || !(b->fc2 = lin(P + "ffn.fc2", C, C, true)) || !(b->fc2p = lin(P + "ffn.fc2", C, C, true, nullptr, 1.f, true)) ||
            !dw(P + "ffn.dw", C, &b->dw, &b->dwb) || !lanes(P + "near_pos", sp.nn, 8, &b->nq, &b->nk, nullptr))
            return false;
        if (nf) {
            if (role == STD) return lanes(P + "far_pos", nf, 32, &b->fq, &b->fk, nullptr);
            return lanes(P + "far_pos", nf, 16, &b->fq, nullptr, &b->ffreq);
        }
        return true;
    }
    bool ffn(const std::string &P, const std::string &norm, Ffn *f)
    {
        return ln(norm, &f->n2) && ln(P + "norm_g", &f->ng) && (f->fc1 = lin(P + "fc1", C, 2 * C, true, nullptr, 1.f, true)) && (f->fc2 = lin(P + "fc2", C, C, true)) &&
               dw(P + "dw", C, &f->dw, &f->dwb);
    }
    bool cross(const std::string &P, Cross *x)
    {
        return ln(P + "norm_x", &x->n) && (x->proj = lin(P + "proj_x", C, C, true, nullptr, 1.f, true)) && conv(P + "conv_s", C, C, C, C, &x->conv);
    }
};

// v1 / v2's tail: the dual-origin mix, the Haar exit tower and the phase head
bool FlashRelay::load_phase_head(Loader &L)
{
    DevRes &r = res;
    if (!L.conv("phase_head.side_tap", C, 64, C, 64, &side_tap) || !L.cross("cross_g5.", &cross[3])) return false;
    if (!L.conv("tail_unpack", C, C, C, C, &tail_unpack) || !(side_unpack = L.lin("side_unpack", C, C, true, nullptr, 1.f, true)) ||
        !L.conv("tail_mix", 48, 32, 48, 32, &tail_mix) || !L.conv("tail_last", 32, 12, 32, 16, &tail_last) || !L.conv("phase_head.in_conv", 64, 96, 64, 96, &in_conv) ||
        !L.ln("phase_head.gate_norm", 48, &gate_norm) || !L.dw("phase_head.gate_dw", 48, &gate_dw, &gate_dwb))
        return false;
    {  // out_conv's 9 Haar details -> the 12 phase outputs (channel c * 4 + q), folded into its weights
        std::vector<float> A((size_t)12 * 9, 0.f);
        const float hv[4][3] = {{1, 1, 1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, 1}};  // p00 p01 p10 p11 from (dh, dv, dd)
        for (int c = 0; c < 3; c++)
            for (int q = 0; q < 4; q++)
                for (int k = 0; k < 3; k++) A[(size_t)(c * 4 + q) * 9 + c * 3 + k] = 0.5f * hv[q][k];
        if (!L.conv("phase_head.out_conv", 48, 9, 48, 16, &out_conv, &A)) return false;
    }
    if (!L.block("priv_block.", {2, 0, false}, STD, &priv[0]) || !L.block("priv_block_2.", {2, 4, true}, STD, &priv[1]) ||
        !(priv_proj = L.lin("priv_proj", C, C, false, nullptr, 1.f, true)))
        return false;
    {
        std::vector<float> pi, ps;
        if (!L.get("perm_idx", {C}, &pi) || !L.get("perm_sgn", {C}, &ps)) return false;
        std::vector<int> ip(C);
        for (int c = 0; c < C; c++) {
            ip[c] = (int)pi[c];
            if (ip[c] < 0 || ip[c] >= C) return refuse(L.why, "FlashRelay: perm_idx");
        }
        perm = (int *)r.alloc(C * 4, AllocationKind::Weight);
        if (perm) cudaMemcpy(perm, ip.data(), C * 4, cudaMemcpyHostToDevice);
        sgn = r.dfl(ps, C);
    }
    return true;
}

bool FlashRelay::load_chroma(Loader &L)
{
    std::vector<float> sel(69 * 136, 0.f);  // the luma's commands
    for (int i = 0; i < 69; i++) sel[(size_t)i * 136 + (i < 68 ? i : 70)] = 1.f;
    if (!L.conv("contour.control", 64, 136, 64, 80, &control, &sel) || !L.conv("chroma.up.0", C, 32, C, 32, &ch_in)) return false;
    for (int i = 0; i < 2; i++) {
        const std::string P = "chroma.up." + std::to_string(2 + 3 * i), G = "chroma.up." + std::to_string(3 + 3 * i) + ".gate";
        std::vector<float> w, b;
        if (!L.conv(P, 32, C, 32, C, &ch_up[i]) || !L.get(G + ".weight", {C, C, 1, 1}, &w) || !L.get(G + ".bias", {C}, &b)) return false;
        std::vector<uint16_t> t((size_t)C * C), tb(C);
        for (int o = 0; o < C; o++) {
            tb[o] = hb(b[o]);
            for (int k = 0; k < C; k++) t[(size_t)k * C + o] = hb(w[(size_t)o * C + k]);
        }
        const std::vector<uint32_t> f = pack_fragments(t.data(), 1, C, C, C, C);
        std::vector<uint16_t> g(f.size() * 2);
        std::memcpy(g.data(), f.data(), f.size() * 4);
        if (!(ch_gate[i] = L.upload16(g)) || !(ch_gbias[i] = L.upload16(tb))) return false;
    }
    std::vector<float> w;
    if (!L.get("chroma.out.weight", {2, 32, 3, 3}, &w)) return false;
    // output 4 q + p (colour q, phase p) from channel 4 i + s (channel i at phase s) of the LR pixel it falls in
    std::vector<uint16_t> t((size_t)9 * C * 8, 0);
    for (int q = 0; q < 2; q++)
        for (int p = 0; p < 4; p++)
            for (int k = 0; k < 9; k++) {
                const int y = (p >> 1) + k / 3 + 1, x = (p & 1) + k % 3 + 1;  // + 2: in the 3 x 3 LR pixels' 6 x 6
                const int tap = y / 2 * 3 + x / 2, ph = (y & 1) * 2 + (x & 1);
                for (int i = 0; i < 32; i++) t[((size_t)tap * C + 4 * i + ph) * 8 + 4 * q + p] = hb(w[((size_t)q * 32 + i) * 9 + k]);
            }
    ch_out.w = L.r.gup(t, std::vector<float>(8, 0.f), C, C, 8, 16);
    return ch_out.w != nullptr;
}

// upstream e5c2fa6's (schema 12): two refinement blocks on the joint state, then the native-lattice contour head
// (its folded kernels and sampling basis written by export.py)
bool FlashRelay::load_contour(Loader &L)
{
    if (!L.block("refine.0.", {2, 0, false}, STD, &refine[0]) || !L.block("refine.1.", {2, 4, true}, STD, &refine[1]) ||
        !L.conv("contour.context", C, C, C, C, &context) || !L.conv("contour.mix", 64, 96, 64, 96, &mix) ||
        !(chroma ? load_chroma(L) : L.conv("contour.control", 64, 136, 64, 144, &control)))
        return false;
    std::vector<float> v, ln_g, ln_b, gw, gb;
    if (!L.get("contour.basis", {16, 16}, &v)) return false;
    std::copy(v.begin(), v.end(), &basis.b[0][0]);
    for (int j = 8; j < 16; j++)
        for (int k = 0; k < 8; k++)
            if (basis.b[j][k] != 0.f) return refuse(L.why, "FlashRelay: contour.basis");
    // group 1 block 2's far head 0 queries, blended with their window's mean
    const std::string P = "groups.1.blocks.2.";
    if (!L.get(P + "norm1.weight", {C}, &ln_g) || !L.get(P + "norm1.bias", {C}, &ln_b) || !L.get(P + "smooth_q_gate.weight", {1, C}, &gw) ||
        !L.get(P + "smooth_q_gate.bias", {1}, &gb))
        return false;
    Blk &b = groups[1][2];
    b.sq_b0 = gb[0];
    for (int c = 0; c < C; c++) {
        b.sq_b0 += ln_b[c] * gw[c];
        b.sq_asum += (gw[c] *= ln_g[c]);
    }
    b.sq_a = res.dfl(gw, C);
    return true;
}

std::unique_ptr<ImgNet> FlashRelay::build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    if (!rd.tensor("groups.0.blocks.0.qkvg.weight") || !rd.tensor("atd_g4.dict_key_init") || (!rd.tensor("priv_block_2.qkvg.weight") && !rd.tensor("refine.1.qkvg.weight")))
        return refuse(why, "not a FlashRelay graph"), nullptr;
    std::unique_ptr<FlashRelay> f(new FlashRelay);
    if (const OnnxTensor *t = rd.tensor("_flashrelay_schema")) {  // upstream's version marker [version, folds...] (v1: none)
        std::vector<float> sv;
        if (!t->floats(&sv) || sv.empty()) return refuse(why, "FlashRelay: unreadable _flashrelay_schema"), nullptr;
        const int ver = (int)std::lround(sv[0]);
        if (ver != 1 && ver != 2 && ver != 12) return refuse(why, "FlashRelay: unsupported version " + std::to_string(ver)), nullptr;
        f->v2 = ver != 1;
        f->contour = ver == 12;
        f->chroma = rd.tensor("chroma.out.weight") != nullptr;
        if (f->chroma && (!f->contour || !rd.tensor("_chroma_only"))) return refuse(why, "FlashRelay: only the colour path \"only\" is supported"), nullptr;
    }
    if (cudaStreamCreateWithFlags(&f->side, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&f->fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&f->join, cudaEventDisableTiming) != cudaSuccess)
        return refuse(why, "cannot create a CUDA stream"), nullptr;
    DevRes &r = f->res;
    Loader L{rd, r, why, f->v2};
    std::vector<float> v, v2;
    if (!L.get("stem_full.weight", {16, 3, 3, 3}, &v) || !L.get("stem_full.bias", {16}, &v2)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.w);
    std::copy(v2.begin(), v2.end(), f->stem.b);
    if (!L.get("mean", {1, 3, 1, 1}, &v)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.m);
    if (!L.conv("stem_pack", 76, C, 80, C, &f->stem_pack)) return nullptr;
    f->groups.resize(5);
    for (int gi = 0; gi < 5; gi++) {
        const std::string G = "groups." + std::to_string(gi) + ".";
        for (size_t i = 0; i < kTrunk[gi].size(); i++) {
            Blk b;
            if (!L.block(G + "blocks." + std::to_string(i) + ".", kTrunk[gi][i], trunk_role(gi, (int)i), &b)) return nullptr;
            f->groups[gi].push_back(b);
        }
        if (rd.tensor("groups.4.blocks.7.qkvg.weight")) return refuse(why, "FlashRelay: unexpected block layout"), nullptr;
        if ((gi == 0 || gi == 2) && !L.conv(G + "mid_conv", C, C, C, C, &f->gmid[gi])) return nullptr;
        if (!L.conv(G + "conv", C, C, C, C, &f->gconv[gi])) return nullptr;
    }
    if (!L.cross("cross_g0.", &f->cross[0]) || !L.cross("cross_g2.", &f->cross[1]) || !L.cross("cross_g4.", &f->cross[2]) ||
        !L.ffn("side_ffn_g4.", "side_norm_g4", &f->side_ffn) || !(f->rev2 = L.lin("rev_proj_g2", C, C, true, nullptr, 1.f, true)) ||
        !(f->rev4 = L.lin("rev_proj_g4", C, C, true, nullptr, 1.f, true)))
        return nullptr;
    {  // Flash-ATD: dk_hat = normalize(init + delta), dv = init + delta, temperatures 8 sigmoid(raw)
        std::vector<float> ki, kd, vi, vd, tp, tr, ga;
        if (!L.get("atd_g4.dict_key_init", {64, C}, &ki) || !L.get("atd_g4.dict_key_delta", {64, C}, &kd) || !L.get("atd_g4.dict_val_init", {64, C}, &vi) ||
            !L.get("atd_g4.dict_val_delta", {64, C}, &vd) || !L.get("atd_g4.tau_pool_raw", {1}, &tp) || !L.get("atd_g4.tau_read_raw", {1}, &tr) ||
            !L.get("atd_g4.gate", {C}, &ga))
            return nullptr;
        for (int a = 0; a < 64; a++) {
            double n = 0;
            for (int c = 0; c < C; c++) {
                ki[a * C + c] += kd[a * C + c];
                vi[a * C + c] += vd[a * C + c];
                n += (double)ki[a * C + c] * ki[a * C + c];
            }
            const double inv = 1.0 / std::max(std::sqrt(n), 1e-6);
            for (int c = 0; c < C; c++) ki[a * C + c] = (float)(ki[a * C + c] * inv);
        }
        f->atd_dk = r.dfl(ki, 64 * C);
        f->atd_dv = r.dfl(vi, 64 * C);
        f->atd_g = r.dfl(ga, C);
        const double tmax = f->contour ? 16.0 : 8.0;
        f->spool = (float)(tmax / (1.0 + std::exp(-(double)tp[0])));
        f->sread = (float)(tmax / (1.0 + std::exp(-(double)tr[0])));
    }
    if (!L.conv("mid_conv_g5", C, C, C, C, &f->mid_g5) || !(f->chart_d = L.lin("chart_d", C, C, false, nullptr, 1.f, true))) return nullptr;
    {  // z0 += pixel-unshuffle(chart_e(full)): over the packed stream p00 (channel (3 + j) * 4 + q is full[j] at phase q)
        std::vector<float> e;
        if (!L.get("chart_e.weight", {32, 16}, &e)) return nullptr;
        // K padded to 128 (zero rows) for tblk_tap2, which runs it with chart_d
        std::vector<float> we((size_t)C * C, 0.f);
        for (int c = 0; c < 32; c++)
            for (int j = 0; j < 16; j++)
                for (int q = 0; q < 4; q++) we[(size_t)((3 + j) * 4 + q) * C + c * 4 + q] = e[c * 16 + j];
        if (!tblk_permute(we.data(), nullptr, C, C)) return refuse(why, "chart_e"), nullptr;
        f->chart_e = r.mat(we, nullptr, C, C);
    }
    for (size_t i = 0; i < kG5.size(); i++) {
        Blk b;
        if (!L.block("g5_blocks." + std::to_string(i) + ".", kG5[i], g5_role((int)i), &b)) return nullptr;
        f->g5.push_back(b);
    }
    {  // the synthesis readout, one GEMM per tap on its difference: x5 = y + 0.5 S0 (h1 - z0) + 0.5 S1 ((0.5 - b)(h2 - z0)
       // + (0.5 + b)(u - z0)) + 0.25 P13 (h13 - u), b = 0.25 tanh(theta)
        std::vector<float> th;
        if (!L.get("cell2_theta", {1}, &th)) return nullptr;
        const float b = 0.25f * std::tanh(th[0]);
        if (!(f->tap_h1 = L.lin("synth_0", C, C, false, nullptr, 0.5f, true)) || !(f->tap_h2 = L.lin("synth_1", C, C, false, nullptr, 0.5f * (0.5f - b), true)) ||
            !(f->tap_u = L.lin("synth_1", C, C, false, nullptr, 0.5f * (0.5f + b), true)) || !(f->tap_h13 = L.lin("g5_proj13", C, C, false, nullptr, 0.25f, true)))
            return nullptr;
    }
    if (!L.conv("conv_g5", C, C, C, C, &f->conv_g5) || !L.conv("conv_after", C, C, C, C, &f->conv_after)) return nullptr;
    if (f->contour ? !f->load_contour(L) : !f->load_phase_head(L)) return nullptr;
    if (r.failed) return refuse(why, "weight upload failed"), nullptr;

    f->maxw = max_w;
    f->maxh = max_h;
    const int Wp = (max_w + 3) / 4 * 4, Hp = (max_h + 3) / 4 * 4, w = Wp / 2, h = Hp / 2;
    const size_t M = (size_t)w * h, LM = (size_t)Wp * Hp;
    // Steps (exec): 1 stem, 2 pack, 3 stem convs, 4 trunk (blocks, crossings, ATD), 5 y = x + conv, 6 z0, 7 synthesis
    // blocks, 8 g = x5 + conv, 9 cross g5, 10 body, 11 TM0, 12 T0, 13 TM1, 14 TACT, 15 SRC, 16 exit tower, 17 DV,
    // 18 PHIN, 19 TL, 20 AB, 21 V, 22 TO, 23 out
    Lifetimes lt;
    if (f->contour) {
        // 1 - 8 as below, 9 body, 10 refinement, 11 context, 12 weave, 13 mix, 14 codes, 15 commands, 16 out
        const size_t E = (size_t)(max_w + 2) * (max_h + 2);
        lt.add(&f->XF, LM * 64, {{1, 12}});
        lt.add(&f->P00, M * 160, {{2, 6}});
        lt.add(&f->P11, M * 160, {{2, 3}});
        lt.add(&f->FIRST, M * C * 2, {{3, 9}});
        lt.add(&f->XA, M * C * 2, {{3, 11}});
        lt.add(&f->XB, M * C * 2, {{3, 7}, {11, 12}});
        lt.add(&f->SS, M * C * 2, {{3, 4}});
        lt.add(&f->QKVG, M * QS * 2, {{4, 7}, {10, 10}});
        lt.add(&f->O, M * C * 2, {{4, 7}, {10, 10}});
        lt.add(&f->H1, M * 2 * C * 2, {{4, 7}, {10, 10}});
        lt.add(&f->X5, M * C * 2, {{5, 8}});
        lt.add(&f->Z0, M * C * 2, {{6, 7}});
        lt.add(&f->U, M * C * 2, {{7, 7}});
        lt.add(&f->GS, M * C * 2, {{8, 9}});
        lt.add(&f->NAT, E * 128, {{12, 15}});
        lt.add(&f->MIX, E * 192, {{13, 14}});
        lt.add(&f->CMD, E * (f->chroma ? 160 : 288), {{15, 16}});
        if (f->chroma) {
            lt.add(&f->C1, M * 64, {{9, 9}});
            lt.add(&f->C2, LM * 64, {{9, 9}});
            lt.add(&f->C3, LM * 256, {{9, 9}});
            lt.add(&f->CC, LM * 32, {{9, 16}});
        }
    } else {
        lt.add(&f->XF, LM * 64, {{1, 18}});
        lt.add(&f->P00, M * 160, {{2, 6}});  // also chart_e's input (z0)
        lt.add(&f->P11, M * 160, {{2, 3}});
        lt.add(&f->FIRST, M * C * 2, {{3, 10}});
        lt.add(&f->XA, M * C * 2, {{3, 9}, {15, 17}});  // the fp16 block streams (trunk, synthesis, exit tower), ping-pong
        lt.add(&f->XB, M * C * 2, {{3, 9}});
        lt.add(&f->SS, M * C * 2, {{3, 13}});
        lt.add(&f->PB, LM * 32, {{4, 18}});
        lt.add(&f->QKVG, M * QS * 2, {{4, 9}, {16, 16}});
        lt.add(&f->O, M * C * 2, {{4, 13}, {16, 17}});
        lt.add(&f->H1, M * 2 * C * 2, {{4, 7}, {16, 16}});
        lt.add((void **)&f->LST, M * 8, {{4, 7}, {16, 16}});
        lt.add(&f->X5, M * C * 2, {{5, 8}});
        lt.add(&f->Z0, M * C * 2, {{6, 7}});
        lt.add(&f->U, M * C * 2, {{7, 7}});
        lt.add(&f->GS, M * C * 2, {{8, 15}});
        lt.add(&f->BODY, M * C * 2, {{10, 11}});
        lt.add(&f->R16, M * C * 2, {{13, 13}});
        lt.add(&f->TM0, LM * 96, {{11, 12}});
        lt.add(&f->T0, LM * 64, {{12, 14}});
        lt.add(&f->TM1, LM * 96, {{13, 14}});
        lt.add(&f->TACT, LM * 64, {{14, 19}});
        lt.add(&f->SRC, M * C * 2, {{15, 17}});
        lt.add(&f->DV, M * C * 2, {{17, 18}});
        lt.add(&f->PHIN, LM * 128, {{18, 20}});
        lt.add(&f->TL, LM * 32, {{19, 22}});
        lt.add(&f->AB, LM * 192, {{20, 21}});
        lt.add(&f->V, LM * 96, {{21, 22}});
        lt.add(&f->TO, LM * 32, {{22, 23}});
    }
    if (!lt.assign(r)) return refuse(why, "out of GPU memory"), nullptr;
    const size_t nt = (size_t)((w + 15) / 16) * ((h + 15) / 16);
    f->DQ = (float *)r.alloc(3 * nt * 24 * 4);
    f->DK = (float *)r.alloc(3 * nt * 24 * 4);
    f->MASS = (float *)r.alloc(3 * nt * 4 * 4);
    f->IDS_SEED = (int *)r.alloc(3 * nt * 4 * 4);
    f->IDS_EXP = (int *)r.alloc(3 * nt * 4 * 4);
    if (f->v2) f->RSC = (float *)r.alloc(M * 4);
    if (r.failed) return refuse(why, "out of GPU memory"), nullptr;
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    // gconv's split-K room for the size the net is built for (a smaller run whose split doesn't fit runs unsplit; sizing
    // for 64 x 64 as well cost 9 MiB, 3% of the net at 640 x 480)
    ops.clear();
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    f->ws_floats = gworkspace_max(ops);
    if (f->ws_floats && !(f->wsp = (float *)r.alloc(f->ws_floats * 4))) return refuse(why, "out of GPU memory"), nullptr;
    ops.clear();
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    if (!gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    f->what = std::string(f->contour ? "FlashRelay contour" : f->v2 ? "FlashRelay v2" : "FlashRelay") + " 2x, 48 bifocal blocks (W8 + W32 / tile-routed), Flash-ATD, " + (f->chroma ? "contour luma + colour path" : f->contour ? "contour" : "Haar phase") + " head, fp16 streams";
    return std::unique_ptr<ImgNet>(f.release());
}

cudaError_t FlashRelay::exec(const void *in, bool in_f32, void *out, bool out_f32, int w_in, int h_in, cudaStream_t s,
                             std::vector<std::pair<GOp *, GConvArgs>> *collect)
{
    const int Wp = (w_in + 3) / 4 * 4, Hp = (h_in + 3) / 4 * 4, w = Wp / 2, h = Hp / 2, M = w * h, LM = Wp * Hp;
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
    // AJI_FR_GCONV=1: the 128 -> 128 convs on gconv too
    static const bool no_c128 = std::getenv("AJI_FR_GCONV") != nullptr;
    // rcond (v2): the input RMS-conditioned (fr_rms's factors into RSC, fr_conv128 scales its halo; 128 -> 128 only)
    auto conv16 = [&](GOp &op, const void *src, int ss, void *dst, int ds, int hh, int ww, GAct act, const void *r1 = nullptr, int s1 = 0,
                      bool a32 = true, bool frag = true, bool rcond = false, bool rep = false) -> cudaError_t {
        if (rep && !rcond) return cudaErrorNotSupported;
        if (rcond && (!frag || !op.frag128 || act != GAct::None || no_c128 || op.frag_k != C || ss != C)) return cudaErrorNotSupported;
        if (frag && op.frag128 && act == GAct::None && !no_c128) {
            // (planning: fr_conv128 refuses only misaligned strides or buffers, none of which this net has)
            if (collect) return cudaSuccess;
            if (rcond) {
                CK(fr_rms(src, ss, C, ww * hh, RSC, nullptr, 0, s));
                return fr_conv128(op.frag128, op.w->bias, src, ss, dst, ds, r1, s1, ww, hh, a32, s, false, op.frag_k, RSC, rep);
            }
            const cudaError_t e = fr_conv128(op.frag128, op.w->bias, src, ss, dst, ds, r1, s1, ww, hh, a32, s, false, op.frag_k);
            if (e != cudaErrorNotSupported || !op.w->frag) return e;
        }
        GConvArgs a = ga(src, ss, hh, ww, dst, ds, hh, ww);
        a.acc32 = a32;
        a.act = act;
        a.r1 = r1;
        a.r1_stride = s1;
        return Gc(op, a);
    };
    // A (fp16) x W -> fp16 out, or added into the fp32 map add32 in place
    auto gemm = [&](const TMat &m, const void *a, int sa, int Mr, void *o, int so, TAct act, float *add32) -> cudaError_t {
        if (collect) return cudaSuccess;
        TGemm gm;
        gm.a = a; gm.sa = sa; gm.M = Mr; gm.act = act;
        if (add32) { gm.out = add32; gm.so = C; gm.out_f32 = true; gm.add1 = add32; gm.s1 = C; gm.add1_f32 = true; }
        else { gm.out = o; gm.so = so; }
        return tgemm(m, gm, s);
    };
    // fp16 sums in the block GEMMs (AJI_FR_ACC32=1: fp32, half the tensor rate on GeForce)
    static const bool acc16 = !std::getenv("AJI_FR_ACC32");
    // x (fp16, in place) += fc2((dw(LN_g(g)) + b) * a), [a, g] = gelu(fc1(LN2(x)))
    auto ffn = [&](const Ln &n2, const Ln &ng, const TMat &fc1, const TMat &fc2, const float *dw, const float *dwb, void *x) -> cudaError_t {
        if (collect) return cudaSuccess;
        TBlk f;
        f.x = x; f.sx = C; f.M = M; f.ln_g = n2.g; f.ln_b = n2.b; f.ln_eps = n2.eps; f.C = C; f.w2 = &fc1; f.out = H1; f.so = 2 * C; f.act = TAct::Gelu;
        f.oln_g = ng.g; f.oln_b = ng.b; f.oln_eps = ng.eps; f.oln_c0 = C; f.acc16 = acc16;
        CK(tblk(f, s));
        TDwGemm dg;
        dg.in = (const uint16_t *)H1 + C; dg.sin = 2 * C; dg.H = h; dg.W = w; dg.dw = dw; dg.dw_t = dw + (size_t)C * 9; dg.dwb = dwb; dg.dwc = C; dg.mul = H1; dg.smul = 2 * C;
        dg.out = x; dg.so = C; dg.add1 = x; dg.s1 = C;
        cudaError_t e = tdwgemm(fc2, dg, s);
        if (e == cudaErrorNotSupported) {
            CK(tdwconv2((const uint16_t *)H1 + C, 2 * C, O, C, h, w, C, dw, dwb, false, H1, 2 * C, nullptr, s));
            TGemm gm;
            gm.a = O; gm.sa = C; gm.M = M; gm.out = x; gm.so = C; gm.add1 = x; gm.s1 = C;
            e = tgemm(fc2, gm, s);
        }
        return e;
    };
    int *cur_ids = nullptr;
    // xin (or null): the block's input, left as it is; x gets its output (no copy of xin into x first)
    // AJI_FR_GATE1=0: the attention reads the gate logits from qkvg's store (else the proj kernel recomputes them)
    static const bool gate1 = [] { const char *e = std::getenv("AJI_FR_GATE1"); return !e || std::atoi(e) != 0; }();
    static const bool ffn2 = [] { const char *e = std::getenv("AJI_FR_FFN2"); return !e || std::atoi(e) != 0; }();
    // AJI_FR_REV=0: every kernel walks the tokens forward (else the attention and the FFN backward, so each of the
    // block's kernels starts on the rows the one before it ended on, still in L2)
    static const bool rev = [] { const char *e = std::getenv("AJI_FR_REV"); return !e || std::atoi(e) != 0; }();
    auto block = [&](Blk &b, void *x, void *xin = nullptr) -> cudaError_t {
        if (collect) return cudaSuccess;
        const bool fused = ffn2 && w % 16 == 0 && b.fc2p, gk = fused && gate1;
        const int QW = gk ? 320 : QS;  // qkvg's stored columns
        {
            TBlk q;  // qkvg = LN1(x) W
            q.x = xin ? xin : x; q.sx = C; q.M = M; q.ln_g = b.n1.g; q.ln_b = b.n1.b; q.ln_eps = b.n1.eps; q.C = C; q.w2 = b.qkvg; q.out = QKVG; q.so = QW; q.acc16 = acc16;
            if (gk) q.w2_n = 320;
            if (v2) {  // the bounded Q/K norm on the store (q is stored times the attention scale times log2(e), and the gain)
                q.qk_heads = 4;
                for (int hh = 0; hh < 4; hh++) q.qk_qf[hh] = b.qf[hh];
            }
            CK(tblk(q, s));
            if (b.sq_a) CK(fr_smooth_q((uint16_t *)QKVG + 160, QW, q.x, C, b.sq_a, b.sq_asum, b.sq_b0, b.n1.eps, w, h, s));
        }
        pr.mark(P_QKV);
        TLaneAttn t;
        t.qkv = QKVG; t.sq = QW; t.hqk = 80; t.hv = 80; t.ho = 32; t.cd = 24; t.H = h; t.W = w; t.out = O; t.so = C;
        // O * sigmoid(gate) at the attention's store (as TensorRT's plugins): the proj block, memory bound, reads less
        t.gate = gk ? nullptr : QKVG; t.sg = QW;
        t.qo = 0; t.ko = 24; t.vo = 48; t.go = 320; t.oo = 0; t.heads = b.nn; t.ws = 8; t.shift = b.nshift; t.qlane = b.nq; t.klane = b.nk;
        const int nf = 4 - b.nn;
        static const bool serial = std::getenv("AJI_FR_SERIAL") != nullptr;
        // the near heads on the side stream, enqueued after the far heads (AJI_FR_NEAR_FIRST: before), so the far
        // kernel takes the SMs first and the short near kernel fills its tail, as TensorRT orders them
        static const bool near_first = std::getenv("AJI_FR_NEAR_FIRST") != nullptr;
        t.rev = rev;
        const TLaneAttn tn = t;
        if (nf && !serial) {
            CK(cudaEventRecord(fork, s));
            CK(cudaStreamWaitEvent(side, fork, 0));
            if (near_first) {
                CK(tlaneattn(tn, side));
                CK(cudaEventRecord(join, side));
            }
        } else {
            CK(tlaneattn(t, s));
        }
        if (nf) {
            t.qo = b.nn * 80; t.ko = b.nn * 80 + 24; t.vo = b.nn * 80 + 48; t.go = 320 + b.nn * 32; t.oo = b.nn * 32; t.heads = nf;
            t.qlane = b.fq;
            if (b.role == STD) {
                t.ws = 32; t.shift = b.fshift; t.klane = b.fk;
            } else {
                t.klane = nullptr; t.kfreq = b.ffreq;
                if (b.role == SEED || b.role == EXPLORE) {
                    CK(tile_desc(QKVG, QW, t.qo, t.ko, 80, 24, nf, h, w, DQ, DK, s));
                    int *ids = b.role == SEED ? IDS_SEED : IDS_EXP;
                    CK(tile_route(DQ, DK, 24, nf, h, w, b.role == EXPLORE, IDS_SEED, MASS, b.role == SEED ? 0.12f : 0.04f, ids, s));
                    cur_ids = ids;
                    // AJI_FR_DUMP_IDS=file: every routing's tile lists appended (int32 [heads][tiles][4]), for tests
                    if (const char *dump = std::getenv("AJI_FR_DUMP_IDS")) {
                        const size_t n = (size_t)nf * ((w + 15) / 16) * ((h + 15) / 16) * 4;
                        std::vector<int> hv(n);
                        CK(cudaMemcpyAsync(hv.data(), ids, n * 4, cudaMemcpyDeviceToHost, s));
                        CK(cudaStreamSynchronize(s));
                        if (FILE *fp = std::fopen(dump, "ab")) {
                            std::fwrite(hv.data(), 4, n, fp);
                            std::fclose(fp);
                        }
                    }
                }
                if (!cur_ids) return cudaErrorInvalidValue;
                t.tiles = cur_ids;
                if (b.role == SEED) {
                    const size_t nt = (size_t)((w + 15) / 16) * ((h + 15) / 16);
                    CK(cudaMemsetAsync(MASS, 0, nf * nt * 16, s));
                    t.mass = MASS;
                }
            }
            CK(tlaneattn(t, s));
            if (!serial) {
                if (!near_first) {
                    CK(tlaneattn(tn, side));
                    CK(cudaEventRecord(join, side));
                }
                CK(cudaStreamWaitEvent(s, join, 0));
            }
        }
        pr.mark(P_WIN);
        // AJI_FR_FFN2=0: the FFN as tblk's [a, g'] to H1 and k_dwmm_fr4 (the a half through memory)
        if (fused) {
            TBlk f;  // x += proj(O); g' = LN_g(gelu(fc1_g(LN2(x)))) to H1 ([M][128])
            f.a1 = O; f.sa1 = C; f.w1 = b.proj; f.x = xin ? xin : x; f.xo = x; f.sx = C; f.M = M; f.ln_g = b.n2.g; f.ln_b = b.n2.b; f.ln_eps = b.n2.eps; f.C = C;
            f.w2 = b.fc1; f.w2_c0 = C; f.w2_n = C; f.out = H1; f.so = C; f.act = TAct::Gelu; f.oln_g = b.ng.g; f.oln_b = b.ng.b; f.oln_eps = b.ng.eps; f.oln_c0 = 0;
            f.acc16 = acc16;
            if (gk) f.gw = b.qkvg, f.gw_c0 = 320, f.g_ln_g = b.n1.g, f.g_ln_b = b.n1.b, f.g_ln_eps = b.n1.eps;
            const cudaError_t e = tblk(f, s);
            if (gk && e == cudaErrorNotSupported) return e;  // (the attention ran without its gate)
            if (e != cudaErrorNotSupported) {
                CK(e);
                pr.mark(P_PROJ);
                TFfn2 q;  // x += fc2((dw(g') + b) * gelu(fc1_a(LN2(x))))
                q.z = x; q.g = H1; q.out = x; q.H = h; q.W = w; q.ln_g = b.n2.g; q.ln_b = b.n2.b; q.ln_eps = b.n2.eps; q.C = C; q.fc1 = b.fc1; q.fc2 = b.fc2p;
                q.dw = b.dw; q.dwb = b.dwb; q.rev = rev;
                CK(tffn2(q, s));
                pr.mark(P_FC2);
                return cudaSuccess;
            }
        }
        {
            TBlk f;  // x += proj(O) (O gated by the attention); [a, LN_g(g)] = gelu(fc1(LN2(x)))
            f.a1 = O; f.sa1 = C; f.w1 = b.proj; f.x = xin ? xin : x; f.xo = x; f.sx = C; f.M = M; f.ln_g = b.n2.g; f.ln_b = b.n2.b; f.ln_eps = b.n2.eps; f.C = C;
            f.w2 = b.fc1; f.out = H1; f.so = 2 * C; f.act = TAct::Gelu; f.oln_g = b.ng.g; f.oln_b = b.ng.b; f.oln_eps = b.ng.eps; f.oln_c0 = C; f.acc16 = acc16;
            CK(tblk(f, s));
        }
        pr.mark(P_PROJ);
        {
            TDwGemm dg;  // x += fc2((dw(g) + b) * a)
            dg.in = (const uint16_t *)H1 + C; dg.sin = 2 * C; dg.H = h; dg.W = w; dg.dw = b.dw; dg.dw_t = b.dw + (size_t)C * 9; dg.dwb = b.dwb; dg.dwc = C; dg.mul = H1; dg.smul = 2 * C;
            dg.out = x; dg.so = C; dg.add1 = x; dg.s1 = C;
            cudaError_t e = tdwgemm(*b.fc2, dg, s);
            if (e == cudaErrorNotSupported) {
                CK(tdwconv2((const uint16_t *)H1 + C, 2 * C, O, C, h, w, C, b.dw, b.dwb, false, H1, 2 * C, nullptr, s));
                TGemm gm;
                gm.a = O; gm.sa = C; gm.M = M; gm.out = x; gm.so = C; gm.add1 = x; gm.s1 = C;
                e = tgemm(*b.fc2, gm, s);
            }
            CK(e);
        }
        pr.mark(P_FC2);
        return cudaSuccess;
    };
    // fp16 stream x -> y = x + conv(x)
    auto resconv16 = [&](GOp &op, const void *x, void *y) -> cudaError_t {
        CK(conv16(op, x, C, y, C, h, w, GAct::None, x, C, !acc16, true, v2));
        pr.mark(P_CONV);
        return cudaSuccess;
    };
    // PhaseCrossing: ss += pack11(d2s(proj(LN(x)))); ss += conv(gelu(ss)); x fp16
    void *J = QKVG, *G16 = (uint16_t *)QKVG + (size_t)M * C;
    auto crossing = [&](Cross &c, void *x) -> cudaError_t {
        if (v2) {  // ss += pack11(...) and g16 = R(gelu(ss)) in one kernel; ss += conv(g16)
            if (!collect) {
                TBlk q;
                q.x = x; q.sx = C; q.M = M; q.ln_g = c.n.g; q.ln_b = c.n.b; q.ln_eps = c.n.eps; q.C = C; q.w2 = c.proj; q.out = J; q.so = C; q.acc16 = acc16;
                q.rms_in = true;
                CK(tblk_cross(q, SS, SS, G16, w, h, s));
            }
            CK(conv16(c.conv, G16, C, SS, C, h, w, GAct::None, SS, C, !acc16));
            return cudaSuccess;
        }
        if (!collect) {
            TBlk q;
            q.x = x; q.sx = C; q.M = M; q.ln_g = c.n.g; q.ln_b = c.n.b; q.ln_eps = c.n.eps; q.C = C; q.w2 = c.proj; q.out = J; q.so = C; q.acc16 = acc16;
            // AJI_FR_CROSS1=0: the projection and the add apart
            static const bool one = [] { const char *e = std::getenv("AJI_FR_CROSS1"); return !e || std::atoi(e) != 0; }();
            // with conv128: ss' = ss + ... into G16's buffer, then ss = ss' + conv(gelu(ss')), the GELU on the conv's loads
            if (one && c.conv.frag128 && !no_c128) {
                const cudaError_t e = tblk_cross(q, SS, G16, nullptr, w, h, s);
                if (e == cudaSuccess) {
                    CK(fr_conv128(c.conv.frag128, c.conv.w->bias, G16, C, SS, C, G16, C, w, h, !acc16, s, true));
                    return cudaSuccess;
                }
                if (e != cudaErrorNotSupported) return e;
            }
            cudaError_t e = one ? tblk_cross(q, SS, SS, G16, w, h, s) : cudaErrorNotSupported;
            if (e == cudaErrorNotSupported) {
                CK(tblk(q, s));
                e = fr_cross_add(J, C, SS, false, G16, w, h, s);
            }
            CK(e);
        }
        CK(conv16(c.conv, G16, C, SS, C, h, w, GAct::None, SS, C, !acc16));
        return cudaSuccess;
    };
    // out = (a - sub) W + bias (+ add), the C x C linears (weights permuted for tblk), fp32 sums
    auto lin16 = [&](const TMat &m, const void *a, const void *sub, const void *add, void *out, bool rcond = false) -> cudaError_t {
        if (collect) return cudaSuccess;
        TBlk q;
        q.x = const_cast<void *>(a); q.sx = C; q.M = M; q.C = C; q.w2 = &m; q.out = out; q.so = C; q.asub = sub; q.add1 = add; q.s1 = C; q.rms_in = rcond;
        return tblk(q, s);
    };
    // x += unpack_shift(ss) W: the packed (1, 1) stream unpacked and shifted in the GEMM's loads (fr_unpack_zero's map)
    auto gemm_add16_unz = [&](const TMat &m, const void *ss, void *x) -> cudaError_t {
        if (collect) return cudaSuccess;
        TBlk q;
        q.x = const_cast<void *>(ss); q.sx = C; q.M = M; q.C = C; q.w2 = &m; q.out = x; q.so = C; q.add1 = x; q.s1 = C; q.unz_w = w;
        return tblk(q, s);
    };

    // 1-3: stem and the two packed streams
    void *xs = XA, *xo = XB;
    K(fr_stem_pack(in, in_f32, w_in, h_in, Wp, Hp, stem, XF, P00, P11, s));
    // fr_conv128's mixed sums (each tap's in fp16, then fp32): 0.6 ms less at 1080p than gconv's fp32 for 0.3-0.45 dB,
    // faster than TensorRT's (fp16) stems and still 2 dB closer to fp32 than its engine on the same weights.
    // AJI_FR_STEM32=1: gconv's fp32 sums; 0: fp16 (a further 80 us, 1 dB)
    static const int stem32 = [] { const char *e = std::getenv("AJI_FR_STEM32"); return e ? std::atoi(e) : 2; }();
    CK(conv16(stem_pack, P00, 80, FIRST, C, h, w, GAct::None, nullptr, 0, stem32 != 0, stem32 != 1));
    CK(conv16(stem_pack, P11, 80, SS, C, h, w, GAct::None, nullptr, 0, stem32 != 0, stem32 != 1));
    pr.mark(P_CONV);
    // 4: trunk
    for (int gi = 0; gi < 5; gi++) {
        cur_ids = nullptr;
        for (size_t i = 0; i < groups[gi].size(); i++) {
            CK(block(groups[gi][i], xs, gi == 0 && i == 0 ? FIRST : nullptr));
            if ((gi == 0 || gi == 2) && i == 2) {
                CK(resconv16(gmid[gi], xs, xo));
                std::swap(xs, xo);
            }
        }
        CK(resconv16(gconv[gi], xs, xo));
        std::swap(xs, xo);
        if (gi == 0) CK(crossing(cross[0], xs));
        if (gi == 2) {
            CK(crossing(cross[1], xs));
            if (contour) {
                CK(gemm_add16_unz(*rev2, SS, xs));
                continue;
            }
            // the side tap of the (1,1) stream now, of the trunk after the feedback below
            void *Q1 = H1, *Q2 = (uint16_t *)H1 + (size_t)M * 64;
            CK(conv16(side_tap, SS, C, Q2, 64, h, w, GAct::None, nullptr, 0, !acc16));
            CK(gemm_add16_unz(*rev2, SS, xs));
            CK(conv16(side_tap, xs, C, Q1, 64, h, w, GAct::None, nullptr, 0, !acc16));
            K(fr_unpack_fill(Q2, 64, 16, Q1, 64, true, PB, 16, true, w, h, s));
        }
        if (gi == 4) {
            CK(ffn(side_ffn.n2, side_ffn.ng, *side_ffn.fc1, *side_ffn.fc2, side_ffn.dw, side_ffn.dwb, SS));
            CK(crossing(cross[2], xs));
            CK(gemm_add16_unz(*rev4, SS, xs));
            const size_t tiles = (size_t)((w + 31) / 32) * ((h + 31) / 32);
            float *num = (float *)QKVG, *atoms = num + tiles * 64 * C, *den = atoms + tiles * 64 * C, *cs = den + tiles * 64;
            K(fr_atd(xs, C, w, h, atd_dk, atd_dv, spool, sread, atd_g, num, den, atoms, cs, s));
        }
    }
    // 5-8: synthesis stage: y = x + conv(x), z0 = chart_d(y) + chart_e(packed full), the blocks on z0 with taps into y
    CK(resconv16(mid_g5, xs, X5));
    if (!collect) CK(tblk_tap2({X5, nullptr, C, C, chart_d}, {P00, nullptr, 80, 80, chart_e}, nullptr, Z0, M, false, s));
    cur_ids = nullptr;
    // block 0 reads z0 into the stream; blocks 4 and 8 move it to the other buffer, so block 3's output (h1) stays
    // for block 7's (h2) and both taps run in one GEMM; the last (12) writes U, so the stream keeps block 11's
    // output (u) for the last two taps
    if (g5.size() != 13) return cudaErrorNotSupported;
    for (int i = 0; i < 13; i++) {
        void *in = i == 0 ? Z0 : i == 4 || i == 8 ? xs : nullptr;
        if (i == 4 || i == 8) std::swap(xs, xo);
        CK(block(g5[i], i == 12 ? U : xs, i == 12 ? xs : in));
        if (collect) continue;
        if (i == 7) CK(tblk_tap2({xo, Z0, C, C, tap_h1}, {xs, Z0, C, C, tap_h2}, X5, X5, M, acc16, s));
        if (i == 12) CK(tblk_tap2({xs, Z0, C, C, tap_u}, {U, xs, C, C, tap_h13}, X5, X5, M, acc16, s));
    }
    // the trunk's 3x3 convs sum in fp16 (as TensorRT's), the stems per tap; everything from conv_after on keeps fp32 sums
    // (fp16 there: -0.1 to -0.17 dB a conv at 640x480), but for in_conv and the second tail_mix (no loss)
    CK(conv16(conv_g5, X5, C, GS, C, h, w, GAct::None, X5, C, !acc16, true, v2));  // g_state
    pr.mark(P_CONV);
    if (contour) {
        xs = XA;
        CK(conv16(conv_after, GS, C, xs, C, h, w, GAct::None, FIRST, C, true, true, true));
        if (chroma) {
            CK(conv16(ch_in, xs, C, C1, 32, h, w, GAct::Gelu, nullptr, 0, !acc16));
            K(fr_convgate128(ch_up[0].frag128, ch_up[0].w->bias, ch_gate[0], ch_gbias[0], C1, 32, C2, 32, w, h, true, s));
            K(fr_convgate128(ch_up[1].frag128, ch_up[1].w->bias, ch_gate[1], ch_gbias[1], C2, 32, C3, C, Wp, Hp, false, s));
            CK(conv16(ch_out, C3, C, CC, 16, Hp, Wp, GAct::None, nullptr, 0, false));
            pr.mark(P_CONV);
        }
        CK(block(refine[0], xs));
        CK(block(refine[1], xs));
        CK(conv16(context, xs, C, XB, C, h, w, GAct::None, nullptr, 0, true, true, true, true));
        pr.mark(P_CONV);
        // the head on the unpadded LR grid, its maps with a replicated one-pixel border; fp16 sums in both convs (fp32 in the
        // second: 0.5 dB closer to PyTorch's fp32 at 75 dB, 60 us more at 640x480)
        const int EW = w_in + 2, EH = h_in + 2;
        K(fr_contour_weave(XB, XF, Wp, in, in_f32, w_in, h_in, basis, NAT, s));
        CK(conv16(mix, NAT, 64, MIX, 96, EH, EW, GAct::None, nullptr, 0, false));
        K(fr_contour_codes(NAT, MIX, w_in, h_in, s));
        const int SC = chroma ? 80 : 144;
        CK(conv16(control, NAT, 64, CMD, SC, EH, EW, GAct::None, nullptr, 0, false));
        if (chroma) K(fr_contour_out_y(CMD, SC, CC, Wp, in, in_f32, w_in, h_in, basis, out, out_f32, s));
        else K(fr_contour_out(CMD, SC, in, in_f32, w_in, h_in, basis, out, out_f32, s));
        pr.mark(P_UP);
        if (!collect) {
            char label[48];
            snprintf(label, sizeof(label), "flashrelay %dx%d", w_in, h_in);
            pr.report(label);
        }
        return cudaSuccess;
    }
    CK(crossing(cross[3], GS));
    // 10-14: dual-origin tail
    CK(conv16(conv_after, GS, C, BODY, C, h, w, GAct::None, FIRST, C, true, true, v2));
    CK(conv16(tail_unpack, BODY, C, O, C, h, w, GAct::None, nullptr, 0, true, true, v2));
    K(fr_tail_tm(O, nullptr, C, XF, TM0, w, h, s));
    CK(conv16(tail_mix, TM0, 48, T0, 32, Hp, Wp, GAct::Gelu));
    CK(lin16(*side_unpack, SS, nullptr, nullptr, R16, v2));
    K(fr_tail_tm(O, R16, C, XF, TM1, w, h, s));
    {  // TACT = (T0 + gelu(conv(TM1))) / 2, in the conv's epilogue
        GConvArgs a = ga(TM1, 48, Hp, Wp, TACT, 32, Hp, Wp);
        a.acc32 = false;  // fp16 sums: no loss here (the first tail_mix: -0.1 dB)
        a.act = GAct::Gelu;
        a.r1 = T0;
        a.r1_stride = 32;
        a.res_after_act = true;
        a.c0 = a.c1 = 0.5f;
        CK(Gc(tail_mix, a));
    }
    pr.mark(P_UP);
    // 15-17: Haar exit tower
    K(fr_src(GS, TACT, 32, PB, 16, XF, 32, perm, sgn, SRC, false, w, h, s));
    xs = XA;
    CK(block(priv[0], xs, SRC));
    CK(block(priv[1], xs));
    CK(lin16(*priv_proj, xs, SRC, nullptr, DV));
    // 18-23: phase head and output
    K(fr_tail_phin(TACT, 32, DV, C, XF, PB, PHIN, w, h, s));
    CK(conv16(tail_last, TACT, 32, TL, 16, Hp, Wp, GAct::None));
    // fp16 sums (TensorRT's): no loss at the full resolution's widest conv, 0.43 ms less at 1080p (fp32: half rate)
    CK(conv16(in_conv, PHIN, 64, AB, 96, Hp, Wp, GAct::None, nullptr, 0, false));
    K(fr_gate_ln(AB, 96, (const uint16_t *)AB + 48, 96, gate_norm.g, gate_norm.b, gate_norm.eps, gate_dw, gate_dwb, V, 48, Wp, Hp, s));
    CK(conv16(out_conv, V, 48, TO, 16, Hp, Wp, GAct::None, TL, 16));
    K(fr_out(TO, 16, Wp, in, in_f32, w_in, h_in, out, out_f32, s));
    pr.mark(P_UP);
#undef K
#undef CK
    if (!collect) {
        char label[48];
        snprintf(label, sizeof(label), "flashrelay %dx%d", w_in, h_in);
        pr.report(label);
    }
    return cudaSuccess;
}

}  // namespace

std::unique_ptr<ImgNet> build_flashrelay(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    return FlashRelay::build(g, max_w, max_h, s, why);
}

}  // namespace ajinative
