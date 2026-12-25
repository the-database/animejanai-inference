// native/flashrelay_full.cpp — FlashRelayFull (traiNNer-redux's flashrelayfull_arch.py: FlashRelay's blocks with one
// token per input pixel, 128 or 192 channels, the groups and the synthesis stage repeated `depth` times) on native
// kernels, from the weights export of experimental/native-flashrelay/export_full.py (the folded parameters as named
// initializers of a stub graph; the block layout is the architecture's, fixed here).
//
// The input (padded to even) goes through a 3x3 stem into the body; its pixel-unshuffle into a half-size path of 128
// channels, which takes the body's features after groups 0, 2 and 4 (each time a conv and two blocks) and feeds back after
// 2 and 4. Then the token dictionary, the synthesis stage with its taps, two refinement blocks and a pixel-shuffle
// upsampler over the bicubic upscale of the input.
//
// The blocks, their Q/K norm, the RMS conditioning of the convs, the smoothed query and the dictionary are FlashRelay's
// (native/flashrelay.cpp); a block here always runs as four kernels: qkvg without the gate, the attention, projection +
// gate + FFN gate half, the rest of the FFN.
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
#include "native/netres.h"
#include "native/pack.h"
#include "native/tblk.h"

namespace ajinative {
namespace {

using namespace onnxread;

constexpr float kLog2e = 1.4426950408889634f;
constexpr int SC = 128;  // the half-size path's channels

enum Role { STD = 0, SMOOTH, SEED, REUSE, EXPLORE };
// near heads of 4 (scaled to the width, rounded up), near shift, far shift, role (flashrelayfull_arch.py's specs)
struct Spec {
    int nn, nshift;
    bool fshift;
    Role role = STD;
};
const std::vector<std::vector<Spec>> kTrunk = {
    {{4, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}, {2, 0, true}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false, SMOOTH}, {2, 4, false}, {2, 0, true}, {2, 4, false}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false, SEED}, {2, 4, false, REUSE}, {2, 0, true}, {2, 4, false, EXPLORE}, {2, 0, true}},
    {{2, 0, false}, {2, 4, true}, {2, 0, false}, {2, 4, false}, {2, 0, true}, {2, 4, false}},
    {{2, 0, false}, {2, 4, true}, {1, 0, false}, {1, 0, true}, {2, 4, false, SEED}, {1, 0, true}, {2, 4, false, EXPLORE}},
};
const std::vector<std::vector<Spec>> kSynth = {
    {{2, 0, false, SEED}, {2, 4, false, REUSE}, {1, 0, true}, {1, 4, false}},
    {{2, 0, false, EXPLORE}, {2, 4, false, REUSE}, {1, 0, true}, {1, 4, false}},
    {{2, 0, false}, {2, 4, false}, {2, 0, true}, {1, 4, false}},
    {{2, 0, false}},
};
const std::vector<Spec> kPair = {{2, 0, false}, {2, 4, true}};

struct Ln {
    float *g = nullptr, *b = nullptr;
};
struct Blk {
    Ln n1, n2, ng;
    TMat *qkvg = nullptr, *proj = nullptr, *fc1 = nullptr, *fc2 = nullptr;
    float *dw = nullptr, *dwb = nullptr;
    int C = 0, nn = 0, nshift = 0, fshift = 0;
    Role role = STD;
    void *nq = nullptr, *nk = nullptr, *fq = nullptr, *fk = nullptr;  // position lanes
    float *ffreq = nullptr;                                            // tile mode
    float *sq_a = nullptr, sq_asum = 0.f, sq_b0 = 0.f;                 // SMOOTH: the first far head's (fr_smooth_q)
};
// a C -> C conv with the RMS conditioning: fr_conv128's weights (C 128) or fr_conv96's two halves
struct RConv {
    int C = 0;
    void *frag[2] = {nullptr, nullptr}, *bias[2] = {nullptr, nullptr};
};
struct Group {
    std::vector<Blk> blocks;
    RConv mid, conv;  // mid: after the third block (C 0: none)
};
struct Side {
    Ln n;
    TMat *proj = nullptr, *rev = nullptr;
    RConv conv;
    std::vector<Blk> pair;
};

int heads_of(int C) { return C / 32; }
// qkvg's stored columns: the heads' [q 24 | k 24 | v 32] padded to 64, then the gates
int gate_col(int C) { return (heads_of(C) * 80 + 63) / 64 * 64; }

struct Loader {
    const Reader &rd;
    DevRes &r;
    std::string *why;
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
    // nn.Linear [N][K] as GEMM weights [Kp][Np] (zero rows and columns added), scaled; tb: a tblk operand. rows, cols: where
    // the input / output i goes (null: i)
    TMat *lin(const std::string &n, int K, int N, int Kp, int Np, bool bias, float scale = 1.f, bool tb = true, const std::vector<int> *rows = nullptr,
              const std::vector<int> *cols = nullptr, const std::vector<float> *colscale = nullptr)
    {
        std::vector<float> w, b0, b(Np, 0.f), t((size_t)Kp * Np, 0.f);
        if (!get(n + ".weight", {N, K}, &w) || (bias && !get(n + ".bias", {N}, &b0))) return nullptr;
        for (int o = 0; o < N; o++) {
            const int d = cols ? (*cols)[o] : o;
            const float sc = (colscale ? (*colscale)[o] : 1.f) * scale;
            for (int k = 0; k < K; k++) t[(size_t)(rows ? (*rows)[k] : k) * Np + d] = w[(size_t)o * K + k] * sc;
            if (bias) b[d] = b0[o] * sc;
        }
        if (tb && !tblk_permute(t.data(), bias ? b.data() : nullptr, Kp, Np)) return refuse(why, n), nullptr;
        return r.mat(t, bias ? &b : nullptr, Kp, Np);
    }
    void *upload16(const std::vector<uint16_t> &v)
    {
        void *p = r.alloc(v.size() * 2, AllocationKind::Weight);
        if (!p) return nullptr;
        r.weight_bytes += v.size() * 2;
        cudaMemcpy(p, v.data(), v.size() * 2, cudaMemcpyHostToDevice);
        return p;
    }
    bool conv_read(const std::string &n, int I, int O, Conv *c)
    {
        c->cin = I;
        c->cout = O;
        return get(n + ".weight", {O, I, 3, 3}, &c->w) && get(n + ".bias", {O}, &c->b);
    }
    // weights [tap][Ip][O] fp16, input i at row map[i] (null: i)
    static std::vector<uint16_t> taps(const Conv &c, int Ip, int o0, int O, const std::vector<int> *map = nullptr)
    {
        std::vector<uint16_t> t((size_t)9 * Ip * O, 0);
        for (int o = 0; o < O; o++)
            for (int i = 0; i < c.cin; i++)
                for (int k = 0; k < 9; k++) t[((size_t)k * Ip + (map ? (*map)[i] : i)) * O + o] = hb(c.w[((size_t)(o0 + o) * c.cin + i) * 9 + k]);
        return t;
    }
    // fr_conv128 / fr_conv96's packing: pack_fragments' [tap][k16][n16 pair][lane] as [k16][tap][n16 pair][lane]
    void *pack_conv(const Conv &c, int Ip, int o0, int O)
    {
        const int nk = Ip / 16;
        const std::vector<uint32_t> f = pack_fragments(taps(c, Ip, o0, O).data(), 9, Ip, Ip, O, O);
        const size_t blk = (size_t)(O / 16) * 32 * 4;
        std::vector<uint16_t> g(f.size() * 2);
        for (int k = 0; k < nk; k++)
            for (int tap = 0; tap < 9; tap++) std::memcpy(&g[((size_t)k * 9 + tap) * blk * 2], &f[((size_t)tap * nk + k) * blk], blk * 4);
        return upload16(g);
    }
    void *bias16(const Conv &c, int o0, int O)
    {
        std::vector<uint16_t> b(O);
        for (int o = 0; o < O; o++) b[o] = hb(c.b[o0 + o]);
        return upload16(b);
    }
    bool rconv(const std::string &n, int C, RConv *rc)
    {
        Conv c;
        if (!conv_read(n, C, C, &c)) return false;
        rc->C = C;
        const int O = C == 192 ? 96 : 128;
        for (int k = 0; k * O < C; k++)
            if (!(rc->frag[k] = pack_conv(c, C, k * O, O)) || !(rc->bias[k] = bias16(c, k * O, O))) return false;
        return true;
    }
    bool dw(const std::string &n, int c, float **w, float **b)
    {
        std::vector<float> v, bb;
        if (!get(n + ".weight", {c, 1, 3, 3}, &v) || !get(n + ".bias", {c}, &bb)) return false;
        v.resize((size_t)c * 18);  // [c][9], then tap-major per 16 channels
        for (int k = 0; k < c; k++)
            for (int t = 0; t < 9; t++) v[(size_t)c * 9 + (k / 16) * 144 + t * 16 + k % 16] = v[(size_t)k * 9 + t];
        *w = r.dfl(v, v.size());
        *b = r.dfl(bb, c);
        return true;
    }
    // as native/flashrelay.cpp's: the heads' Fourier lanes over a ws x ws grid centred at its middle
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
    bool block(const std::string &P, int C, const Spec &sp, Blk *b)
    {
        const int H = heads_of(C), G = gate_col(C), N = 80 * H + 32 * H;
        b->C = C;
        b->nn = (sp.nn * H + 3) / 4;
        b->nshift = sp.nshift;
        b->fshift = sp.fshift ? 16 : 0;
        b->role = sp.role;
        const int nf = H - b->nn;
        // the model's columns [q 24 H | k 24 H | v 32 H | gate 32 H] to [q 24 | k 24 | v 32] at 80 h, the gates at G; q
        // pre-scaled by the attention scale times log2(e)
        std::vector<int> cols(N);
        std::vector<float> cs(N, 1.f);
        for (int h = 0; h < H; h++) {
            for (int i = 0; i < 24; i++) {
                cols[24 * h + i] = 80 * h + i;
                cols[24 * (H + h) + i] = 80 * h + 24 + i;
                cs[24 * h + i] = kLog2e / std::sqrt(24.f);
            }
            for (int i = 0; i < 32; i++) {
                cols[48 * H + 32 * h + i] = 80 * h + 48 + i;
                cols[80 * H + 32 * h + i] = G + 32 * h + i;
            }
        }
        if (!ln(P + "norm1", C, &b->n1) || !ln(P + "norm2", C, &b->n2) || !ln(P + "ffn.norm_g", C, &b->ng) ||
            !(b->qkvg = lin(P + "qkvg", C, N, C, G + C, true, 1.f, true, nullptr, &cols, &cs)) || !(b->proj = lin(P + "proj", C, C, C, C, true)) ||
            !(b->fc1 = lin(P + "ffn.fc1", C, 2 * C, C, 2 * C, true)) || !(b->fc2 = lin(P + "ffn.fc2", C, C, C, C, true)) ||
            !dw(P + "ffn.dw", C, &b->dw, &b->dwb) || !lanes(P + "near_pos", b->nn, 8, &b->nq, &b->nk, nullptr))
            return false;
        if (b->role == SMOOTH) {
            std::vector<float> g, be, gw, gb;
            if (!get(P + "norm1.weight", {C}, &g) || !get(P + "norm1.bias", {C}, &be) || !get(P + "smooth_q_gate.weight", {1, C}, &gw) ||
                !get(P + "smooth_q_gate.bias", {1}, &gb))
                return false;
            b->sq_b0 = gb[0];
            for (int c = 0; c < C; c++) {
                b->sq_b0 += be[c] * gw[c];
                b->sq_asum += (gw[c] *= g[c]);
            }
            b->sq_a = r.dfl(gw, C);
        }
        if (!nf) return true;
        if (b->role == STD || b->role == SMOOTH) return lanes(P + "far_pos", nf, 32, &b->fq, &b->fk, nullptr);
        return lanes(P + "far_pos", nf, 16, &b->fq, nullptr, &b->ffreq);
    }
};

class FlashRelayFull : public ImgNet {
public:
    ~FlashRelayFull() override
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
    int scale() const override { return 1 << nup; }
    std::string describe() const override { return what; }
    size_t device_bytes() const override { return res.bytes; }
    size_t weight_bytes() const override { return res.weight_bytes; }
    // the half-size path's grid of 32+ (its W32 windows' reflections stay inside)
    bool accepts(int w, int h) const override { return w >= 64 && h >= 64 && w <= maxw && h <= maxh; }

private:
    DevRes res;
    int maxw = 0, maxh = 0, C = 0, depth = 0, nup = 0;
    std::string what;
    StemW stem;
    GOp stem_conv, before, up[3][2], last;

    void *side_frag = nullptr, *side_bias = nullptr;  // the half-size path's stem (fr_conv128, 80 -> 128)
    std::vector<Group> groups[5];
    Side sides[5];
    float *atd_dk = nullptr, *atd_dv = nullptr, *atd_g = nullptr, spool = 0.f, sread = 0.f;
    RConv mid_synth, conv_synth, conv_after;
    TMat *chart_d = nullptr, *chart_e = nullptr, *tap_h1 = nullptr, *tap_h2 = nullptr, *tap_u = nullptr, *tap_last = nullptr;
    std::vector<Blk> synth, refine;
    void *XF = nullptr, *P00 = nullptr, *FIRST = nullptr, *XA = nullptr, *XB = nullptr, *SS = nullptr, *QKV = nullptr, *O = nullptr, *H1 = nullptr,
         *X5 = nullptr, *Z0 = nullptr, *U = nullptr, *GS = nullptr, *F0 = nullptr, *V[3] = {}, *O16 = nullptr;
    float *RSC = nullptr, *DQ = nullptr, *DK = nullptr, *MASS = nullptr, *wsp = nullptr;
    int *IDS_SEED = nullptr, *IDS_EXP = nullptr;
    size_t ws_floats = 0;
    // the W8 attention runs on a side stream beside the long-range attention
    cudaStream_t side = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;

    cudaError_t exec(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s,
                     std::vector<std::pair<GOp *, GConvArgs>> *collect);
};

std::unique_ptr<ImgNet> FlashRelayFull::build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    const OnnxTensor *q0 = rd.tensor("groups.0.0.chain.blocks.0.qkvg.weight");
    if (!q0 || !rd.tensor("upsampler.before.weight") || !rd.tensor("atd.dict_key_init")) return refuse(why, "not a FlashRelayFull graph"), nullptr;
    std::unique_ptr<FlashRelayFull> f(new FlashRelayFull);
    const int C = f->C = q0->dims.size() == 2 ? (int)q0->dims[1] : 0;
    if (C != 128 && C != 192) return refuse(why, "FlashRelayFull: unsupported width " + std::to_string(C)), nullptr;
    while (rd.tensor("groups.0." + std::to_string(f->depth) + ".conv.weight")) f->depth++;
    while (rd.tensor("upsampler.ups." + std::to_string(f->nup) + ".weight")) f->nup++;
    if (f->nup < 1 || f->nup > 3) return refuse(why, "FlashRelayFull: unsupported scale"), nullptr;
    if (cudaStreamCreateWithFlags(&f->side, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&f->fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&f->join, cudaEventDisableTiming) != cudaSuccess)
        return refuse(why, "cannot create a CUDA stream"), nullptr;
    DevRes &r = f->res;
    Loader L{rd, r, why};
    std::vector<float> v;
    if (!L.get("stem_full.weight", {16, 3, 3, 3}, &v)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.w);
    if (!L.get("stem_full.bias", {16}, &v)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.b);
    if (!L.get("mean", {1, 3, 1, 1}, &v)) return nullptr;
    std::copy(v.begin(), v.end(), f->stem.m);
    {
        Conv c;
        std::vector<int> map(19);  // XF's channels of the 19 inputs
        for (int i = 0; i < 19; i++) map[i] = i < 3 ? i : 13 + i;
        if (!L.conv_read("stem", 19, C, &c)) return nullptr;
        f->stem_conv.w = r.gup(Loader::taps(c, 32, 0, C, &map), c.b, 32, 32, C, C);
        if (!L.conv_read("stem_side", 76, SC, &c) || !(f->side_frag = L.pack_conv(c, 80, 0, SC)) || !(f->side_bias = L.bias16(c, 0, SC))) return nullptr;
    }
    for (int gi = 0; gi < 5; gi++)
        for (int d = 0; d < f->depth; d++) {
            const std::string P = "groups." + std::to_string(gi) + "." + std::to_string(d) + ".";
            Group gr;
            for (size_t i = 0; i < kTrunk[gi].size(); i++) {
                gr.blocks.emplace_back();
                if (!L.block(P + "chain.blocks." + std::to_string(i) + ".", C, kTrunk[gi][i], &gr.blocks.back())) return nullptr;
            }
            if (((gi == 0 || gi == 2) && !L.rconv(P + "chain.mid_conv", C, &gr.mid)) || !L.rconv(P + "conv", C, &gr.conv)) return nullptr;
            f->groups[gi].push_back(std::move(gr));
        }
    auto pair = [&](const std::string &P, int c, std::vector<Blk> *b) {
        b->resize(2);
        for (int i = 0; i < 2; i++)
            if (!L.block(P + "blocks." + std::to_string(i) + ".", c, kPair[i], &(*b)[i])) return false;
        return true;
    };
    for (int gi : {0, 2, 4}) {
        const std::string P = "sides." + std::to_string(gi) + ".";
        Side &sd = f->sides[gi];
        if (!L.ln(P + "norm_x", C, &sd.n) || !(sd.proj = L.lin(P + "proj_x", C, 32, C, 64, true)) || !L.rconv(P + "conv_s", SC, &sd.conv) ||
            !pair(P + "pair.", SC, &sd.pair) || (gi && !(sd.rev = L.lin(P + "rev_proj", 32, C, 32, C, true, 1.f, false))))
            return nullptr;
    }
    {  // the dictionary: dk_hat = normalize(init + delta), dv = init + delta, temperatures 16 sigmoid(raw)
        std::vector<float> ki, kd, vi, vd, tp, tr, ga;
        if (!L.get("atd.dict_key_init", {64, C}, &ki) || !L.get("atd.dict_key_delta", {64, C}, &kd) || !L.get("atd.dict_val_init", {64, C}, &vi) ||
            !L.get("atd.dict_val_delta", {64, C}, &vd) || !L.get("atd.tau_pool_raw", {1}, &tp) || !L.get("atd.tau_read_raw", {1}, &tr) ||
            !L.get("atd.gate", {C}, &ga))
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
        f->atd_dk = r.dfl(ki, (size_t)64 * C);
        f->atd_dv = r.dfl(vi, (size_t)64 * C);
        f->atd_g = r.dfl(ga, C);
        f->spool = (float)(16.0 / (1.0 + std::exp(-(double)tp[0])));
        f->sread = (float)(16.0 / (1.0 + std::exp(-(double)tr[0])));
    }
    {
        std::vector<int> rows(16);  // full is XF's channels 16 .. 31
        for (int i = 0; i < 16; i++) rows[i] = 16 + i;
        if (!L.rconv("mid_conv_synth", C, &f->mid_synth) || !(f->chart_d = L.lin("chart_d", C, C, C, C, false)) ||
            !(f->chart_e = L.lin("chart_e", 16, C, C, C, false, 1.f, true, &rows)))
            return nullptr;
        int n = 0;
        for (const std::vector<Spec> &part : kSynth)
            for (int d = 0; d < f->depth; d++)
                for (const Spec &sp : part) {
                    f->synth.emplace_back();
                    if (!L.block("synth.blocks." + std::to_string(n++) + ".", C, sp, &f->synth.back())) return nullptr;
                }
        // x5 = y + 0.5 S0 (h1 - z0) + 0.5 S1 ((0.5 - b)(h2 - z0) + (0.5 + b)(u - z0)) + 0.25 S2 (last - u), b = 0.25 tanh(theta)
        if (!L.get("theta", {1}, &v)) return nullptr;
        const float b = 0.25f * std::tanh(v[0]);
        if (!(f->tap_h1 = L.lin("synth_0", C, C, C, C, false, 0.5f)) || !(f->tap_h2 = L.lin("synth_1", C, C, C, C, false, 0.5f * (0.5f - b))) ||
            !(f->tap_u = L.lin("synth_1", C, C, C, C, false, 0.5f * (0.5f + b))) || !(f->tap_last = L.lin("synth_2", C, C, C, C, false, 0.25f)) ||
            !L.rconv("conv_synth", C, &f->conv_synth) || !L.rconv("conv_after", C, &f->conv_after) || !pair("refine.", C, &f->refine))
            return nullptr;
    }
    {
        Conv c;
        if (!L.conv_read("upsampler.before", C, 64, &c)) return nullptr;
        f->before.w = r.gup(Loader::taps(c, C, 0, 64), c.b, C, C, 64, 64);
        for (int k = 0; k < f->nup; k++) {
            if (!L.conv_read("upsampler.ups." + std::to_string(k), 64, 256, &c)) return nullptr;
            for (int sy = 0; sy < 2; sy++) {
                std::vector<uint16_t> wt;
                std::vector<float> bt;
                ps_weights(c, sy, 64, &wt, &bt);
                f->up[k][sy].w = r.gup(wt, bt, 64, 64, 128, 128);
            }
        }
        if (!L.conv_read("upsampler.last", 64, 3, &c)) return nullptr;
        f->last.w = r.gup(Loader::taps(c, 64, 0, 3), c.b, 64, 64, 3, 16);
    }
    if (r.failed) return refuse(why, "weight upload failed"), nullptr;

    f->maxw = max_w;
    f->maxh = max_h;
    const int w = (max_w + 1) / 2 * 2, h = (max_h + 1) / 2 * 2;
    const size_t M = (size_t)w * h, S2 = M / 4;
    // Steps (exec): 1 stem, 2 its convs, 3 trunk, 4 the synthesis stage's input, 5 its blocks, 6 conv, 7 conv_after, 8
    // refinement, 9 the first upsampler conv, 10 .. 10 + nup - 1 the pixel shuffles, then the last conv and the output
    Lifetimes lt;
    const size_t tiles = (size_t)((w + 31) / 32) * ((h + 31) / 32);
    const int G = gate_col(C), L0 = 10 + f->nup;
    lt.add(&f->XF, M * 64, {{1, 4}});
    lt.add(&f->P00, S2 * 160, {{1, 2}});
    lt.add(&f->FIRST, M * C * 2, {{2, 7}});
    lt.add(&f->XA, M * C * 2, {{3, 9}});
    lt.add(&f->XB, M * C * 2, {{3, 5}, {9, 9}});
    lt.add(&f->SS, S2 * SC * 2, {{2, 3}});
    // (also the dictionary's sums: num, atoms [tiles][64][C], den [tiles][64], cos [M][64], all fp32)
    lt.add(&f->QKV, std::max(M * G * 2, (tiles * 64 * (2 * C + 1) + M * 64) * 4), {{3, 5}, {8, 8}});
    lt.add(&f->O, M * C * 2, {{3, 5}, {8, 8}});
    lt.add(&f->H1, M * C * 2, {{3, 5}, {8, 8}});
    lt.add(&f->X5, M * C * 2, {{4, 6}});
    lt.add(&f->Z0, M * C * 2, {{4, 5}});
    lt.add(&f->U, M * C * 2, {{5, 5}});
    lt.add(&f->GS, M * C * 2, {{6, 7}});
    lt.add(&f->F0, M * 128, {{9, 10}});
    for (int k = 0; k < f->nup; k++) lt.add(&f->V[k], (M * 128) << (2 * (k + 1)), {{10 + k, 11 + k}});
    lt.add(&f->O16, (M * 32) << (2 * f->nup), {{L0, L0}});
    if (!lt.assign(r)) return refuse(why, "out of GPU memory"), nullptr;
    const size_t nt = (size_t)((w + 15) / 16) * ((h + 15) / 16), nfm = heads_of(C) - 1;
    f->DQ = (float *)r.alloc(nfm * nt * 24 * 4);
    f->DK = (float *)r.alloc(nfm * nt * 24 * 4);
    f->MASS = (float *)r.alloc(nfm * nt * 4 * 4);
    f->IDS_SEED = (int *)r.alloc(nfm * nt * 4 * 4);
    f->IDS_EXP = (int *)r.alloc(nfm * nt * 4 * 4);
    f->RSC = (float *)r.alloc(M * 4);
    if (r.failed) return refuse(why, "out of GPU memory"), nullptr;
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    f->ws_floats = gworkspace_max(ops);
    if (f->ws_floats && !(f->wsp = (float *)r.alloc(f->ws_floats * 4))) return refuse(why, "out of GPU memory"), nullptr;
    ops.clear();
    f->exec(nullptr, false, nullptr, false, max_w, max_h, s, &ops);
    if (!gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    char buf[160];
    snprintf(buf, sizeof(buf), "FlashRelayFull %dx, %d channels, depth %d, %d + 8 bifocal blocks (W8 + W32 / tile-routed), Flash-ATD, pixel shuffle, fp16 streams",
             f->scale(), C, f->depth, 46 * f->depth);
    f->what = buf;
    return std::unique_ptr<ImgNet>(f.release());
}

cudaError_t FlashRelayFull::exec(const void *in, bool in_f32, void *out, bool out_f32, int w_in, int h_in, cudaStream_t s,
                                 std::vector<std::pair<GOp *, GConvArgs>> *collect)
{
    const int w = (w_in + 1) / 2 * 2, h = (h_in + 1) / 2 * 2, M = w * h;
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
    // y = add + conv(R(x)) (or x already conditioned: cond false, 128 channels)
    auto rconv = [&](const RConv &c, const void *x, void *y, const void *add, int cw, int ch, bool a32 = false, bool cond = true) -> cudaError_t {
        if (collect) return cudaSuccess;
        if (cond) CK(fr_rms(x, c.C, c.C, cw * ch, RSC, nullptr, 0, s));
        if (c.C == 128) return fr_conv128(c.frag[0], c.bias[0], x, 128, y, 128, add, 128, cw, ch, a32, s, false, 128, cond ? RSC : nullptr);
        for (int k = 0; k < 2; k++)
            CK(fr_conv96(c.frag[k], c.bias[k], x, 192, (uint16_t *)y + 96 * k, 192, (const uint16_t *)add + 96 * k, 192, cw, ch, a32, RSC, s));
        return cudaSuccess;
    };
    int *cur_ids = nullptr;
    // x += attention, x += FFN on a bw x bh map; xin (or null): the block's input, left as it is
    auto block = [&](const Blk &b, int bw, int bh, void *x, const void *xin = nullptr) -> cudaError_t {
        if (collect) return cudaSuccess;
        const int c = b.C, H = heads_of(c), G = gate_col(c), n = bw * bh, nf = H - b.nn;
        void *src = const_cast<void *>(xin ? xin : x);
        {
            TBlk q;
            q.x = src; q.sx = c; q.M = n; q.ln_g = b.n1.g; q.ln_b = b.n1.b; q.C = c; q.w2 = b.qkvg; q.w2_n = G; q.out = QKV; q.so = G; q.acc16 = true;
            q.qk_heads = H;
            for (int k = 0; k < H; k++) q.qk_qf[k] = 24.f / (kLog2e * kLog2e);  // 1 / the stored q's pre-scale squared
            CK(tblk(q, s));
            if (b.sq_a) CK(fr_smooth_q((uint16_t *)QKV + 80 * b.nn, G, src, c, b.sq_a, b.sq_asum, b.sq_b0, 1e-5f, bw, bh, s, c));
        }
        pr.mark(P_QKV);
        TLaneAttn t;
        t.qkv = QKV; t.sq = G; t.hqk = 80; t.hv = 80; t.ho = 32; t.cd = 24; t.H = bh; t.W = bw; t.out = O; t.so = c;
        t.qo = 0; t.ko = 24; t.vo = 48; t.oo = 0; t.heads = b.nn; t.ws = 8; t.shift = b.nshift; t.qlane = b.nq; t.klane = b.nk; t.rev = true;
        const TLaneAttn tn = t;
        if (!nf) {
            CK(tlaneattn(tn, s));
        } else {
            CK(cudaEventRecord(fork, s));
            CK(cudaStreamWaitEvent(side, fork, 0));
            t.qo = b.nn * 80; t.ko = t.qo + 24; t.vo = t.qo + 48; t.oo = b.nn * 32; t.heads = nf; t.qlane = b.fq;
            if (b.role == STD || b.role == SMOOTH) {
                t.ws = 32; t.shift = b.fshift; t.klane = b.fk;
            } else {
                t.klane = nullptr; t.kfreq = b.ffreq;
                if (b.role != REUSE) {
                    CK(tile_desc(QKV, G, t.qo, t.ko, 80, 24, nf, bh, bw, DQ, DK, s));
                    cur_ids = b.role == SEED ? IDS_SEED : IDS_EXP;
                    CK(tile_route(DQ, DK, 24, nf, bh, bw, b.role == EXPLORE, IDS_SEED, MASS, b.role == SEED ? 0.12f : 0.04f, cur_ids, s));
                }
                if (!cur_ids) return cudaErrorInvalidValue;
                t.tiles = cur_ids;
                if (b.role == SEED) {
                    CK(cudaMemsetAsync(MASS, 0, (size_t)nf * ((bw + 15) / 16) * ((bh + 15) / 16) * 16, s));
                    t.mass = MASS;
                }
            }
            CK(tlaneattn(t, s));
            CK(tlaneattn(tn, side));
            CK(cudaEventRecord(join, side));
            CK(cudaStreamWaitEvent(s, join, 0));
        }
        pr.mark(P_WIN);
        {  // x += proj(O * sigmoid(gate)); g' = LN_g(gelu(fc1_g(LN2(x)))) to H1
            TBlk f;
            f.a1 = O; f.sa1 = c; f.w1 = b.proj; f.x = src; f.xo = x; f.sx = c; f.M = n; f.ln_g = b.n2.g; f.ln_b = b.n2.b; f.C = c;
            f.w2 = b.fc1; f.w2_c0 = c; f.w2_n = c; f.out = H1; f.so = c; f.act = TAct::Gelu; f.oln_g = b.ng.g; f.oln_b = b.ng.b; f.oln_c0 = 0; f.acc16 = true;
            f.gw = b.qkvg; f.gw_c0 = G; f.g_ln_g = b.n1.g; f.g_ln_b = b.n1.b;
            CK(tblk(f, s));
        }
        pr.mark(P_PROJ);
        TFfn2 q;  // x += fc2((dw(g') + b) * gelu(fc1_a(LN2(x))))
        q.z = x; q.g = H1; q.out = x; q.H = bh; q.W = bw; q.ln_g = b.n2.g; q.ln_b = b.n2.b; q.C = c; q.fc1 = b.fc1; q.fc2 = b.fc2;
        q.dw = b.dw; q.dwb = b.dwb; q.rev = true;
        CK(tffn2(q, s));
        pr.mark(P_FC2);
        return cudaSuccess;
    };
    // the half-size path's step: ss += unshuffle(proj(LN(x))); ss += conv(R(gelu(ss))); its two blocks; x += rev(shuffle(ss))
    auto crossing = [&](const Side &sd, void *x) -> cudaError_t {
        const int w2 = w / 2, h2 = h / 2;
        if (collect) return cudaSuccess;
        TBlk q;
        q.x = x; q.sx = C; q.M = M; q.ln_g = sd.n.g; q.ln_b = sd.n.b; q.C = C; q.w2 = sd.proj; q.out = QKV; q.so = 64; q.acc16 = true;
        CK(tblk(q, s));
        CK(fr_side_in(QKV, 64, SS, O, w2, h2, s));
        CK(rconv(sd.conv, O, SS, SS, w2, h2, false, false));
        pr.mark(P_CONV);
        for (const Blk &b : sd.pair) CK(block(b, w2, h2, SS));
        if (sd.rev) {
            CK(fr_side_up(SS, O, w2, h2, s));
            TGemm gm;
            gm.a = O; gm.sa = 32; gm.M = M; gm.out = x; gm.so = C; gm.add1 = x; gm.s1 = C;
            CK(tgemm(*sd.rev, gm, s));
        }
        pr.mark(P_CONV);
        return cudaSuccess;
    };

    // 1, 2: the stem; XF [M][32]: the input less its mean, then the stem's 16 features
    K(fr_stem_pack(in, in_f32, w_in, h_in, w, h, stem, XF, P00, nullptr, s));
    {
        GConvArgs a = ga(XF, 32, h, w, FIRST, C, h, w);
        a.acc32 = true;
        CK(Gc(stem_conv, a));
    }
    K(fr_conv128(side_frag, side_bias, P00, 80, SS, SC, nullptr, 0, w / 2, h / 2, true, s, false, 80));
    pr.mark(P_CONV);
    // 3: the trunk
    void *xs = XA, *xo = XB;
    const void *first = FIRST;
    for (int gi = 0; gi < 5; gi++) {
        for (const Group &gr : groups[gi]) {
            cur_ids = nullptr;
            for (size_t i = 0; i < gr.blocks.size(); i++) {
                CK(block(gr.blocks[i], w, h, xs, first));
                first = nullptr;
                if (gr.mid.C && i == 2) {
                    CK(rconv(gr.mid, xs, xo, xs, w, h));
                    std::swap(xs, xo);
                    pr.mark(P_CONV);
                }
            }
            CK(rconv(gr.conv, xs, xo, xs, w, h));
            std::swap(xs, xo);
            pr.mark(P_CONV);
        }
        if (sides[gi].proj) CK(crossing(sides[gi], xs));
    }
    {
        const size_t tiles = (size_t)((w + 31) / 32) * ((h + 31) / 32);
        float *num = (float *)QKV, *atoms = num + tiles * 64 * C, *den = atoms + tiles * 64 * C, *cs = den + tiles * 64;
        K(fr_atd(xs, C, w, h, atd_dk, atd_dv, spool, sread, atd_g, num, den, atoms, cs, s, C));
        pr.mark(P_GATE);
    }
    // 4, 5: y = x + conv(x), z0 = chart_d(y) + chart_e(full), the blocks on z0 with taps into y. The stream moves to the
    // other buffer at the second and third part, so that h1 stays for h2's GEMM; the last part writes U, u stays in xs
    CK(rconv(mid_synth, xs, X5, xs, w, h));
    K(tblk_tap2({X5, nullptr, C, C, chart_d}, {XF, nullptr, 32, 32, chart_e}, nullptr, Z0, M, false, s));
    pr.mark(P_CONV);
    cur_ids = nullptr;
    for (int i = 0; i < 13 * depth; i++) {
        const void *from = i == 0 ? Z0 : i == 4 * depth || i == 8 * depth || i == 12 * depth ? xs : nullptr;
        if (i == 4 * depth || i == 8 * depth) std::swap(xs, xo);
        CK(block(synth[i], w, h, i >= 12 * depth ? U : xs, from));
        if (i == 8 * depth - 1) K(tblk_tap2({xo, Z0, C, C, tap_h1}, {xs, Z0, C, C, tap_h2}, X5, X5, M, true, s));
        if (i == 13 * depth - 1) K(tblk_tap2({xs, Z0, C, C, tap_u}, {U, xs, C, C, tap_last}, X5, X5, M, true, s));
    }
    // 6 - 8
    CK(rconv(conv_synth, X5, GS, X5, w, h));
    CK(rconv(conv_after, GS, XA, FIRST, w, h, true));
    pr.mark(P_CONV);
    for (const Blk &b : refine) CK(block(b, w, h, XA));
    // 9 ..: the upsampler
    K(fr_rms(XA, C, C, M, nullptr, XB, C, s));
    {
        GConvArgs a = ga(XB, C, h, w, F0, 64, h, w);
        a.act = GAct::LRelu;
        a.slope = 0.01f;
        a.acc32 = true;
        CK(Gc(before, a));
    }
    const void *src = F0;
    for (int k = 0; k < nup; k++) {
        const int sc = 1 << k;
        for (int sy = 0; sy < 2; sy++) {
            GConvArgs a = ga(src, 64, sc * h, sc * w, V[k], 64, sc * h, sc * w);
            a.R = 2;
            a.sy = sy;
            CK(Gc(up[k][sy], a));
        }
        src = V[k];
    }
    const int S = 1 << nup;
    CK(Gc(last, ga(src, 64, S * h, S * w, O16, 16, S * h, S * w)));
    K(fr_out_scaled(O16, S * w, S, in, in_f32, w_in, h_in, out, out_f32, s));
    pr.mark(P_UP);
#undef K
#undef CK
    if (!collect) {
        char label[48];
        snprintf(label, sizeof(label), "flashrelayfull %dx%d", w_in, h_in);
        pr.report(label);
    }
    return cudaSuccess;
}

}  // namespace

std::unique_ptr<ImgNet> build_flashrelay_full(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    return FlashRelayFull::build(g, max_w, max_h, s, why);
}

}  // namespace ajinative
