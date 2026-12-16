// native/rvsr_lr.cpp — traiNNer-redux's RVSR (rvsr_arch) on native kernels, from a weights export like
// experimental/native-rvsr/export_rvsr.py's: the backbone as its own native model (recbackbone.h; FlashRelay tiny
// from its named weights, FDAT from its graph) and the recurrent parts as named initializers under "rvsr.", with
// the configuration in rvsr._config.
//
// Supported: memory "lr" (the memory at the frame size, fused into the trunk pixel-unshuffled), alignment "dcn"
// (flow-guided modulated deformable conv) or "flow", look-ahead 0-4, hidden 64, look-ahead channels 32, gates 3x3,
// trunk stride 2. Per output frame t (as forward_sequence):
//   flow from the anchor (the last frame stepped, or t itself after a reset) to t; the photometric error;
//   emb = lr_embed(t); h_al = align(h, flow, emb) * valid; r = sigmoid(reset_gate([emb, error, h_al])); hr = r h_al;
//   look = the backward ConvGRU over t + n .. t + 1 (n = the look-ahead frames there are), aligned to t and gated;
//   feat += fuse_in([feat, unshuffle(hr)]) + fuse_look([feat, look]); the backbone's body and tail;
//   h' = ((1 - z) hr + z tanh(cand)) * valid from [shuffle(deep), hr].
// Per-frame work that doesn't depend on the memory (the flow pyramid, the look-ahead embedding, the backward flow
// and error to the next frame) is kept per frame and reused by the overlapping look-ahead windows.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "native/gconv.h"
#include "native/netres.h"
#include "native/onnx_read.h"
#include "native/recbackbone.h"
#include "native/rvsr_kernels.h"
#include "native/rvsr_lr_kernels.h"
#include "native/tfdat_kernels.h"
#include "native/vidnet.h"

namespace ajinative {
namespace {

using namespace onnxread;

constexpr int CH = 64, CB = 32;
constexpr int QS = 208;  // Q: [h_flow 64 | emb 64 | flow 2, error 3, zeros | h_al 64]
constexpr int QF = 0, QE = 64, QO = 128, QA = 144;
constexpr int CS1 = 80, CS2 = 144, CS3 = 192;  // the flow concats: [src | tgt | up flow, zeros]

class RvsrLr : public VidNet {
public:
    static std::unique_ptr<VidNet> build(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why);
    cudaError_t run(const void *, void *, cudaStream_t) override { return cudaErrorNotSupported; }
    int frames() const override { return 2 * std::max(K, 1) + 1; }
    int scale() const override { return bb->scale(); }
    std::string describe() const override { return what; }
    size_t device_bytes() const override { return res.bytes + bb->rec_device_bytes(); }
    int rec_lookahead() const override { return K; }
    cudaError_t run_rec(const RecStep &st, void *out, cudaStream_t s) override;

private:
    struct Entry {
        uint64_t gen = 0, pair = 0, used = 0;  // the frame's store, the next frame's for BF/BO, last use
        void *X = nullptr, *P1 = nullptr, *P2 = nullptr, *P3 = nullptr, *LE = nullptr, *BO = nullptr;  // P: its flow pyramid
        float *BF = nullptr;
    };
    DevRes res;
    std::unique_ptr<RecBackbone> bb;
    int W = 0, H = 0, K = 0, C = 0, FS = 0, Cd = 0, GO = 0, GS = 0, FINS = 0;
    bool dcn = true;
    bool acc32 = false;  // fp16 sums: twice as fast on GeForce, 0.001 levels mean error
    float maxres = 10.f;
    std::string what;
    GOp enc[6], dec3[3], dec2[3], dec1[3], look_e[2], lr_e[2], off[3], rgate, fin, flook, gru, lreset, lgru, lgate;
    void *dcn_w = nullptr;
    float *dcn_b = nullptr;
    std::vector<Entry> ent;
    uint64_t tick = 0;
    int anchor = -1, hp = 0;
    // scratch
    void *C1, *C2, *C3, *E1a, *E2a, *E3a, *D3a, *D3b, *D3, *D2a, *D2b, *D2, *D1a, *D1b, *D1, *LEa;
    float *F3, *U2, *F2, *U1, *F1m, *FF, *wsp = nullptr;
    size_t ws_floats = 0;
    void *XN, *Q, *AA, *AB, *HS[2], *FIN, *TL, *LC, *LG, *LR, *LGZ, *LS[2];
    int *flag = nullptr;

    struct Ctx {
        cudaStream_t s;
        std::vector<std::pair<GOp *, GConvArgs>> *collect;
    };
    cudaError_t gc(const Ctx &c, GOp &op, GConvArgs a)
    {
        a.ws = wsp;
        a.ws_floats = ws_floats;
        if (c.collect) {
            c.collect->push_back({&op, a});
            return cudaSuccess;
        }
        return glaunch(*op.w, a, op.variant, c.s);
    }
    int find(uint64_t gen) const
    {
        for (size_t i = 0; i < ent.size(); i++)
            if (ent[i].gen == gen && gen) return (int)i;
        return -1;
    }
    cudaError_t encode(const Ctx &c, Entry &e, const void *frame, int vw, int vh);
    cudaError_t flow(const Ctx &c, Entry &tgt, const Entry &sa, const Entry &sb, const int *fl, float *out);
    cudaError_t exec(const RecStep &st, const int *fr, int nfr, void *out, const Ctx &c);
};

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define KR(x) do { if (!c.collect) CK(x); } while (0)

cudaError_t RvsrLr::encode(const Ctx &c, Entry &e, const void *frame, int vw, int vh)
{
    const int w1 = W / 2, h1 = H / 2, w2 = W / 4, h2 = H / 4, w3 = W / 8, h3 = H / 8;
    auto act = [](GConvArgs a) {
        a.act = GAct::LRelu;
        a.slope = 0.2f;
        return a;
    };
    auto s2 = [](GConvArgs a) {
        a.stride = 2;
        return a;
    };
    KR(rl_pad(frame, vw, vh, e.X, W, H, c.s));
    GConvArgs a = s2(act(ga(e.X, W * H, H, W, E1a, 32, h1, w1)));
    a.nchw = true;
    CK(gc(c, enc[0], a));
    CK(gc(c, enc[1], act(ga(E1a, 32, h1, w1, e.P1, 32, h1, w1))));
    CK(gc(c, enc[2], s2(act(ga(e.P1, 32, h1, w1, E2a, 64, h2, w2)))));
    CK(gc(c, enc[3], act(ga(E2a, 64, h2, w2, e.P2, 64, h2, w2))));
    CK(gc(c, enc[4], s2(act(ga(e.P2, 64, h2, w2, E3a, 96, h3, w3)))));
    CK(gc(c, enc[5], act(ga(E3a, 96, h3, w3, e.P3, 96, h3, w3))));
    if (K) {
        GConvArgs l = s2(act(ga(e.X, W * H, H, W, LEa, 32, h1, w1)));
        l.nchw = true;
        CK(gc(c, look_e[0], l));
        GConvArgs l2 = act(ga(LEa, 32, h1, w1, e.LE, 32, h1, w1));
        l2.acc32 = acc32;
        CK(gc(c, look_e[1], l2));
    }
    return cudaSuccess;
}

// The flow from source sa (sb where *fl) to tgt into out (F1, the trunk size), through the concat buffers
// [source (warped) | target | up flow, zeros].
cudaError_t RvsrLr::flow(const Ctx &c, Entry &tgt, const Entry &sa, const Entry &sb, const int *fl, float *out)
{
    const int w1 = W / 2, h1 = H / 2, w2 = W / 4, h2 = H / 4, w3 = W / 8, h3 = H / 8, M1 = w1 * h1, M2 = w2 * h2, M3 = w3 * h3;
    auto off_ = [](void *p, int halfs) { return (void *)((uint16_t *)p + halfs); };
    auto dec = [&](GOp *ops, const void *cin, int cs, void *a, void *b, void *d, int ch, int hh, int ww) -> cudaError_t {
        GConvArgs x = ga(cin, cs, hh, ww, a, ch, hh, ww);
        x.act = GAct::LRelu, x.slope = 0.2f, x.acc32 = acc32;
        CK(gc(c, ops[0], x));
        x = ga(a, ch, hh, ww, b, ch, hh, ww);
        x.act = GAct::LRelu, x.slope = 0.2f, x.acc32 = acc32;
        CK(gc(c, ops[1], x));
        x = ga(b, ch, hh, ww, d, 16, hh, ww);
        x.acc32 = acc32;
        CK(gc(c, ops[2], x));
        return cudaSuccess;
    };
    KR(rl_cat_sel(sa.P3, sb.P3, fl, 96, 96, C3, CS3, M3, c.s));
    KR(rl_cat_sel(tgt.P3, nullptr, nullptr, 96, 96, off_(C3, 96), CS3, M3, c.s));
    CK(dec(dec3, C3, CS3, D3a, D3b, D3, 96, h3, w3));
    KR(tf_flow_add(nullptr, D3, 16, F3, M3, c.s));
    KR(rl_up_warp_sel(F3, h3, w3, sa.P2, sb.P2, fl, 64, 64, C2, CS2, 128, U2, c.s));
    KR(rl_cat_sel(tgt.P2, nullptr, nullptr, 64, 64, off_(C2, 64), CS2, M2, c.s));
    CK(dec(dec2, C2, CS2, D2a, D2b, D2, 64, h2, w2));
    KR(tf_flow_add(U2, D2, 16, F2, M2, c.s));
    KR(rl_up_warp_sel(F2, h2, w2, sa.P1, sb.P1, fl, 32, 32, C1, CS1, 64, U1, c.s));
    KR(rl_cat_sel(tgt.P1, nullptr, nullptr, 32, 32, off_(C1, 32), CS1, M1, c.s));
    CK(dec(dec1, C1, CS1, D1a, D1b, D1, 32, h1, w1));
    KR(tf_flow_add(U1, D1, 16, out, M1, c.s));
    return cudaSuccess;
}

// One step: fr[0] the output frame's entry, fr[1 .. nfr) its look-ahead frames' (entries ready, pairs done).
cudaError_t RvsrLr::exec(const RecStep &st, const int *fr, int nfr, void *out, const Ctx &c)
{
    const int M = W * H, w1 = W / 2, h1 = H / 2, MT = w1 * h1;
    const int vh2 = std::min((st.vh + 1) / 2, h1), vw2 = std::min((st.vw + 1) / 2, w1), vhl = 2 * vh2, vwl = 2 * vw2;
    Entry &cur = ent[fr[0]];
    const Entry &anc = st.cont && anchor >= 0 ? ent[anchor] : cur;
    auto off_ = [](void *p, int halfs) { return (void *)((uint16_t *)p + halfs); };
    auto conv = [&](GOp &op, const void *src, int ss, void *dst, int ds, int hh, int ww, bool lrelu) -> cudaError_t {
        GConvArgs a = ga(src, ss, hh, ww, dst, ds, hh, ww);
        a.acc32 = acc32;
        if (lrelu) a.act = GAct::LRelu, a.slope = 0.2f;
        return gc(c, op, a);
    };
    StepProf pr(c.s, !c.collect);
    // the flow from the anchor (the frame itself after a reset) and the photometric error
    CK(flow(c, cur, anc, cur, flag, F1m));
    KR(rl_occ(F1m, cur.X, anc.X, cur.X, flag, H, W, FF, Q, QS, QO, c.s));
    pr.mark(P_FLOW);
    // emb into Q, then the aligned memory
    KR(tf_resize(cur.X, H, W, 1, XN, c.s));
    CK(conv(lr_e[0], XN, 16, AB, 64, H, W, true));
    CK(conv(lr_e[1], AB, 64, off_(Q, QE), QS, H, W, true));
    KR(rl_hwarp(FF, HS[hp], CH, flag, H, W, Q, QS, QF, c.s));
    if (dcn) {
        void *T1 = AB, *T2 = off_(AB, M * 64);
        CK(conv(off[0], Q, QS, T1, 64, H, W, true));
        CK(conv(off[1], T1, 64, T2, 64, H, W, true));
        CK(conv(off[2], T2, 64, AA, 224, H, W, false));
        KR(rl_dcn(HS[hp], flag, FF, AA, 224, dcn_w, dcn_b, maxres, H, W, vhl, vwl, Q, QS, QA, c.s));
    } else {
        KR(rl_mask_copy(Q, QS, QF, QA, CH, H, W, vhl, vwl, c.s));
    }
    pr.mark(P_WARP);
    // the reset gate; the backbone's shallow features
    void *R = AA, *G = off_(AA, M * 64);
    CK(conv(rgate, off_(Q, QE), QS, R, 64, H, W, false));
    if (!c.collect) CK(bb->rec_shallow(cur.X, c.s));
    KR(rl_reset_apply(R, Q, QS, QA, G, GS, GO, FIN, FINS, CB + C, H, W, c.s));
    pr.mark(P_GATE);
    // the look-ahead: the backward cell from the furthest frame there is down to the next one, then aligned to t
    if (K) {
        const int top = nfr - 1;
        if (top == 0) {
            KR(cudaMemset2DAsync(FIN, (size_t)FINS * 2, 0, CB * 2, MT, c.s));
        } else {
            int sp = 0;
            for (int i = top; i >= 1; i--) {
                const Entry &e = ent[fr[i]];
                const bool first = i == top;
                KR(rl_look_in(e.LE, first ? nullptr : e.BO, first ? nullptr : LS[sp], first ? nullptr : e.BF, first ? nullptr : st.cut_fut[i],
                              st.thr, h1, w1, vh2, vw2, LC, LG, c.s));
                CK(conv(lreset, LC, 80, LR, 32, h1, w1, false));
                KR(rl_look_reset(LR, LC, LG, MT, c.s));
                CK(conv(lgru, LG, 64, LGZ, 64, h1, w1, false));
                KR(rl_look_cell(LGZ, LG, LS[sp ^ 1], MT, c.s));
                sp ^= 1;
            }
            KR(rl_look_in(cur.LE, cur.BO, LS[sp], cur.BF, st.cut_fut[0], st.thr, h1, w1, vh2, vw2, LC, LG, c.s));
            CK(conv(lgate, LC, 80, LR, 32, h1, w1, false));
            KR(rl_look_out(LR, LC, FIN, FINS, MT, c.s));
        }
    }
    pr.mark(P_MLP);
    // the fusion: feat += fuse_in([feat, unshuffle(hr)]) (+ fuse_look([feat, look]))
    void *feat = c.collect ? TL : bb->feat();
    KR(cudaMemcpy2DAsync(off_(FIN, CB), (size_t)FINS * 2, feat, (size_t)FS * 2, (size_t)C * 2, MT, cudaMemcpyDeviceToDevice, c.s));
    if (K) CK(conv(flook, FIN, FINS, TL, C, h1, w1, false));
    {
        GConvArgs a = ga(off_(FIN, CB), FINS, h1, w1, feat, FS, h1, w1);
        a.acc32 = acc32;
        a.r1 = off_(FIN, CB), a.r1_stride = FINS;
        if (K) a.r2 = TL, a.r2_stride = C;
        CK(gc(c, fin, a));
    }
    pr.mark(P_FUSE);
    if (!c.collect) CK(bb->rec_body(c.s));
    pr.mark(P_CONV);
    // the memory update, before the tail (whose buffers may reuse the deep features')
    KR(rl_shuffle_deep(c.collect ? TL : bb->deep(), FS, Cd, G, GS, GO, H, W, c.s));
    CK(conv(gru, G, GS, AB, 2 * CH, H, W, false));
    KR(rl_gru(AB, G, GS, GO, HS[hp ^ 1], CH, H, W, vhl, vwl, c.s));
    pr.mark(P_FUSE);
    if (!c.collect) CK(bb->rec_tail(out, c.s));
    pr.mark(P_UP);
    if (!c.collect) {
        char label[48];
        snprintf(label, sizeof(label), "rvsr %dx%d", W, H);
        pr.report(label);
    }
    return cudaSuccess;
}

cudaError_t RvsrLr::run_rec(const RecStep &st, void *out, cudaStream_t s)
{
    if (st.nfut < 0 || st.nfut > kRecMaxAhead || st.ncut < 0 || st.ncut > kRlMaxCuts || !st.cur || st.vw < 1 || st.vh < 1 || st.vw > W ||
        st.vh > H)
        return cudaErrorInvalidValue;
    const Ctx c{s, nullptr};
    const int nf = std::min(st.nfut, K);
    // the reset flag
    RlCuts cuts{};
    cuts.n = st.ncut;
    for (int i = 0; i < st.ncut; i++) cuts.d[i] = st.cut_cur[i];
    cuts.host_reset = !st.cont || anchor < 0;
    cuts.thr = st.thr;
    CK(rl_flag(cuts, flag, s));
    // the frames' entries: kept ones, else encoded into the least recently used other than the anchor and these
    int fr[1 + kRecMaxAhead];
    const void *frames[1 + kRecMaxAhead] = {st.cur};
    uint64_t gens[1 + kRecMaxAhead] = {st.cur_gen};
    for (int i = 0; i < nf; i++) frames[1 + i] = st.fut[i], gens[1 + i] = st.fut_gen[i];
    for (int i = 0; i <= nf; i++) fr[i] = -1;
    for (int i = 0; i <= nf; i++) {
        int e = gens[i] ? find(gens[i]) : -1;
        if (e < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int k = 0; k < (int)ent.size(); k++) {
                bool busy = k == anchor;
                for (int j = 0; j < i; j++) busy = busy || fr[j] == k;
                if (!busy && ent[k].used < oldest) oldest = ent[k].used, e = k;
            }
            if (e < 0) return cudaErrorUnknown;
            ent[e].gen = gens[i];
            ent[e].pair = 0;
            CK(encode(c, ent[e], frames[i], st.vw, st.vh));
        }
        fr[i] = e;
        ent[e].used = ++tick;
    }
    // the backward flow and error of each look-ahead pair (frame i from frame i + 1)
    for (int i = 0; i < nf; i++) {
        Entry &a = ent[fr[i]];
        if (a.pair == gens[i + 1] && gens[i + 1]) continue;
        const Entry &b = ent[fr[i + 1]];
        CK(flow(c, a, b, b, nullptr, a.BF));
        CK(rv_frame_occ(a.BF, a.X, b.X, H, W, a.BO, 4, 0, s, 2));
        a.pair = gens[i + 1];
    }
    CK(exec(st, fr, 1 + nf, out, c));
    anchor = fr[0];
    hp ^= 1;
    return cudaSuccess;
}

#undef KR

bool conv3(const Reader &rd, DevRes &r, const std::string &n, int cin, int cout, const std::vector<int> &rows, int cin_pad, int cout_pad,
           GOp *op, std::string *why, int ocol = 0, std::vector<uint16_t> *wacc = nullptr, std::vector<float> *bacc = nullptr,
           const std::vector<int> *cols = nullptr)
{
    const OnnxTensor *w = rd.tensor(n + ".weight"), *b = rd.tensor(n + ".bias");
    std::vector<float> wv, bv;
    if (!w || !b || !w->floats(&wv) || !b->floats(&bv) || w->dims != std::vector<int64_t>{cout, cin, 3, 3} || (int)bv.size() != cout)
        return refuse(why, "RVSR: " + n + " shape");
    std::vector<uint16_t> own;
    std::vector<float> ownb;
    std::vector<uint16_t> &t = wacc ? *wacc : own;
    std::vector<float> &bb = bacc ? *bacc : ownb;
    const int CO = wacc || cols ? cout_pad : cout;
    // the rows the weights fill (the GEMM pads them to cin_pad; NCHW stems need their 3 exactly)
    const int LC = wacc ? cin_pad : *std::max_element(rows.begin(), rows.end()) + 1;
    if (t.empty()) t.assign((size_t)9 * LC * CO, 0);
    if (bb.empty()) bb.assign(CO, 0.f);
    for (int o = 0; o < cout; o++) {
        const int col = cols ? (*cols)[o] : ocol + o;
        bb[col] = bv[o];
        for (int i = 0; i < cin; i++)
            for (int k = 0; k < 9; k++) t[((size_t)k * LC + rows[i]) * CO + col] = hb(wv[((size_t)o * cin + i) * 9 + k]);
    }
    if (!wacc) op->w = r.gup(t, bb, LC, cin_pad, CO, cout_pad);
    return true;
}

std::vector<int> ident(int n, int at = 0)
{
    std::vector<int> v(n);
    for (int i = 0; i < n; i++) v[i] = at + i;
    return v;
}

std::unique_ptr<VidNet> RvsrLr::build(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    const OnnxTensor *cfg = rd.tensor("rvsr._config");
    if (!cfg) return refuse(why, "not an RVSR graph"), nullptr;
    // [version, look-ahead, hidden, look-ahead channels, alignment (0 flow, 1 dcn), dcn groups, dcn max residue, scale,
    //  memory (1 lr), gate kernel, flow base channels, fb_cue]
    std::vector<float> cv;
    if (!cfg->floats(&cv) || cv.size() < 12 || std::lround(cv[0]) != 1) return refuse(why, "RVSR: unsupported export version"), nullptr;
    const int k = (int)std::lround(cv[1]);
    if (k < 0 || k > kRecMaxAhead) return refuse(why, "RVSR: look-ahead 0-4"), nullptr;
    if (std::lround(cv[2]) != CH || (k && std::lround(cv[3]) != CB)) return refuse(why, "RVSR: hidden 64, look-ahead channels 32 only"), nullptr;
    if (std::lround(cv[8]) != 1) return refuse(why, "RVSR: only memory 'lr'"), nullptr;
    if (std::lround(cv[9]) != 3 || std::lround(cv[10]) != 32) return refuse(why, "RVSR: gates 3x3 and flow base 32 only"), nullptr;
    if (std::lround(cv[11]) != 0) return refuse(why, "RVSR: fb_cue is not supported"), nullptr;
    const bool dcn = std::lround(cv[4]) == 1;
    if (dcn && std::lround(cv[5]) != 8) return refuse(why, "RVSR: 8 dcn groups only"), nullptr;
    if (w % 32 || h % 32 || w < 64 || h < 64) return refuse(why, "RVSR: the frame size must be a multiple of 32"), nullptr;

    std::unique_ptr<RvsrLr> f(new RvsrLr);
    f->W = w, f->H = h, f->K = k, f->dcn = dcn, f->maxres = cv[6];
    {
        // the backbone: its own native model, from the same file: FlashRelay tiny from its named weights, other
        // families from the backbone's SISR graph (x_t -> y_t) next to the temporal stub (input -> output)
        OnnxGraph bg = g;
        bg.nodes.clear();
        for (const OnnxNode &n : g.nodes)
            if (std::find(n.in.begin(), n.in.end(), std::string("input")) == n.in.end()) bg.nodes.push_back(n);
        bg.inputs.erase(std::remove(bg.inputs.begin(), bg.inputs.end(), std::string("input")), bg.inputs.end());
        bg.outputs.erase(std::remove(bg.outputs.begin(), bg.outputs.end(), std::string("output")), bg.outputs.end());
        std::string bwhy;
        f->bb = RecBackbone::create(bg, w, h, s, &bwhy);
        if (!f->bb) return refuse(why, "RVSR backbone: " + bwhy), nullptr;
    }
    RecBackbone &bb = *f->bb;
    const int C = f->C = bb.channels(), FS = f->FS = bb.feat_stride();
    if (bb.trunk_stride() != 2 || bb.scale() != std::lround(cv[7])) return refuse(why, "RVSR: the backbone's trunk stride must be 2"), nullptr;
    if (C % 16 || FS < C) return refuse(why, "RVSR: backbone feature width"), nullptr;
    f->Cd = C / 4;
    f->GO = (f->Cd + 15) / 16 * 16;
    f->GS = f->GO + CH;
    f->FINS = CB + C + 4 * CH;
    DevRes &r = f->res;
    const std::string P = "rvsr.";
    // the flow net
    const char *encs[6] = {"flow_net.enc1.0", "flow_net.enc1.2", "flow_net.enc2.0", "flow_net.enc2.2", "flow_net.enc3.0", "flow_net.enc3.2"};
    const int ecin[6] = {3, 32, 32, 64, 64, 96}, ecout[6] = {32, 32, 64, 64, 96, 96};
    for (int i = 0; i < 6; i++)
        if (!conv3(rd, r, P + encs[i], ecin[i], ecout[i], ident(ecin[i]), (ecin[i] + 15) / 16 * 16, ecout[i], &f->enc[i], why)) return nullptr;
    struct Dec { const char *name; int cin, ch, cin_pad; GOp *ops; } decs[3] = {
        {"flow_net.dec3", 192, 96, CS3, f->dec3}, {"flow_net.dec2", 130, 64, CS2, f->dec2}, {"flow_net.dec1", 66, 32, CS1, f->dec1}};
    for (auto &d : decs) {
        const std::string n = P + d.name;
        if (!conv3(rd, r, n + ".0", d.cin, d.ch, ident(d.cin), d.cin_pad, d.ch, &d.ops[0], why) ||
            !conv3(rd, r, n + ".2", d.ch, d.ch, ident(d.ch), d.ch, d.ch, &d.ops[1], why) ||
            !conv3(rd, r, n + ".4", d.ch, 2, ident(d.ch), d.ch, 16, &d.ops[2], why))
            return nullptr;
    }
    // the memory path: Q rows for reset_gate (from QE): emb 0-63, error 66-68, h_al 80-143
    if (!conv3(rd, r, P + "lr_embed.0", 3, CH, ident(3), 16, CH, &f->lr_e[0], why) ||
        !conv3(rd, r, P + "lr_embed.2", CH, CH, ident(CH), CH, CH, &f->lr_e[1], why))
        return nullptr;
    {
        std::vector<int> rows = ident(CH);
        for (int i = 0; i < 3; i++) rows.push_back(QO - QE + 2 + i);
        for (int i = 0; i < CH; i++) rows.push_back(QA - QE + i);
        if (!conv3(rd, r, P + "reset_gate", 2 * CH + 3, CH, rows, 144, CH, &f->rgate, why)) return nullptr;
    }
    if (dcn) {
        // the offset net's outputs tap-major for rl_dcn: [tap k][dy x 8 groups | dx x 8 | mask x 8]
        std::vector<int> cols(216);
        for (int o = 0; o < 216; o++) {
            const int i = o < 144 ? o / 2 : o - 144, g = i / 9, k = i % 9;
            cols[o] = 24 * k + (o < 144 ? 8 * (o % 2) : 16) + g;
        }
        if (!conv3(rd, r, P + "dcn_offset.0", 2 * CH + 2, CH, ident(2 * CH + 2), 144, CH, &f->off[0], why) ||
            !conv3(rd, r, P + "dcn_offset.2", CH, CH, ident(CH), CH, CH, &f->off[1], why) ||
            !conv3(rd, r, P + "dcn_offset.4", CH, 216, ident(CH), CH, 224, &f->off[2], why, 0, nullptr, nullptr, &cols))
            return nullptr;
        const OnnxTensor *dw = rd.tensor(P + "dcn_weight"), *db = rd.tensor(P + "dcn_bias");
        std::vector<float> wv, bv;
        if (!dw || !db || !dw->floats(&wv) || !db->floats(&bv) || dw->dims != std::vector<int64_t>{CH, CH, 3, 3} || bv.size() != (size_t)CH)
            return refuse(why, "RVSR: dcn weight shape"), nullptr;
        std::vector<uint16_t> t((size_t)9 * CH * CH);
        for (int o = 0; o < CH; o++)
            for (int i = 0; i < CH; i++)
                for (int q = 0; q < 9; q++) t[((size_t)q * CH + i) * CH + o] = hb(wv[((size_t)o * CH + i) * 9 + q]);
        f->dcn_w = r.alloc(t.size() * 2, AllocationKind::Weight);
        if (f->dcn_w) cudaMemcpy(f->dcn_w, t.data(), t.size() * 2, cudaMemcpyHostToDevice);
        f->dcn_b = r.dfl(bv, CH);
    }
    // fusion: fuse_in over FIN + CB = [feat C | unshuffled hr 4 CH]; fuse_look over FIN = [look CB | feat C]
    if (!conv3(rd, r, P + "fuse_in", C + 4 * CH, C, ident(C + 4 * CH), C + 4 * CH, C, &f->fin, why)) return nullptr;
    {
        // state_cand and update_gate as one conv: [cand | z]
        std::vector<int> rows = ident(f->Cd);
        for (int i = 0; i < CH; i++) rows.push_back(f->GO + i);
        std::vector<uint16_t> t;
        std::vector<float> b;
        if (!conv3(rd, r, P + "state_cand", f->Cd + CH, CH, rows, f->GS, 2 * CH, nullptr, why, 0, &t, &b) ||
            !conv3(rd, r, P + "update_gate", f->Cd + CH, CH, rows, f->GS, 2 * CH, nullptr, why, CH, &t, &b))
            return nullptr;
        f->gru.w = r.gup(t, b, f->GS, f->GS, 2 * CH, 2 * CH);
    }
    if (k) {
        if (!conv3(rd, r, P + "look_embed.0", 3, CB, ident(3), 16, CB, &f->look_e[0], why) ||
            !conv3(rd, r, P + "look_embed.2", CB, CB, ident(CB), CB, CB, &f->look_e[1], why))
            return nullptr;
        std::vector<int> rows = ident(CB);
        for (int i = 0; i < 3; i++) rows.push_back(CB + i);
        for (int i = 0; i < CB; i++) rows.push_back(48 + i);
        if (!conv3(rd, r, P + "look_reset", 2 * CB + 3, CB, rows, 80, CB, &f->lreset, why) ||
            !conv3(rd, r, P + "look_gate", 2 * CB + 3, CB, rows, 80, CB, &f->lgate, why))
            return nullptr;
        std::vector<uint16_t> t;
        std::vector<float> b;
        if (!conv3(rd, r, P + "look_cand", 2 * CB, CB, ident(2 * CB), 2 * CB, 2 * CB, nullptr, why, 0, &t, &b) ||
            !conv3(rd, r, P + "look_update", 2 * CB, CB, ident(2 * CB), 2 * CB, 2 * CB, nullptr, why, CB, &t, &b))
            return nullptr;
        f->lgru.w = r.gup(t, b, 2 * CB, 2 * CB, 2 * CB, 2 * CB);
        std::vector<int> fr = ident(C, CB);
        for (int i = 0; i < CB; i++) fr.push_back(i);
        if (!conv3(rd, r, P + "fuse_look", C + CB, C, fr, (CB + C + 15) / 16 * 16, C, &f->flook, why)) return nullptr;
    }
    if (r.failed) return refuse(why, "weight upload failed"), nullptr;

    // buffers
    const size_t M = (size_t)w * h, M1 = M / 4, M2 = M / 16, M3 = M / 64;
    auto B = [&](size_t n, int ch) { return r.alloc(n * ch * 2); };
    auto Fl = [&](size_t n) { return (float *)r.alloc(n * 8); };
    f->ent.resize(k + 2);  // the anchor, the frame and its look-ahead (each step encodes one new frame)
    for (auto &e : f->ent) {
        e.X = B(M, 3);
        e.P1 = B(M1, 32);
        e.P2 = B(M2, 64);
        e.P3 = B(M3, 96);
        if (k) e.LE = B(M1, CB), e.BO = B(M1, 4), e.BF = Fl(M1);
    }
    f->C1 = B(M1, CS1); f->C2 = B(M2, CS2); f->C3 = B(M3, CS3);
    f->E1a = B(M1, 32); f->E2a = B(M2, 64); f->E3a = B(M3, 96);
    f->D3a = B(M3, 96); f->D3b = B(M3, 96); f->D3 = B(M3, 16);
    f->D2a = B(M2, 64); f->D2b = B(M2, 64); f->D2 = B(M2, 16);
    f->D1a = B(M1, 32); f->D1b = B(M1, 32); f->D1 = B(M1, 16);
    f->LEa = B(M1, 32);
    f->F3 = Fl(M3); f->U2 = Fl(M2); f->F2 = Fl(M2); f->U1 = Fl(M1); f->F1m = Fl(M1); f->FF = Fl(M);
    f->XN = B(M, 16); f->Q = B(M, QS); f->AA = B(M, 224); f->AB = B(M, 128);
    f->HS[0] = B(M, CH); f->HS[1] = B(M, CH);
    f->FIN = B(M1, f->FINS); f->TL = B(M1, C);
    f->LC = B(M1, 80); f->LG = B(M1, 64); f->LR = B(M1, 32); f->LGZ = B(M1, 64); f->LS[0] = B(M1, CB); f->LS[1] = B(M1, CB);
    f->flag = (int *)r.alloc(16);
    if (r.failed) return refuse(why, "out of GPU memory"), nullptr;
    // kernel picks and the split-K workspace
    RecStep st;
    st.vw = w, st.vh = h, st.cont = true;
    int fr[1 + kRecMaxAhead];
    for (int i = 0; i <= k; i++) fr[i] = i;
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    auto collect = [&]() -> bool {
        ops.clear();
        const Ctx c{s, &ops};
        if (f->encode(c, f->ent[0], nullptr, w, h) != cudaSuccess || f->flow(c, f->ent[0], f->ent[1], f->ent[1], nullptr, f->ent[0].BF) != cudaSuccess)
            return false;
        f->anchor = 1;
        const cudaError_t e = f->exec(st, fr, 1 + k, nullptr, c);
        f->anchor = -1;
        return e == cudaSuccess;
    };
    if (!collect()) return refuse(why, "RVSR: setup"), nullptr;
    f->ws_floats = gworkspace_max(ops);
    if (f->ws_floats && !(f->wsp = (float *)r.alloc(f->ws_floats * 4))) return refuse(why, "out of GPU memory"), nullptr;
    if (!collect() || !gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    char d[256];
    std::snprintf(d, sizeof(d), "RVSR %dx, memory at the frame size, %s alignment, look-ahead %d; backbone %s", bb.scale(),
                  dcn ? "deformable" : "flow", k, bb.rec_describe().c_str());
    f->what = d;
    return std::unique_ptr<VidNet>(f.release());
}

#undef CK

}  // namespace

std::unique_ptr<VidNet> build_rvsr_lr(const OnnxGraph &g, int w, int h, cudaStream_t s, std::string *why)
{
    std::unique_ptr<VidNet> n = RvsrLr::build(g, w, h, s, why);
    if (!n && why && why->rfind("not a", 0)) *why = "RVSR: " + *why;
    return n;
}

}  // namespace ajinative
