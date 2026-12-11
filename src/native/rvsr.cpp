// native/rvsr.cpp — see rvsr.h. The flow front end reuses TFDAT's encoder, flow decoder and warps
// (tfdat_kernels); the backbone is any native SISR family split for the wrapper (recbackbone.h).
#include "native/rvsr.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "native/gconv.h"
#include "native/img_kernels.h"
#include "native/netres.h"
#include "native/onnx_read.h"
#include "native/tfm.h"
#include "native/recbackbone.h"
#include "native/rvsr_kernels.h"
#include "native/tfdat_kernels.h"

namespace ajinative {
namespace {

using namespace onnxread;

class Rvsr : public RecNet {
public:
    static std::unique_ptr<RecNet> build(const OnnxGraph &g, int w, int h, int vw, int vh, cudaStream_t s, std::string *why);
    ~Rvsr() override
    {
        for (auto &gr : graph)
            if (gr) cudaGraphExecDestroy(gr);
        if (side) cudaStreamDestroy(side);
        if (ev_fork) cudaEventDestroy(ev_fork);
        if (ev_join) cudaEventDestroy(ev_join);
    }
    // A step is ~70 launches plus the backbone's: captured once per (parity, in, next, out, lookahead
    // state) as a CUDA graph and replayed (reset steps and AJI_NATIVE_PROFILE run directly).
    cudaError_t step(const void *in, const void *next, void *out, bool reset, cudaStream_t s) override
    {
        static const bool prof = std::getenv("AJI_NATIVE_PROFILE") != nullptr;
        const int cur = parity;
        parity ^= 1;
        const bool have = ready && ready_in == in;  // the previous step encoded this frame (and its flow)
        ready = next != nullptr;
        ready_in = next;
        if (prof || reset || started < 1) {
            started++;
            return exec(in, next, out, cur, reset, have, s, nullptr);
        }
        Captured &c = graph_key[cur];
        cudaGraphExec_t &gr = graph[cur];
        if (!gr || c.in != in || c.next != next || c.out != out || c.have != have) {
            if (gr) cudaGraphExecDestroy(gr);
            gr = nullptr;
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            if (e != cudaSuccess) return exec(in, next, out, cur, false, have, s, nullptr);
            const cudaError_t er = exec(in, next, out, cur, false, have, s, nullptr);
            e = cudaStreamEndCapture(s, &g);
            if (er != cudaSuccess || e != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                return er != cudaSuccess ? er : e;
            }
            e = cudaGraphInstantiate(&gr, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) {
                gr = nullptr;
                return exec(in, next, out, cur, false, have, s, nullptr);
            }
            c = {in, next, out, have};
        }
        return cudaGraphLaunch(gr, s);
    }
    int scale() const override { return bb->scale(); }
    std::string describe() const override { return what; }
    size_t device_bytes() const override { return res.bytes + bb->rec_device_bytes(); }

private:
    DevRes res;
    std::unique_ptr<RecBackbone> bb;
    // W x H the frame; the trunk (the backbone's features, the hidden state) at W / ST x H / ST
    int W = 0, H = 0, VW = 0, VH = 0, C = 0, FS = 0, CH = 0, ST = 1, HOS = 0;
    GOp enc[6], dec3[3], dec2[3], dec1[3];
    // the 1x1 gates over [features | hidden, occlusion], split by their two sources: the feature rows
    // (f) and the HO rows (h, with the bias)
    TMat *rf = nullptr, *rh = nullptr, *ff = nullptr, *fh = nullptr, *gd = nullptr, *gh = nullptr;
    static constexpr int CS1 = 80, CS2 = 144, CS3 = 192;
    void *X[2], *C1[2], *C2[2], *C3[2], *HS[2];
    void *E1a, *E2a, *E3a, *D3a, *D3b, *D3, *D2a, *D2b, *D2, *D1a, *D1b, *D1;
    float *F3, *U2, *F2, *U1, *F1, *wsp = nullptr, *wsp2 = nullptr;
    // HO: NHWC stride HOS, [0, CH) the warped (then reset) hidden state, [CH, CH + 3) the occlusion
    void *HO, *R0, *R, *T, *X0, *GT, *GZ;
    size_t ws_floats = 0;
    int parity = 0, started = 0;
    bool ready = false;
    const void *ready_in = nullptr;
    std::string what;
    struct Captured {
        const void *in, *next, *out;
        bool have;
    };
    cudaGraphExec_t graph[2] = {nullptr, nullptr};
    Captured graph_key[2] = {};
    // the next frame's encoder and flow run on side, beside this frame's backbone
    cudaStream_t side = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;

    // One step. have: X[cur], its pyramid and (unless reset) the flow to it are already there (the
    // previous step's lookahead). next: encode the next frame and its flow on the side stream.
    cudaError_t exec(const void *in, const void *next, void *out, int cur, bool reset, bool have, cudaStream_t s,
                     std::vector<std::pair<GOp *, GConvArgs>> *collect);
    // X[k] = in, its pyramid and (with flow) the flow from X[k ^ 1] to it, on stream s with workspace ws.
    cudaError_t front(const void *in, int k, bool flow, cudaStream_t s, float *ws, std::vector<std::pair<GOp *, GConvArgs>> *collect);
};

bool cv(const Reader &rd, const std::string &name, Conv *c, float slope, int cin, int cout, std::string *why)
{
    if (!rd.conv(name, c, why)) return false;
    if ((slope > 0) != c->lrelu || (slope > 0 && std::fabs(c->slope - slope) > 1e-6f) || (cin && c->cin != cin) || (cout && c->cout != cout))
        return refuse(why, name + ": unexpected shape or activation");
    return true;
}

// A 1x1 gate over [features (C) | the rest] as two matrices: the feature rows at [0, FS) and the
// others mapped by hmap into an HOS-row matrix carrying the bias; N columns (zero past cout).
bool split_gate(const Reader &rd, const std::string &name, int C, int FS, const std::vector<int> &hmap, int HOS, int N, DevRes &r,
                TMat **f, TMat **hm, int *cout, std::string *why)
{
    std::vector<int> map(C + hmap.size());
    for (int i = 0; i < C; i++) map[i] = i;
    for (size_t i = 0; i < hmap.size(); i++) map[C + i] = FS + hmap[i];
    std::vector<float> w, b;
    if (!conv1x1_matrix(rd, name, FS + HOS, &map, &w, &b, cout, why)) return false;
    if (*cout > N || b.size() != (size_t)*cout) return refuse(why, name + ": shape");
    std::vector<float> wf((size_t)FS * N, 0.f), wh((size_t)HOS * N, 0.f), bh(N, 0.f);
    for (int k = 0; k < FS + HOS; k++)
        for (int o = 0; o < *cout; o++) (k < FS ? wf[(size_t)k * N + o] : wh[(size_t)(k - FS) * N + o]) = w[(size_t)k * *cout + o];
    for (int o = 0; o < *cout; o++) bh[o] = b[o];
    *f = r.mat(wf, nullptr, FS, N);
    *hm = r.mat(wh, &bh, HOS, N);
    return true;
}

std::unique_ptr<RecNet> Rvsr::build(const OnnxGraph &g, int w, int h, int vw, int vh, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    rd.any_slope = true;
    if (!rd.node("/flow_net/dec3/dec3.0/Conv") || !rd.node("/reset_gate/Conv") || !rd.node("/update_gate/Conv"))
        return refuse(why, "not a recurrent graph"), nullptr;
    if (w % 32 || h % 32 || w < 64 || h < 64) return refuse(why, "the recurrent model needs a frame size that is a multiple of 32"), nullptr;
    std::unique_ptr<Rvsr> f(new Rvsr);
    f->W = w;
    f->H = h;
    Conv c;
    auto G = [&](GOp &op, const Conv &cc, int cin_pad, int cout_pad) {
        op.w = f->res.gup(conv_taps(cc, nullptr), cc.b, cc.cin, cin_pad, cc.cout, cout_pad);
    };
    const char *encs[6] = {"/enc1/enc1.0", "/enc1/enc1.2", "/enc2/enc2.0", "/enc2/enc2.2", "/enc3/enc3.0", "/enc3/enc3.2"};
    const int ecin[6] = {3, 32, 32, 64, 64, 96}, ecout[6] = {32, 32, 64, 64, 96, 96};
    for (int i = 0; i < 6; i++) {
        if (!cv(rd, std::string(encs[i]) + "/Conv", &c, 0.2f, ecin[i], ecout[i], why)) return nullptr;
        if (c.stride != (i % 2 ? 1 : 2)) return refuse(why, std::string(encs[i]) + ": stride"), nullptr;
        G(f->enc[i], c, pad16(ecin[i]), ecout[i]);
    }
    struct Dec { const char *name; int cin, ch, cin_pad; GOp *ops; } decs[3] = {
        {"/flow_net/dec3/dec3", 192, 96, CS3, f->dec3}, {"/flow_net/dec2/dec2", 130, 64, CS2, f->dec2}, {"/flow_net/dec1/dec1", 66, 32, CS1, f->dec1}};
    for (auto &d : decs) {
        const std::string n = d.name;
        if (!cv(rd, n + ".0/Conv", &c, 0.2f, d.cin, d.ch, why)) return nullptr;
        G(d.ops[0], c, d.cin_pad, d.ch);
        if (!cv(rd, n + ".2/Conv", &c, 0.2f, d.ch, d.ch, why)) return nullptr;
        G(d.ops[1], c, d.ch, d.ch);
        if (!cv(rd, n + ".4/Conv", &c, 0, d.ch, 2, why)) return nullptr;
        G(d.ops[2], c, d.ch, 16);
    }
    // the backbone: the step's x_t -> y_t without the fusion, as its own SISR graph
    {
        OnnxGraph sisr;
        if (!recurrent_backbone_graph(g, &sisr, why)) return nullptr;
        std::string bwhy;
        f->bb = RecBackbone::create(sisr, w, h, s, &bwhy);
        if (!f->bb) return refuse(why, "recurrent backbone: " + bwhy), nullptr;
    }
    RecBackbone &bb = *f->bb;
    const int C = f->C = bb.channels(), FS = f->FS = bb.feat_stride(), ST = f->ST = bb.trunk_stride();
    if (ST != 1 && ST != 2) return refuse(why, "recurrent backbone trunk stride"), nullptr;
    if (FS % 16) return refuse(why, "recurrent backbone feature stride"), nullptr;
    f->VW = ST == 2 ? (std::min(vw, w) + 1) / 2 : std::min(vw, w);
    f->VH = ST == 2 ? (std::min(vh, h) + 1) / 2 : std::min(vh, h);
    {
        const OnnxNode *n = rd.node("/reset_gate/Conv");
        std::vector<float> v;
        std::vector<int64_t> d;
        if (!tensor_floats(rd, n, 1, &v, &d) || d.size() != 4) return refuse(why, "reset_gate"), nullptr;
        f->CH = (int)d[0];
        if (f->CH % 8 || f->CH > 64 || d[1] != C + 3 + f->CH) return refuse(why, "reset_gate shape"), nullptr;
    }
    const int CH = f->CH, HOS = f->HOS = pad16(CH + 3);
    // reset_gate reads [features, occlusion, warped hidden]; fuse_in, state_cand and update_gate
    // [features, reset hidden] (the deep features for the last two)
    std::vector<int> occ_h(3 + CH), hid(CH);
    for (int i = 0; i < 3; i++) occ_h[i] = CH + i;
    for (int i = 0; i < CH; i++) occ_h[3 + i] = hid[i] = i;
    int co = 0;
    if (!split_gate(rd, "/reset_gate/Conv", C, FS, occ_h, HOS, CH, f->res, &f->rf, &f->rh, &co, why) || co != CH) return nullptr;
    if (!split_gate(rd, "/fuse_in/Conv", C, FS, hid, HOS, FS, f->res, &f->ff, &f->fh, &co, why) || co != C) return nullptr;
    {
        // state_cand and update_gate as one 2 CH matrix: candidate, then update
        std::vector<float> wm, bm, wz, bz;
        std::vector<int> map(C + CH);
        for (int i = 0; i < C; i++) map[i] = i;
        for (int i = 0; i < CH; i++) map[C + i] = FS + i;
        if (!conv1x1_matrix(rd, "/state_cand/Conv", FS + HOS, &map, &wm, &bm, &co, why) || co != CH || bm.size() != (size_t)CH ||
            !conv1x1_matrix(rd, "/update_gate/Conv", FS + HOS, &map, &wz, &bz, &co, why) || co != CH || bz.size() != (size_t)CH)
            return refuse(why, "state_cand / update_gate"), nullptr;
        std::vector<float> wd((size_t)FS * 2 * CH), wh((size_t)HOS * 2 * CH), bg(2 * CH);
        for (int k = 0; k < FS + HOS; k++)
            for (int o = 0; o < CH; o++) {
                float *row = k < FS ? &wd[(size_t)k * 2 * CH] : &wh[(size_t)(k - FS) * 2 * CH];
                row[o] = wm[(size_t)k * CH + o];
                row[CH + o] = wz[(size_t)k * CH + o];
            }
        for (int o = 0; o < CH; o++) bg[o] = bm[o], bg[CH + o] = bz[o];
        f->gd = f->res.mat(wd, nullptr, FS, 2 * CH);
        f->gh = f->res.mat(wh, &bg, HOS, 2 * CH);
    }
    if (f->res.failed) return refuse(why, "weight upload failed"), nullptr;

    // buffers (all persistent)
    const size_t M1 = (size_t)(w / 2) * (h / 2), M2 = M1 / 4, M3 = M2 / 4, MT = (size_t)(w / ST) * (h / ST);
    DevRes &r = f->res;
    auto B = [&](size_t n, int ch) { return r.alloc(n * ch * 2); };
    auto Fl = [&](size_t n) { return (float *)r.alloc(n * 8); };
    for (int k = 0; k < 2; k++) {
        f->X[k] = B((size_t)w * h, 3);
        f->C1[k] = B(M1, CS1);
        f->C2[k] = B(M2, CS2);
        f->C3[k] = B(M3, CS3);
        f->HS[k] = B(MT, CH);
    }
    f->E1a = B(M1, 32); f->E2a = B(M2, 64); f->E3a = B(M3, 96);
    f->D3a = B(M3, 96); f->D3b = B(M3, 96); f->D3 = B(M3, 16);
    f->D2a = B(M2, 64); f->D2b = B(M2, 64); f->D2 = B(M2, 16);
    f->D1a = B(M1, 32); f->D1b = B(M1, 32); f->D1 = B(M1, 16);
    f->F3 = Fl(M3); f->U2 = Fl(M2); f->F2 = Fl(M2); f->U1 = Fl(M1); f->F1 = Fl(M1);
    f->HO = B(MT, HOS); f->R0 = B(MT, CH); f->R = B(MT, CH); f->T = B(MT, FS); f->X0 = B(MT, FS);
    f->GT = B(MT, 2 * CH); f->GZ = B(MT, 2 * CH);
    if (r.failed) return refuse(why, "out of GPU memory"), nullptr;
    if (cudaStreamCreateWithFlags(&f->side, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&f->ev_fork, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&f->ev_join, cudaEventDisableTiming) != cudaSuccess)
        return refuse(why, "CUDA stream setup failed"), nullptr;
    // kernel picks and the split-K workspace, from the front end's gconvs
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    f->exec(nullptr, nullptr, nullptr, 0, false, false, s, &ops);
    f->ws_floats = gworkspace_max(ops);
    if (f->ws_floats && (!(f->wsp = (float *)r.alloc(f->ws_floats * 4)) || !(f->wsp2 = (float *)r.alloc(f->ws_floats * 4))))
        return refuse(why, "out of GPU memory"), nullptr;
    ops.clear();
    f->exec(nullptr, nullptr, nullptr, 0, false, false, s, &ops);
    if (!gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess || cudaGetLastError() != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    f->what = "recurrent " + std::to_string(bb.scale()) + "x, hidden " + std::to_string(CH) + " at trunk stride " + std::to_string(ST) +
              ", backbone " + bb.rec_describe();
    return std::unique_ptr<RecNet>(f.release());
}

cudaError_t Rvsr::exec(const void *in, const void *next, void *out, int cur, bool reset, bool have, cudaStream_t s,
                       std::vector<std::pair<GOp *, GConvArgs>> *collect)
{
    const int prev = cur ^ 1;
    const int wt = W / ST, ht = H / ST, MT = wt * ht;
    StepProf pr(s, !collect);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define K(x) do { if (!collect) CK(x); } while (0)
    auto gemm = [&](const TMat &m, const void *a, int sa, void *o, int so, const void *add1, int s1, const void *add2 = nullptr,
                    int s2 = 0) -> cudaError_t {
        TGemm g;
        g.a = a; g.sa = sa; g.M = MT; g.out = o; g.so = so;
        if (add1) { g.add1 = add1; g.s1 = s1; }
        if (add2) { g.add2 = add2; g.s2 = s2; }
        return tgemm(m, g, s);
    };

    if (!have) CK(front(in, cur, !reset, s, wsp, collect));
    if (collect) {
        // the lookahead's front end, for its kernel picks
        CK(front(next, cur ^ 1, true, side, wsp2, collect));
        return cudaSuccess;
    }
    if (!reset) {
        CK(rv_frame_occ(F1, X[cur], X[prev], H, W, HO, HOS, CH, s, ST));
        CK(rv_warp_h(F1, HS[prev], CH, CH, ht, wt, VH, VW, HO, HOS, 0, s, ST));
        pr.mark(P_WARP);
    } else {
        // a new shot: no hidden state (the reset gate then has nothing to gate)
        CK(cudaMemsetAsync(HO, 0, (size_t)MT * HOS * 2, s));
    }
    // lookahead: the next frame's encoder and flow (they don't depend on the hidden state) beside the
    // backbone; it reads X[cur] and this frame's pyramid, and overwrites the previous frame's buffers
    // and the flow, which this frame is done with
    if (next) {
        CK(cudaEventRecord(ev_fork, s));
        CK(cudaStreamWaitEvent(side, ev_fork, 0));
        CK(front(next, cur ^ 1, true, side, wsp2, nullptr));
        CK(cudaEventRecord(ev_join, side));
    }
    // shallow features; the reset gate; the fusion into the features in place (through X0)
    CK(bb->rec_shallow(X[cur], s));
    void *feat = bb->feat();
    CK(gemm(*rh, HO, HOS, R0, CH, nullptr, 0));
    CK(gemm(*rf, feat, FS, R, CH, R0, CH));
    CK(rv_reset(R, CH, HO, HOS, 0, CH, MT, s));
    CK(gemm(*fh, HO, HOS, T, FS, nullptr, 0));
    CK(cudaMemcpyAsync(X0, feat, (size_t)MT * FS * 2, cudaMemcpyDeviceToDevice, s));
    CK(gemm(*ff, X0, FS, feat, FS, T, FS, X0, FS));
    pr.mark(P_ALIGN);
    CK(bb->rec_body(s));
    // the state update from the deep features, before the tail (whose buffers may reuse theirs)
    CK(gemm(*gh, HO, HOS, GT, 2 * CH, nullptr, 0));
    CK(gemm(*gd, bb->deep(), FS, GZ, 2 * CH, GT, 2 * CH));
    CK(rv_gru(GZ, HO, HOS, 0, HS[cur], CH, ht, wt, VH, VW, s));
    pr.mark(P_FUSE);
    CK(bb->rec_tail(out, s));
    pr.mark(P_UP);
    if (next) CK(cudaStreamWaitEvent(s, ev_join, 0));
#undef K
#undef CK
    char label[48];
    snprintf(label, sizeof(label), "rvsr %dx%d", W, H);
    pr.report(label);
    return cudaSuccess;
}

cudaError_t Rvsr::front(const void *in, int k, bool flow, cudaStream_t s, float *ws, std::vector<std::pair<GOp *, GConvArgs>> *collect)
{
    const int prev = k ^ 1;
    const int w1 = W / 2, h1 = H / 2, w2 = W / 4, h2 = H / 4, w3 = W / 8, h3 = H / 8, M1 = w1 * h1, M2 = w2 * h2, M3 = w3 * h3;
    const size_t plane = (size_t)W * H;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define K(x) do { if (!collect) CK(x); } while (0)
    auto Gc = [&](GOp &op, GConvArgs a) -> cudaError_t {
        a.ws = ws;
        a.ws_floats = ws_floats;
        if (collect) {
            collect->push_back({&op, a});
            return cudaSuccess;
        }
        return glaunch(*op.w, a, op.variant, s);
    };
    auto act = [](GConvArgs a) {
        a.act = GAct::LRelu;
        a.slope = 0.2f;
        return a;
    };
    auto s2 = [](GConvArgs a) {
        a.stride = 2;
        return a;
    };
    auto off = [](void *p, int halfs) { return (void *)((uint16_t *)p + halfs); };
    auto dec = [&](GOp *ops, const void *cin, int cs, void *a, void *b, void *d, int ch, int hh, int ww) -> cudaError_t {
        CK(Gc(ops[0], act(ga(cin, cs, hh, ww, a, ch, hh, ww))));
        CK(Gc(ops[1], act(ga(a, ch, hh, ww, b, ch, hh, ww))));
        CK(Gc(ops[2], ga(b, ch, hh, ww, d, 16, hh, ww)));
        return cudaSuccess;
    };
    K(cudaMemcpyAsync(X[k], in, plane * 3 * 2, cudaMemcpyDeviceToDevice, s));
    // the frame's pyramid, into the tgt slices of the flow concat buffers (the next frame's anchor)
    GConvArgs a = s2(act(ga(X[k], (int)plane, H, W, E1a, 32, h1, w1)));
    a.nchw = true;
    CK(Gc(enc[0], a));
    CK(Gc(enc[1], act(ga(E1a, 32, h1, w1, off(C1[k], 32), CS1, h1, w1))));
    CK(Gc(enc[2], s2(act(ga(off(C1[k], 32), CS1, h1, w1, E2a, 64, h2, w2)))));
    CK(Gc(enc[3], act(ga(E2a, 64, h2, w2, off(C2[k], 64), CS2, h2, w2))));
    CK(Gc(enc[4], s2(act(ga(off(C2[k], 64), CS2, h2, w2, E3a, 96, h3, w3)))));
    CK(Gc(enc[5], act(ga(E3a, 96, h3, w3, off(C3[k], 96), CS3, h3, w3))));
    if (!flow) return cudaSuccess;
    // flow from the anchor (the previous frame) to this frame, coarse to fine
    K(cudaMemcpy2DAsync(C3[k], CS3 * 2, off(C3[prev], 96), CS3 * 2, 96 * 2, M3, cudaMemcpyDeviceToDevice, s));
    CK(dec(dec3, C3[k], CS3, D3a, D3b, D3, 96, h3, w3));
    K(tf_flow_add(nullptr, D3, 16, F3, M3, s));
    K(tf_up_warp(F3, h3, w3, off(C2[prev], 64), CS2, 64, C2[k], CS2, 128, U2, s));
    CK(dec(dec2, C2[k], CS2, D2a, D2b, D2, 64, h2, w2));
    K(tf_flow_add(U2, D2, 16, F2, M2, s));
    K(tf_up_warp(F2, h2, w2, off(C1[prev], 32), CS1, 32, C1[k], CS1, 64, U1, s));
    CK(dec(dec1, C1[k], CS1, D1a, D1b, D1, 32, h1, w1));
    K(tf_flow_add(U1, D1, 16, F1, M1, s));
#undef K
#undef CK
    return cudaSuccess;
}

}  // namespace

std::unique_ptr<RecNet> RecNet::create(const OnnxGraph &g, int w, int h, int vw, int vh, cudaStream_t s, std::string *why)
{
    return Rvsr::build(g, w, h, vw, vh, s, why);
}

}  // namespace ajinative
