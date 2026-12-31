// native/rife.cpp — see rife.h.
#include "native/rife.h"
#include "native/temporal_workspace.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "native/gconv.h"
#include "native/gconv_workspace.h"
#include "native/onnx_graph.h"
#include "native/pack.h"
#include "native/onnx_read.h"
#include "native/rife_kernels.h"
#include "native/rife_plan.h"

namespace ajinative {

namespace {

using namespace onnxread;

struct Step {
    enum Kind { GCONV, ROW_PHASES, GATHER, MERGE, FINAL } kind;
    RifeBlockOut mo;
    const void *mr = nullptr;
    GWeights *w = nullptr;
    GConvArgs a;
    int variant = 0;
    RowPhasePlan phase_plan;
    const GWeights *phase_weights[4] = {};
    RifeGather g;
};

}  // namespace

struct Rife::Impl {
    int W = 0, H = 0, F = 0, FP = 0, nb = 0;
    std::vector<int> scales;
    std::vector<GWeights *> weights;
    std::vector<void *> bufs;
    size_t bytes = 0;
    RifeFrame frame;
    std::vector<RifeBlockOut> outs;
    std::vector<Step> steps;
    std::string what;
    float *dt = nullptr;                  // the timestep, device
    // pinned host ring for the timestep copies: a pageable source makes cudaMemcpyAsync wait for the
    // stream, which serializes back-to-back calls; the ring keeps the source valid until the copy runs
    float *dt_host = nullptr;
    unsigned dt_slot = 0;
    static constexpr unsigned kDtSlots = 64;
    // the steps in parts: frame 0's encoder, frame 1's, then the blocks ([begin, end) each; no encoder:
    // empty parts); each replayed as a graph of its own for (graph_in, graph_out)
    size_t part[4] = {0, 0, 0, 0};
    cudaGraphExec_t graph[3] = {};
    const void *graph_in[3] = {};
    void *graph_out[3] = {};
    bool graph_ok = true;
    size_t fbytes = 0;                    // a frame's features
    // The two encoder passes write separate ping-pong buffers and run concurrently: frame 1 on s2,
    // joined with the caller's stream by events (no host sync).
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev_in = nullptr, ev_done = nullptr;

    cudaError_t enqueue(const void *in11, void *out3, cudaStream_t s, bool prof, size_t b, size_t e);
    cudaError_t ensure(int k, const void *in11, void *out3, cudaStream_t s);
    cudaError_t launch(int k, const void *in11, void *out3, cudaStream_t s);

    ~Impl()
    {
        if (ev_in) cudaEventDestroy(ev_in);
        if (ev_done) cudaEventDestroy(ev_done);
        if (s2) cudaStreamDestroy(s2);
        for (cudaGraphExec_t g : graph)
            if (g) cudaGraphExecDestroy(g);
        for (GWeights *w : weights) {
            grelease(*w);
            delete w;
        }
        for (void *b : bufs) cudaFree(b);
        if (dt_host) cudaFreeHost(dt_host);
    }
    void *alloc(size_t halfs)
    {
        void *p = nullptr;
        if (cudaMalloc(&p, halfs * 2) != cudaSuccess) return nullptr;
        cudaMemset(p, 0, halfs * 2);
        bufs.push_back(p);
        bytes += halfs * 2;
        return p;
    }
    GWeights *upload(const std::vector<uint16_t> &w, const std::vector<float> &b, int cin, int cin_pad, int cout, int cout_pad)
    {
        GWeights *g = new GWeights;
        if (gupload(*g, w.data(), b.data(), cin, cin_pad, cout, cout_pad) != cudaSuccess) {
            delete g;
            return nullptr;
        }
        weights.push_back(g);
        bytes += (size_t)9 * cin_pad * cout_pad * 2;
        return g;
    }
};

std::unique_ptr<Rife> Rife::create(const OnnxGraph &g, int W, int H, cudaStream_t s, std::string *why, size_t phase_workspace_limit)
{
    RifePlan plan;
    if (!rife_plan(g, W, H, &plan, why)) return nullptr;
    const bool ens = plan.ens;
    const std::vector<Conv> &enc = plan.enc;
    const int F = plan.F;

    std::unique_ptr<Rife> r(new Rife);
    r->d.reset(new Impl);
    Impl &d = *r->d;
    d.W = W;
    d.H = H;
    d.F = F;
    d.FP = F ? pad8(F) : 0;
    d.dt = (float *)d.alloc(2);
    if (!d.dt) return refuse(why, "out of GPU memory"), nullptr;
    if (cudaHostAlloc(&d.dt_host, Impl::kDtSlots * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        return refuse(why, "out of host memory"), nullptr;
    }
    if (cudaStreamCreateWithFlags(&d.s2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&d.ev_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&d.ev_done, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        return refuse(why, "out of GPU resources"), nullptr;
    }
    const size_t plane = (size_t)W * H;

    // ---- blocks: the shared scratch sizes (a block's input and conv buffers are only used inside
    // it; the block outputs and the frame features persist)
    size_t needX = 0, needT1 = 0, needA = 0;
    for (const RifeBlockPlan &bp : plan.blocks) {
        const size_t px = (size_t)(W / bp.s) * (H / bp.s);
        needX = std::max(needX, px * pad16(bp.c0a.cin));
        needT1 = std::max(needT1, px / 4 * pad16(bp.c0a.cout));
        needA = std::max(needA, px / 16 * pad16(bp.c0b.cout));
    }
    // Each pass gathers into X. conv0a is its last reader and writes separate T1.
    // Only then does conv0b write A, and residuals alternate disjoint A/B until
    // lastconv writes the persistent block output. The next gather starts on the same stream.
    // The optional feature heads finish writing separate feat[0/1] before the first gather.
    // Repeated/shifted frame IDs keep those and the input planes (move_frame copies features).
    // Scene cuts skip the blocks; neither entry point needs X/A/B from a previous pair.
    const auto workspace = ping_pong_layout(needX, needA);
    void *sX = d.alloc(workspace.size), *sT1 = d.alloc(needT1);
    if (!sX || !sT1) return refuse(why, "out of GPU memory"), nullptr;
    void *sA = sX, *sB = (uint16_t *)sX + workspace.second_offset;
    void *sR = ens ? d.alloc(plane * 16) : nullptr;  // ensemble: the reverse pass's block output
    if (ens && !sR) return refuse(why, "out of GPU memory"), nullptr;
    // ---- encoder steps (per frame)
    void *feat[2] = {nullptr, nullptr};
    if (F) {
        int maxc = 0;
        for (const Conv &c : enc) maxc = std::max(maxc, pad16(c.cout));
        // the encoder runs before any block: its ping-pong buffers live in the block input scratch; each
        // frame gets its own pair so the two encoder passes can run on two streams
        const size_t hbsz = plane / 4 * maxc;
        void *hb[4];
        if (needX >= 4 * hbsz) {
            for (int i = 0; i < 4; i++) hb[i] = (uint16_t *)sX + i * hbsz;
        } else {
            for (int i = 0; i < 4; i++) hb[i] = d.alloc(hbsz);
        }
        feat[0] = d.alloc(plane * d.FP);
        feat[1] = d.alloc(plane * d.FP);
        bool hb_ok = true;
        for (int i = 0; i < 4; i++) hb_ok = hb_ok && hb[i];
        if (!hb_ok || !feat[0] || !feat[1]) return refuse(why, "out of GPU memory"), nullptr;
        std::vector<GWeights *> ew;
        for (size_t i = 0; i + 1 < enc.size(); i++) {
            const Conv &c = enc[i];
            GWeights *w = d.upload(conv_taps(c, nullptr), c.b, c.cin, pad16(c.cin), c.cout, pad16(c.cout));
            if (!w) return refuse(why, "weight upload failed"), nullptr;
            ew.push_back(w);
        }
        d.fbytes = plane * d.FP * 2;
        // The encoder's last conv is a 2x2 phase scatter: the two row phases share the input halo, so
        // they are stacked in the output channels (py*2*FP + sx*FP + ch) and run as one stacked-phase
        // launch instead of two separate phase launches.
        GWeights *ph = nullptr;
        {
            const int cout = 4 * d.FP;
            std::vector<uint16_t> w2((size_t)9 * enc.back().cin * cout, 0);
            std::vector<float> b2(cout, 0.f);
            for (int py = 0; py < 2; py++) {
                std::vector<uint16_t> w;
                std::vector<float> b;
                phase_weights(enc.back(), 2, py, d.FP, &w, &b);
                const int cout1 = 2 * d.FP;
                for (size_t t = 0; t < 9; t++)
                    for (int i = 0; i < enc.back().cin; i++)
                        for (int o = 0; o < cout1; o++)
                            w2[(t * enc.back().cin + i) * cout + py * cout1 + o] = w[(t * enc.back().cin + i) * cout1 + o];
                for (int o = 0; o < cout1; o++) b2[py * cout1 + o] = b[o];
            }
            ph = d.upload(w2, b2, enc.back().cin, pad16(enc.back().cin), cout, cout);
            if (!ph) return refuse(why, "weight upload failed"), nullptr;
        }
        for (int k = 0; k < 2; k++) {
            d.part[k] = d.steps.size();
            void *cur = nullptr;
            int curc = 0;
            for (size_t i = 0; i + 1 < enc.size(); i++) {
                Step st{Step::GCONV};
                st.w = ew[i];
                GConvArgs &a = st.a;
                void *dst = hb[2 * k + (i % 2)];
                if (i == 0) {
                    a.src = nullptr;  // the frame plane, set at run
                    a.nchw = true;
                    a.stride = 2;
                    a.src_stride = (int)plane;
                    a.IH = H;
                    a.IW = W;
                    a.H = H / 2;
                    a.W = W / 2;
                } else {
                    a.src = cur;
                    a.src_stride = curc;
                    a.IH = H / 2;
                    a.IW = W / 2;
                    a.H = H / 2;
                    a.W = W / 2;
                }
                a.dst = dst;
                a.dst_stride = pad16(enc[i].cout);
                a.act = enc[i].lrelu ? GAct::LRelu : GAct::None;
                st.variant = k;  // frame index for the input pointer (patched at run); variant picked below
                d.steps.push_back(st);
                cur = dst;
                curc = pad16(enc[i].cout);
            }
            {
                Step st{Step::GCONV};
                st.w = ph;
                GConvArgs &a = st.a;
                a.src = cur;
                a.src_stride = curc;
                a.IH = H / 2;
                a.IW = W / 2;
                a.H = H / 2;
                a.W = W / 2;
                a.dst = feat[k];
                a.dst_stride = d.FP;
                a.R = 2;
                a.sy = 0;
                a.phase_stack = 2;
                d.steps.push_back(st);
            }
        }
    }
    d.part[2] = d.steps.size();
    if (!F) d.part[0] = d.part[1] = d.part[2];
    d.frame.W = W;
    d.frame.H = H;
    d.frame.feat[0] = feat[0];
    d.frame.feat[1] = feat[1];
    d.frame.F = F;
    d.frame.fstride = d.FP;

    const int nb = (int)plan.blocks.size();
    int prevK = 0;
    for (int b = 0; b < nb; b++) {
        const RifeBlockPlan &bp = plan.blocks[b];
        const std::string pre = "/block" + std::to_string(b) + "/";
        const Conv &c0a = bp.c0a, &c0b = bp.c0b, &last = bp.last;
        const std::vector<Conv> &res = bp.res;
        const std::vector<std::vector<float>> &beta = bp.beta;
        const int c = c0b.cout, K = bp.K, s = bp.s;
        const bool feeds = bp.feeds;
        d.scales.push_back(s);

        // buffers
        const int bw = W / s, bh = H / s, cinp = pad16(c0a.cin), KP = K <= 8 ? 8 : 16;
        if ((size_t)bw * bh * cinp > needX || (size_t)bw * bh / 4 * pad16(c0a.cout) > needT1 || (size_t)bw * bh / 16 * pad16(c) > needA)
            return refuse(why, "scratch sizing"), nullptr;
        void *X = sX, *T1 = sT1, *A = sA, *B = sB;
        void *O = d.alloc((size_t)bw * bh * KP);
        if (!O) return refuse(why, "out of GPU memory"), nullptr;
        RifeBlockOut bo;
        bo.b = O;
        bo.s = s;
        bo.kstride = KP;

        GWeights *w0a = nullptr, *w0b = nullptr, *wlast[4] = {};
        std::vector<GWeights *> wres;
        for (int pass = 0; pass < (ens ? 2 : 1); pass++) {
        void *Odst = pass ? sR : O;
        // gather
        Step ga{Step::GATHER};
        ga.g.nprev = b;
        for (int j = 0; j < b; j++) ga.g.prev[j] = d.outs[j];
        ga.g.feeds_feat = feeds;
        ga.g.K = prevK;
        ga.g.s = s;
        ga.g.dst = X;
        ga.g.dstride = cinp;
        ga.g.cin = c0a.cin;
        ga.g.rev = pass == 1;
        d.steps.push_back(ga);
        // conv0
        if (pass == 0) {
            w0a = d.upload(conv_taps(c0a, nullptr), c0a.b, c0a.cin, cinp, c0a.cout, pad16(c0a.cout));
            w0b = d.upload(conv_taps(c0b, nullptr), c0b.b, c0b.cin, pad16(c0b.cin), c, pad16(c));
            if (!w0a || !w0b) return refuse(why, "weight upload failed"), nullptr;
        }
        Step s0{Step::GCONV};
        s0.w = w0a;
        s0.a.src = X;
        s0.a.src_stride = cinp;
        s0.a.IH = bh;
        s0.a.IW = bw;
        s0.a.H = bh / 2;
        s0.a.W = bw / 2;
        s0.a.dst = T1;
        s0.a.dst_stride = pad16(c0a.cout);
        s0.a.act = GAct::LRelu;
        s0.a.stride = 2;
        d.steps.push_back(s0);
        Step s1{Step::GCONV};
        s1.w = w0b;
        s1.a.src = T1;
        s1.a.src_stride = pad16(c0a.cout);
        s1.a.IH = bh / 2;
        s1.a.IW = bw / 2;
        s1.a.H = bh / 4;
        s1.a.W = bw / 4;
        s1.a.dst = A;
        s1.a.dst_stride = pad16(c);
        s1.a.act = GAct::LRelu;
        s1.a.stride = 2;
        d.steps.push_back(s1);
        // residual convs: lrelu(conv * beta + x), beta folded into weights and bias
        void *cur = A, *oth = B;
        for (size_t k = 0; k < res.size(); k++) {
            if (pass == 0) {
                std::vector<float> bb(c);
                for (int o = 0; o < c; o++) bb[o] = res[k].b[o] * beta[k][o];
                wres.push_back(d.upload(conv_taps(res[k], &beta[k]), bb, c, pad16(c), c, pad16(c)));
                if (!wres.back()) return refuse(why, "weight upload failed"), nullptr;
            }
            GWeights *wr = wres[k];
            Step sr{Step::GCONV};
            sr.w = wr;
            sr.a.src = cur;
            sr.a.src_stride = pad16(c);
            sr.a.IH = bh / 4;
            sr.a.IW = bw / 4;
            sr.a.H = bh / 4;
            sr.a.W = bw / 4;
            sr.a.dst = oth;
            sr.a.dst_stride = pad16(c);
            sr.a.r1 = cur;
            sr.a.r1_stride = pad16(c);
            sr.a.c1 = 1.f;
            sr.a.act = GAct::LRelu;
            d.steps.push_back(sr);
            std::swap(cur, oth);
        }
        // lastconv (transposed) + depth-to-space as 4 row-phase convs
        for (int sy = 0; sy < 4; sy++) {
            if (pass == 0) {
                std::vector<uint16_t> w;
                std::vector<float> bias;
                phase_weights(last, 4, sy, KP, &w, &bias);
                wlast[sy] = d.upload(w, bias, c, pad16(c), 4 * KP, 4 * KP);
                if (!wlast[sy]) return refuse(why, "weight upload failed"), nullptr;
            }
            GWeights *wl = wlast[sy];
            Step sl{Step::GCONV};
            sl.w = wl;
            sl.a.src = cur;
            sl.a.src_stride = pad16(c);
            sl.a.IH = bh / 4;
            sl.a.IW = bw / 4;
            sl.a.H = bh / 4;
            sl.a.W = bw / 4;
            sl.a.dst = Odst;
            sl.a.dst_stride = KP;
            sl.a.R = 4;
            sl.a.sy = sy;
            d.steps.push_back(sl);
        }
        }
        if (ens) {
            Step mg{Step::MERGE};
            mg.mo = bo;
            mg.mr = sR;
            d.steps.push_back(mg);
        }
        d.outs.push_back(bo);
        prevK = K;
    }
    d.nb = nb;
    d.steps.push_back(Step{Step::FINAL});

    size_t wsf = 0;
    for (Step &st : d.steps)
        if (st.kind == Step::GCONV) wsf = std::max(wsf, gworkspace(*st.w, st.a));
    if (wsf) {
        float *ws = (float *)d.alloc(wsf * 2);  // alloc counts halfs
        if (!ws) return refuse(why, "out of GPU memory"), nullptr;
        for (Step &st : d.steps)
            if (st.kind == Step::GCONV) {
                st.a.ws = ws;
                st.a.ws_floats = wsf;
            }
    }
    for (Step &st : d.steps)
        if (st.kind == Step::GATHER && !rife_gather_supported(d.frame, st.g))
            return refuse(why, "no gather kernel for this feature layout"), nullptr;
    // check every conv and set its tile variant
    for (Step &st : d.steps) {
        if (st.kind != Step::GCONV) continue;
        std::string w;
        if (!gsupported(*st.w, st.a, &w)) return refuse(why, "kernel: " + w), nullptr;
        const int v = gvariant_for(*st.w, st.a);
        if (!st.a.nchw) st.variant = v;
        else st.a.sy = st.variant, st.variant = v;  // remember the frame index in sy (unused for NHWC output)
    }
    // The four consecutive lastconv steps were constructed together from one tensor. They
    // read the same completed input (including its halo) and scatter to rows 4*y + sy.
    int batched = 0;
    for (size_t i = d.part[2]; i + 3 < d.steps.size(); ++i) {
        Step &st = d.steps[i];
        if (st.kind != Step::GCONV || st.a.R != 4 || st.a.sy != 0) continue;
        const auto plan = gplan_row_phases(*st.w, st.a, st.variant, phase_workspace_limit);
        if (plan.batch == 1) continue;
        st.kind = Step::ROW_PHASES;
        st.phase_plan = plan;
        for (int sy = 0; sy < 4; ++sy) st.phase_weights[sy] = d.steps[i + sy].w;
        d.steps.erase(d.steps.begin() + i + 1, d.steps.begin() + i + 4);
        ++batched;
    }
    d.part[3] = d.steps.size();
    if (cudaStreamSynchronize(s) != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;

    char buf[160];
    std::string sc;
    for (size_t i = 0; i < d.scales.size(); i++) sc += (i ? "/" : "") + std::to_string(d.scales[i]);
    snprintf(buf, sizeof(buf), "%d blocks, scales %s, %d feature channels%s", nb, sc.c_str(), F, ens ? ", ensemble" : "");
    d.what = buf;
    if (batched) d.what += ", row-phase groups " + std::to_string(batched);
    return r;
}

Rife::~Rife() = default;

cudaError_t Rife::Impl::enqueue(const void *in11, void *out3, cudaStream_t s, bool prof, size_t b, size_t e)
{
    Impl &d = *this;
    std::vector<cudaEvent_t> ev;
    if (prof) {
        ev.resize(e - b + 1);
        for (auto &e : ev) cudaEventCreate(&e);
        cudaEventRecord(ev[0], s);
    }
    size_t si = 0;
    const size_t plane = (size_t)d.W * d.H;
    RifeFrame fr = d.frame;
    fr.in11 = in11;
    for (size_t i = b; i < e; i++) {
        Step &st = d.steps[i];
        cudaError_t e = cudaSuccess;
        switch (st.kind) {
        case Step::GCONV: {
            if (st.a.nchw) {
                GConvArgs a = st.a;
                a.src = (const uint16_t *)in11 + (size_t)st.a.sy * 3 * plane;
                a.sy = 0;
                e = glaunch(*st.w, a, st.variant, s);
            } else {
                e = glaunch(*st.w, st.a, st.variant, s);
            }
            break;
        }
        case Step::ROW_PHASES:
            e = glaunch_row_phases(st.phase_weights, st.a, st.phase_plan, s);
            break;
        case Step::GATHER: {
            RifeGather g = st.g;
            g.t = d.dt;
            e = rife_gather(fr, g, s);
            break;
        }
        case Step::MERGE:
            e = rife_merge(fr, st.mo, st.mr, s);
            break;
        case Step::FINAL:
            e = rife_final(fr, d.nb, d.outs.data(), out3, s);
            break;
        }
        if (e != cudaSuccess) return e;
        if (prof) cudaEventRecord(ev[++si], s);
    }
    if (prof) {
        cudaEventSynchronize(ev.back());
        std::map<std::string, float> agg;
        for (size_t i = b; i < e; i++) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev[i - b], ev[i - b + 1]);
            const Step &st = d.steps[i];
            std::string k = st.kind == Step::GATHER ? "gather s" + std::to_string(st.g.s)
                          : st.kind == Step::ROW_PHASES ? "row phases x" + std::to_string(st.phase_plan.batch)
                          : st.kind == Step::FINAL ? "final"
                          : st.kind == Step::MERGE ? "merge"
                          : "conv " + std::to_string(st.w->cin) + "->" + std::to_string(st.w->cout) + " " +
                                std::to_string(st.a.W) + "x" + std::to_string(st.a.H) + (st.a.stride == 2 ? " s2" : "") +
                                (st.a.R ? " phase" + std::to_string(st.a.R) : "");
            agg[k] += ms;
        }
        float tot = 0;
        for (auto &kv : agg) tot += kv.second;
        for (auto &kv : agg) fprintf(stderr, "  %-34s %7.3f ms\n", kv.first.c_str(), kv.second);
        fprintf(stderr, "  total %.3f ms\n", tot);
        for (auto &e : ev) cudaEventDestroy(e);
    }
    return cudaSuccess;
}

cudaError_t Rife::Impl::ensure(int k, const void *in11, void *out3, cudaStream_t s)
{
    Impl &d = *this;
    const size_t b = d.part[k], e = d.part[k + 1];
    if (b == e) return cudaSuccess;
    if (!d.graph_ok) return cudaSuccess;
    if (!d.graph[k] || d.graph_in[k] != in11 || d.graph_out[k] != out3) {
        if (d.graph[k]) cudaGraphExecDestroy(d.graph[k]);
        d.graph[k] = nullptr;
        cudaGraph_t gr = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            d.graph_ok = false;
            return cudaSuccess;
        }
        cudaError_t r = d.enqueue(in11, out3, s, false, b, e);
        const cudaError_t ce = cudaStreamEndCapture(s, &gr);
        if (r != cudaSuccess || ce != cudaSuccess || !gr || cudaGraphInstantiate(&d.graph[k], gr, 0) != cudaSuccess) {
            if (gr) cudaGraphDestroy(gr);
            cudaGetLastError();
            d.graph[k] = nullptr;
            d.graph_ok = false;
            return cudaSuccess;
        }
        cudaGraphDestroy(gr);
        d.graph_in[k] = in11;
        d.graph_out[k] = out3;
    }
    return cudaSuccess;
}

cudaError_t Rife::Impl::launch(int k, const void *in11, void *out3, cudaStream_t s)
{
    Impl &d = *this;
    const size_t b = d.part[k], e = d.part[k + 1];
    if (b == e) return cudaSuccess;
    cudaError_t r = d.ensure(k, in11, out3, s);
    if (r != cudaSuccess) return r;
    if (!d.graph_ok || !d.graph[k]) return d.enqueue(in11, out3, s, false, b, e);
    return cudaGraphLaunch(d.graph[k], s);
}

cudaError_t Rife::run(const void *in11, float t, void *out3, cudaStream_t s) { return run(in11, t, out3, s, true, true); }

cudaError_t Rife::run(const void *in11, float t, void *out3, cudaStream_t s, bool enc0, bool enc1)
{
    Impl &d = *this->d;
    static const bool prof = getenv("AJI_NATIVE_PROFILE") != nullptr;
    float *h = d.dt_host + (d.dt_slot++ & (Impl::kDtSlots - 1));
    *h = t;
    cudaError_t e = cudaMemcpyAsync(d.dt, h, sizeof(float), cudaMemcpyHostToDevice, s);
    if (e != cudaSuccess) return e;
    const bool enc[2] = {enc0, enc1};
    if (prof) {
        for (int k = 0; k < 2; k++)
            if (enc[k] && (e = d.enqueue(in11, out3, s, true, d.part[k], d.part[k + 1])) != cudaSuccess) return e;
        return d.enqueue(in11, out3, s, true, d.part[2], d.part[3]);
    }
    if (enc[0] && enc[1] && d.F > 0) {
        // both encoder passes run concurrently on two streams (each has its own ping-pong buffers)
        for (int k = 0; k < 2; k++)
            if ((e = d.ensure(k, in11, out3, s)) != cudaSuccess) return e;
        if (d.graph_ok && d.graph[0] && d.graph[1]) {
            if ((e = cudaEventRecord(d.ev_in, s)) != cudaSuccess) return e;
            if ((e = cudaStreamWaitEvent(d.s2, d.ev_in, 0)) != cudaSuccess) return e;
            const cudaError_t e0 = cudaGraphLaunch(d.graph[0], s);
            const cudaError_t e1 = cudaGraphLaunch(d.graph[1], d.s2);
            if ((e = cudaEventRecord(d.ev_done, d.s2)) != cudaSuccess) return e;
            if ((e = cudaStreamWaitEvent(s, d.ev_done, 0)) != cudaSuccess) return e;
            if (e0 != cudaSuccess) return e0;
            if (e1 != cudaSuccess) return e1;
            return d.launch(2, in11, out3, s);
        }
    }
    for (int k = 0; k < 2; k++)
        if (enc[k] && (e = d.launch(k, in11, out3, s)) != cudaSuccess) return e;
    return d.launch(2, in11, out3, s);
}

cudaError_t Rife::move_frame(cudaStream_t s)
{
    Impl &d = *this->d;
    if (!d.frame.F || !d.fbytes) return cudaSuccess;
    return cudaMemcpyAsync(const_cast<void *>(d.frame.feat[0]), d.frame.feat[1], d.fbytes, cudaMemcpyDeviceToDevice, s);
}

std::string Rife::describe() const { return d->what; }
size_t Rife::device_bytes() const { return d->bytes; }

}  // namespace ajinative
