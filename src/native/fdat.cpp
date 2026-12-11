// native/fdat.cpp — FDAT (traiNNer-redux fdat_arch: IllustrationJaNai's FDAT_M/XL) on native kernels:
// conv_first (after the 2x pixel-unshuffle for the 2x models), the body (fdat_body.h), conv_after
// plus the shallow features, and the transpose+conv upsampler (two stride-2 transposed convs as
// phase convs, a 3x3 conv).
#include <algorithm>
#include <cstdio>
#include <memory>
#include <vector>

#include "native/fdat_body.h"
#include "native/img_kernels.h"
#include "native/imgnet.h"
#include "native/recbackbone.h"

namespace ajinative {
namespace {

using namespace onnxread;

class Fdat : public ImgNet, public RecBackbone, private FdatImageBuffers {
public:
    static std::unique_ptr<ImgNet> build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why);
    cudaError_t run(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s) override;
    int scale() const override { return unshuffle ? 2 : 4; }
    std::string describe() const override { return what; }
    size_t device_bytes() const override { return res.bytes + body.device_bytes(); }
    size_t weight_bytes() const override { return res.weight_bytes + body.weight_bytes(); }
    bool accepts(int w, int h) const override
    {
        return w > 0 && h > 0 && w <= maxw && h <= maxh && (!unshuffle || (w % 2 == 0 && h % 2 == 0));
    }

    // RecBackbone: the run's three phases at the built size; the shallow features in XS (also the
    // body's residual), the deep ones in T
    int channels() const override { return C; }
    int feat_stride() const override { return CP; }
    int trunk_stride() const override { return unshuffle ? 2 : 1; }
    cudaError_t rec_shallow(const void *in, cudaStream_t s) override { return phase_run(1, in, nullptr, s); }
    cudaError_t rec_body(cudaStream_t s) override { return phase_run(2, nullptr, nullptr, s); }
    cudaError_t rec_tail(void *out, cudaStream_t s) override { return phase_run(4, nullptr, out, s); }
    void *feat() override { return XS; }
    const void *deep() override { return T; }
    std::string rec_describe() const override { return describe(); }
    size_t rec_device_bytes() const override { return device_bytes(); }

private:
    DevRes res;
    FdatBody body;
    int C = 0, CP = 0, UP = 0, maxw = 0, maxh = 0;  // UP: up0's channels per output phase
    bool unshuffle = false;
    GOp first, after, up0[2], up2[2], up3;
    LifetimeCheck *checks = LifetimeCheck::active;
    float *wsp = nullptr;
    size_t ws_floats = 0;
    std::string what;
    int run_phases = 7;  // of run(): 1 shallow features, 2 body, 4 upsampler

    cudaError_t phase_run(int ph, const void *in, void *out, cudaStream_t s)
    {
        run_phases = ph;
        const cudaError_t e = run(in, false, out, false, maxw, maxh, s);
        run_phases = 7;
        return e;
    }

    // The gconv ops of a run around the body: [0] conv_first, then conv_after and the upsampler.
    void gplan(int bw, int bh, std::vector<std::pair<GOp *, GConvArgs>> *ops);
};

void Fdat::gplan(int bw, int bh, std::vector<std::pair<GOp *, GConvArgs>> *ops)
{
    ops->clear();
    ops->push_back({&first, ga(IN16, 16, bh, bw, XS, CP, bh, bw)});
    GConvArgs a = ga(body.out(), CP, bh, bw, T, CP, bh, bw);
    a.r1 = XS;
    a.r1_stride = CP;
    ops->push_back({&after, a});
    for (int py = 0; py < 2; py++) {
        GConvArgs u = ga(T, CP, bh, bw, U1, UP, bh, bw);
        u.R = 2;
        u.sy = py;
        u.act = GAct::Gelu;
        ops->push_back({&up0[py], u});
    }
    for (int py = 0; py < 2; py++) {
        GConvArgs u = ga(U1, UP, 2 * bh, 2 * bw, U2, 16, 2 * bh, 2 * bw);
        u.R = 2;
        u.sy = py;
        ops->push_back({&up2[py], u});
    }
    ops->push_back({&up3, ga(U2, 16, 4 * bh, 4 * bw, O16, 16, 4 * bh, 4 * bw)});
    for (auto &o : *ops) {
        o.second.ws = wsp;
        o.second.ws_floats = ws_floats;
    }
}

std::unique_ptr<ImgNet> Fdat::build(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    Reader rd(g);
    if (!FdatBody::present(rd, "/")) return refuse(why, "not an FDAT graph"), nullptr;
    std::unique_ptr<Fdat> f(new Fdat);
    Conv cfirst, cafter, cu0, cu2, cu3;
    if (rd.node("/conv_first/conv_first.1/Conv")) {
        if (!rd.conv("/conv_first/conv_first.1/Conv", &cfirst, why)) return nullptr;
        f->unshuffle = true;
        if (cfirst.cin != 12) return refuse(why, "FDAT unshuffle input"), nullptr;
    } else {
        if (!rd.conv("/conv_first/Conv", &cfirst, why)) return nullptr;
        if (cfirst.cin != 3) return refuse(why, "FDAT input channels"), nullptr;
    }
    const int C = f->C = cfirst.cout;
    f->CP = pad16(C);
    if (!rd.conv("/conv_after/Conv", &cafter, why) || !rd.conv("/upsampler/upsampler.0/ConvTranspose", &cu0, why) ||
        !rd.conv("/upsampler/upsampler.2/ConvTranspose", &cu2, why) || !rd.conv("/upsampler/upsampler.3/Conv", &cu3, why))
        return nullptr;
    if (cu0.cin != C || cu0.cout != C || cu2.cin != C || cu2.cout != 3 || cu3.cin != 3 || cu3.cout != 3)
        return refuse(why, "FDAT upsampler shape (expected transpose+conv)"), nullptr;
    if (!f->body.parse(rd, "/", C, why)) return nullptr;
    const int CP = f->CP;
    // the phase scatter splits each phase into 64-channel tiles: pad up0's phases to 64 (FDAT-Tiny's 96 -> 128)
    const int UP = f->UP = (CP + 63) / 64 * 64;
    f->first.w = f->res.gup(conv_taps(cfirst, nullptr), cfirst.b, cfirst.cin, 16, C, CP);
    f->after.w = f->res.gup(conv_taps(cafter, nullptr), cafter.b, C, CP, C, CP);
    for (int py = 0; py < 2; py++) {
        std::vector<uint16_t> w;
        std::vector<float> b;
        phase_weights(cu0, 2, py, UP, &w, &b);
        f->up0[py].w = f->res.gup(w, b, C, CP, 2 * UP, 2 * UP);
        phase_weights(cu2, 2, py, 16, &w, &b);
        f->up2[py].w = f->res.gup(w, b, C, CP, 32, 32);
    }
    f->up3.w = f->res.gup(conv_taps(cu3, nullptr), cu3.b, 3, 16, 3, 16);

    // buffers for the largest tile
    f->maxw = max_w;
    f->maxh = max_h;
    const int bw = f->unshuffle ? max_w / 2 : max_w, bh = f->unshuffle ? max_h / 2 : max_h;
    const size_t M = (size_t)bw * bh, CPb = (size_t)CP * 2;
    // XS (the body input, also conv_after's residual) on its own; the rest in one arena shared, as
    // TFDAT's is, by phases that never overlap in time: the input (IN16, before the body), the body
    // (its scratch, its output G first) and the tail (T, U1, U2, O16, after G).
    f->XS = f->res.alloc(M * CPb);
    if (f->res.failed) return refuse(why, "out of GPU memory"), nullptr;
    const bool disjoint = f->checks && f->checks->disjoint_features;
    FdatPhaseLayout count{nullptr, nullptr, disjoint};
    f->phases(count, M, CP, UP);
    f->body.image_phases(count, M);
    auto *arena = static_cast<char *>(f->res.alloc(count.high));
    if (!arena) return refuse(why, "out of GPU memory"), nullptr;
    LifetimePlan view;
    FdatPhaseLayout bound{arena, f->checks ? &view : nullptr, disjoint};
    f->phases(bound, M, CP, UP);
    if (!f->body.setup(bw, bh, s, why, arena, &bound, f->checks)) return nullptr;
    if (f->checks) {
        if (f->checks->edit) f->checks->edit(view);
        f->checks->capture(view, arena, count.high);
        LifetimePlan residual;
        residual.buffers.push_back({&f->XS, M * CPb, {{2,12}}, 0, "XS"});
        f->checks->capture(residual, f->XS, M * CPb);
    }
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    for (int sz : {0, 1}) {
        f->gplan(sz ? std::min(bw, 32) : bw, sz ? std::min(bh, 32) : bh, &ops);
        f->ws_floats = std::max(f->ws_floats, gworkspace_max(ops));
    }
    if (f->ws_floats && !(f->wsp = (float *)f->res.alloc(f->ws_floats * 4))) return refuse(why, "out of GPU memory"), nullptr;
    if (f->checks) {
        f->checks->region(f->wsp, f->ws_floats * sizeof(float));
        if (!f->checks->valid()) return refuse(why, f->checks->error), nullptr;
    }
    f->gplan(bw, bh, &ops);
    if (!gprepare(ops, s, why)) return nullptr;
    if (cudaStreamSynchronize(s) != cudaSuccess) return refuse(why, "CUDA error during setup"), nullptr;
    f->what = "FDAT " + std::to_string(f->scale()) + "x, " + f->body.describe();
    return std::unique_ptr<ImgNet>(f.release());
}

cudaError_t Fdat::run(const void *in, bool in_f32, void *out, bool out_f32, int w, int h, cudaStream_t s)
{
    if (!accepts(w, h)) return cudaErrorInvalidValue;
    const int bw = unshuffle ? w / 2 : w, bh = unshuffle ? h / 2 : h;
    std::vector<std::pair<GOp *, GConvArgs>> ops;
    gplan(bw, bh, &ops);
    StepProf pr(s);
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return e_; } while (0)
#define STEP(n) do { if (checks && !checks->enter(n, [&](void *p, size_t bytes) { \
    return cudaMemsetAsync(p, 0xff, bytes, s) == cudaSuccess; })) return cudaErrorInvalidValue; } while (0)
    auto gl = [&](size_t i) -> cudaError_t {
        constexpr int steps[] = {2,12,13,13,14,14,15};
        const int step = steps[i];
        const auto &a = ops[i].second;
        STEP(step);
        if (checks && !checks->workspace(step, a.ws, a.ws_floats * sizeof(float))) return cudaErrorInvalidValue;
        return glaunch(*ops[i].first->w, a, ops[i].first->variant, s);
    };
    if (run_phases & 1) {
        STEP(1);
        CK(img_to_nhwc(in, in_f32, w, h, unshuffle, IN16, 16, s));
        pr.mark(P_IO);
        CK(gl(0));  // conv_first -> XS
        pr.mark(P_CONV);
    }
    if (run_phases & 2) {
        CK(body.run(XS, bw, bh, s, &pr));
        CK(gl(1));  // conv_after + XS
        pr.mark(P_CONV);
    }
    if (run_phases & 4) {
        for (size_t i = 2; i < ops.size(); i++) CK(gl(i));
        pr.mark(P_UP);
        STEP(16);
        CK(img_from_nhwc(O16, 16, 4 * bw, 4 * bh, out, out_f32, s));
        pr.mark(P_IO);
    }
#undef STEP
#undef CK
    char label[48];
    snprintf(label, sizeof(label), "fdat %dx%d", w, h);
    pr.report(label);
    return cudaSuccess;
}

}  // namespace

std::unique_ptr<ImgNet> build_fdat(const OnnxGraph &g, int max_w, int max_h, cudaStream_t s, std::string *why)
{
    return Fdat::build(g, max_w, max_h, s, why);
}

}  // namespace ajinative
