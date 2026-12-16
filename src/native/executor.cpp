// native/executor.cpp — see executor.h.
#include "native/executor.h"

#include <cstdio>
#include <cstdlib>

#include "native/layout.h"

namespace ajinative {

Executor::~Executor()
{
    for (void *b : buffers_) cudaFree(b);
    for (auto &w : weights_) release(*w);
}

const void *Executor::ptr(int t, const void *in, void *out) const
{
    if (t == kModelInput) return in;
    if (t == kModelOutput) return out;
    return t >= 0 ? tensor_[t] : nullptr;
}

std::unique_ptr<Executor> Executor::create(const Plan &plan, int in_w, int in_h, cudaStream_t s, std::string *why)
{
    auto fail = [&](const std::string &m) -> std::unique_ptr<Executor> {
        if (why) *why = m;
        return nullptr;
    };
    int dev = 0;
    std::string reason;
    if (cudaGetDevice(&dev) != cudaSuccess || !device_supported(dev, &reason)) return fail(reason.empty() ? "no CUDA device" : reason);
    Layout L;
    if (!layout(plan, in_w, in_h, &L, &reason)) return fail(reason);

    std::unique_ptr<Executor> e(new Executor());
    e->u_ = L.u;
    e->W_ = L.W;
    e->H_ = L.H;
    e->out_w_ = L.out_w;
    e->out_h_ = L.out_h;

    // weights and ops
    auto upload_w = [&](const PlanWeights &pw, int cin_pad, int cout_pad, const Weights **out) -> bool {
        e->weights_.push_back(std::make_unique<Weights>());
        Weights &w = *e->weights_.back();
        const cudaError_t ce = upload(w, pw.w.data(), pw.bias.data(), pw.slope.empty() ? nullptr : pw.slope.data(), pw.taps,
                                      pw.cin, cin_pad, pw.cout, cout_pad);
        if (ce != cudaSuccess) { reason = std::string("weight upload failed: ") + cudaGetErrorString(ce); return false; }
        const size_t wb = (size_t)pw.taps * cin_pad * cout_pad * 2 + (size_t)cout_pad * 4;
        e->bytes_ += wb;
        e->weight_bytes_ += wb;
        *out = &w;
        return true;
    };
    for (size_t i = 0; i < plan.steps.size(); i++) {
        const PlanStep &ps = plan.steps[i];
        Step st;
        st.src = ps.src;
        st.resid = ps.resid;
        st.dst = ps.dst;
        if (ps.kind == PlanStep::CONCAT) {
            st.concat = true;
            const Weights *w;
            if (!upload_w(ps.w, L.cin_pad[i], L.cout_pad[i], &w)) return fail(reason);
            st.cop = ConcatConv1x1{ps.c, ps.nsrc, w};
            for (int k = 0; k < 4; k++) st.srcs[k] = ps.srcs[k];
            if (!supported(st.cop, &reason)) return fail("concat: " + reason);
        } else {
            st.op.in = (Input)ps.in;
            st.op.act = (Act)ps.act;
            st.op.gate = (Gate)ps.gate;
            st.op.out = (Output)ps.out;
            st.op.cin = ps.cin;
            st.op.cout = ps.cout;
            st.op.in_norm = ps.in_norm;
            st.op.out_clamp = ps.out_clamp;
            for (int c = 0; c < 3; c++) {
                st.op.in_mean[c] = ps.in_mean[c];
                st.op.in_scale[c] = ps.in_scale[c];
            }
            if (!upload_w(ps.w, L.cin_pad[i], L.cout_pad[i], &st.op.w)) return fail(reason);
            if (ps.gate == 2 && !upload_w(ps.att, ps.att.cin, ps.att.cout, &st.op.att)) return fail(reason);
            if (!supported(st.op, &reason)) return fail("conv " + std::to_string(ps.cin) + "->" + std::to_string(ps.cout) + ": " + reason);
        }
        e->steps_.push_back(st);
    }

    // feature buffers, as the layout assigned them
    for (size_t need : L.buffer_bytes) {
        void *b = nullptr;
        const cudaError_t ce = cudaMalloc(&b, need);
        if (ce != cudaSuccess) return fail(std::string("feature buffer allocation failed: ") + cudaGetErrorString(ce));
        e->buffers_.push_back(b);
        e->bytes_ += need;
    }
    e->tensor_.assign(plan.channels.size(), nullptr);
    for (size_t t = 0; t < L.buffer.size(); t++)
        if (L.buffer[t] >= 0) e->tensor_[t] = e->buffers_[L.buffer[t]];

    // tile variants from the ops' shapes
    for (Step &st : e->steps_)
        if (!st.concat) st.variant = tile_variant(st.op);
    if (const char *env = std::getenv("AJI_TMP_GPICK"); env && *env) {
        void *in = nullptr, *out = nullptr;
        const size_t in_bytes = (size_t)3 * in_w * in_h * 2, out_bytes = (size_t)3 * e->out_w_ * e->out_h_ * 2;
        cudaMalloc(&in, in_bytes);
        cudaMalloc(&out, out_bytes);
        cudaMemsetAsync(in, 0, in_bytes, s);
        for (Step &st : e->steps_) {
            if (st.concat) {
                const void *srcs[4];
                for (int k = 0; k < 4; k++) srcs[k] = e->ptr(st.srcs[k], in, out);
                launch(st.cop, srcs, const_cast<void *>(e->ptr(st.dst, in, out)), e->W_ * e->H_, 0, s);
                continue;
            }
            Tensors t;
            t.src = e->ptr(st.src, in, out);
            t.resid = e->ptr(st.resid, in, out);
            t.dst = const_cast<void *>(e->ptr(st.dst, in, out));
            float tv[4] = {};
            for (int v = 0; v < 4; v++) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                for (int i = 0; i < 2; i++) launch(st.op, t, e->H_, e->W_, v, s);
                cudaEventRecord(e0, s);
                for (int i = 0; i < 5; i++) launch(st.op, t, e->H_, e->W_, v, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                cudaEventElapsedTime(&tv[v], e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
            }
            int best = 0;
            for (int v = 1; v < 4; v++)
                if (tv[v] < tv[best]) best = v;
            std::fprintf(stderr, "GP c cin %d cout %d in %d act %d gate %d out %d H %d W %d rule %d timed %d : %.4f %.4f %.4f %.4f\n", st.op.cin, st.op.cout,
                         (int)st.op.in, (int)st.op.act, (int)st.op.gate, (int)st.op.out, e->H_, e->W_, st.variant, best, tv[0] / 5, tv[1] / 5,
                         tv[2] / 5, tv[3] / 5);
            if (env[0] == '1') st.variant = best;
            launch(st.op, t, e->H_, e->W_, st.variant, s);
        }
        cudaStreamSynchronize(s);
        cudaFree(in);
        cudaFree(out);
    }
    (void)s;
    return e;
}

cudaError_t Executor::run(const void *in, void *out, int w, int h, cudaStream_t s) const
{
    if (w < 1 || h < 1 || w % u_ || h % u_ || w / u_ > W_ || h / u_ > H_) return cudaErrorInvalidValue;
    const int W = w / u_, H = h / u_;
    for (const Step &st : steps_) {
        cudaError_t ce;
        if (st.concat) {
            const void *srcs[4];
            for (int k = 0; k < 4; k++) srcs[k] = ptr(st.srcs[k], in, out);
            ce = launch(st.cop, srcs, const_cast<void *>(ptr(st.dst, in, out)), W * H, 0, s);
        } else {
            Tensors t;
            t.src = ptr(st.src, in, out);
            t.resid = ptr(st.resid, in, out);
            t.dst = const_cast<void *>(ptr(st.dst, in, out));
            ce = launch(st.op, t, H, W, st.variant, s);
        }
        if (ce != cudaSuccess) return ce;
    }
    return cudaSuccess;
}

}  // namespace ajinative
